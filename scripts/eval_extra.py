#!/usr/bin/env python3
"""Extra evaluations: reference points for the CLIP metrics and a larger attribute-swap test.

  refs  CLIP similarity / R-precision for the REAL test photos and for model C with NO text.
  swap  20 prompt pairs x many seeds for A, B and C; all models share prompts and starting noise.

Both are scored with CLIP ViT-B/32 and with the larger ViT-L/14, which is not the model that
conditions the UNet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval_t2i import ClipScorer, generate, load_models, r_precision
from src.data.cub import CubDataset
from src.data.transforms import minus1_1_to_pil
from src.diffusion.sample import ddim_sample
from src.diffusion.schedule import CosineSchedule
from src.utils.amp import autocast_context
from src.utils.ckpt import load_checkpoint
from src.utils.config import load_yaml
from src.utils.device import get_device

SCORERS = {"vit_b32": "openai/clip-vit-base-patch32", "vit_l14": "openai/clip-vit-large-patch14"}

# (template, first colour pair); each yields a prompt and the same prompt with the two colours exchanged.
SWAPS = [
    ("a small bird with a {} crown and a {} throat", "red", "black"),
    ("a yellow bird with a {} belly and {} wings", "white", "blue"),
    ("a bird with a {} head and a {} body", "red", "gray"),
    ("a bird with a {} head and a {} body", "black", "yellow"),
    ("a bird with a {} head and a {} body", "blue", "white"),
    ("a bird with {} wings and a {} belly", "black", "yellow"),
    ("a bird with {} wings and a {} belly", "brown", "white"),
    ("a bird with {} wings and a {} belly", "blue", "orange"),
    ("a bird with a {} breast and a {} back", "red", "black"),
    ("a bird with a {} breast and a {} back", "yellow", "brown"),
    ("a bird with a {} breast and a {} back", "white", "blue"),
    ("a bird with {} wings and a {} tail", "black", "red"),
    ("a bird with {} wings and a {} tail", "white", "black"),
    ("a bird with a {} crown and {} wings", "yellow", "black"),
    ("a bird with a {} crown and {} wings", "blue", "brown"),
    ("a bird with a {} throat and a {} belly", "black", "white"),
    ("a bird with a {} throat and a {} belly", "red", "yellow"),
    ("a bird with a {} beak and a {} head", "yellow", "black"),
    ("a bird with a {} beak and a {} head", "black", "white"),
    ("a bird with a {} head and {} wings", "orange", "black"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["refs", "swap"])
    p.add_argument("--settings", default="runs/sweep/chosen.json")
    p.add_argument("--data_root", default="data/cub/CUB_200_2011")
    p.add_argument("--vae_ckpt", default="runs/vae/vae_ema.pt")
    p.add_argument("--n_notext", type=int, default=2048)
    p.add_argument("--seeds", type=int, default=64, help="Noise seeds per swap prompt.")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", default="results/extra")
    return p.parse_args()


def sampling_config(settings_path: Path) -> tuple[dict, float]:
    chosen = json.loads(settings_path.read_text(encoding="utf-8-sig"))
    cfg = load_yaml(ROOT / "configs/unet_C.yaml")
    cfg.update(ddim_steps=chosen["ddim_steps"], ddim_eta=chosen["ddim_eta"], x0_clip=chosen["x0_clip"])
    return cfg, float(chosen["guidance_w"])


def load_unet(exp: str, ckpt: str, vae_ckpt: dict, device):
    cfg = load_yaml(ROOT / f"configs/unet_{exp}.yaml")
    return load_models(cfg, load_checkpoint(ROOT / ckpt), vae_ckpt, device)


def clip_summary(img: torch.Tensor, txt: torch.Tensor) -> dict:
    sims = (img * txt).sum(-1)
    return {"n": int(img.size(0)), "clip_similarity": float(sims.mean()), "clip_r_precision": r_precision(img, txt, 0)}


@torch.no_grad()
def run_refs(args, device, out: Path) -> None:
    ds = CubDataset(ROOT / args.data_root, split="test", require_captions=True)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()  # as eval_t2i
    captions = [ds.samples[i]["captions"][0] for i in order]
    real_paths = [ROOT / "runs/eval_real_test" / f"{ds.samples[i]['image_id']:05d}.png" for i in order]

    cfg, _ = sampling_config(ROOT / args.settings)
    vae_ckpt = load_checkpoint(ROOT / args.vae_ckpt)
    unet, vae, _, sigma = load_unet("C", "runs/unet_C/unet_ema.pt", vae_ckpt, device)
    schedule = CosineSchedule(1000, device=device)
    pils = []
    bs = args.batch_size
    for start in tqdm(range(0, args.n_notext, bs), desc="no-text", mininterval=30):
        n = min(bs, args.n_notext - start)
        null = unet.make_uncond(n, 77, device, torch.float32)
        torch.manual_seed(100_000 + start)

        def fn(z, t, text):
            with autocast_context(device, "amp_fp16"):
                return unet(z, t, text).float()

        z = ddim_sample(fn, schedule, (n, 4, 64, 64), null, null, steps=int(cfg["ddim_steps"]),
                        eta=float(cfg["ddim_eta"]), guidance_w=1.0, device=device, progress=False,
                        x0_clip=float(cfg["x0_clip"]))
        with autocast_context(device, "amp_fp16"):
            images = vae.decode(z * sigma)
        pils.extend(minus1_1_to_pil(im) for im in images.float().clamp(-1, 1))
    del unet, vae
    torch.cuda.empty_cache()

    result = {}
    for key, name in SCORERS.items():
        scorer = ClipScorer(device, name)
        txt = torch.cat([scorer.text_embeds(captions[i : i + 64]) for i in range(0, len(captions), 64)])
        real = torch.cat([
            scorer.image_embeds([Image.open(p).convert("RGB") for p in real_paths[i : i + 64]])
            for i in range(0, len(real_paths), 64)
        ])
        none = torch.cat([scorer.image_embeds(pils[i : i + 64]) for i in range(0, len(pils), 64)])
        result[key] = {"real_photos": clip_summary(real, txt), "model_C_no_text": clip_summary(none, txt[: len(none)])}
        del scorer
        torch.cuda.empty_cache()
    (out / "references.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def bootstrap(wins: torch.Tensor, draws: int = 10_000) -> list[float]:
    """95% interval of mean(wins) resampling whole prompt pairs. wins: [pairs, trials]."""
    per_pair = wins.float().mean(1)
    gen = torch.Generator().manual_seed(0)
    idx = torch.randint(0, len(per_pair), (draws, len(per_pair)), generator=gen)
    means = per_pair[idx].mean(1)
    return [float(torch.quantile(means, 0.025)), float(torch.quantile(means, 0.975))]


@torch.no_grad()
def run_swap(args, device, out: Path) -> None:
    models = {
        "A_400k": ("A", "runs/unet_A/unet_step400000.pt"),
        "B_400k": ("B", "runs/unet_B/unet_step400000.pt"),
        "C_400k": ("C", "runs/unet_C/unet_step400000.pt"),
    }
    prompts = [[t.format(a, b), t.format(b, a)] for t, a, b in SWAPS]
    cfg, w = sampling_config(ROOT / args.settings)
    vae_ckpt = load_checkpoint(ROOT / args.vae_ckpt)
    schedule = CosineSchedule(1000, device=device)
    scorers = {key: ClipScorer(device, name) for key, name in SCORERS.items()}
    text = {key: [scorer.text_embeds(pair) for pair in prompts] for key, scorer in scorers.items()}
    wins: dict[str, dict[str, torch.Tensor]] = {}
    for model_name, (exp, ckpt) in models.items():
        saved = out / f"swap_{model_name}.pt"
        if saved.is_file():
            wins[model_name] = torch.load(saved, weights_only=True)
            print("loaded", saved.name)
            continue
        unet, vae, clip, sigma = load_unet(exp, ckpt, vae_ckpt, device)
        table = {key: torch.zeros(len(prompts), 2 * args.seeds, dtype=torch.bool) for key in scorers}
        for p, pair in enumerate(tqdm(prompts, desc=model_name, mininterval=30)):
            for side, prompt in enumerate(pair):
                pils = []
                for start in range(0, args.seeds, args.batch_size):
                    n = min(args.batch_size, args.seeds - start)
                    # Same noise for both prompts of a pair and for every model.
                    torch.manual_seed(10_000 * p + start)
                    imgs = generate(unet, vae, clip, schedule, [prompt] * n, sigma, cfg, device, w)
                    pils.extend(minus1_1_to_pil(im) for im in imgs)
                if p < 6:
                    keep = out / "swap_images" / model_name
                    keep.mkdir(parents=True, exist_ok=True)
                    for k in range(4):
                        pils[k].save(keep / f"pair{p:02d}_side{side}_seed{k}.png")
                for key, scorer in scorers.items():
                    sims = scorer.image_embeds(pils) @ text[key][p].T  # [seeds, 2]
                    table[key][p, side * args.seeds : (side + 1) * args.seeds] = sims[:, side] > sims[:, 1 - side]
        torch.save(table, saved)
        wins[model_name] = table
        del unet, vae, clip
        torch.cuda.empty_cache()

    summary = {"prompt_pairs": prompts, "seeds_per_prompt": args.seeds, "chance": 0.5, "scorers": {}}
    for key in scorers:
        entry = {}
        for name, table in wins.items():
            entry[name] = {"accuracy": float(table[key].float().mean()), "ci95": bootstrap(table[key]),
                           "n_images": table[key].numel()}
        for other in ("A_400k", "B_400k"):
            diff = wins["C_400k"][key].float() - wins[other][key].float()
            entry[f"C_minus_{other}"] = {"difference": float(diff.mean()), "ci95": bootstrap(diff)}
        summary["scorers"][key] = entry
    (out / "swap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["scorers"], indent=2))


def main() -> None:
    args = parse_args()
    device = get_device()
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (run_refs if args.task == "refs" else run_swap)(args, device, out)


if __name__ == "__main__":
    main()
