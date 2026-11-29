#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cub import CubDataset
from src.data.transforms import minus1_1_to_pil
from src.diffusion.sample import ddim_sample
from src.diffusion.schedule import CosineSchedule
from src.text.clip_embed import CLIPTextEmbedder
from src.text.condition import TextCondition
from src.unet.model import unet_from_config
from src.utils.amp import autocast_context
from src.utils.ckpt import load_checkpoint, unet_state_dict
from src.utils.config import latent_scale_from_ckpt, load_yaml
from src.utils.device import get_device
from src.utils.fid import folder_statistics, frechet_distance, load_inception
from src.utils.seed import set_seed
from src.vae.model import AutoencoderKL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--unet_config", default="configs/unet_C.yaml")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vae_ckpt", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--out_dir", default="runs/unet_C/eval")
    p.add_argument("--n_fid", type=int, default=None, help="Number of generated images. 30000 for paper tables.")
    p.add_argument("--skip_fid", action="store_true")
    p.add_argument("--split", choices=["train", "test"], default="test",
                   help="Captions and real images. Use train to pick settings, test to report.")
    p.add_argument("--real_dir", default=None, help="Cache of real images (default runs/eval_real_<split>).")
    p.add_argument("--ddim_steps", type=int, default=None)
    p.add_argument("--ddim_eta", type=float, default=None)
    p.add_argument("--x0_clip", type=float, default=None, help="Clip range for predicted x0 (default 5).")
    p.add_argument("--w_global", type=float, default=None, help="Separate guidance for the pooled-text pathway.")
    p.add_argument("--w_local", type=float, default=None, help="Separate guidance for the token pathway.")
    p.add_argument("--drop_global", choices=["none", "early", "late", "all"], default="none")
    p.add_argument("--drop_local", choices=["none", "early", "late", "all"], default="none")
    p.add_argument("--delete_generated", action="store_true", help="Remove generated PNGs after scoring.")
    p.add_argument("--skip_is", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="Same seed => same captions and noise for A/B/C.")
    p.add_argument("--guidance_w", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--swap_seeds", type=int, default=32, help="Noise seeds per swap prompt.")
    p.add_argument("--raw_weights", action="store_true", help="Use raw weights even if the checkpoint has EMA.")
    return p.parse_args()


def load_models(unet_cfg, unet_ckpt, vae_ckpt, device, use_ema: bool = True):
    sigma = latent_scale_from_ckpt(vae_ckpt)
    unet = unet_from_config(unet_ckpt.get("config", unet_cfg))
    unet.load_state_dict(unet_state_dict(unet_ckpt, use_ema))
    unet.to(device).eval()
    vae = AutoencoderKL(latent_channels=int(unet_cfg.get("latent_channels", 4)))
    vae.load_state_dict(vae_ckpt["model"] if "model" in vae_ckpt else vae_ckpt)
    vae.to(device).eval()
    clip = CLIPTextEmbedder(unet_cfg.get("clip_model", "openai/clip-vit-base-patch32")).to(device)
    return unet, vae, clip, sigma


def uses_variant(cfg: dict) -> bool:
    keys = ("w_global", "w_local", "drop_global", "drop_local")
    return any(cfg.get(k) not in (None, "none") for k in keys)


def variant_eps_fn(model_fn, uncond: TextCondition, cfg: dict, guidance_w: float):
    """Guided noise prediction with separately controllable text pathways.

    Nested guidance:  eps = e_null + w_g (e_global - e_null) + w_l (e_full - e_global)
    where e_global sees only the pooled vector (tokens replaced by the learned null token).
    With w_g == w_l == w this is exactly standard classifier-free guidance, using two
    model calls instead of three.

    drop_global / drop_local remove one pathway during "early" (t >= 500, noisy),
    "late" (t < 500) or "all" sampling steps.
    """
    w_g = float(cfg["w_global"]) if cfg.get("w_global") is not None else guidance_w
    w_l = float(cfg["w_local"]) if cfg.get("w_local") is not None else guidance_w

    def removed(which: str, t: int) -> bool:
        stage = cfg.get(which) or "none"
        return stage == "all" or (stage == "early" and t >= 500) or (stage == "late" and t < 500)

    def fn(z, t, cond: TextCondition):
        step = int(t[0])
        pooled = uncond.pooled if removed("drop_global", step) else cond.pooled
        tokens = uncond.tokens if removed("drop_local", step) else cond.tokens
        full = TextCondition(tokens=tokens, pooled=pooled)
        n = z.size(0)
        if w_g == w_l:
            parts = [uncond, full]
        else:
            parts = [uncond, TextCondition(tokens=uncond.tokens, pooled=pooled), full]
        mixed = TextCondition(
            tokens=torch.cat([c.tokens for c in parts], 0), pooled=torch.cat([c.pooled for c in parts], 0)
        )
        eps = model_fn(torch.cat([z] * len(parts), 0), torch.cat([t] * len(parts), 0), mixed).split(n, 0)
        if w_g == w_l:
            return eps[0] + w_g * (eps[1] - eps[0])
        return eps[0] + w_g * (eps[1] - eps[0]) + w_l * (eps[2] - eps[1])

    return fn


@torch.no_grad()
def generate(unet, vae, clip, schedule, prompts, sigma, cfg, device, guidance_w: float) -> torch.Tensor:
    cond = clip(prompts, device=device)
    uncond = unet.make_uncond(len(prompts), cond.tokens.size(1), device, cond.tokens.dtype)
    shape = (
        len(prompts),
        int(cfg.get("latent_channels", 4)),
        int(cfg.get("latent_size", 64)),
        int(cfg.get("latent_size", 64)),
    )

    def plain_fn(z, t, text):
        with autocast_context(device, "amp_fp16"):
            eps = unet(z, t, text)
        return eps.float()

    model_fn = plain_fn
    if uses_variant(cfg):
        model_fn = variant_eps_fn(plain_fn, uncond, cfg, guidance_w)
        guidance_w = 1.0  # guidance is applied inside model_fn; the sampler must not apply it again

    z = ddim_sample(
        model_fn,
        schedule,
        shape,
        cond,
        uncond,
        steps=int(cfg.get("ddim_steps", 50)),
        eta=float(cfg.get("ddim_eta", 0.0)),
        guidance_w=guidance_w,
        device=device,
        progress=False,
        x0_clip=float(cfg.get("x0_clip", 5.0)),
    )
    with autocast_context(device, "amp_fp16"):
        images = vae.decode(z * sigma)
    return images.float().clamp(-1, 1)


class ClipScorer:
    """CLIP image/text similarity (evaluation only, never used for training)."""

    def __init__(self, device, name: str = "openai/clip-vit-base-patch32") -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def image_embeds(self, pils: list) -> torch.Tensor:
        inputs = self.processor(images=pils, return_tensors="pt").to(self.device)
        return torch.nn.functional.normalize(self.model.get_image_features(**inputs), dim=-1).cpu()

    @torch.no_grad()
    def text_embeds(self, prompts: list[str]) -> torch.Tensor:
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        return torch.nn.functional.normalize(self.model.get_text_features(**inputs), dim=-1).cpu()


def swap_partner(index: int) -> int:
    """Swap prompts are listed in pairs: 0<->1, 2<->3, ..."""
    return index ^ 1


def r_precision(img: torch.Tensor, txt: torch.Tensor, seed: int, n_candidates: int = 100) -> float:
    """CLIP R-precision@1: the true caption against n_candidates-1 random other captions."""
    gen = torch.Generator().manual_seed(seed)
    n = img.size(0)
    k = min(n_candidates, n) - 1
    hits = 0
    for i in range(n):
        others = torch.randperm(n - 1, generator=gen)[:k]
        others = others + (others >= i).long()
        own = float(img[i] @ txt[i])
        hits += int(own > float((txt[others] @ img[i]).max()))
    return hits / n


def inception_score(gen_dir: Path, device, batch_size: int = 64) -> tuple[float, float]:
    """ImageNet InceptionV3 IS. NOT comparable to CUB papers, which use a CUB-finetuned net."""
    import numpy as np
    from torchmetrics.image.inception import InceptionScore

    metric = InceptionScore(splits=10).to(device)
    paths = sorted(gen_dir.glob("*.png"))
    paths = [paths[i] for i in torch.randperm(len(paths), generator=torch.Generator().manual_seed(0)).tolist()]
    for start in range(0, len(paths), batch_size):
        arrs = [np.array(Image.open(p).convert("RGB")) for p in paths[start : start + batch_size]]
        metric.update(torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(device))
    mean, std = metric.compute()
    return float(mean), float(std)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    eval_cfg = load_yaml(args.config)
    unet_cfg = load_yaml(args.unet_config)
    cfg = {**unet_cfg, **eval_cfg}
    seed = int(args.seed if args.seed is not None else eval_cfg.get("seed", 0))
    set_seed(seed)
    if args.ddim_steps:
        cfg["ddim_steps"] = args.ddim_steps
    if args.ddim_eta is not None:
        cfg["ddim_eta"] = args.ddim_eta
    if args.x0_clip is not None:
        cfg["x0_clip"] = args.x0_clip
    variant = {k: getattr(args, k) for k in ("w_global", "w_local", "drop_global", "drop_local")}
    cfg.update(variant)
    device = get_device()
    out_dir = Path(args.out_dir)
    gen_dir = out_dir / "generated"
    real_dir = Path(args.real_dir or f"runs/eval_real_{args.split}")
    for d in (gen_dir, real_dir):
        d.mkdir(parents=True, exist_ok=True)
    if any(gen_dir.glob("*.png")):
        raise SystemExit(f"{gen_dir} already holds images. Use a new --out_dir so old files are not mixed in.")

    unet_ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    vae_ckpt = load_checkpoint(args.vae_ckpt, map_location="cpu")
    unet, vae, clip, sigma = load_models(cfg, unet_ckpt, vae_ckpt, device, use_ema=not args.raw_weights)
    scorer = ClipScorer(device, cfg.get("clip_model", "openai/clip-vit-base-patch32"))
    schedule = CosineSchedule(int(cfg.get("timesteps", 1000)), device=device)
    w_default = float(args.guidance_w if args.guidance_w is not None else cfg.get("default_guidance_w", 3.0))

    # Guidance qualitative grid (same starting noise for every w)
    prompt = "a small bird with a red crown and a black throat"
    grid_imgs = []
    for w in cfg.get("guidance_grid", [1.0, 3.0, 5.0, 7.5]):
        torch.manual_seed(seed)
        img = generate(unet, vae, clip, schedule, [prompt], sigma, cfg, device, float(w))[0]
        grid_imgs.append(minus1_1_to_pil(img))
    canvas = Image.new("RGB", (256 * len(grid_imgs), 256))
    for i, im in enumerate(grid_imgs):
        canvas.paste(im, (i * 256, 0))
    canvas.save(out_dir / "guidance_grid.png")

    # Color/part swap: is each image closer to its own prompt than to the swapped one?
    swap = list(cfg.get("swap_prompts", []))
    swap_scores = {}
    if len(swap) >= 2 and args.swap_seeds > 0:
        if len(swap) % 2:
            raise ValueError("swap_prompts must be listed in pairs")
        txt = scorer.text_embeds(swap)
        embeds = []
        for i, pr in enumerate(swap):
            # Re-seeding gives every prompt the same batch of starting noise, so only the text differs.
            torch.manual_seed(seed)
            imgs = generate(unet, vae, clip, schedule, [pr] * args.swap_seeds, sigma, cfg, device, w_default)
            pils = [minus1_1_to_pil(imgs[k]) for k in range(args.swap_seeds)]
            pils[0].save(out_dir / f"swap_{i}.png")
            embeds.append(scorer.image_embeds(pils))
        aligned, swapped, wins = [], [], []
        for i in range(len(swap)):
            own = embeds[i] @ txt[i]
            other = embeds[i] @ txt[swap_partner(i)]
            aligned.extend(own.tolist())
            swapped.extend(other.tolist())
            wins.extend((own > other).tolist())
        swap_scores = {
            "aligned_clip": sum(aligned) / len(aligned),
            "swapped_clip": sum(swapped) / len(swapped),
            "swap_accuracy": sum(wins) / len(wins),
            "chance": 0.5,
            "n_images": len(wins),
            "prompts": swap,
        }
        print("swap", swap_scores)

    test_ds = CubDataset(args.data_root, split=args.split, require_captions=True)
    n_test = len(test_ds)
    n_fid = int(args.n_fid if args.n_fid is not None else cfg.get("n_fid_samples", 1000))
    # Fixed, seeded order over the whole test set (all species); captions cycle after one pass.
    order = torch.randperm(n_test, generator=torch.Generator().manual_seed(seed)).tolist()
    jobs = []
    for k in range(n_fid):
        captions = test_ds.samples[order[k % n_test]]["captions"]
        jobs.append(captions[(k // n_test) % len(captions)])

    # Real reference images: the full test split, written once and shared between runs.
    if len(list(real_dir.glob("*.png"))) != n_test:
        for i in tqdm(range(n_test), desc="real"):
            rec = test_ds[i]
            minus1_1_to_pil(rec["image"]).save(real_dir / f"{rec['image_id']:05d}.png")

    bs = int(args.batch_size or cfg.get("batch_size", 8))
    img_embeds, txt_embeds = [], []
    for start in tqdm(range(0, n_fid, bs), desc="gen", mininterval=30):
        prompts = jobs[start : start + bs]
        torch.manual_seed(seed + 100_000 + start)
        imgs = generate(unet, vae, clip, schedule, prompts, sigma, cfg, device, w_default)
        pils = [minus1_1_to_pil(imgs[j]) for j in range(len(prompts))]
        for j, im in enumerate(pils):
            im.save(gen_dir / f"{start + j:06d}.png", compress_level=1)
        img_embeds.append(scorer.image_embeds(pils))
        txt_embeds.append(scorer.text_embeds(prompts))
    img_e = torch.cat(img_embeds)
    txt_e = torch.cat(txt_embeds)
    sims = (img_e * txt_e).sum(dim=-1)

    metrics = {
        "experiment": unet_cfg.get("experiment"),
        "checkpoint": str(args.ckpt),
        "step": unet_ckpt.get("step"),
        "weights": "raw" if args.raw_weights else "ema",
        "n_params": unet_ckpt.get("n_params"),
        "n_generated": n_fid,
        "split": args.split,
        "n_real": n_test,
        "guidance_w": w_default,
        "ddim_steps": int(cfg.get("ddim_steps", 50)),
        "ddim_eta": float(cfg.get("ddim_eta", 0.0)),
        "x0_clip": float(cfg.get("x0_clip", 5.0)),
        "extra_updates": unet_ckpt.get("extra_updates", 0),
        **variant,
        "batch_size": bs,
        "seed": seed,
        "clip_similarity": float(sims.mean()),
        "clip_score": float(100.0 * sims.clamp(min=0).mean()),
        "clip_r_precision": r_precision(img_e, txt_e, seed),
        "swap": swap_scores,
    }
    if not args.skip_fid and n_fid >= 64:
        inception = load_inception(device)
        stats_path = real_dir / "fid_stats.pt"
        if stats_path.is_file():
            real_stats = torch.load(stats_path, weights_only=True)
        else:
            real_stats = folder_statistics(real_dir, inception, device)
            torch.save(real_stats, stats_path)
        metrics["fid"] = frechet_distance(*folder_statistics(gen_dir, inception, device), *real_stats)
        print("FID", metrics["fid"])
    if not args.skip_is and n_fid >= 100:
        metrics["inception_score_imagenet"], metrics["inception_score_std"] = inception_score(gen_dir, device)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.delete_generated:
        # Keep the first 64 for inspection; only files this run wrote are removed.
        for k in range(64, n_fid):
            (gen_dir / f"{k:06d}.png").unlink(missing_ok=True)
    print(json.dumps(metrics, indent=2))
    print("Wrote guidance_grid.png and generated/ under", out_dir)


if __name__ == "__main__":
    main()
