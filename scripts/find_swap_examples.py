#!/usr/bin/env python3
"""Search for color-swap examples that follow the instruction, for an illustrative slide figure.

This is a SELECTION tool: anything chosen from its output must be labelled as selected.
The unbiased swap scores come from eval_extra.py, not from here.

For each of the 20 prompt pairs and each noise index, A, B and C generate both prompts from the
same starting noise. Candidates are ranked by how many of the six images CLIP ViT-L/14 scores
higher for their own prompt than for the swapped one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval_extra import SWAPS, load_unet, sampling_config
from eval_t2i import ClipScorer, generate
from src.data.transforms import minus1_1_to_pil
from src.diffusion.schedule import CosineSchedule
from src.utils.ckpt import load_checkpoint
from src.utils.device import get_device

MODELS = {"A": "runs/unet_A/unet_step400000.pt", "B": "runs/unet_B/unet_step400000.pt",
          "C": "runs/unet_C/unet_step400000.pt"}


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--out_dir", default="results/swap_search")
    args = p.parse_args()
    device = get_device()
    out = ROOT / args.out_dir
    cfg, w = sampling_config(ROOT / "runs/sweep/chosen.json")
    vae_ckpt = load_checkpoint(ROOT / "runs/vae/vae_ema.pt")
    schedule = CosineSchedule(1000, device=device)
    scorer = ClipScorer(device, "openai/clip-vit-large-patch14")
    prompts = [[t.format(a, b), t.format(b, a)] for t, a, b in SWAPS]
    margins = torch.zeros(len(MODELS), len(prompts), 2, args.seeds)
    for m, (key, ckpt) in enumerate(MODELS.items()):
        unet, vae, clip, sigma = load_unet(key, ckpt, vae_ckpt, device)
        for i, pair in enumerate(tqdm(prompts, desc=key, mininterval=30)):
            text = scorer.text_embeds(pair)
            for side, prompt in enumerate(pair):
                torch.manual_seed(500_000 + i)  # same noise for both prompts and all models
                images = generate(unet, vae, clip, schedule, [prompt] * args.seeds, sigma, cfg, device, w)
                pils = [minus1_1_to_pil(im) for im in images]
                folder = out / key
                folder.mkdir(parents=True, exist_ok=True)
                for k, im in enumerate(pils):
                    im.save(folder / f"pair{i:02d}_side{side}_seed{k}.png")
                sims = scorer.image_embeds(pils) @ text.T
                margins[m, i, side] = sims[:, side] - sims[:, 1 - side]
        del unet, vae, clip
        torch.cuda.empty_cache()
    wins = (margins > 0).sum(dim=(0, 2))          # [pairs, seeds], 0..6
    weakest = margins.amin(dim=(0, 2))            # largest worst-case margin breaks ties
    score = wins.float() + weakest
    order = torch.argsort(score.flatten(), descending=True)[:30].tolist()
    ranked = [{"pair": j // args.seeds, "seed": j % args.seeds, "correct_of_6": int(wins.flatten()[j]),
               "worst_margin": float(weakest.flatten()[j]), "prompts": prompts[j // args.seeds]} for j in order]
    torch.save(margins, out / "margins.pt")
    (out / "ranked.json").write_text(json.dumps(ranked, indent=2), encoding="utf-8")
    print(json.dumps(ranked[:10], indent=2))
    print("SEARCH COMPLETE")


if __name__ == "__main__":
    main()
