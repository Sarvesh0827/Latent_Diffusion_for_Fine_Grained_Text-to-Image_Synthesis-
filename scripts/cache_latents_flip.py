#!/usr/bin/env python3
"""Encode horizontally flipped TRAIN images so UNet fine-tuning can use flip augmentation.

Writes a new cache file; the original cache/latents is left unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cub import CubDataset, cub_collate
from src.utils.ckpt import load_checkpoint
from src.utils.config import latent_scale_from_ckpt, load_yaml
from src.utils.device import get_device
from src.vae.model import AutoencoderKL


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/vae.yaml")
    p.add_argument("--data_root", default="data/cub/CUB_200_2011")
    p.add_argument("--ckpt", default="runs/vae/vae_ema.pt")
    p.add_argument("--latent_cache", default="cache/latents/train.pt")
    p.add_argument("--out", default="cache/latents_flip/train.pt")
    args = p.parse_args()
    cfg = load_yaml(args.config)
    device = get_device()
    ckpt = load_checkpoint(args.ckpt)
    sigma = latent_scale_from_ckpt(ckpt)
    vae = AutoencoderKL(
        latent_channels=int(cfg.get("latent_channels", 4)),
        channels=tuple(cfg.get("channels", [128, 256, 512, 512])),
        num_res_blocks=int(cfg.get("num_res_blocks", 2)),
    )
    vae.load_state_dict(ckpt["model"])
    vae.to(device).eval()
    base = torch.load(args.latent_cache, map_location="cpu", weights_only=True)
    ds = CubDataset(
        args.data_root,
        split="train",
        image_size=int(cfg["image_size"]),
        bbox_expand=float(cfg.get("bbox_expand", 1.1)),
        require_captions=False,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=cub_collate)
    flipped, ids, max_err = [], [], 0.0
    offset = 0
    for batch in tqdm(loader, desc="flip-encode", mininterval=10):
        x = batch["image"].to(device)
        flipped.append((vae.encode(torch.flip(x, dims=[3]))[0].float() / sigma).cpu())
        if offset == 0:
            # Consistency check: re-encoding unflipped images must reproduce the existing cache.
            again = (vae.encode(x)[0].float() / sigma).cpu()
            max_err = float((again - base["z"][: len(x)]).abs().mean())
            print(f"mean abs difference vs existing cache: {max_err:.5f}")
            if max_err > 0.02:
                raise SystemExit("Existing latent cache does not match this VAE / preprocessing.")
        ids.append(batch["image_id"])
        offset += len(x)
    ids = torch.cat(ids)
    if not torch.equal(ids, base["image_ids"]):
        raise SystemExit("image id order differs from the existing latent cache")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"z": base["z"], "z_flip": torch.cat(flipped), "image_ids": ids, "sigma": sigma}, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
