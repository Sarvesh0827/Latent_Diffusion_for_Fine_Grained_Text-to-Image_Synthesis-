#!/usr/bin/env python3
"""Labelled comparison grids: every model on the same prompts and the same starting noise."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.transforms import minus1_1_to_pil
from src.diffusion.sample import ddim_sample
from src.diffusion.schedule import CosineSchedule
from src.text.clip_embed import CLIPTextEmbedder
from src.unet.model import unet_from_config
from src.utils.ckpt import load_checkpoint, unet_state_dict
from src.utils.config import latent_scale_from_ckpt
from src.utils.device import get_device
from src.vae.model import AutoencoderKL

PROMPTS = [
    "a small bird with a red crown and a black throat",
    "a small bird with a black crown and a red throat",
    "a bright blue bird with a white chest",
    "a small yellow bird with black wings",
    "a brown bird with a speckled white chest",
    "a white bird with black wing tips",
]
MODELS = [
    ("A 400k  local only", "runs/unet_A/unet_step400000.pt"),
    ("B 400k  global only", "runs/unet_B/unet_step400000.pt"),
    ("C 400k  global+local", "runs/unet_C/unet_step400000.pt"),
    ("C 500k", "runs/unet_C/unet_ema.pt"),
    ("C extended", "runs/unet_C_ext/unet_ema.pt"),
]
CELL, LEFT, TOP = 256, 200, 56


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap(text: str, width: int = 34) -> str:
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


def grid(rows, columns, out: Path) -> None:
    canvas = Image.new("RGB", (LEFT + CELL * len(columns), TOP + CELL * len(rows)), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(columns):
        draw.multiline_text((LEFT + j * CELL + 8, 10), wrap(title), fill=(30, 30, 30), font=font(14))
    for i, (label, images) in enumerate(rows):
        draw.text((10, TOP + i * CELL + CELL // 2 - 8), label, fill=(20, 20, 20), font=font(16))
        for j, image in enumerate(images):
            canvas.paste(image, (LEFT + j * CELL, TOP + i * CELL))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print("wrote", out)


@torch.no_grad()
def main() -> None:
    device = get_device()
    chosen_path = ROOT / "runs/sweep/chosen.json"
    chosen = json.loads(chosen_path.read_text(encoding="utf-8-sig")) if chosen_path.is_file() else {}
    w = float(chosen.get("guidance_w", 3.0))
    kwargs = dict(steps=int(chosen.get("ddim_steps", 50)), eta=float(chosen.get("ddim_eta", 0.0)),
                  x0_clip=float(chosen.get("x0_clip", 5.0)), progress=False)
    vae_ckpt = load_checkpoint(ROOT / "runs/vae/vae_ema.pt")
    sigma = latent_scale_from_ckpt(vae_ckpt)
    vae = AutoencoderKL()
    vae.load_state_dict(vae_ckpt["model"])
    vae.to(device).eval()
    clip = CLIPTextEmbedder().to(device)
    cond = clip(PROMPTS, device=device)
    schedule = CosineSchedule(1000, device=device)

    def load(path: str):
        ckpt = load_checkpoint(ROOT / path)
        unet = unet_from_config(ckpt["config"])
        unet.load_state_dict(unet_state_dict(ckpt))
        return unet.to(device).eval()

    def sample(unet, text, guidance, seed=0):
        torch.manual_seed(seed)
        n = text.tokens.size(0)
        uncond = unet.make_uncond(n, 77, device, text.tokens.dtype)
        z = ddim_sample(unet, schedule, (n, 4, 64, 64), text, uncond, guidance_w=guidance, device=device, **kwargs)
        return [minus1_1_to_pil(im) for im in vae.decode(z * sigma).clamp(-1, 1)]

    figures = ROOT / "results/figures"
    rows = []
    for label, path in MODELS:
        if (ROOT / path).is_file():
            unet = load(path)
            rows.append((label, sample(unet, cond, w)))
            del unet
            torch.cuda.empty_cache()
    grid(rows, PROMPTS, figures / "model_comparison.png")

    unet = load("runs/unet_C/unet_ema.pt")
    rows = [(f"guidance w={g:g}", sample(unet, cond, g)) for g in (1.0, 2.0, 3.0, 5.0, 7.5)]
    grid(rows, PROMPTS, figures / "guidance_comparison.png")


if __name__ == "__main__":
    main()
