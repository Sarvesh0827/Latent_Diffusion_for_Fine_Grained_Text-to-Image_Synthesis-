#!/usr/bin/env python3
"""Generate the same prompts with models A, B and C (400k) from identical noise.

Writes every single image plus labelled grids (wide ones for slides, one tall one for a report)
under results/gallery/. Nothing is hand-picked: the grids show seed 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval_t2i import generate, load_models
from src.data.transforms import minus1_1_to_pil
from src.diffusion.schedule import CosineSchedule
from src.utils.ckpt import load_checkpoint
from src.utils.config import load_yaml
from src.utils.device import get_device

PROMPTS = [
    "a small bird with a bright red body and black wings",
    "a small yellow bird with black wings",
    "this bird is bright blue all over with a short pointed beak",
    "a white bird with black wing tips and a long orange beak",
    "a brown bird with a speckled white chest",
    "a black bird with a red patch on its wing",
    "a small bird with a grey back and an orange belly",
    "this bird has a white belly, black head and a long tail",
    "a green bird with a red throat and a long thin beak",
    "a large seabird with a white head and dark grey wings",
    "a small bird with a red crown and a black throat",
    "a small bird with a black crown and a red throat",
]
MODELS = [
    ("A", "A: local only", "runs/unet_A/unet_step400000.pt"),
    ("B", "B: global only", "runs/unet_B/unet_step400000.pt"),
    ("C", "C: global + local", "runs/unet_C/unet_step400000.pt"),
]
CELL = 256


def font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap(draw, text: str, fnt, width: int) -> str:
    lines = [""]
    for word in text.split():
        if lines[-1] and draw.textlength(f"{lines[-1]} {word}", font=fnt) > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return "\n".join(lines)


def wide_grid(images, picks, out: Path) -> None:
    """Rows = models, columns = prompts (fits a 16:9 slide)."""
    left, top = 260, 128
    canvas = Image.new("RGB", (left + CELL * len(picks) + 6 * len(picks), top + (CELL + 6) * len(MODELS)), (247, 245, 240))
    draw = ImageDraw.Draw(canvas)
    small, bold = font(26), font(28, True)
    for col, p in enumerate(picks):
        x = left + col * (CELL + 6)
        draw.multiline_text((x + 4, 8), wrap(draw, PROMPTS[p], small, CELL - 10), fill=(20, 33, 61), font=small)
    for row, (key, label, _) in enumerate(MODELS):
        y = top + row * (CELL + 6)
        draw.text((10, y + CELL // 2 - 20), label, fill=(178, 76, 10) if key == "C" else (20, 33, 61), font=bold)
        for col, p in enumerate(picks):
            canvas.paste(images[key][p], (left + col * (CELL + 6), y))
    canvas.save(out)


def tall_grid(images, out: Path) -> None:
    """Rows = prompts, columns = models (fits a report page)."""
    left, top = 300, 46
    canvas = Image.new("RGB", (left + (CELL + 6) * len(MODELS), top + (CELL + 6) * len(PROMPTS)), "white")
    draw = ImageDraw.Draw(canvas)
    small, bold = font(20), font(22, True)
    for col, (_, label, _) in enumerate(MODELS):
        draw.text((left + col * (CELL + 6) + 20, 8), label, fill="black", font=bold)
    for row, prompt in enumerate(PROMPTS):
        y = top + row * (CELL + 6)
        text = wrap(draw, f"{row + 1}. {prompt}", small, left - 24)
        draw.multiline_text((10, y + CELL // 2 - 14 * len(text.split(chr(10)))), text, fill="black", font=small)
        for col, (key, _, _) in enumerate(MODELS):
            canvas.paste(images[key][row], (left + col * (CELL + 6), y))
    canvas.save(out)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--settings", default="runs/sweep/chosen.json")
    p.add_argument("--out_dir", default="results/gallery")
    args = p.parse_args()
    device = get_device()
    chosen = json.loads((ROOT / args.settings).read_text(encoding="utf-8-sig"))
    out = ROOT / args.out_dir
    vae_ckpt = load_checkpoint(ROOT / "runs/vae/vae_ema.pt")
    schedule = CosineSchedule(1000, device=device)
    first = {}
    for key, _, ckpt in MODELS:
        cfg = load_yaml(ROOT / f"configs/unet_{key}.yaml")
        cfg.update(ddim_steps=chosen["ddim_steps"], ddim_eta=chosen["ddim_eta"], x0_clip=chosen["x0_clip"])
        unet, vae, clip, sigma = load_models(cfg, load_checkpoint(ROOT / ckpt), vae_ckpt, device)
        for seed in range(args.seeds):
            torch.manual_seed(seed)  # same noise for every model
            batch = generate(unet, vae, clip, schedule, PROMPTS, sigma, cfg, device, float(chosen["guidance_w"]))
            pils = [minus1_1_to_pil(im) for im in batch]
            folder = out / "images" / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            for i, im in enumerate(pils):
                im.save(folder / f"prompt{i + 1:02d}_{key}.png")
            if seed == 0:
                first[key] = pils
            else:
                first.setdefault(f"{key}_{seed}", pils)
        print("done", key, flush=True)
        del unet, vae, clip
        torch.cuda.empty_cache()

    for seed in range(args.seeds):
        images = {k: first[k if seed == 0 else f"{k}_{seed}"] for k, _, _ in MODELS}
        tall_grid(images, out / f"report_all_prompts_seed{seed}.png")
        if seed == 0:
            wide_grid(images, range(0, 6), out / "slide_prompts_1-6.png")
            wide_grid(images, range(6, 12), out / "slide_prompts_7-12.png")
    (out / "prompts.txt").write_text(
        "\n".join(f"{i + 1}. {t}" for i, t in enumerate(PROMPTS))
        + f"\n\nModels at 400k, guidance {chosen['guidance_w']}, DDIM {chosen['ddim_steps']} steps, "
          f"clip {chosen['x0_clip']}. Same noise for A, B and C. Grids are not hand-picked.\n",
        encoding="utf-8",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
