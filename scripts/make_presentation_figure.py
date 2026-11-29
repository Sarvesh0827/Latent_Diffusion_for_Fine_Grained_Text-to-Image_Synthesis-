#!/usr/bin/env python3
"""Build a labeled A/B/C × attribute-swap figure for the presentation."""
from __future__ import annotations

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
from src.utils.ckpt import load_checkpoint
from src.utils.config import latent_scale_from_ckpt, load_yaml
from src.utils.device import get_device
from src.vae.model import AutoencoderKL

PROMPTS = [
    "a small bird with a red crown and a black throat",
    "a small bird with a black crown and a red throat",
    "a yellow bird with a white belly and blue wings",
    "a yellow bird with a blue belly and white wings",
]
SHORT = [
    "red crown / black throat",
    "black crown / red throat",
    "yellow + white belly / blue wings",
    "yellow + blue belly / white wings",
]
EXPS = [
    ("A", "local only", ROOT / "configs" / "unet_A.yaml", ROOT / "runs" / "unet_A" / "unet_ema.pt"),
    ("B", "global only", ROOT / "configs" / "unet_B.yaml", ROOT / "runs" / "unet_B" / "unet_ema.pt"),
    ("C", "global + local", ROOT / "configs" / "unet_C.yaml", ROOT / "runs" / "unet_C" / "unet_ema.pt"),
]


def load_font(size: int):
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@torch.no_grad()
def sample_model(cfg_path: Path, ckpt_path: Path, vae, clip, sigma, device, prompts, seed: int = 0):
    cfg = load_yaml(cfg_path)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    unet = unet_from_config(ckpt.get("config", cfg))
    unet.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    unet.to(device).eval()

    schedule = CosineSchedule(int(cfg.get("timesteps", 1000)), device=device)
    n = len(prompts)
    cond = clip(prompts, device=device)
    uncond = unet.make_uncond(n, cond.tokens.size(1), device, cond.tokens.dtype)
    shape = (n, int(cfg.get("latent_channels", 4)), int(cfg.get("latent_size", 64)), int(cfg.get("latent_size", 64)))
    w = float(cfg.get("guidance_w", 3.0))

    def model_fn(z, t, text):
        return unet(z, t, text)

    z = ddim_sample(
        model_fn,
        schedule,
        shape,
        cond,
        uncond,
        steps=int(cfg.get("ddim_steps", 50)),
        eta=float(cfg.get("ddim_eta", 0.0)),
        guidance_w=w,
        device=device,
    )
    images = vae.decode(z * sigma).clamp(-1, 1)
    del unet
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return [minus1_1_to_pil(images[i]) for i in range(n)]


def main() -> None:
    device = get_device()
    out_dir = ROOT / "samples" / "presentation"
    out_dir.mkdir(parents=True, exist_ok=True)

    vae_ckpt = load_checkpoint(ROOT / "runs" / "vae" / "vae_ema.pt", map_location="cpu")
    sigma = latent_scale_from_ckpt(vae_ckpt)
    vae = AutoencoderKL(latent_channels=4)
    vae.load_state_dict(vae_ckpt["model"] if "model" in vae_ckpt else vae_ckpt)
    vae.to(device).eval()
    clip = CLIPTextEmbedder("openai/clip-vit-base-patch32").to(device)

    all_rows = []
    for tag, label, cfg_path, ckpt_path in EXPS:
        print(f"sampling {tag} ({label}) ...", flush=True)
        pils = sample_model(cfg_path, ckpt_path, vae, clip, sigma, device, PROMPTS, seed=0)
        for i, im in enumerate(pils):
            im.save(out_dir / f"{tag}_prompt{i}.png")
        all_rows.append((tag, label, pils))

    cell = 256
    left = 170
    top = 70
    bottom = 24
    W = left + cell * len(PROMPTS)
    H = top + cell * len(EXPS) + bottom
    canvas = Image.new("RGB", (W, H), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = load_font(18)
    font_sm = load_font(14)
    font_title = load_font(22)

    draw.text((left, 18), "Attribute swap prompts  (same seed, CFG=3, DDIM-50)", fill=(20, 20, 20), font=font_title)
    for j, short in enumerate(SHORT):
        x = left + j * cell + 8
        draw.multiline_text((x, 48), short, fill=(40, 40, 40), font=font_sm, spacing=2)

    for i, (tag, label, pils) in enumerate(all_rows):
        y = top + i * cell
        draw.text((12, y + cell // 2 - 24), f"Exp {tag}", fill=(10, 10, 10), font=font)
        draw.text((12, y + cell // 2), label, fill=(80, 80, 80), font=font_sm)
        for j, im in enumerate(pils):
            canvas.paste(im.resize((cell, cell)), (left + j * cell, y))

    out = out_dir / "abc_attribute_swap.png"
    canvas.save(out)
    print("wrote", out)

    # Also a single-row “story” for C only, larger labels — easy first slide figure
    story = Image.new("RGB", (left + cell * 2, top + cell * 2 + bottom), (248, 248, 248))
    d2 = ImageDraw.Draw(story)
    d2.text((left, 18), "Exp C — crown / throat color swap", fill=(20, 20, 20), font=font_title)
    c_pils = all_rows[2][2]
    pairs = [(0, "red crown, black throat"), (1, "black crown, red throat")]
    for col, (idx, lab) in enumerate(pairs):
        d2.text((left + col * cell + 8, 48), lab, fill=(40, 40, 40), font=font_sm)
        story.paste(c_pils[idx].resize((cell, cell)), (left + col * cell, top))
    pairs2 = [(2, "white belly, blue wings"), (3, "blue belly, white wings")]
    for col, (idx, lab) in enumerate(pairs2):
        y = top + cell
        d2.text((12, y + cell // 2 - 10), "Exp C", fill=(10, 10, 10), font=font)
        d2.text((left + col * cell + 8, y - 22), lab, fill=(40, 40, 40), font=font_sm)
        story.paste(c_pils[idx].resize((cell, cell)), (left + col * cell, y))
    out2 = out_dir / "C_color_part_story.png"
    story.save(out2)
    print("wrote", out2)


if __name__ == "__main__":
    main()
