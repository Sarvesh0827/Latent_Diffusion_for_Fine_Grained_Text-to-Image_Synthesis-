"""Sample current UNet C EMA for a side-by-side check. Does not touch training."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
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
    "white belly / blue wings",
    "blue belly / white wings",
]


@torch.no_grad()
def main() -> None:
    device = get_device()
    cfg = load_yaml(ROOT / "configs/unet_C.yaml")
    ckpt_path = ROOT / "runs/unet_C/unet_ema.pt"
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    step = int(ckpt.get("step", -1))
    print("ema step", step, flush=True)
    vae_ckpt = load_checkpoint(ROOT / "runs/vae/vae_ema.pt", map_location="cpu")
    sigma = latent_scale_from_ckpt(vae_ckpt)

    unet = unet_from_config(ckpt.get("config", cfg))
    unet.load_state_dict(ckpt["model"])
    unet.to(device).eval()
    vae = AutoencoderKL(latent_channels=4)
    vae.load_state_dict(vae_ckpt["model"])
    vae.to(device).eval()
    clip = CLIPTextEmbedder("openai/clip-vit-base-patch32").to(device)

    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)
    cond = clip(PROMPTS, device=device)
    uncond = unet.make_uncond(len(PROMPTS), cond.tokens.size(1), device, cond.tokens.dtype)
    schedule = CosineSchedule(int(cfg.get("timesteps", 1000)), device=device)
    shape = (len(PROMPTS), 4, 64, 64)

    def model_fn(z, t, text):
        return unet(z, t, text)

    z = ddim_sample(
        model_fn, schedule, shape, cond, uncond,
        steps=int(cfg.get("ddim_steps", 50)), eta=0.0,
        guidance_w=float(cfg.get("guidance_w", 3.0)), device=device,
    )
    print("z std", float(z.std()), flush=True)
    images = vae.decode(z * sigma).clamp(-1, 1)
    pils = [minus1_1_to_pil(images[i]) for i in range(len(PROMPTS))]

    cell = 256
    top = 56
    canvas = Image.new("RGB", (cell * len(pils), top + cell), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        font_sm = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = font_sm = ImageFont.load_default()
    draw.text((8, 6), f"UNet C EMA step {step}   CFG=3  DDIM-50  seed 0", fill=(20, 20, 20), font=font)
    for i, (im, lab) in enumerate(zip(pils, SHORT)):
        canvas.paste(im, (i * cell, top))
        draw.text((i * cell + 8, 30), lab, fill=(40, 40, 40), font=font_sm)
    out = ROOT / "samples" / "presentation" / f"C_step{step}_swap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
