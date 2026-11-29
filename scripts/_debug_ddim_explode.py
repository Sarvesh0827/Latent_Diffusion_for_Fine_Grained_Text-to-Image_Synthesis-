"""Diagnose DDIM latent explosion; try x0 clipping."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.transforms import minus1_1_to_pil
from src.diffusion.schedule import CosineSchedule
from src.text.clip_embed import CLIPTextEmbedder
from src.unet.model import unet_from_config
from src.utils.ckpt import load_checkpoint
from src.utils.config import latent_scale_from_ckpt, load_yaml
from src.utils.device import get_device
from src.vae.model import AutoencoderKL
from src.text.condition import TextCondition

PROMPT = "a red bird with a yellow belly"


@torch.no_grad()
def ddim_clipped(model, schedule, shape, cond, uncond, steps=50, guidance_w=1.0, x0_clip=5.0, device=None):
    device = device or cond.tokens.device
    z = torch.randn(shape, device=device)
    ts = torch.linspace(schedule.timesteps - 1, 0, steps, device=device).long()
    stats = []
    for idx in range(len(ts)):
        i = int(ts[idx].item())
        i_prev = int(ts[idx + 1].item()) if idx + 1 < len(ts) else -1
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        if guidance_w <= 1.0:
            eps = model(z, t, cond)
        else:
            z_in = torch.cat([z, z], 0)
            t_in = torch.cat([t, t], 0)
            mixed = TextCondition(
                tokens=torch.cat([uncond.tokens, cond.tokens], 0),
                pooled=torch.cat([uncond.pooled, cond.pooled], 0),
            )
            eps_u, eps_c = model(z_in, t_in, mixed).chunk(2, 0)
            eps = eps_u + guidance_w * (eps_c - eps_u)
        a_t = schedule.alphas_cumprod[i].to(dtype=z.dtype)
        a_prev = schedule.alphas_cumprod[i_prev].to(dtype=z.dtype) if i_prev >= 0 else z.new_ones(())
        x0 = (z - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t.clamp(min=1e-8))
        if x0_clip is not None:
            x0 = x0.clamp(-x0_clip, x0_clip)
        if idx in (0, 1, 10, 25, 49) or i_prev < 0:
            stats.append(
                f"step{idx} t={i} a={float(a_t):.3e} eps_std={float(eps.std()):.3f} "
                f"x0_std={float(x0.std()):.3f} z_std={float(z.std()):.3f}"
            )
        if i_prev < 0:
            z = x0
            continue
        dir_xt = torch.sqrt((1.0 - a_prev).clamp(min=0)) * eps
        z = torch.sqrt(a_prev) * x0 + dir_xt
    return z, stats


@torch.no_grad()
def main() -> None:
    device = get_device()
    cfg = load_yaml(ROOT / "configs/unet_C.yaml")
    unet_ckpt = load_checkpoint(ROOT / "runs/unet_C/unet_ema.pt", map_location="cpu")
    vae_ckpt = load_checkpoint(ROOT / "runs/vae/vae_ema.pt", map_location="cpu")
    sigma = latent_scale_from_ckpt(vae_ckpt)

    unet = unet_from_config(unet_ckpt.get("config", cfg)).to(device).eval()
    unet.load_state_dict(unet_ckpt["model"])
    vae = AutoencoderKL(latent_channels=4).to(device).eval()
    vae.load_state_dict(vae_ckpt["model"])
    clip = CLIPTextEmbedder("openai/clip-vit-base-patch32").to(device)
    schedule = CosineSchedule(1000, device=device)
    print("alpha[0]", float(schedule.alphas_cumprod[0]), "alpha[999]", float(schedule.alphas_cumprod[999]))

    cond = clip([PROMPT], device=device)
    uncond = unet.make_uncond(1, cond.tokens.size(1), device, cond.tokens.dtype)
    out = ROOT / "samples/presentation/debug"
    out.mkdir(parents=True, exist_ok=True)

    for clip_v, w in [(None, 1.0), (5.0, 1.0), (5.0, 3.0), (3.0, 1.0)]:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        z, stats = ddim_clipped(
            unet, schedule, (1, 4, 64, 64), cond, uncond,
            steps=50, guidance_w=w, x0_clip=clip_v, device=device,
        )
        print(f"\n=== x0_clip={clip_v} w={w} final z std={float(z.std()):.3f} absmax={float(z.abs().max()):.3f}")
        for s in stats:
            print(s)
        img = minus1_1_to_pil(vae.decode(z * sigma)[0].clamp(-1, 1))
        name = f"C_clip{clip_v}_w{w}.png"
        img.save(out / name)
        print("wrote", name)


if __name__ == "__main__":
    main()
