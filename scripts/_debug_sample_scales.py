"""Quick sanity samples: CFG=1 and decode-scale variants for UNet C."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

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

PROMPT = "a small bird with a red crown and a black throat"


@torch.no_grad()
def main() -> None:
    device = get_device()
    cfg = load_yaml(ROOT / "configs/unet_C.yaml")
    unet_ckpt = load_checkpoint(ROOT / "runs/unet_C/unet_ema.pt", map_location="cpu")
    vae_ckpt = load_checkpoint(ROOT / "runs/vae/vae_ema.pt", map_location="cpu")
    sigma = latent_scale_from_ckpt(vae_ckpt)
    print("sigma", sigma)

    unet = unet_from_config(unet_ckpt.get("config", cfg))
    unet.load_state_dict(unet_ckpt["model"])
    unet.to(device).eval()

    vae = AutoencoderKL(latent_channels=4)
    vae.load_state_dict(vae_ckpt["model"] if "model" in vae_ckpt else vae_ckpt)
    vae.to(device).eval()

    clip = CLIPTextEmbedder("openai/clip-vit-base-patch32").to(device)
    schedule = CosineSchedule(int(cfg.get("timesteps", 1000)), device=device)
    out_dir = ROOT / "samples/presentation/debug"
    out_dir.mkdir(parents=True, exist_ok=True)

    # also decode real cached latents
    cache = torch.load(ROOT / "cache/latents/train.pt", map_location="cpu", weights_only=False)
    zc = cache["z"][:4].to(device)
    imgs = vae.decode(zc * sigma).clamp(-1, 1)
    canvas = Image.new("RGB", (256 * 4, 256))
    for i in range(4):
        canvas.paste(minus1_1_to_pil(imgs[i]), (i * 256, 0))
    canvas.save(out_dir / "cache_decode.png")
    print("wrote cache_decode.png  z_std", float(cache["z"].float().std()))

    for w in (1.0, 3.0):
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
        cond = clip([PROMPT], device=device)
        uncond = unet.make_uncond(1, cond.tokens.size(1), device, cond.tokens.dtype)
        shape = (1, 4, 64, 64)

        def model_fn(z, t, text):
            return unet(z, t, text)

        z = ddim_sample(
            model_fn, schedule, shape, cond, uncond,
            steps=50, eta=0.0, guidance_w=w, device=device,
        )
        print(f"w={w} z mean/std", float(z.mean()), float(z.std()), "absmax", float(z.abs().max()))
        for name, decoded in [
            ("times_sigma", vae.decode(z * sigma)),
            ("raw_z", vae.decode(z)),
            ("div_sigma", vae.decode(z / sigma)),
        ]:
            im = minus1_1_to_pil(decoded[0].clamp(-1, 1))
            path = out_dir / f"C_w{w}_{name}.png"
            im.save(path)
            print("wrote", path.name)


if __name__ == "__main__":
    main()
