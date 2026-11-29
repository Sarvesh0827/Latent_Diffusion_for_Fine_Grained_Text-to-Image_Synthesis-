import torch
from pathlib import Path
from PIL import Image

from src.utils.ckpt import load_checkpoint
from src.utils.config import latent_scale_from_ckpt
from src.vae.model import AutoencoderKL
from src.data.transforms import minus1_1_to_pil
from src.utils.device import get_device

device = get_device()
vae_ckpt = load_checkpoint("runs/vae/vae_ema.pt", map_location="cpu")
sigma = latent_scale_from_ckpt(vae_ckpt)
print("sigma", sigma)
vae = AutoencoderKL(latent_channels=4)
vae.load_state_dict(vae_ckpt["model"] if "model" in vae_ckpt else vae_ckpt)
vae.to(device).eval()

cache_path = Path("cache/latents/latents.pt")
if not cache_path.exists():
    # try alternate layouts
    cands = list(Path("cache").rglob("*.pt"))
    print("latents.pt missing; candidates:", cands[:20])
    raise SystemExit(1)

cache = torch.load(cache_path, map_location="cpu", weights_only=False)
print("keys", list(cache.keys()))
print("z", tuple(cache["z"].shape), "sigma", cache["sigma"],
      "mean", float(cache["z"].float().mean()), "std", float(cache["z"].float().std()))
z = cache["z"][:4].to(device)
with torch.no_grad():
    imgs = vae.decode(z * sigma).clamp(-1, 1)
out = Path("samples/presentation/cache_latent_decode.png")
out.parent.mkdir(parents=True, exist_ok=True)
pils = [minus1_1_to_pil(imgs[i]) for i in range(4)]
canvas = Image.new("RGB", (256 * 4, 256))
for i, im in enumerate(pils):
    canvas.paste(im, (i * 256, 0))
canvas.save(out)
print("wrote", out)
