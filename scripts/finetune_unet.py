#!/usr/bin/env python3
"""Continue training a finished UNet with flip augmentation, for a fixed wall-clock time.

Differences from train_unet.py (which is left unchanged):
  * larger micro-batch with less accumulation (same effective batch of 64) for speed;
  * random horizontal flip, using the flipped latents from cache_latents_flip.py;
  * stops at a deadline or update count; saves periodically; resumes from its own out_dir;
  * progress is counted in optimizer updates.
The source checkpoint is only read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diffusion.forward import q_sample
from src.diffusion.schedule import CosineSchedule
from src.text.condition import TextCondition
from src.unet.model import unet_from_config
from src.utils.amp import autocast_context
from src.utils.ckpt import load_checkpoint, save_checkpoint
from src.utils.device import device_name, get_device
from src.utils.ema import EMA
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="runs/unet_C/unet_last.pt", help="Checkpoint to continue from.")
    p.add_argument("--out_dir", default="runs/unet_C_ext")
    p.add_argument("--latent_cache", default="cache/latents_flip/train.pt")
    p.add_argument("--clip_cache", default="cache/clip/train.pt")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--hours", type=float, default=3.0, help="Wall-clock training time for this invocation.")
    p.add_argument("--stop_at", type=float, default=None, help="Absolute deadline (unix seconds); overrides --hours.")
    p.add_argument("--max_updates", type=int, default=None, help="Optional cap on new optimizer updates in total.")
    p.add_argument("--save_minutes", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    if device.type != "cuda":
        raise SystemExit("Fine-tuning needs a CUDA GPU.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() == Path(args.init).resolve().parent:
        raise SystemExit("--out_dir must differ from the folder of --init so the source run is not overwritten.")
    last = out_dir / "unet_last.pt"
    source = last if last.is_file() else Path(args.init)
    ckpt = load_checkpoint(source, map_location="cpu")
    cfg = ckpt["config"]
    done = int(ckpt.get("extra_updates", 0))
    set_seed(args.seed + done)

    lat = torch.load(args.latent_cache, map_location="cpu", weights_only=True)
    clip = torch.load(args.clip_cache, map_location="cpu", weights_only=True, mmap=True)
    if not torch.equal(lat["image_ids"], clip["image_ids"]):
        raise SystemExit("latent and CLIP caches are not aligned")
    z_all = torch.stack([lat["z"], lat["z_flip"]], dim=1)  # [N, 2, 4, 64, 64]
    tokens_all = clip["tokens"].clone()                     # [N, 10, 77, 512] fp16
    pooled_all = clip["pooled"].clone()
    n, n_caps = z_all.size(0), tokens_all.size(1)

    model = unet_from_config(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    ema = EMA(model, decay=float(cfg.get("ema_decay", 0.9999)))
    ema.load_state_dict(ckpt["ema"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.0)))
    opt.load_state_dict(ckpt["optimizer"])
    scaler = torch.amp.GradScaler("cuda")
    if "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    source_step = int(ckpt.get("step", 0))
    n_params = ckpt.get("n_params")
    del ckpt
    schedule = CosineSchedule(int(cfg["timesteps"]), device=device)
    p_uncond = float(cfg.get("p_uncond", 0.10))

    deadline = args.stop_at if args.stop_at else time.time() + args.hours * 3600
    print(f"device={device_name(device)} source={source} extra_updates_so_far={done} "
          f"batch={args.batch_size}x{args.accum} deadline={time.strftime('%H:%M:%S', time.localtime(deadline))}", flush=True)

    def save(reason: str) -> None:
        payload = {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "step": source_step,
            "extra_updates": done,
            "config": cfg,
            "n_params": n_params,
            "init": str(args.init),
            "flip_augmentation": True,
        }
        save_checkpoint(out_dir / "unet_last.pt", payload)
        save_checkpoint(out_dir / "unet_ema.pt", {
            "model": ema.shadow.state_dict(), "step": source_step, "extra_updates": done,
            "config": cfg, "n_params": n_params, "init": str(args.init), "flip_augmentation": True,
        })
        print(f"[{time.strftime('%H:%M:%S')}] saved ({reason}) extra_updates={done}", flush=True)

    model.train()
    start = last_save = last_log = time.time()
    start_done = done
    losses: list[float] = []
    bad_updates = 0
    while time.time() < deadline and (args.max_updates is None or done < args.max_updates):
        total = 0.0
        for _ in range(args.accum):
            idx = torch.randint(0, n, (args.batch_size,))
            flip = torch.randint(0, 2, (args.batch_size,))
            cap = torch.randint(0, n_caps, (args.batch_size,))
            z = z_all[idx, flip].to(device)
            cond = TextCondition(
                tokens=tokens_all[idx, cap].to(device).float(),
                pooled=pooled_all[idx, cap].to(device).float(),
            )
            t = torch.randint(0, schedule.timesteps, (args.batch_size,), device=device)
            drop = torch.rand(args.batch_size, device=device) < p_uncond
            with autocast_context(device, "amp_fp16"):
                zt, noise = q_sample(z, t, schedule)
                pred = model(zt, t, cond, drop_cond=drop)
                loss = torch.nn.functional.mse_loss(pred.float(), noise.float()) / args.accum
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        value = float(total)
        if math.isfinite(value):
            ema.update(model)
            losses.append(value)
            bad_updates = 0
        else:
            bad_updates += 1
            if bad_updates >= 50:
                raise SystemExit("loss is not finite for 50 updates; stopping without overwriting the last good save")
        done += 1
        now = time.time()
        if now - last_log >= 60:
            mean = sum(losses) / max(len(losses), 1)
            rate = (done - start_done) / (now - start)
            print(f"[{time.strftime('%H:%M:%S')}] extra_updates={done} mse={mean:.4f} updates/s={rate:.2f}", flush=True)
            with (out_dir / "train_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"extra_updates": done, "mse": mean, "updates_per_s": rate}) + "\n")
            losses, last_log = [], now
        if now - last_save >= args.save_minutes * 60 and bad_updates == 0:
            save("periodic")
            last_save = now
    if bad_updates == 0:
        save("final")
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
