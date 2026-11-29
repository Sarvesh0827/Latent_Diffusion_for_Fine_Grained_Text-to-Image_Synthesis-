#!/usr/bin/env python3
"""Plot UNet and VAE training losses from the TensorBoard logs under runs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"A": "#2a78d6", "B": "#1baf7a", "C": "#d97706"}
LABELS = {"A": "A: local only", "B": "B: global only", "C": "C: global + local"}


def read_scalar(tb_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Merge all event files; a later run wins where resumed runs overlap."""
    points: dict[int, float] = {}
    for path in sorted(tb_dir.glob("events.out.tfevents.*"), key=lambda p: int(p.name.split(".")[3])):
        acc = EventAccumulator(str(path), size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags().get("scalars", []):
            for event in acc.Scalars(tag):
                points[event.step] = event.value
    steps = np.array(sorted(points))
    return steps, np.array([points[s] for s in steps])


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    window = min(window, len(y))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/figures/training_loss.png")
    p.add_argument("--window", type=int, default=200, help="Smoothing window in logged points.")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    summary = {}
    for exp in "ABC":
        steps, loss = read_scalar(ROOT / "runs" / f"unet_{exp}" / "tb", "loss/mse")
        if not len(steps):
            continue
        s = smooth(loss, args.window)
        ax.plot(steps[len(steps) - len(s) :], s, color=COLORS[exp], label=LABELS[exp], linewidth=1.4)
        near_400k = loss[(steps > 375_000) & (steps <= 400_000)]
        summary[exp] = {
            "last_logged_step": int(steps[-1]),
            "mean_loss_375k_400k": float(near_400k.mean()) if len(near_400k) else None,
            "mean_loss_last_25k": float(loss[steps > steps[-1] - 25_000].mean()),
        }
    ax.set_xlabel("micro-step (8 micro-steps = 1 optimizer update)")
    ax.set_ylabel("noise-prediction MSE (smoothed)")
    ax.set_title("UNet training loss")
    ax.set_ylim(top=float(np.percentile(ax.lines[0].get_ydata(), 98)) if ax.lines else None)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    (out.parent / "training_loss.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
