"""FID from InceptionV3 pool features (pytorch-fid weights), with a stable matrix square root."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_inception(device):
    from pytorch_fid.inception import InceptionV3

    return InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()


@torch.no_grad()
def folder_statistics(folder: str | Path, model, device, batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and covariance of Inception features over every PNG in a folder."""
    paths = sorted(Path(folder).glob("*.png"))
    if len(paths) < 2:
        raise ValueError(f"need at least 2 PNG files in {folder}")
    feats = []
    for start in range(0, len(paths), batch_size):
        arrs = [np.array(Image.open(p).convert("RGB")) for p in paths[start : start + batch_size]]
        x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(device).float() / 255.0
        feats.append(model(x)[0].flatten(1).double().cpu())
    f = torch.cat(feats)
    return f.mean(0), torch.cov(f.T)


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """||mu1-mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^1/2).

    tr((S1 S2)^1/2) equals the sum of square roots of the eigenvalues of the
    symmetric matrix S1^1/2 S2 S1^1/2, so only symmetric eigensolvers are needed.
    """
    vals, vecs = torch.linalg.eigh(sigma1)
    root1 = (vecs * vals.clamp(min=0).sqrt()) @ vecs.T
    middle = root1 @ sigma2 @ root1
    cross = torch.linalg.eigvalsh((middle + middle.T) / 2).clamp(min=0).sqrt().sum()
    diff = mu1 - mu2
    return float(diff @ diff + sigma1.trace() + sigma2.trace() - 2 * cross)
