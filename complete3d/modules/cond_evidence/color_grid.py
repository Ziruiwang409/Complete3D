"""Colour evidence: coloured points -> the per-chunk colour grid the appearance stage reads.

The coloured points come from the input photos projected onto the predicted geometry, or
from a coloured scan.

Grid [4, R, R, R] (R = 128 = 4x the 32^3 token lattice of the appearance stage), on the chunk
cube [-0.5, 0.5]^3 with the same axis order as the token coords (grid[:, i, j, k] <-> coords (i, j, k)):
  [0:3] mean sRGB in [0, 1] of the points in the fine cell (0 where unobserved),
  [3]   observed mask (1 where >= 1 point).
Colour is sRGB as captured (no linearisation, no de-lighting).
"""

from typing import Optional

import torch

GRID_CHANNELS = 4


def build_color_grid(points: torch.Tensor, rgb: torch.Tensor, weight: Optional[torch.Tensor] = None,
                     res: int = 128) -> torch.Tensor:
    """points [M, 3] chunk frame, rgb [M, 3] in [0, 1], weight [M] (None = uniform mean) -> [4, res, res, res] f32.
    Points outside the chunk cube are dropped."""
    grid = torch.zeros(GRID_CHANNELS, res, res, res, dtype=torch.float32)
    if points is None or points.shape[0] == 0:
        return grid
    pts = points.detach().to(torch.float32).cpu()
    col = rgb.detach().to(torch.float32).cpu().clamp(0.0, 1.0)
    ijk = torch.floor((pts + 0.5) * res).long()
    keep = ((ijk >= 0) & (ijk < res)).all(-1)
    if not bool(keep.any()):
        return grid
    ijk, col = ijk[keep], col[keep]
    w = torch.ones(ijk.shape[0]) if weight is None else weight.detach().to(torch.float32).cpu()[keep].clamp_min(0.0)
    flat = (ijk[:, 0] * res + ijk[:, 1]) * res + ijk[:, 2]
    wsum = torch.zeros(res**3).index_add_(0, flat, w)
    csum = torch.zeros(res**3, 3).index_add_(0, flat, col * w[:, None])
    obs = wsum > 0
    mean = csum / wsum.clamp_min(1e-12)[:, None] * obs[:, None].float()
    grid[:3] = mean.T.reshape(3, res, res, res)
    grid[3] = obs.float().reshape(res, res, res)
    return grid
