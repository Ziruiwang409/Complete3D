"""Layout evidence: oriented 3D boxes rasterised on the fine chunk grid."""

from typing import List

import torch


def raster_boxes(chunk_objects: List[dict], resolution: int = 64, mode: str = "faces") -> torch.Tensor:
    """Chunk-frame boxes (center, size, rotation_matrix, cube [-0.5, 0.5]^3) -> bool [F, F, F].
    filled = voxel centre inside the box; faces = inside the box but not inside the box shrunk by one
    voxel along every local axis (a ~1-voxel shell; a box thinner than 2 voxels stays solid). Each box is
    shelled separately and the shells are OR-ed, so touching boxes keep their shared faces; a box cut by
    the chunk boundary gets no artificial face there."""
    assert mode in ("faces", "filled"), mode
    F = int(resolution)
    grid = torch.zeros(F, F, F, dtype=torch.bool)
    vox = 1.0 / F
    for o in chunk_objects:
        c = torch.tensor(o["center"], dtype=torch.float64)
        s = torch.tensor(o["size"], dtype=torch.float64)
        R = torch.tensor(o["rotation_matrix"], dtype=torch.float64).reshape(3, 3)
        half = R.abs() @ (s / 2)
        lo = torch.clamp(((c - half + 0.5) * F).floor().long(), 0, F - 1)
        hi = torch.clamp(((c + half + 0.5) * F).ceil().long(), 0, F - 1)
        if (hi < lo).any():
            continue
        ax = [torch.arange(int(lo[d]), int(hi[d]) + 1) for d in range(3)]
        ii, jj, kk = torch.meshgrid(*ax, indexing="ij")
        p = torch.stack([ii, jj, kk], -1).to(torch.float64)
        p = (p + 0.5) / F - 0.5
        local = (p - c) @ R  # [.., 3] local coordinates
        inside = (local.abs() <= s / 2).all(-1)
        if mode == "faces":
            core = (local.abs() <= (s / 2 - vox)).all(-1)
            inside = inside & ~core
        grid[ii[inside], jj[inside], kk[inside]] = True
    return grid
