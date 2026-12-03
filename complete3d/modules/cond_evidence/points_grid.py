"""Point cloud -> the point evidence grids of a chunk (sparse-structure and shape stages).

One shared builder for every stage, ``build_fused_inputs``: chunk-frame points (+ optional sensor
origins) ->
  - "occupancy": [1, F, F, F] float32 binary at F = fine_ratio * resolution — the
    tensor type the pretrained sparse-structure encoder takes (64^3 for the
    16^3 latent lattice; the encoder is fully convolutional)
  - "m_grid":    [2, R, R, R] float32 on the latent lattice = voxelize_scan channels
    [3, 2] = {observation weight, observed-free} (ray carving via the origins;
    both zero = unknown). Together with the occupancy this separates observed
    surface, observed free space and unknown space.
Confidence is not a grid channel: it acts at the point level (a threshold on the
points before this builder), so the encoder input stays pure occupancy. Empty
input -> zero occupancy and an all-unknown M, the valid "no evidence" state.

``voxelize_scan`` builds the observation grid on the latent lattice (chunk frame
[-0.5, 0.5]^3), with free space carved along the sensor rays by ``carve_free_space``.
Without sensor origins nothing is carved, so the grid degrades to occupied / unknown.
"""

from typing import Optional

import torch

M_WEIGHT = 0  # m_grid channel: observation weight
M_FREE = 1  # m_grid channel: observed-free mask


def build_fused_inputs(
    points: torch.Tensor,
    origins: Optional[torch.Tensor] = None,
    resolution: int = 16,
    fine_ratio: int = 4,
    generator: Optional[torch.Generator] = None,
) -> dict:
    """The shared per-chunk builder:
    {"occupancy": [1, F, F, F], "m_grid": [2, R, R, R]} float32."""
    scan = voxelize_scan(points, origins=origins, resolution=resolution, generator=generator)
    return {
        "occupancy": voxelize_occupancy(points, resolution=resolution, fine_ratio=fine_ratio),
        "m_grid": torch.stack([scan[3], scan[2]], dim=0),
    }


def voxelize_occupancy(
    points: torch.Tensor,  # [N, 3] chunk frame [-0.5, 0.5]^3
    resolution: int = 16,
    fine_ratio: int = 4,
) -> torch.Tensor:
    """Points -> binary occupancy [1, F, F, F] float32, F = fine_ratio * resolution."""
    F = resolution * fine_ratio
    occ = torch.zeros(F, F, F, dtype=torch.float32)
    if points.numel() == 0:
        return occ.unsqueeze(0)
    inside = (points.abs() <= 0.5).all(dim=-1)
    pts = points[inside]
    if pts.numel() == 0:
        return occ.unsqueeze(0)
    idx = ((pts + 0.5) * F).long().clamp(0, F - 1)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
    return occ.unsqueeze(0)


SCAN_CHANNELS = 4


def voxelize_scan(
    points: torch.Tensor,
    origins: Optional[torch.Tensor] = None,
    resolution: int = 16,
    trunc_voxels: float = 3.0,
    weight_saturation: float = 4.0,
    max_carve_rays: int = 32768,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Partial scan [N, 3] (chunk frame) -> scan grid [SCAN_CHANNELS, R, R, R].

    Channels:
        [0] TSDF in [-1, 1]: Euclidean distance to the nearest occupied voxel
            center, truncated at ``trunc_voxels`` voxel widths; positive in
            ray-carved observed-free space, negative in unobserved space,
            ~0 at observed surfaces.
        [1] occupied mask (voxel contains >= 1 scan point)
        [2] observed-free mask (ray carving from sensor origins; occupied wins;
            all-zero when origins are unavailable)
        [3] observation weight in [0, 1]: free -> 1, occupied -> point count
            saturating at ``weight_saturation``, unknown -> 0.
    """
    R = resolution
    dtype = points.dtype if points.numel() else torch.float32
    device = points.device
    grid = torch.zeros(SCAN_CHANNELS, R, R, R, dtype=dtype, device=device)

    inside = (points.abs() <= 0.5).all(dim=-1) if points.numel() else torch.zeros(0, dtype=torch.bool, device=device)
    pts_in = points[inside]

    count = torch.zeros(R**3, dtype=dtype, device=device)
    if pts_in.numel():
        idx = ((pts_in + 0.5) * R).long().clamp(0, R - 1)
        flat = (idx[:, 0] * R + idx[:, 1]) * R + idx[:, 2]
        count.scatter_add_(0, flat, torch.ones_like(flat, dtype=dtype))
    occupied = count > 0  # [R^3]
    grid[1] = occupied.to(dtype).reshape(R, R, R)

    free = torch.zeros(R, R, R, dtype=torch.bool, device=device)
    if origins is not None and pts_in.numel():
        free = carve_free_space(
            points, origins, R, max_rays=max_carve_rays, generator=generator
        )
        free = free & ~occupied.reshape(R, R, R)
    free_flat = free.reshape(-1)
    grid[2] = free.to(dtype)

    coords = torch.meshgrid(*[torch.arange(R, device=device) for _ in range(3)], indexing="ij")
    centers = torch.stack(coords, dim=-1).reshape(-1, 3).to(dtype)
    centers = (centers + 0.5) / R - 0.5
    trunc = trunc_voxels / R
    if occupied.any():
        dist = torch.cdist(centers, centers[occupied]).amin(dim=1)
    else:
        dist = torch.full((R**3,), trunc, dtype=dtype, device=device)
    sign = torch.where(free_flat, torch.ones_like(count), -torch.ones_like(count))
    grid[0] = (sign * dist.clamp(max=trunc) / trunc).reshape(R, R, R)

    weight = torch.where(
        occupied, (count / weight_saturation).clamp(max=1.0), free_flat.to(dtype)
    )
    grid[3] = weight.reshape(R, R, R)
    return grid


def carve_free_space(
    points: torch.Tensor,
    origins: torch.Tensor,
    resolution: int = 16,
    max_rays: int = 32768,
    samples_per_voxel: float = 2.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Mark voxels traversed by sensor rays before their hit point.

    points: [N, 3] hit points, origins: [N, 3] per-point sensor origins — both in
    the chunk frame; either may lie outside [-0.5, 0.5]^3 (segments are clipped).
    Returns a bool [R, R, R] grid of observed-free votes (before the occupied
    override applied in voxelize_scan).
    """
    R = resolution
    free = torch.zeros(R, R, R, dtype=torch.bool, device=points.device)
    if points.numel() == 0:
        return free

    if points.shape[0] > max_rays:
        idx = torch.randperm(points.shape[0], generator=generator, device=points.device)[:max_rays]
        points, origins = points[idx], origins[idx]

    o, p = origins, points
    d = p - o
    length = d.norm(dim=-1)
    ok = length > 1e-9
    o, d, length = o[ok], d[ok], length[ok]
    if o.numel() == 0:
        return free

    # slab-clip each segment o + t*d, t in [0, 1], to the chunk AABB
    inv = 1.0 / torch.where(d.abs() > 1e-12, d, torch.full_like(d, 1e-12))
    t_lo = (-0.5 - o) * inv
    t_hi = (0.5 - o) * inv
    t0 = torch.minimum(t_lo, t_hi).amax(dim=-1).clamp(min=0.0)
    t1 = torch.maximum(t_lo, t_hi).amin(dim=-1).clamp(max=1.0)
    # stop half a voxel short of the hit so the surface voxel is not carved
    t1 = torch.minimum(t1, 1.0 - (0.5 / R) / length)
    ok = t1 > t0
    o, d, t0, t1 = o[ok], d[ok], t0[ok], t1[ok]
    if o.numel() == 0:
        return free

    n_steps = int(round(3**0.5 * R * samples_per_voxel))
    ts = torch.linspace(0.0, 1.0, n_steps, device=o.device, dtype=o.dtype)
    t = t0.unsqueeze(-1) + (t1 - t0).unsqueeze(-1) * ts  # [M, n_steps]
    samples = o.unsqueeze(1) + d.unsqueeze(1) * t.unsqueeze(-1)  # [M, n_steps, 3]
    idx = ((samples.reshape(-1, 3) + 0.5) * R).long().clamp(0, R - 1)
    free[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return free
