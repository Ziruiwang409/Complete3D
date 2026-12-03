"""Point evidence for scene reconstruction (--use_scan).

A point source gives ``(points, origins, conf)`` in the chunk-0 frame; the points are then
voxelized into one evidence dict per kept chunk by the same builder the models were trained
with (``complete3d.modules.cond_evidence.points_grid.build_fused_inputs``).

Point sources (``load_scan_points``):

- ``"file"`` / ``"vggt"``: a point cloud file in the ORIGINAL scene frame, i.e. the frame of the
  camera poses. ``"vggt"`` is the name used for clouds written by
  ``tools/precompute_vggt_points.py``; both names read the same formats:

  * ``.npz`` with ``points`` [N, 3] and, optionally, ``origins`` [N, 3] (the sensor position
    each point was observed from) and ``conf`` [N] (a per-point confidence).
  * ``.ply`` point cloud or mesh (vertices are used). A ``.ply`` carries no sensor origins.

  With origins, the free space between each sensor position and its point is carved and enters
  the evidence as observed-free. Without origins the evidence only says occupied / unknown.

- ``"raycast"``: depth ray-cast from a mesh of the scene at the selected input views. This is
  an idealized depth sensor, perfectly registered to the images; it needs a scene mesh, so it is
  meant for benchmarks that ship one.

Frames follow SelectedImages: extrinsics are OpenCV w2c in the chunk-0 local frame (chunk i
occupies rel_t_i + [-0.5, 0.5]^3 there), intrinsics normalized to the unit image plane.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _raycasting_scene_c0(mesh_path: Path, m_o2c_0: torch.Tensor):
    """Load a scene mesh and build an open3d RaycastingScene in the chunk-0 frame."""
    import open3d as o3d
    import trimesh

    mesh = trimesh.load(str(mesh_path), force="mesh")
    verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32))
    verts = verts @ m_o2c_0[:3, :3].T + m_o2c_0[:3, 3]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(verts.numpy(), o3d.core.Dtype.Float32),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32), o3d.core.Dtype.UInt32),
    )
    return scene


def _cast_view(scene, extrinsics_c0: torch.Tensor, intrinsics: torch.Tensor, depth_res: int):
    """Depth-cast one view. Returns (points [M, 3], origin [3]) in the chunk-0 frame."""
    import open3d as o3d

    c2w = torch.linalg.inv(extrinsics_c0.double()).float()
    k_inv = torch.linalg.inv(intrinsics.double()).float()

    px = (torch.arange(depth_res, dtype=torch.float32) + 0.5) / depth_res
    u, v = torch.meshgrid(px, px, indexing="xy")  # u right, v down (OpenCV)
    uv1 = torch.stack([u, v, torch.ones_like(u)], dim=-1).reshape(-1, 3)
    dirs = (uv1 @ k_inv.T) @ c2w[:3, :3].T
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    origin = c2w[:3, 3]

    rays = torch.cat([origin.expand_as(dirs), dirs], dim=-1)
    hits = scene.cast_rays(o3d.core.Tensor(rays.numpy(), o3d.core.Dtype.Float32))
    t_hit = torch.from_numpy(hits["t_hit"].numpy())
    valid = torch.isfinite(t_hit)
    points = origin + t_hit[valid, None] * dirs[valid]
    return points, origin


def read_point_file(path: str | Path):
    """Read a point cloud file in the original scene frame.

    Returns ``(points [N, 3], origins [N, 3] or None, conf [N] or None)`` as float32 tensors.
    See the module docstring for the supported formats.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        npz = np.load(path)
        if "points" not in npz.files:
            raise ValueError(f"{path}: an npz point cloud needs a 'points' array [N, 3]")
        points = torch.from_numpy(npz["points"].astype(np.float32))
        origins = torch.from_numpy(npz["origins"].astype(np.float32)) if "origins" in npz.files else None
        conf = torch.from_numpy(npz["conf"].astype(np.float32)) if "conf" in npz.files else None
        if origins is not None and origins.shape != points.shape:
            raise ValueError(f"{path}: 'origins' {tuple(origins.shape)} must match 'points' {tuple(points.shape)}")
        return points, origins, conf
    if path.suffix.lower() == ".ply":
        import trimesh

        geom = trimesh.load(str(path), process=False)
        points = torch.from_numpy(np.asarray(geom.vertices, dtype=np.float32))
        return points, None, None
    raise ValueError(f"{path}: unsupported point cloud format (use .npz or .ply)")


def load_scan_points(
    source: str,
    *,
    mesh_path: Path = None,
    sel=None,
    vggt_npz: Path = None,
    m_o2c_0: torch.Tensor = None,
    depth_res: int = 512,
):
    """Chunk-0-frame ``(points, origins, conf)`` from a point source.

    - ``"raycast"``: needs ``mesh_path``, ``sel`` and ``m_o2c_0``; conf is None.
    - ``"file"`` / ``"vggt"``: needs ``vggt_npz`` (the point cloud file, .npz or .ply, in the
      original scene frame) and ``m_o2c_0``.
    """
    if source == "raycast":
        scene = _raycasting_scene_c0(Path(mesh_path), m_o2c_0)
        pts_all, org_all = [], []
        for n in range(sel.scene_extrinsics_c0.shape[0]):
            pts, origin = _cast_view(scene, sel.scene_extrinsics_c0[n], sel.scene_intrinsics[n], depth_res)
            if pts.shape[0]:
                pts_all.append(pts)
                org_all.append(origin.expand(pts.shape[0], 3))
        points = torch.cat(pts_all) if pts_all else torch.zeros(0, 3)
        origins = torch.cat(org_all) if org_all else None
        return points, origins, None

    if source in ("file", "vggt"):
        points, origins, conf = read_point_file(vggt_npz)
        m = m_o2c_0.to(points.dtype)
        points = points @ m[:3, :3].T + m[:3, 3]
        if origins is not None:
            origins = origins @ m[:3, :3].T + m[:3, 3]
        return points, origins, conf

    raise ValueError(f"unknown scan source {source!r}")


def build_fused_chunk_inputs(
    points: torch.Tensor,
    origins,
    conf,
    rel_t_kept: list[torch.Tensor],
    resolution: int = 16,
    fine_ratio: int = 4,
    max_points: int = 500_000,
    seed: int = 42,
    conf_min: float | None = None,
) -> list[dict]:
    """Per-chunk evidence dicts: ``[{"occupancy": [1, F, F, F], "m_grid": [2, R, R, R]}, ...]``
    with F = resolution * fine_ratio and R = resolution.

    Confidence acts at the point level only: points below ``conf_min`` are dropped before
    voxelization. More than ``max_points`` points are subsampled with a seeded permutation.
    """
    from complete3d.modules.cond_evidence.points_grid import M_WEIGHT, build_fused_inputs

    if conf is not None and conf_min is not None:
        keep = conf >= conf_min
        points = points[keep]
        origins = origins[keep] if origins is not None else None
        conf = conf[keep]
    if points.shape[0] > max_points:
        gen = torch.Generator().manual_seed(seed)
        keep = torch.randperm(points.shape[0], generator=gen)[:max_points]
        points = points[keep]
        origins = origins[keep] if origins is not None else None
        conf = conf[keep] if conf is not None else None
    out = []
    for i, rel_t in enumerate(rel_t_kept):
        offset = rel_t.to(points.dtype)
        out.append(
            build_fused_inputs(
                points - offset,
                origins=origins - offset if origins is not None else None,
                resolution=resolution,
                fine_ratio=fine_ratio,
                generator=torch.Generator().manual_seed(seed * 100003 + i),
            )
        )
    n_occ = [int((o["m_grid"][M_WEIGHT] > 0).sum()) for o in out]
    print(f"[get_scan] fused inputs: {points.shape[0]} points; w>0 voxels/chunk median {sorted(n_occ)[len(n_occ) // 2]}")
    return out


def add_layout_boxes(fused_inputs: list[dict], chunk_boxes: list[list[dict]]) -> dict:
    """Add the layout evidence to each chunk's dict, in place: ``layout_occ`` [1, F, F, F], the
    faces of the chunk's boxes rasterized on the fine evidence grid.

    ``chunk_boxes`` holds, per kept chunk, the boxes already moved into that chunk's frame
    (``inference.get_boxes.chunk_layout_boxes``). Returns counts for logging, including the
    share of face voxels within one voxel of an observed point: a low share points to a frame or
    axis-order mismatch between the boxes and the points.
    """
    from complete3d.modules.cond_evidence.layout_grid import raster_boxes

    F = int(fused_inputs[0]["occupancy"].shape[-1])
    n_vox = n_near = 0
    for d, boxes in zip(fused_inputs, chunk_boxes):
        d["layout_occ"] = raster_boxes(boxes, F, "faces").float().unsqueeze(0)
        near = torch.nn.functional.max_pool3d(d["occupancy"].float()[None], 3, stride=1, padding=1)[0] > 0
        n_vox += int(d["layout_occ"].sum())
        n_near += int((d["layout_occ"].bool() & near).sum())
    per_chunk = [int(d["layout_occ"].sum()) for d in fused_inputs]
    return {
        "chunk_entries": sum(len(c) for c in chunk_boxes),
        "face_voxels": n_vox,
        "near_observed": n_near / max(n_vox, 1),
        "grid": F,
        "chunks_with_layout": sum(v > 0 for v in per_chunk),
        "chunks": len(per_chunk),
    }
