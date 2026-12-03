"""Colour evidence for the texture stage: observed colours from the input photos, projected
onto the predicted shape (``--color_evidence project``).

``make_color_evidence_fn`` returns the callable that ``FullSceneImagesTo3DPipeline.run`` invokes
once after the shape stage. It samples the predicted scene surface densely, colours each sample
from the photos that see it, and returns the coloured points per chunk.

Visibility: the surface's own depth is rendered at each camera (nvdiffrast). A sample counts as
seen by a camera when it projects inside the photo, lies in front of the camera and is within
``VIS_TOL`` of the rendered depth. Colours are the photos' bilinear samples, averaged with
weights cos(theta) / depth, theta being the angle between the surface normal and the view ray.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

VIS_TOL = 0.02  # metres
MAX_TRIS_PER_PASS = 8_000_000

# Blender camera axes -> OpenCV (y and z flipped).
_FLIP_Y_Z = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def w2c_from_c2w_blender(c2w_blender: np.ndarray) -> np.ndarray:
    """OpenCV world-to-camera (+Z forward, y down) from a Blender-axes c2w."""
    return _FLIP_Y_Z @ np.linalg.inv(c2w_blender)


def opencv_projection(K_px: np.ndarray, width: int, height: int, near: float, far: float) -> np.ndarray:
    """Clip-space projection for an OpenCV pinhole camera (pixel intrinsics). NDC x is right and
    y is DOWN, so the rasterizer's output rows are already in image order."""
    fx, fy = K_px[0, 0], K_px[1, 1]
    cx, cy = K_px[0, 2], K_px[1, 2]
    return np.array(
        [
            [2.0 * fx / width, 0.0, 2.0 * cx / width - 1.0, 0.0],
            [0.0, 2.0 * fy / height, 2.0 * cy / height - 1.0, 0.0],
            [0.0, 0.0, (far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )


def _frustum_cull_faces(v_cam, faces, K_px_t, width: int, height: int, near: float, far: float, margin: float = 0.1):
    """Faces with at least one vertex inside the (margin-expanded) view frustum. Drops the bulk
    of a room-scale mesh that a single view cannot see."""
    z = v_cam[:, 2]
    safe_z = z.clamp_min(1e-6)
    u = v_cam[:, 0] / safe_z * K_px_t[0, 0] + K_px_t[0, 2]
    v = v_cam[:, 1] / safe_z * K_px_t[1, 1] + K_px_t[1, 2]
    inside = (
        (z > near)
        & (z < far)
        & (u > -margin * width)
        & (u < (1.0 + margin) * width)
        & (v > -margin * height)
        & (v < (1.0 + margin) * height)
    )
    keep = inside[faces.long()].any(dim=1)
    return faces[keep]


class DepthRenderer:
    """Minimal nvdiffrast depth rasterizer for a triangle mesh."""

    def __init__(self, device: str = "cuda"):
        import nvdiffrast.torch as dr
        import torch

        self.dr = dr
        self.torch = torch
        self.device = torch.device(device)
        self.ctx = dr.RasterizeCudaContext(device=self.device)

    def upload(self, mesh) -> dict:
        torch = self.torch
        verts_np = np.asarray(mesh.vertices, dtype=np.float32)
        faces_np = np.asarray(mesh.faces)
        finite = np.isfinite(verts_np).all(axis=1)
        if not finite.all():
            faces_np = faces_np[finite[faces_np].all(axis=1)]
            verts_np = np.nan_to_num(verts_np, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "verts": torch.as_tensor(verts_np, dtype=torch.float32, device=self.device),
            "faces": torch.as_tensor(faces_np, dtype=torch.int32, device=self.device),
        }

    def render_depth(
        self, gpu_mesh: dict, w2c: np.ndarray, K_px: np.ndarray, width: int, height: int, near: float = 0.01, far: float = 100.0
    ) -> np.ndarray:
        """Camera-space depth [height, width] (0 where nothing is hit)."""
        torch, dr = self.torch, self.dr
        verts, faces = gpu_mesh["verts"], gpu_mesh["faces"]

        w2c_t = torch.as_tensor(w2c, dtype=torch.float32, device=self.device)
        K_px_t = torch.as_tensor(K_px, dtype=torch.float32, device=self.device)
        v_cam = verts @ w2c_t[:3, :3].T + w2c_t[:3, 3]

        faces_view = _frustum_cull_faces(v_cam, faces, K_px_t, width, height, near, far)
        if len(faces_view) == 0:
            return np.zeros((height, width), dtype=np.float32)

        proj = torch.as_tensor(opencv_projection(K_px, width, height, near, far), dtype=torch.float32, device=self.device)
        v_clip = torch.cat([v_cam, torch.ones_like(v_cam[:, :1])], dim=1) @ proj.T

        def raster_pass(faces_subset):
            rast, _ = dr.rasterize(self.ctx, v_clip[None], faces_subset, (height, width))
            p_mask = rast[0, ..., 3] > 0
            p_depth, _ = dr.interpolate(v_cam[None, :, 2:3].contiguous(), rast, faces_subset)
            return p_depth[0, ..., 0], p_mask

        if len(faces_view) <= MAX_TRIS_PER_PASS:
            depth, mask = raster_pass(faces_view)
            depth = depth * mask
        else:
            # Very large mesh: rasterize in face groups and merge per pixel by nearest depth,
            # which is equivalent to one pass.
            n_groups = int(np.ceil(len(faces_view) / MAX_TRIS_PER_PASS))
            depth = torch.full((height, width), float("inf"), device=self.device)
            mask = torch.zeros((height, width), dtype=torch.bool, device=self.device)
            for g in range(n_groups):
                p_depth, p_mask = raster_pass(faces_view[g * MAX_TRIS_PER_PASS : (g + 1) * MAX_TRIS_PER_PASS])
                closer = p_mask & (p_depth < depth)
                depth = torch.where(closer, p_depth, depth)
                mask = mask | p_mask
            depth = torch.where(mask, depth, torch.zeros_like(depth))
        return depth.cpu().numpy()


def bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    u = np.clip(uv[:, 0] - 0.5, 0, W - 1.001)
    v = np.clip(uv[:, 1] - 0.5, 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    return (
        img[v0, u0] * (1 - du) * (1 - dv)
        + img[v0, u0 + 1] * du * (1 - dv)
        + img[v0 + 1, u0] * (1 - du) * dv
        + img[v0 + 1, u0 + 1] * du * dv
    )


def project_colours(
    points: np.ndarray, normals: np.ndarray, renderer: DepthRenderer, surface_gpu: dict, cams: list[dict], render_scale: float = 0.5
) -> tuple[np.ndarray, np.ndarray, int]:
    """Colour surface points from photos.

    ``cams``: ``[{"img_path", "K_norm" (3x3, normalized to the photo), "c2w_blender" (4x4, world)}]``.
    Returns ``(rgb [N, 3] in [0, 1], zero where unseen; weight [N], 0 where unseen; number of
    cameras used)``. Depth is rendered at ``render_scale`` times the photo resolution.
    """
    from PIL import Image

    acc = np.zeros((len(points), 3))
    wsum = np.zeros(len(points))
    used = 0
    for cam in cams:
        photo = np.asarray(Image.open(cam["img_path"]).convert("RGB"), np.float64) / 255.0
        H, W = photo.shape[:2]
        Wr, Hr = round(W * render_scale), round(H * render_scale)
        K = np.asarray(cam["K_norm"], np.float64) * np.array([[Wr], [Hr], [1.0]])
        w2c = w2c_from_c2w_blender(np.asarray(cam["c2w_blender"], np.float64))
        depth = renderer.render_depth(surface_gpu, w2c, K, Wr, Hr, 0.01, 100.0)
        xc = points @ w2c[:3, :3].T + w2c[:3, 3]
        ok = xc[:, 2] > 0.05
        uv = np.zeros((len(points), 2))
        uv[ok] = xc[ok, :2] / xc[ok, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
        ui, vi = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        idx = np.flatnonzero(ok & (ui >= 0) & (ui < Wr) & (vi >= 0) & (vi < Hr))
        dr = depth[vi[idx], ui[idx]]
        vis = idx[(dr > 0) & (np.abs(xc[idx, 2] - dr) < VIS_TOL)]
        if len(vis) == 0:
            continue
        used += 1
        ray = points[vis] - np.linalg.inv(w2c)[:3, 3]
        dist = np.linalg.norm(ray, axis=1)
        wgt = np.abs((normals[vis] * ray).sum(1) / np.maximum(dist, 1e-9)) / np.maximum(dist, 0.1)
        acc[vis] += bilinear(photo, uv[vis] / render_scale) * wgt[:, None]
        wsum[vis] += wgt
    rgb = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1e-12)[:, None], 0.0)
    return rgb, wsum, used


def make_color_evidence_fn(
    selecter,
    transforms_path,
    m_o2c,
    m_c2o,
    num_imgs: int,
    seed: int,
    device: str = "cuda",
    spacing: float = 0.01,
    log_path: Path | None = None,
):
    """Build the colour-evidence callable for ``FullSceneImagesTo3DPipeline.run(color_evidence=...)``:
    ``fn(verts [V, 3], faces [F, 3], relative_translations) -> [per kept chunk {points [M, 3] f32 in
    the chunk frame, rgb [M, 3] sRGB, weight [M]}]``.

    ``verts`` is the predicted scene mesh in the joint (chunk-0) frame. It is lifted to the world
    with ``m_c2o[0]``, sampled at about one point per ``spacing``^2, coloured from the run's own
    input photos at full resolution, and returned per chunk in that chunk's frame (joint minus the
    chunk's relative translation, kept inside [-0.5, 0.5]^3). The input views are re-derived with
    the selecter's own functions and the same ``seed``, so they match the views the run conditions on.
    """
    import random

    cams_all = selecter._get_cameras(transforms_path)
    picks = selecter._prepare_scene_pool(
        selecter._sample_scene_cameras(cams_all, num_imgs, random.Random(seed), m_original_to_chunk=m_o2c)
    )
    cams = [
        {
            "img_path": c["img_path"],
            "K_norm": np.asarray(c["intrinsics"], np.float64),
            "c2w_blender": np.asarray(c["c2w_blender"], np.float64),
        }
        for c in picks
    ]
    M_c2w, M_w2c = np.asarray(m_c2o[0], np.float64), np.asarray(m_o2c[0], np.float64)

    def fn(verts, faces, relative_translations):
        import json

        import torch
        import trimesh

        V = np.asarray(verts, np.float64) @ M_c2w[:3, :3].T + M_c2w[:3, 3]
        mesh = trimesh.Trimesh(V, np.asarray(faces), process=False)
        n = int(np.clip(mesh.area / spacing**2, 1e5, 2e7))
        pts, fid = trimesh.sample.sample_surface(mesh, n, seed=0)
        renderer = DepthRenderer(device)
        rgb, w, used = project_colours(pts, mesh.face_normals[fid], renderer, renderer.upload(mesh), cams)
        seen = w > 0
        pj = pts[seen] @ M_w2c[:3, :3].T + M_w2c[:3, 3]
        out, counts = [], []

        def as_tensor(a):
            return torch.from_numpy(np.ascontiguousarray(np.asarray(a), dtype=np.float32))

        for rt in relative_translations:
            p = pj - np.asarray(rt.cpu() if hasattr(rt, "cpu") else rt, np.float64).reshape(1, 3)
            keep = (np.abs(p) <= 0.5).all(1)
            out.append({"points": as_tensor(p[keep]), "rgb": as_tensor(rgb[seen][keep]), "weight": as_tensor(w[seen][keep])})
            counts.append(int(keep.sum()))
        print(
            f"[color_evidence] {n:,} surface samples on {mesh.area:.1f} m^2, seen {seen.mean():.3f} by {used} cameras, "
            f"points/chunk median {int(np.median(counts)) if counts else 0}",
            flush=True,
        )
        if log_path is not None:
            rec = {
                "source": "project (predicted shape, input photos)",
                "surface_area_m2": float(mesh.area),
                "samples": n,
                "seen_share": float(seen.mean()),
                "cameras_used": used,
                "points_per_chunk": counts,
                "photos": [c["img_path"] for c in cams],
            }
            Path(log_path).write_text(json.dumps(rec, indent=1))
        return out

    return fn
