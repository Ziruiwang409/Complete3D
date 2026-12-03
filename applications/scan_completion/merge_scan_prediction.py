"""Observation-preserving merge of a partial laser scan and a completed scene.

The scan surface is kept verbatim and the generated geometry is added only
where the scan could not have seen: the result is "the scan where it
observed, the prediction in the gaps". Training-free, CPU only.

All inputs are in the same frame (the frame of the partial scan), in metres:
    --pred         the completed scene mesh (mesh.ply of the reconstruction)
    --scan_points  the partial scan <scene>.npz with points and their station
                   origins (make_partial_scans.py), the point input of the
                   reconstruction
    --scan_mesh    the partial scan as a triangle mesh (make_partial_scans.py
                   --write_mesh, or any fusion of the same stations)

Rule:
    free   voxels (2 cm) crossed by a station -> point ray, stopping 4 cm
           before the hit, are space the laser saw empty. A predicted vertex
           counts as being in free space only with 3 cm clearance: its own
           voxel and the voxels 3 cm away along the 26 neighbour directions
           are all free. A ray that grazes a floor or a wall therefore does
           not remove the surface it grazes, while geometry floating in
           empty space is removed.
    seam   a predicted vertex within 1.5 cm of a scan face (point-to-triangle
           distance) duplicates the scan surface and is removed. Past the
           edge of a hole there is no scan face, so the prediction runs up to
           the edge.
    keep   a predicted face survives if at least one of its vertices
           survives, so faces that straddle the seam overlap the scan edge
           instead of leaving a gap.
    merge  scan mesh + surviving predicted faces, without blending.

Outputs in --out_dir:
    mesh.ply     the merged mesh
    labels.npz   vertex_label: 0 = scan vertex, 1 = generated vertex
    merge.json   counts and the leakage (share of the raw predicted surface
                 area that lies in free space, i.e. predicted geometry the
                 scan contradicts)

Usage:
    python applications/scan_completion/merge_scan_prediction.py \
        --pred <recon>/<scene>/mesh.ply \
        --scan_points <partial_scans>/<scene>.npz \
        --scan_mesh <partial_scans>/<scene>.ply \
        --out_dir <merged>/<scene>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

VOXEL = 0.02  # free-space voxel size (m)
TRUNC = 0.04  # rays stop this far before the measured point (m)
STEP = 0.01  # sampling step along a ray (m)
SEAM_FACE = 0.015  # predicted vertices this close to a scan face are removed (m)
CLEAR = 0.03  # clearance required for a vertex to count as in free space (m)
RAY_BATCH = 40_000
FACE_BATCH = 2_000_000
_DIRS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], np.float64)
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def _keys(ijk: np.ndarray) -> np.ndarray:
    ijk = ijk.astype(np.int64) + (1 << 20)  # shift to non-negative indices
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def free_voxels(points: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """Sorted unique keys of the voxels crossed by origin -> point rays, truncated TRUNC before the hit."""
    out = []
    for b in range(0, len(points), RAY_BATCH):
        p, o = points[b:b + RAY_BATCH].astype(np.float64), origins[b:b + RAY_BATCH].astype(np.float64)
        d = p - o
        length = np.linalg.norm(d, axis=1)
        length_free = np.maximum(length - TRUNC, 0.0)
        n = np.ceil(length_free / STEP).astype(np.int64)
        keep = n > 0
        if not keep.any():
            continue
        d, o, length_free, n = d[keep] / length[keep, None], o[keep], length_free[keep], n[keep]
        ray = np.repeat(np.arange(len(n)), n)
        t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) * STEP
        t = np.minimum(t, length_free[ray])
        pts = o[ray] + d[ray] * t[:, None]
        out.append(np.unique(_keys(np.floor(pts / VOXEL))))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def in_free(xyz: np.ndarray, free: np.ndarray) -> np.ndarray:
    """True where the voxel of xyz is a free voxel."""
    if not len(free):
        return np.zeros(len(xyz), bool)
    k = _keys(np.floor(xyz / VOXEL))
    i = np.clip(np.searchsorted(free, k), 0, len(free) - 1)
    return free[i] == k


def in_free_clear(xyz: np.ndarray, free: np.ndarray, clear: float = CLEAR) -> np.ndarray:
    """True where the voxel of xyz and of xyz + clear * u, for the 26 unit neighbour directions u, are all free."""
    idx = np.where(in_free(xyz, free))[0]
    for u in _DIRS:
        if not len(idx):
            break
        idx = idx[in_free(xyz[idx] + clear * u, free)]
    out = np.zeros(len(xyz), bool)
    out[idx] = True
    return out


def scan_face_distance(scan, xyz: np.ndarray) -> np.ndarray:
    """Unsigned point-to-triangle distance from each xyz to the scan mesh."""
    import open3d as o3d

    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.core.Tensor(np.asarray(scan.vertices, np.float32)), o3d.core.Tensor(np.asarray(scan.triangles, np.uint32)))
    out = np.empty(len(xyz), np.float32)
    for b in range(0, len(xyz), 4_000_000):
        out[b:b + 4_000_000] = rs.compute_distance(o3d.core.Tensor(xyz[b:b + 4_000_000].astype(np.float32))).numpy()
    return out


def merge_scene(pred_path: Path, scan_points_path: Path, scan_mesh_path: Path, out_dir: Path) -> dict:
    import open3d as o3d

    t0 = time.time()
    z = np.load(scan_points_path)
    pts, org = z["points"], z["origins"]
    scan = o3d.io.read_triangle_mesh(str(scan_mesh_path))
    if len(scan.triangles) == 0:
        raise RuntimeError(f"scan mesh has no faces: {scan_mesh_path}")
    pred = o3d.io.read_triangle_mesh(str(pred_path))
    if len(pred.triangles) == 0:
        raise RuntimeError(f"empty prediction: {pred_path}")
    free = free_voxels(pts, org)

    pv, pf = np.asarray(pred.vertices), np.asarray(pred.triangles)
    a_tot = a_free_voxel = a_free_clear = 0.0
    for b in range(0, len(pf), FACE_BATCH):  # batched: completed scenes reach tens of millions of faces
        tri = pv[pf[b:b + FACE_BATCH]]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        cen = tri.mean(1)
        a_tot += float(area.sum())
        a_free_voxel += float(area[in_free(cen, free)].sum())
        a_free_clear += float(area[in_free_clear(cen, free)].sum())
        del tri, area, cen

    n_faces_raw = len(pf)
    v_free = in_free_clear(pv, free)
    v_seam = scan_face_distance(scan, pv) <= SEAM_FACE
    drop = v_free | v_seam
    keep_f = ~drop[pf].all(1)  # a face survives if at least one vertex survives
    n_faces_kept = int(keep_f.sum())
    pred.remove_triangles_by_mask(~keep_f)
    del keep_f
    pred.remove_unreferenced_vertices()

    merged = scan + pred
    labels = np.r_[np.zeros(len(scan.vertices), np.uint8), np.ones(len(pred.vertices), np.uint8)]
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "mesh.tmp.ply"
    o3d.io.write_triangle_mesh(str(tmp), merged, write_vertex_colors=True, write_ascii=False)
    tmp.rename(out_dir / "mesh.ply")
    np.savez_compressed(out_dir / "labels.npz", vertex_label=labels)
    rec = {
        "pred": str(pred_path), "scan_points": str(scan_points_path), "scan_mesh": str(scan_mesh_path),
        "voxel_m": VOXEL, "trunc_m": TRUNC, "seam_face_m": SEAM_FACE, "clear_m": CLEAR, "face_keep": ">= 1 vertex",
        "n_free_voxels": int(len(free)), "n_scan_points": int(len(pts)), "n_scan_faces": int(len(scan.triangles)),
        "n_pred_faces_raw": int(n_faces_raw), "n_pred_faces_kept": int(n_faces_kept),
        "frac_pred_vertices_free": float(v_free.mean()), "frac_pred_vertices_seam": float(v_seam.mean()),
        "leakage_area_frac": a_free_clear / max(a_tot, 1e-12),
        "leakage_area_frac_no_clearance": a_free_voxel / max(a_tot, 1e-12),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "merge.json").write_text(json.dumps(rec, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="Completed scene mesh (mesh.ply of the reconstruction).")
    ap.add_argument("--scan_points", required=True, help="Partial scan .npz with points and origins (make_partial_scans.py).")
    ap.add_argument("--scan_mesh", required=True, help="Partial scan as a triangle mesh in the same frame.")
    ap.add_argument("--out_dir", required=True, help="Output directory for mesh.ply, labels.npz, merge.json.")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing result.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if (out_dir / "merge.json").exists() and not args.force:
        print(f"{out_dir}: merge.json exists, skipping (pass --force to redo)")
        return
    r = merge_scene(Path(args.pred), Path(args.scan_points), Path(args.scan_mesh), out_dir)
    print(f"kept {r['n_pred_faces_kept']:,}/{r['n_pred_faces_raw']:,} predicted faces | vertices in free space "
          f"{r['frac_pred_vertices_free']:.3f}, at the seam {r['frac_pred_vertices_seam']:.3f} | leakage {r['leakage_area_frac']:.3f} | "
          f"{r['seconds']} s -> {out_dir / 'mesh.ply'}")


if __name__ == "__main__":
    main()
