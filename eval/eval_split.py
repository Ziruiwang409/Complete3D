"""Observed / unobserved evaluation of a reconstruction against ground truth.

The ground-truth surface is split by what the input views saw:

  observed    a GT surface sample that projects inside at least one input view
              and is the first surface hit along that camera ray (within 2 cm;
              ray cast on the GT mesh)
  unobserved  the rest of the GT surface: what only completion can recover

The mask depends only on the GT mesh and the input cameras, so every method
evaluated on the same scene and views is scored against the same split.

Protocol. GT: 200k area-weighted samples (seed 0). Prediction: culled to the
scanner envelope (vertices within 15 cm of the envelope, a face is kept only
if all three vertices are kept) or to the GT bounding box inflated by 20 %,
then 200k area-weighted samples. A predicted sample belongs to the region of
its nearest GT sample. Distances are always measured to the full other set.

Per region (tau = 0.10 m):
  <region>_accuracy       mean distance, predicted samples of the region -> GT
  <region>_precision      share of those within tau
  <region>_completeness   mean distance, GT samples of the region -> prediction
  <region>_recall         share of those within tau
  <region>_chamfer        0.5 * (<region>_accuracy + <region>_completeness)
  <region>_{precision,recall}_{2,5}cm   the same at 2 cm and 5 cm; precision at
                          these thresholds uses the distance to the GT mesh
                          surface, because sample-to-sample distances have a
                          sampling floor at that scale

Cameras (--cameras): an .npz with
  c2w     [V, 4, 4]  camera-to-world, OpenGL convention (x right, y up, z back),
                     in the GT frame, metres
  K       [V, 3, 3]  pinhole intrinsics in pixels
  height, width      image size in pixels the intrinsics refer to
The keys c2w_known / K_known / depth ([V, H, W]) written by the point
precompute step are accepted as well.

Usage:
    python eval/eval_split.py --pred <out_dir>/mesh.ply \
        --gt <scannetpp>/data/<scene>/scans/mesh_aligned_0.05.ply \
        --cameras <scene cameras>.npz --envelope_npz <envelopes>/<scene>.npz \
        --out split.json
    python eval/eval_split.py --pred mesh.ply --gt gt_mesh.ply --cameras cams.npz --culling bbox
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

import culling  # noqa: E402
import fusion_utils  # noqa: E402
import metrics3d  # noqa: E402

TAU = metrics3d.DEFAULT_TAU
EXTRA_TAUS = (0.02, 0.05)
FIRST_HIT_TOL = 0.02  # a GT sample is seen by a view if the first hit along its ray is within this distance of it (m)
MIN_DEPTH = 0.05  # samples closer than this to the camera plane are not projected (m)


def load_cameras(path: str | Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(c2w [V, 4, 4] OpenGL, K [V, 3, 3] pixels, height, width) from a camera .npz."""
    z = np.load(path, allow_pickle=True)
    files = set(z.files)
    c2w = z["c2w"] if "c2w" in files else z["c2w_known"]
    K = z["K"] if "K" in files else z["K_known"]
    if {"height", "width"} <= files:
        h, w = int(z["height"]), int(z["width"])
    elif "depth" in files:
        h, w = (int(v) for v in z["depth"].shape[1:])
    else:
        raise KeyError(f"{path}: needs height / width (or a depth array [V, H, W])")
    return c2w.astype(np.float64), K.astype(np.float64), h, w


def _raycasting_scene(mesh: trimesh.Trimesh):
    import open3d as o3d

    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32))
    )
    return rs


def gt_samples_and_visibility(gt_mesh: trimesh.Trimesh, rs, cameras, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """GT surface samples and their observed mask from the input cameras."""
    import open3d as o3d

    c2w, K, H, W = cameras
    pts, _ = metrics3d.sample_surface(gt_mesh, metrics3d.DEFAULT_NUM_POINTS, seed=seed)
    obs = np.zeros(len(pts), bool)
    for i in range(len(c2w)):
        R = c2w[i, :3, :3] @ np.diag([1.0, -1.0, -1.0])  # OpenGL camera axes -> OpenCV (z forward)
        c = c2w[i, :3, 3]
        cam = (pts - c) @ R
        z = cam[:, 2]
        ok = z > MIN_DEPTH
        uv = (cam[ok] / z[ok, None]) @ K[i].T
        in_img = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        idx = np.flatnonzero(ok)[in_img]
        if len(idx) == 0:
            continue
        d = pts[idx] - c
        dist = np.linalg.norm(d, axis=1)
        rays = np.concatenate([np.repeat(c[None], len(idx), 0), d / dist[:, None]], 1).astype(np.float32)
        t = rs.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        obs[idx[np.abs(t - dist) < FIRST_HIT_TOL]] = True
    return pts.astype(np.float32), obs


def cull_and_sample(mesh_path: str | Path, env_tree: cKDTree | None, bbox: tuple | None, seed: int = 0):
    """Cull the prediction and draw area-weighted samples.

    Uses Open3D for loading and sampling so that meshes with tens of millions
    of faces fit in a few GB of memory. Returns (samples or None, kept face fraction).
    """
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(str(mesh_path))
    n_faces = len(m.triangles)
    if n_faces == 0:
        return None, 0.0
    if bbox is not None:
        center, half = bbox
        m.remove_vertices_by_mask(~np.all(np.abs(np.asarray(m.vertices) - center) <= half, axis=1))
    elif env_tree is not None:
        d, _ = env_tree.query(np.asarray(m.vertices), k=1, workers=-1)
        m.remove_vertices_by_mask(d > culling.DEFAULT_ENVELOPE_DILATION)
    if len(m.triangles) == 0:
        return None, 0.0
    o3d.utility.random.seed(seed)
    pc = m.sample_points_uniformly(number_of_points=metrics3d.DEFAULT_NUM_POINTS)
    return np.asarray(pc.points, np.float32), float(len(m.triangles) / n_faces)


def region_metrics(pred_pts: np.ndarray, gt_pts: np.ndarray, gt_obs: np.ndarray, d_p2mesh: np.ndarray | None = None) -> dict:
    """Per-region metrics. `d_p2mesh` (optional): prediction sample -> GT mesh distances for the 2 / 5 cm precision keys."""
    d_p2g, j = cKDTree(gt_pts).query(pred_pts, k=1, workers=-1)
    d_px = d_p2g if d_p2mesh is None else d_p2mesh
    d_g2p, _ = cKDTree(pred_pts).query(gt_pts, k=1, workers=-1)
    pred_obs = gt_obs[j]
    out = {"frac_gt_obs": float(gt_obs.mean()), "frac_pred_obs": float(pred_obs.mean())}
    for name, pm, gm in (("obs", pred_obs, gt_obs), ("unobs", ~pred_obs, ~gt_obs)):
        out[f"{name}_accuracy"] = float(d_p2g[pm].mean()) if pm.any() else float("nan")
        out[f"{name}_precision"] = float((d_p2g[pm] < TAU).mean()) if pm.any() else float("nan")
        out[f"{name}_completeness"] = float(d_g2p[gm].mean()) if gm.any() else float("nan")
        out[f"{name}_recall"] = float((d_g2p[gm] < TAU).mean()) if gm.any() else float("nan")
        # region Chamfer distance: mean of the two directional mean distances of the region
        out[f"{name}_chamfer"] = 0.5 * (out[f"{name}_accuracy"] + out[f"{name}_completeness"])
        for t in EXTRA_TAUS:
            out[f"{name}_precision_{round(t * 100)}cm"] = float((d_px[pm] < t).mean()) if pm.any() else float("nan")
            out[f"{name}_recall_{round(t * 100)}cm"] = float((d_g2p[gm] < t).mean()) if gm.any() else float("nan")
    # consistency check: the region-weighted recall equals the recall over the whole GT
    full_recall = float((d_g2p < TAU).mean())
    w = gt_obs.mean()
    rec = (w * out["obs_recall"] if gt_obs.any() else 0) + ((1 - w) * out["unobs_recall"] if (~gt_obs).any() else 0)
    assert abs(rec - full_recall) < 1e-6, (rec, full_recall)
    out["recall_all"] = full_recall
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="Predicted mesh (GT frame, metres).")
    ap.add_argument("--gt", required=True, help="Ground-truth mesh.")
    ap.add_argument("--cameras", required=True, help="Input-view cameras .npz (see the module docstring).")
    ap.add_argument("--culling", choices=["envelope", "bbox", "none"], default="envelope")
    ap.add_argument("--envelope_npz", default=None, help="Envelope from eval/build_envelope.py (--culling envelope).")
    ap.add_argument("--mask_cache", default=None, help="Optional .npz caching the GT samples + observed mask of this scene and "
                    "view set; reuse it to score several methods against the identical split.")
    ap.add_argument("--out", default=None, help="Write the metrics JSON here.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gt_mesh = trimesh.load(str(args.gt), force="mesh", process=False)
    rs = _raycasting_scene(gt_mesh)
    if args.mask_cache and Path(args.mask_cache).exists():
        z = np.load(args.mask_cache)
        gt_pts, gt_obs = z["pts"], z["obs"]
    else:
        gt_pts, gt_obs = gt_samples_and_visibility(gt_mesh, rs, load_cameras(args.cameras), seed=args.seed)
        if args.mask_cache:
            Path(args.mask_cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.mask_cache, pts=gt_pts, obs=gt_obs)

    env_tree = bbox = None
    if args.culling == "envelope":
        if args.envelope_npz is None:
            print("[warn] no --envelope_npz given; falling back to a GT-surface envelope (approximation)")
            env_tree = cKDTree(culling.envelope_from_gt_mesh(gt_mesh, seed=args.seed))
        else:
            env_tree = cKDTree(fusion_utils.load_envelope(args.envelope_npz))
    elif args.culling == "bbox":
        lo, hi = np.asarray(gt_mesh.bounds, np.float64)
        bbox = (0.5 * (lo + hi), 0.5 * (hi - lo) * (1.0 + culling.DEFAULT_BBOX_INFLATE))

    pred_pts, kept = cull_and_sample(args.pred, env_tree, bbox, seed=args.seed)
    if pred_pts is None:
        raise SystemExit(f"empty prediction after culling: {args.pred}")
    d_p2mesh = rs.compute_distance(_o3d_tensor(pred_pts)).numpy()
    rec = {
        "pred": str(args.pred), "gt": str(args.gt), "cameras": str(args.cameras), "culling": args.culling,
        **region_metrics(pred_pts, gt_pts, gt_obs, d_p2mesh),
        "kept_fraction": kept, "tau": TAU, "precision_2_5cm_distance": "prediction sample -> GT mesh surface",
    }
    print(f"observed GT share {rec['frac_gt_obs']:.3f} | observed: accuracy {rec['obs_accuracy']:.4f} m, precision "
          f"{rec['obs_precision']:.3f}, recall {rec['obs_recall']:.3f} | unobserved: completeness {rec['unobs_completeness']:.4f} m, "
          f"recall {rec['unobs_recall']:.3f}, precision {rec['unobs_precision']:.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rec, indent=1))
        print(f"wrote {args.out}")


def _o3d_tensor(a: np.ndarray):
    import open3d as o3d

    return o3d.core.Tensor(np.asarray(a, np.float32))


if __name__ == "__main__":
    main()
