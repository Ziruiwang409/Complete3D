"""Evaluate one predicted scene mesh against ground truth (GenRecon protocol).

Pair evaluation with explicit paths. The prediction is culled (scanner
envelope, GT bounding box, or not at all), both surfaces are sampled, and
Chamfer distance, F-score and normal consistency are reported.

Usage (ScanNet++, envelope culling; build the envelope once with
eval/build_envelope.py):
    python eval/eval_scene.py \
        --pred <out_dir>/mesh.ply \
        --gt   <scannetpp>/data/<scene>/scans/mesh_aligned_0.05.ply \
        --envelope_npz <envelopes>/<scene>.npz \
        --out metrics.json

Usage (synthetic scenes, bounding-box culling):
    python eval/eval_scene.py --pred mesh.ply --gt gt_mesh.ply --culling bbox
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))

import culling
import metrics3d


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Not a triangle mesh: {path} ({type(mesh).__name__})")
    return mesh


def evaluate_pair(
    pred_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh,
    culling_mode: str = "envelope",
    envelope_points: np.ndarray | None = None,
    num_points: int = metrics3d.DEFAULT_NUM_POINTS,
    tau: float = metrics3d.DEFAULT_TAU,
    nc_max_dist: float = metrics3d.DEFAULT_NC_MAX_DIST,
    dilation: float = culling.DEFAULT_ENVELOPE_DILATION,
    bbox_inflate: float = culling.DEFAULT_BBOX_INFLATE,
    cull_face_mode: str = "all",
    seed: int = 0,
    save_culled: str | Path | None = None,
) -> dict:
    """Cull prediction, sample both meshes, compute the 3D metrics."""
    pred_raw_faces = 0 if pred_mesh.faces is None else len(pred_mesh.faces)

    if culling_mode == "envelope":
        if envelope_points is None:
            envelope_points = culling.envelope_from_gt_mesh(gt_mesh, seed=seed)
            envelope_source = "gt_mesh_fallback"
        else:
            envelope_source = "scanner_fusion"
        pred_culled = culling.envelope_cull(pred_mesh, envelope_points, dilation, cull_face_mode)
    elif culling_mode == "bbox":
        envelope_source = None
        pred_culled = culling.bbox_cull(pred_mesh, gt_mesh, bbox_inflate, cull_face_mode)
    elif culling_mode == "none":
        envelope_source = None
        pred_culled = pred_mesh
    else:
        raise ValueError(f"Unknown culling mode {culling_mode!r}")

    if save_culled is not None:
        pred_culled.export(str(save_culled))

    pred_pts, pred_nrm = metrics3d.sample_surface(pred_culled, num_points, seed=seed)
    gt_pts, gt_nrm = metrics3d.sample_surface(gt_mesh, num_points, seed=seed)
    metrics = metrics3d.compute_geometry_metrics(
        pred_pts, gt_pts, pred_nrm, gt_nrm, tau=tau, nc_max_dist=nc_max_dist
    )

    culled_faces = 0 if pred_culled.faces is None else len(pred_culled.faces)
    return {
        "metrics": metrics.to_dict(),
        "culling": {
            "mode": culling_mode,
            "envelope_source": envelope_source,
            "pred_faces_before": pred_raw_faces,
            "pred_faces_after": culled_faces,
            "kept_fraction": culled_faces / pred_raw_faces if pred_raw_faces else None,
        },
        "params": {
            "num_points": num_points,
            "tau": tau,
            "nc_max_dist": nc_max_dist,
            "dilation": dilation,
            "bbox_inflate": bbox_inflate,
            "cull_face_mode": cull_face_mode,
            "seed": seed,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, help="Predicted mesh (world/GT frame, metres).")
    parser.add_argument("--gt", required=True, help="Ground-truth mesh.")
    parser.add_argument("--out", default=None, help="Write metrics JSON here.")
    parser.add_argument("--culling", choices=["envelope", "bbox", "none"], default="envelope")
    parser.add_argument("--envelope_npz", default=None, help="Cached envelope voxel centers (.npz).")
    parser.add_argument("--num_points", type=int, default=metrics3d.DEFAULT_NUM_POINTS)
    parser.add_argument("--tau", type=float, default=metrics3d.DEFAULT_TAU)
    parser.add_argument("--nc_max_dist", type=float, default=metrics3d.DEFAULT_NC_MAX_DIST)
    parser.add_argument("--dilation", type=float, default=culling.DEFAULT_ENVELOPE_DILATION)
    parser.add_argument("--bbox_inflate", type=float, default=culling.DEFAULT_BBOX_INFLATE)
    parser.add_argument("--cull_face_mode", choices=["all", "any"], default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_culled", default=None, help="Optionally export the culled prediction .ply.")
    args = parser.parse_args()

    envelope_points = None
    if args.envelope_npz is not None:
        import fusion_utils

        envelope_points = fusion_utils.load_envelope(args.envelope_npz)
    elif args.culling == "envelope":
        print("[warn] no --envelope_npz given; falling back to GT-surface envelope (approximation)")

    result = evaluate_pair(
        load_mesh(args.pred),
        load_mesh(args.gt),
        culling_mode=args.culling,
        envelope_points=envelope_points,
        num_points=args.num_points,
        tau=args.tau,
        nc_max_dist=args.nc_max_dist,
        dilation=args.dilation,
        bbox_inflate=args.bbox_inflate,
        cull_face_mode=args.cull_face_mode,
        seed=args.seed,
        save_culled=args.save_culled,
    )
    result["inputs"] = {"pred": str(args.pred), "gt": str(args.gt), "envelope_npz": args.envelope_npz}

    m = result["metrics"]
    nc = f"{m['normal_consistency']:.4f}" if m["normal_consistency"] is not None else "n/a"
    print(
        f"chamfer {m['chamfer']:.4f} m | F@{args.tau*100:.0f}cm {m['fscore']:.4f} "
        f"(P {m['precision']:.4f} / R {m['recall']:.4f}) | NC {nc} | "
        f"kept {result['culling']['kept_fraction']}"
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
