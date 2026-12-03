"""3D geometry metrics, following the GenRecon evaluation protocol (arXiv 2605.23888).

All metrics operate on point samples drawn uniformly (area-weighted) from the
predicted and ground-truth surfaces (paper: 200k points each):

- Chamfer distance (m): mean of the predicted-to-GT and GT-to-predicted
  nearest-neighbor distances (average of the two directional means).
- F-score@tau: precision = fraction of predicted samples within tau of the GT
  surface, recall = fraction of GT samples within tau of the predicted
  surface, F = harmonic mean. Paper uses tau = 0.10 m.
- Normal consistency: average absolute normal dot product over
  nearest-neighbor pairs, in both directions; pairs farther apart than
  `nc_max_dist` (paper: 0.2 m) contribute 0.

Distances are in mesh units — meshes must be in metres, in the GT frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree

DEFAULT_NUM_POINTS = 200_000
DEFAULT_TAU = 0.10
DEFAULT_NC_MAX_DIST = 0.20


@dataclass
class GeometryMetrics:
    chamfer: float
    accuracy: float  # mean pred->GT nearest-neighbor distance
    completeness: float  # mean GT->pred nearest-neighbor distance
    precision: float
    recall: float
    fscore: float
    normal_consistency: float | None
    nc_pred_to_gt: float | None
    nc_gt_to_pred: float | None
    num_pred_samples: int
    num_gt_samples: int

    def to_dict(self) -> dict:
        return asdict(self)


def sample_surface(
    mesh: trimesh.Trimesh,
    num_points: int = DEFAULT_NUM_POINTS,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Area-weighted uniform surface samples with per-sample face normals.

    Falls back to the raw vertices (normals=None) when the input has no faces
    (e.g. a point-cloud PLY); normal consistency is then reported as None.
    """
    if mesh.faces is None or len(mesh.faces) == 0:
        return np.asarray(mesh.vertices, dtype=np.float64), None
    points, face_idx = trimesh.sample.sample_surface(mesh, num_points, seed=seed)
    normals = mesh.face_normals[face_idx]
    return np.asarray(points, dtype=np.float64), np.asarray(normals, dtype=np.float64)


def _nn(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dists, idx = cKDTree(reference).query(query, k=1, workers=-1)
    return np.asarray(dists), np.asarray(idx)


def compute_geometry_metrics(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    pred_normals: np.ndarray | None = None,
    gt_normals: np.ndarray | None = None,
    tau: float = DEFAULT_TAU,
    nc_max_dist: float = DEFAULT_NC_MAX_DIST,
) -> GeometryMetrics:
    if len(pred_points) == 0 or len(gt_points) == 0:
        raise ValueError(
            f"Empty point set: pred={len(pred_points)}, gt={len(gt_points)}. "
            "Did culling remove the entire prediction?"
        )

    d_pg, idx_pg = _nn(pred_points, gt_points)
    d_gp, idx_gp = _nn(gt_points, pred_points)

    accuracy = float(d_pg.mean())
    completeness = float(d_gp.mean())
    chamfer = 0.5 * (accuracy + completeness)

    precision = float((d_pg <= tau).mean())
    recall = float((d_gp <= tau).mean())
    fscore = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    nc = nc_pg = nc_gp = None
    if pred_normals is not None and gt_normals is not None:
        cos_pg = np.abs(np.sum(pred_normals * gt_normals[idx_pg], axis=1))
        cos_pg[d_pg > nc_max_dist] = 0.0
        cos_gp = np.abs(np.sum(gt_normals * pred_normals[idx_gp], axis=1))
        cos_gp[d_gp > nc_max_dist] = 0.0
        nc_pg = float(cos_pg.mean())
        nc_gp = float(cos_gp.mean())
        nc = 0.5 * (nc_pg + nc_gp)

    return GeometryMetrics(
        chamfer=chamfer,
        accuracy=accuracy,
        completeness=completeness,
        precision=precision,
        recall=recall,
        fscore=fscore,
        normal_consistency=nc,
        nc_pred_to_gt=nc_pg,
        nc_gt_to_pred=nc_gp,
        num_pred_samples=len(pred_points),
        num_gt_samples=len(gt_points),
    )
