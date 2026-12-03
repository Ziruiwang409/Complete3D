"""Prediction culling, following the GenRecon evaluation protocol.

GenRecon's generative prior hallucinates plausible geometry in unobserved
regions, so predictions are culled before sampling (the GT is never culled).
Paper (arXiv 2605.23888):

  "this envelope is derived from the full-scanner fusion at 1.1 cm voxel
   resolution and dilated by 15 cm, yielding a permissive region around
   observed surfaces" ... "Predicted meshes are clipped to this envelope
   before sampling."
  "For 3D-FRONT, we instead use the ground-truth mesh axis-aligned bounding
   box inflated by 20%."

The envelope is the fusion's occupied 1.1 cm voxels dilated by 15 cm.
Ball-dilation of a voxel set equals a distance test against the voxel
centers, so the clip keeps a predicted vertex iff its nearest envelope point
is within `dilation`. Envelope points come from eval/build_envelope.py
(cached .npz); when no envelope is given, a dense GT-surface sampling
substitutes as an approximation.

Faces are kept when all (mode="all", default) or any (mode="any") of their
vertices pass; unreferenced vertices are dropped afterwards.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

DEFAULT_ENVELOPE_DILATION = 0.15
DEFAULT_BBOX_INFLATE = 0.20
DEFAULT_GT_FALLBACK_SAMPLES = 1_000_000


def envelope_from_gt_mesh(
    gt_mesh: trimesh.Trimesh,
    num_samples: int = DEFAULT_GT_FALLBACK_SAMPLES,
    seed: int = 0,
) -> np.ndarray:
    """Fallback envelope reference when no scanner fusion exists: GT surface samples."""
    reference = np.asarray(gt_mesh.vertices, dtype=np.float64)
    if gt_mesh.faces is not None and len(gt_mesh.faces) > 0 and num_samples > 0:
        samples, _ = trimesh.sample.sample_surface(gt_mesh, num_samples, seed=seed)
        reference = np.vstack([reference, np.asarray(samples, dtype=np.float64)])
    return reference


def _submesh_from_vertex_mask(
    mesh: trimesh.Trimesh, keep_vertex: np.ndarray, mode: str
) -> trimesh.Trimesh:
    if mode not in ("all", "any"):
        raise ValueError(f"cull mode must be 'all' or 'any', got {mode!r}")
    if mesh.faces is None or len(mesh.faces) == 0:
        return trimesh.Trimesh(vertices=np.asarray(mesh.vertices)[keep_vertex], process=False)
    face_flags = keep_vertex[mesh.faces]
    keep_face = face_flags.all(axis=1) if mode == "all" else face_flags.any(axis=1)
    out = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices).copy(),
        faces=np.asarray(mesh.faces)[keep_face],
        process=False,
    )
    out.remove_unreferenced_vertices()
    return out


def envelope_cull(
    pred_mesh: trimesh.Trimesh,
    envelope_points: np.ndarray,
    dilation: float = DEFAULT_ENVELOPE_DILATION,
    mode: str = "all",
) -> trimesh.Trimesh:
    """Clip prediction to within `dilation` of the envelope reference points."""
    dists, _ = cKDTree(envelope_points).query(
        np.asarray(pred_mesh.vertices, dtype=np.float64), k=1, workers=-1
    )
    return _submesh_from_vertex_mask(pred_mesh, dists <= dilation, mode)


def bbox_cull(
    pred_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh,
    inflate: float = DEFAULT_BBOX_INFLATE,
    mode: str = "all",
) -> trimesh.Trimesh:
    """Clip prediction to the GT axis-aligned bounding box inflated about its center."""
    lo, hi = np.asarray(gt_mesh.bounds, dtype=np.float64)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * (1.0 + inflate)
    verts = np.asarray(pred_mesh.vertices, dtype=np.float64)
    inside = np.all(np.abs(verts - center) <= half, axis=1)
    return _submesh_from_vertex_mask(pred_mesh, inside, mode)
