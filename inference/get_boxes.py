"""Layout boxes: oriented object boxes of a scene, used as optional layout evidence.

Box file (``<scene>.json``, read by ``--layout_boxes``): ``{"boxes": [box, ...]}`` in the
ORIGINAL scene frame (the frame of the camera poses; z up, metres). Each box has

    centroid          [3]     box centre
    axes_lengths      [3]     full extents along the box's own axes
    normalized_axes   [3, 3]  the box axes as ROWS (unit vectors in the scene frame)

and may carry ``label``, ``label_raw`` and ``object_id`` for bookkeeping. Only the geometry is
used: the boxes' faces are rasterized on the chunk grid.

``chunk_layout_boxes`` moves the boxes into each chunk's frame. Run as a script, this file
writes box files for ScanNet++ scenes from their instance annotation:

    python -m inference.get_boxes --data_root <scannetpp>/data --scene_list scenes.txt --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

_TRAILING_ID = re.compile(r"[\s_-]*\d+$")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
STRUCTURAL = re.compile(r"\b(walls?|floors?|ceilings?|doors?|doorframes?)\b")
MARKERS = re.compile(r"^(remove|delete|ignore|unknown|unlabeled|unlabelled)$")  # bookkeeping labels, not objects
MIN_FOOTPRINT_M2, MIN_EXTENT_M = 0.05, 0.01


def normalize_label(raw: str) -> str:
    """Lower-case, strip punctuation and trailing instance numbers: "Chair_12" -> "chair"."""
    s = _NON_ALNUM.sub(" ", str(raw).strip().lower()).strip()
    prev = None
    while prev != s:
        prev = s
        s = _TRAILING_ID.sub("", s).strip()
    return s or "object"


def chunk_layout_boxes(boxes: list[dict], m_o2c_0, rel_t_kept, margin: float = 0.0) -> list[list[dict]]:
    """Scene-frame boxes -> one list per kept chunk, in that chunk's frame.

    Same path as the points: the chunk-0 frame is x_c0 = A x + b with (A, b) from ``m_o2c_0``
    (the original-to-chunk transform of chunk 0), then chunk i = x_c0 - rel_t_kept[i].
    Output boxes use ``center``, ``size`` (full extents) and ``rotation_matrix`` whose COLUMNS are
    the box axes in the chunk frame (local = R^T (x - center)); ``normalized_axes`` stores the
    axes as rows, hence the transpose. A box enters chunk i when its chunk-frame AABB meets the
    chunk cube [-0.5, 0.5]^3 (+ margin).
    """
    M = np.asarray(m_o2c_0, np.float64)
    A, b = M[:3, :3], M[:3, 3]
    rels = [np.asarray(r, np.float64).reshape(3) for r in rel_t_kept]
    out = [[] for _ in rels]
    for row, bx in enumerate(boxes):
        axes = np.asarray(bx["normalized_axes"], np.float64).reshape(3, 3).T  # columns = axes (scene frame)
        edges = A @ (axes * np.asarray(bx["axes_lengths"], np.float64)[None, :])  # scaled axis vectors, chunk-0 frame
        size = np.linalg.norm(edges, axis=0)
        rot = edges / size[None, :]
        c0 = A @ np.asarray(bx["centroid"], np.float64) + b
        half = np.abs(rot) @ (size / 2.0)
        for i, rel in enumerate(rels):
            c = c0 - rel
            if np.all(np.abs(c) - half <= 0.5 + margin):
                label = bx.get("label", "object")
                out[i].append(
                    {
                        "type": bx.get("label_raw", label),
                        "center": c.tolist(),
                        "size": size.tolist(),
                        "rotation_matrix": rot.tolist(),
                        "label": label,
                        "object_id": bx.get("object_id", row),
                        "emb_row": row,
                    }
                )
    return out


def load_layout_boxes(path: str | Path, scene: str) -> list[dict]:
    """Boxes of one scene from ``path``: a ``.json`` file, or a directory holding ``<scene>.json``."""
    path = Path(path)
    if path.is_dir():
        path = path / f"{scene}.json"
    with path.open() as f:
        return json.load(f)["boxes"]


def scannetpp_scene_boxes(scene_dir: str | Path) -> dict:
    """Object boxes of a ScanNet++ scene from ``scans/segments_anno.json``, in the frame of
    ``scans/mesh_aligned_0.05.ply``.

    Walls, floors, ceilings and doors are dropped, as are boxes with a footprint below 0.05 m^2
    (axis-aligned XY footprint) and slabs thinner than 1 cm.
    """
    scene_dir = Path(scene_dir)
    anno = json.load((scene_dir / "scans" / "segments_anno.json").open())
    boxes, dropped = [], Counter()
    for g in anno["segGroups"]:
        raw = g.get("label", "")
        label = normalize_label(raw)
        obb = g.get("obb")
        if not obb:
            dropped["no_obb"] += 1
            continue
        if STRUCTURAL.search(label):
            dropped["structural"] += 1
            continue
        if MARKERS.match(label):
            dropped["marker"] += 1
            continue
        ext = np.asarray(obb["axesLengths"], np.float64)
        if ext.min() <= MIN_EXTENT_M:
            dropped["degenerate"] += 1
            continue
        mn, mx = np.asarray(obb["min"], np.float64), np.asarray(obb["max"], np.float64)
        footprint = float((mx[0] - mn[0]) * (mx[1] - mn[1]))
        if footprint < MIN_FOOTPRINT_M2:
            dropped["small"] += 1
            continue
        axes = np.asarray(obb["normalizedAxes"], np.float64).reshape(3, 3)
        boxes.append(
            {
                "object_id": int(g.get("objectId", g.get("id", -1))),
                "label": label,
                "label_raw": raw,
                "centroid": [float(x) for x in obb["centroid"]],
                "axes_lengths": ext.tolist(),
                "normalized_axes": axes.tolist(),
                "aabb_min": mn.tolist(),
                "aabb_max": mx.tolist(),
                "footprint_m2": footprint,
            }
        )
    return {
        "scene": scene_dir.name,
        "frame": "scan (scans/mesh_aligned_0.05.ply), z up, metres",
        "n_instances": len(anno["segGroups"]),
        "n_boxes": len(boxes),
        "dropped": dict(dropped),
        "boxes": boxes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="ScanNet++ data directory holding one folder per scene.")
    ap.add_argument("--scene_list", default=None, help="Text file of scene ids (one per line).")
    ap.add_argument("--scenes", nargs="*", default=None, help="Explicit scene ids.")
    ap.add_argument("--out", required=True, help="Output directory; one <scene>.json per scene.")
    args = ap.parse_args()
    if args.scenes:
        scenes = args.scenes
    elif args.scene_list:
        scenes = [s.split("#", 1)[0].strip() for s in Path(args.scene_list).read_text().splitlines()]
        scenes = [s for s in scenes if s]
    else:
        ap.error("Provide --scenes or --scene_list.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(scenes, 1):
        d = scannetpp_scene_boxes(Path(args.data_root) / s)
        with (out / f"{s}.json").open("w") as f:
            json.dump(d, f, indent=1)
        print(f"[{k}/{len(scenes)}] {s}: {d['n_boxes']} boxes of {d['n_instances']} instances (dropped {d['dropped']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
