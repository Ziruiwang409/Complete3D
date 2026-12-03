"""Build the culling envelope of a scene from its full scanner fusion.

The envelope is the set of occupied voxel centers of the scanner fusion at a
1.1 cm grid. eval_scene.py and eval_split.py keep a predicted vertex only if
it lies within 15 cm of an envelope point, so geometry generated far outside
the scanned region does not enter the metrics.

For ScanNet++ the fusion is the laser-scan point cloud or mesh of the scene in
the same frame as the ground-truth mesh, e.g. scans/mesh_aligned_0.05.ply or a
denser fusion of the scanner stations.

Usage:
    python eval/build_envelope.py --fusion_ply <scene fusion>.ply --out <envelopes>/<scene>.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusion_utils


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fusion_ply", required=True, help="Scanner fusion (point cloud or mesh PLY) in the GT frame, metres.")
    parser.add_argument("--out", required=True, help="Output envelope .npz.")
    parser.add_argument("--voxel", type=float, default=0.011, help="Envelope voxel size in metres (default 0.011).")
    args = parser.parse_args()

    points = fusion_utils.build_envelope(args.fusion_ply, args.voxel)
    fusion_utils.save_envelope(args.out, points, args.voxel, source=str(args.fusion_ply))
    print(f"wrote {args.out} ({len(points):,} voxels at {args.voxel} m)")


if __name__ == "__main__":
    main()
