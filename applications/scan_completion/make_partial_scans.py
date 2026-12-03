"""Partial laser scans of ScanNet++ scenes for scan completion.

A partial scan is the first max(1, floor(p * N)) laser stations of a scene
(stations sorted by id, N = number of stations). This is the station set of
Seen2Scene's `fusion_p_{p}` split, so results are comparable with it.

Per scene, reads from <scannetpp_root>/<scene>/scans/:
    separate/<station>.ply   the point cloud of one laser station
    poses/<station>.txt      the station pose (4x4, comma separated)
    1mm/transform.txt        the alignment to the frame of mesh_aligned_0.05.ply

and writes <out_dir>/<scene>.npz in the point-cloud format the reconstruction
driver reads (--scan_source vggt --scan_cache <out_dir>):
    points   [M, 3] float32   points in the aligned (ground-truth) frame, metres
    origins  [M, 3] float32   for each point, the position of the station that
                              measured it; the evidence builder carves free
                              space along the ray origin -> point
    conf     [M]    float16   per-point confidence, all ones for a laser scan
    view_idx [M]    int32     station index of each point
plus stations, n_stations, p and the constants center_rms = conf_min = 0, and
a <scene>.json with point counts.

Points are thinned to one per 1.1 cm voxel (the first point in station order,
which keeps its own origin), so that the dense region around each station
does not dominate later random subsampling, then capped at --max_points.

With --write_mesh, the same stations are also fused into a triangle mesh
<out_dir>/<scene>.ply by TSDF fusion with space carving (needs the
`vdbfusion` package). merge_scan_prediction.py uses this mesh as the scan
surface that is kept verbatim.

Usage:
    python applications/scan_completion/make_partial_scans.py \
        --scannetpp_root <scannetpp>/data --out_dir <partial_scans> \
        --percent 0.5 --scenes e3b3b0d0c7 --write_mesh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def load_txt44(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",").reshape(4, 4)


def read_xyz(path: Path) -> np.ndarray:
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"]
    return np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], 1).astype(np.float64)


def station_set(scans_dir: Path, p: float):
    """(ids, poses [k, 4, 4] in the aligned frame, alignment transform, N) of the first max(1, floor(p * N)) stations."""
    trans = load_txt44(scans_dir / "1mm" / "transform.txt")
    ids = sorted(f.stem for f in (scans_dir / "poses").glob("*.txt"))
    if not ids:
        raise FileNotFoundError(f"no station poses under {scans_dir / 'poses'}")
    k = max(1, int(p * len(ids)))
    poses = np.stack([trans @ load_txt44(scans_dir / "poses" / f"{i}.txt") for i in ids[:k]])
    return ids[:k], poses, trans, len(ids)


def voxel_thin(points: np.ndarray, voxel: float) -> np.ndarray:
    """Indices of the first point in each voxel (input order)."""
    ijk = np.floor((points - points.min(0)) / voxel).astype(np.int64)
    key = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
    _, first = np.unique(key, return_index=True)
    return np.sort(first)


def fuse_mesh(station_points: list[np.ndarray], poses: np.ndarray, voxel: float, out_ply: Path) -> tuple[int, int]:
    """TSDF fusion of the station clouds (truncation 3 voxels, space carving), written as a triangle mesh without hole filling."""
    import trimesh
    import vdbfusion

    volume = vdbfusion.VDBVolume(voxel, voxel * 3, space_carving=True)
    for xyz, pose in zip(station_points, poses):
        volume.integrate(xyz, pose)
    vert, tri = volume.extract_triangle_mesh(fill_holes=False)
    tmp = out_ply.with_suffix(".tmp.ply")
    trimesh.Trimesh(vertices=vert, faces=tri, process=False).export(str(tmp))
    tmp.rename(out_ply)
    return len(vert), len(tri)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scannetpp_root", required=True, help="ScanNet++ data root containing <scene>/scans/{separate,poses,1mm}.")
    ap.add_argument("--out_dir", required=True, help="Output directory for <scene>.npz (+ .json, + .ply with --write_mesh).")
    ap.add_argument("--percent", type=float, default=0.5, help="Share p of the laser stations to keep (default 0.5).")
    ap.add_argument("--scenes", nargs="*", default=None, help="Scene ids.")
    ap.add_argument("--scene_list", default=None, help="Text file with one scene id per line.")
    ap.add_argument("--voxel", type=float, default=0.011, help="Thinning / fusion voxel size in metres (default 0.011).")
    ap.add_argument("--max_points", type=int, default=1_000_000, help="Cap on the saved points (default 1,000,000).")
    ap.add_argument("--write_mesh", action="store_true", help="Also write the fused scan mesh <scene>.ply (needs vdbfusion).")
    ap.add_argument("--seed", type=int, default=42, help="Seed of the random cap.")
    ap.add_argument("--force", action="store_true", help="Recompute scenes whose outputs exist.")
    args = ap.parse_args()

    if args.scenes:
        scenes = args.scenes
    elif args.scene_list:
        scenes = [s.split("#", 1)[0].strip() for s in open(args.scene_list)]
        scenes = [s for s in scenes if s]
    else:
        ap.error("provide --scenes or --scene_list")
    scenes = sorted(scenes)
    root, out_dir, p = Path(args.scannetpp_root), Path(args.out_dir), args.percent
    print(f"p {p} | voxel {args.voxel} | cap {args.max_points:,} | {len(scenes)} scenes", flush=True)

    n_ok = n_fail = 0
    for k_s, scene in enumerate(scenes, 1):
        out, out_json, out_ply = out_dir / f"{scene}.npz", out_dir / f"{scene}.json", out_dir / f"{scene}.ply"
        done = out.exists() and out_json.exists() and (out_ply.exists() or not args.write_mesh)
        if done and not args.force:
            print(f"[{k_s}/{len(scenes)}] {scene}: skip")
            continue
        t0 = time.time()
        try:
            scans_dir = root / scene / "scans"
            ids, poses, trans, n_st = station_set(scans_dir, p)
            station_points, vid, org = [], [], []
            for j, sid in enumerate(ids):
                xyz = read_xyz(scans_dir / "separate" / f"{sid}.ply")
                xyz = xyz @ trans[:3, :3].T + trans[:3, 3]
                station_points.append(xyz)
                vid.append(np.full(len(xyz), j, np.int32))
                org.append(poses[j, :3, 3])
            out_dir.mkdir(parents=True, exist_ok=True)
            mesh_info = None
            if args.write_mesh:
                n_v, n_f = fuse_mesh(station_points, poses, args.voxel, out_ply)
                mesh_info = {"vertices": int(n_v), "faces": int(n_f)}
            pts, vid = np.concatenate(station_points), np.concatenate(vid)
            del station_points
            n_raw = len(pts)
            keep = voxel_thin(pts, args.voxel)
            pts, vid = pts[keep], vid[keep]
            n_thin = len(pts)
            if n_thin > args.max_points:
                sel = np.sort(np.random.default_rng(args.seed).choice(n_thin, args.max_points, replace=False))
                pts, vid = pts[sel], vid[sel]
            origins = np.stack(org)[vid]
            tmp = out_dir / f"{scene}.tmp.npz"
            np.savez_compressed(
                tmp, points=pts.astype(np.float32), origins=origins.astype(np.float32), conf=np.ones(len(pts), np.float16),
                view_idx=vid, center_rms=np.float32(0.0), conf_min=np.float32(0.0), stations=np.array(ids),
                n_stations=np.int32(n_st), p=np.float32(p),
            )
            tmp.rename(out)
            rec = {
                "scene": scene, "p": p, "n_stations": n_st, "stations_used": ids, "n_raw": int(n_raw), "n_thinned": int(n_thin),
                "n_saved": int(len(pts)), "voxel": args.voxel, "per_station": np.bincount(vid, minlength=len(ids)).tolist(),
                "mesh": mesh_info, "seconds": round(time.time() - t0, 1),
            }
            out_json.write_text(json.dumps(rec, indent=1))
            print(f"[{k_s}/{len(scenes)}] {scene}: {len(ids)}/{n_st} stations, {n_raw:,} -> {n_thin:,} -> {len(pts):,} points"
                  + (f", mesh {mesh_info['faces']:,} faces" if mesh_info else "") + f", {rec['seconds']} s", flush=True)
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print(f"[{k_s}/{len(scenes)}] {scene}: FAILED {e!r}\n{traceback.format_exc()}", flush=True)
    print(f"done: {n_ok} written, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
