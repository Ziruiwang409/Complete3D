"""Estimate a point cloud from the input images of a scene with VGGT-Omega.

This produces the "estimated points" input of the reconstruction drivers: no depth sensor is
needed, only the posed images the run conditions on.

For each scene the tool re-derives the input views exactly as the drivers pick them (same chunk
layout, same ``--num_views`` and ``--seed``), runs VGGT-Omega on those images, unprojects its
per-view depth in its own frame, and aligns that frame to the scene frame with a similarity
transform fitted on the predicted vs the known camera centres (Umeyama, with scale). Each
point's origin is the known camera centre of the view that produced it, so the reconstruction
can carve free space along the viewing rays.

Output, read by ``--use_scan --scan_source vggt --scan_cache <out>``:
    <out>/<scene>.npz   points [N, 3], origins [N, 3], conf [N] (float32, scene frame), view_idx,
                        sim_scale / sim_R / sim_t (the alignment), center_rms, conf_min, files
    <out>/<scene>.json  a small summary

Requirements: VGGT-Omega (https://github.com/facebookresearch/vggt-omega) importable as
``vggt_omega``, or its checkout passed with ``--vggt_repo``; its checkpoint passed with ``--ckpt``.

Run from the repository root, with the same --dataset / --num_views / --seed / chunk settings
as the reconstruction it feeds:
    python tools/precompute_vggt_points.py --dataset scannetpp --path_template "<scannetpp>/data/{scene}" \
        --scene_list scenes.txt --num_views 32 --ckpt <vggt_omega.pt> --out points_32views

Datasets:
    scannetpp  ScanNet++ DSLR; views = the drivers' evenly spaced pick over the DSLR frames
    custom     <scene>/transforms.json; all its frames are the input views (the cloud is needed
               before a chunk layout exists, so transforms.json must list exactly the input views)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def select_views(args, scene_path: Path, scratch: Path):
    """``(image files, known c2w [N, 4, 4] with Blender camera axes)`` of the views a run with the
    same settings conditions on."""
    from inference.get_images import SageImageSelecter, ScannetImageSelecter

    if args.dataset == "scannetpp":
        from inference.get_chunks import ScannetChunker

        # the drivers chunk a ScanNet++ scene over its COLMAP points and pick the views from that layout
        sfm = scene_path / "dslr" / "colmap" / "points3D.txt"
        if not sfm.exists():
            raise FileNotFoundError(f"{scene_path.name}: {sfm} not found; the ScanNet++ view selection needs the COLMAP points")
        scratch.mkdir(parents=True, exist_ok=True)
        chunker = ScannetChunker(min_overlap_factor=args.min_overlap_factor, chunk_size_factor=args.chunk_size_factor)
        _, m_o2c, _, _ = chunker.get_chunks(scene_path, scratch)
        selecter = ScannetImageSelecter()
        cams = selecter._get_cameras(scene_path / "dslr" / "nerfstudio" / "transforms_undistorted.json")
        picks = selecter._sample_scene_cameras(cams, args.num_views, random.Random(args.seed), m_original_to_chunk=m_o2c)
    else:
        picks = SageImageSelecter()._get_cameras(scene_path / "transforms.json")
        if len(picks) > args.num_views:
            raise ValueError(
                f"{scene_path.name}: transforms.json lists {len(picks)} views, more than --num_views {args.num_views}; "
                "it must list exactly the input views"
            )
    files = [str(c["img_path"]) for c in picks]
    c2w = np.stack([np.asarray(c["c2w_blender"], dtype=np.float64) for c in picks])
    return files, c2w


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity (s, R, t) minimizing ||s R src + t - dst||, src/dst [N, 3]."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (xs**2).sum() * len(src))
    t = mu_d - s * R @ mu_s
    return s, R, t


def run_vggt(model, files: list[str], resolution: int):
    """One VGGT-Omega pass over ``files`` -> (ext [S, 3, 4] cam-from-world OpenCV, intr [S, 3, 3],
    depth [S, H, W], conf [S, H, W]). Pass RGB files: RGBA images are composited onto white."""
    import torch
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    images = load_and_preprocess_images(files, image_resolution=resolution).to("cuda")
    with torch.inference_mode():
        pred = model(images)
    H, W = pred["images"].shape[-2:]
    ext, intr = encoding_to_camera(pred["pose_enc"], (H, W))  # cam-from-world OpenCV [1, S, 3, 4], [1, S, 3, 3]
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()  # [S, H, W]
    if pred["depth_conf"].ndim == 5:
        conf = pred["depth_conf"][0, ..., 0].float().cpu().numpy()
    else:
        conf = pred["depth_conf"][0].float().cpu().numpy()
    return ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy(), depth, conf


def unproject(depth: np.ndarray, conf: np.ndarray, ext: np.ndarray, intr: np.ndarray, conf_min: float):
    """Per-view depth -> points in VGGT's own frame, their confidence, view index and the camera centres."""
    S, H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    uv1 = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float64)
    pts, cf, vid, centers = [], [], [], []
    for i in range(S):
        R, t = ext[i, :3, :3].astype(np.float64), ext[i, :3, 3].astype(np.float64)
        centers.append(-R.T @ t)
        z = depth[i].reshape(-1)
        keep = (z > 1e-6) & np.isfinite(z) & (conf[i].reshape(-1) >= conf_min)
        cam = (uv1[keep] @ np.linalg.inv(intr[i]).T) * z[keep, None]
        pts.append((cam - t) @ R)  # R^T (cam - t)
        cf.append(conf[i].reshape(-1)[keep])
        vid.append(np.full(keep.sum(), i, np.int32))
    return np.concatenate(pts), np.concatenate(cf), np.concatenate(vid), np.stack(centers)


def cap_per_view(view_idx: np.ndarray, cap: int, seed: int = 42) -> np.ndarray:
    """Indices to keep under a total cap with per-view proportional quotas (each view keeps a
    share proportional to its own point count, at least 1 point for a non-empty view), so a
    subsample never starves a view."""
    n = len(view_idx)
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    views, counts = np.unique(view_idx, return_counts=True)
    quotas = np.maximum(1, np.floor(counts * cap / n)).astype(np.int64)
    # distribute the rounding remainder to the largest views, never exceeding a view's count
    for _ in range(int(cap - quotas.sum())):
        room = counts - quotas
        if room.max() <= 0:
            break
        quotas[np.argmax(room)] += 1
    keep = []
    for v, q in zip(views, quotas):
        idx = np.flatnonzero(view_idx == v)
        keep.append(rng.choice(idx, size=min(int(q), len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="VGGT-Omega checkpoint (.pt state dict).")
    ap.add_argument("--vggt_repo", default=None, help="Path to a VGGT-Omega checkout, if `vggt_omega` is not installed.")
    ap.add_argument("--dataset", choices=["scannetpp", "custom"], default="scannetpp")
    ap.add_argument("--path_template", required=True, help="Per-scene folder with a {scene} placeholder.")
    ap.add_argument("--scenes", nargs="*", default=None, help="Explicit scene ids.")
    ap.add_argument("--scene_list", default=None, help="Text file of scene ids (one per line).")
    ap.add_argument("--out", required=True, help="Output directory; one <scene>.npz per scene.")
    ap.add_argument("--num_views", type=int, default=32, help="Input views per scene (= the run's --num_imgs_per_scene).")
    ap.add_argument("--seed", type=int, default=42, help="The run's --seed.")
    ap.add_argument("--min_overlap_factor", type=int, default=4, help="The run's --min_overlap_factor (scannetpp).")
    ap.add_argument("--chunk_size_factor", type=float, default=1.11, help="The run's --chunk_size_factor (scannetpp).")
    ap.add_argument("--resolution", type=int, default=512, help="VGGT-Omega input resolution.")
    ap.add_argument("--conf_min", type=float, default=1.5, help="Keep pixels with depth confidence >= this (1.0 keeps all).")
    ap.add_argument("--max_save", type=int, default=1_000_000, help="Point cap per scene (per-view proportional quotas).")
    ap.add_argument("--scratch", default=None, help="Directory for the chunk-layout by-products (default: <out>/_layout).")
    ap.add_argument("--force", action="store_true", help="Recompute scenes whose .npz already exists.")
    args = ap.parse_args()

    if args.vggt_repo:
        sys.path.insert(0, args.vggt_repo)
    if "{scene}" not in args.path_template:
        ap.error("--path_template must contain a {scene} placeholder.")
    if args.scenes:
        scenes = args.scenes
    elif args.scene_list:
        scenes = [s.split("#", 1)[0].strip() for s in Path(args.scene_list).read_text().splitlines()]
        scenes = [s for s in scenes if s]
    else:
        ap.error("Provide --scenes or --scene_list.")

    import torch
    from vggt_omega.models import VGGTOmega

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(args.scratch) if args.scratch else out_dir / "_layout"

    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))

    n_ok = n_fail = 0
    for i, scene in enumerate(scenes, 1):
        out = out_dir / f"{scene}.npz"
        if out.exists() and not args.force:
            print(f"[{i}/{len(scenes)}] {scene}: skip")
            continue
        print(f"[{i}/{len(scenes)}] {scene}", flush=True)
        try:
            files, c2w_known = select_views(args, Path(args.path_template.format(scene=scene)), scratch / scene)
            ext, intr, depth, conf = run_vggt(model, files, args.resolution)
            pts_v, cf, vid, centers_v = unproject(depth, conf, ext, intr, args.conf_min)
            s, R, t = umeyama(centers_v, c2w_known[:, :3, 3])
            centers_al = (s * (R @ centers_v.T)).T + t
            rms = float(np.sqrt(((centers_al - c2w_known[:, :3, 3]) ** 2).sum(1).mean()))
            pts = (s * (R @ pts_v.T)).T + t
            origins = c2w_known[vid, :3, 3]
            if len(pts) > args.max_save:
                idx = cap_per_view(vid, args.max_save, seed=42)
                pts, cf, vid, origins = pts[idx], cf[idx], vid[idx], origins[idx]
            per_view = np.bincount(vid, minlength=len(files))
            np.savez_compressed(
                out,
                points=pts.astype(np.float32),
                origins=origins.astype(np.float32),
                conf=cf.astype(np.float32),
                view_idx=vid,
                sim_scale=s,
                sim_R=R,
                sim_t=t,
                center_rms=rms,
                conf_min=args.conf_min,
                files=np.array(files),
            )
            print(
                f"    {len(pts)} pts (conf>={args.conf_min}, of {depth.size} px; per-view min {per_view.min()} / "
                f"max {per_view.max()}, {int((per_view == 0).sum())} empty) | scale {s:.3f} | "
                f"camera-centre RMS after alignment {rms * 100:.1f} cm",
                flush=True,
            )
            with open(out_dir / f"{scene}.json", "w") as f:
                json.dump(
                    {
                        "scene": scene,
                        "dataset": args.dataset,
                        "num_views": len(files),
                        "n_points": int(len(pts)),
                        "sim_scale": s,
                        "center_rms_m": rms,
                        "conf_min": args.conf_min,
                        "cap": args.max_save,
                        "per_view_counts": per_view.tolist(),
                    },
                    f,
                    indent=2,
                )
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"    FAILED: {e}", flush=True)
            n_fail += 1
        torch.cuda.empty_cache()
    print(f"point estimation done: {n_ok} ok, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
