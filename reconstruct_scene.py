"""Reconstruct and complete one scene.

Inputs:
    - posed images of the scene (``--mode`` selects the capture format, ``--path`` the scene folder)
    - optionally a point cloud of the scene (``--use_scan``): points estimated from the images
      (``tools/precompute_vggt_points.py``), a depth-sensor or laser scan, or any other partial
      cloud in the frame of the camera poses
    - optionally layout boxes (``--layout_boxes``)
    - the three stage checkpoints (sparse structure, shape, texture): ``--pretrained wwwwzr409/complete3d``
      (or a local copy of that folder), or one flag per stage

Steps:
    - chunk layout: inference/get_chunks.py
    - image selection per chunk: inference/get_images.py
    - point / layout evidence per chunk: inference/get_scan.py
    - generation: complete3d/pipelines/full_scene_images_to_3d.py
    - output: <output_path>/mesh.ply (PBR vertex attributes, original scene frame), the per-chunk
      coords and the inputs of chunked_to_glb.py

Scene formats (``--mode``):
    Scannet_colmap   ScanNet++ scene folder, DSLR images, chunk layout from the COLMAP points
    Scannet_gt       ScanNet++ scene folder, DSLR images, chunk layout from the scan mesh
    Scannet_iphone   ScanNet++ scene folder, iPhone images
    Iphone           smartphone video with a COLMAP model in <path>/<colmap_subdir>/
    Custom           <path>/transforms.json plus a point cloud given with --scan_points.
                     transforms.json is Blender / NeRF style: ``frames`` with ``file_path`` and
                     ``transform_matrix`` (camera-to-world, Blender camera axes), in a z-up metric
                     world frame, and the intrinsics as pixel ``fl_x`` / ``fl_y`` / ``cx`` / ``cy``
                     or as ``camera_angle_x`` (top level or per frame). Images of any size. The
                     point cloud must be in the same frame; see inference/get_scan.py for its
                     format, and data/README.md for a walk-through.

Chunk layout (``--chunk_source``, default ``auto``): tiled over the scene format's own SfM points or
mesh when the scene has them (the COLMAP points for Scannet_colmap / Scannet_iphone / Iphone, the
scan mesh for Scannet_gt), otherwise over the input point cloud (always for Custom). Points
estimated from a few images can be off by ~10 cm in height, and the models expect the bottom of a
chunk on the floor, so SfM points are preferred when they exist. ``--chunk_source points`` forces
the input cloud, ``--chunk_source scene`` the scene's own source.

Examples:
    # images + estimated points
    python reconstruct_scene.py --mode Scannet_colmap --path <scannetpp>/data/<scene> --output_path out/<scene> \
        --pretrained wwwwzr409/complete3d \
        --use_scan --scan_source vggt --scan_points <points_dir>/<scene>.npz --num_imgs_per_scene 32

    # geometry from a partial scan alone (the images only colour the result)
    python reconstruct_scene.py --mode Custom --path <scene_dir> --output_path out/<scene> \
        --pretrained wwwwzr409/complete3d \
        --use_scan --scan_source file --scan_points <scan.ply> --scan_only --shape_images_off
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from inference import runner
from inference.transform_to_original import (
    save_coords_to_original,
    save_mesh_to_original,
)


def _next_halving_friendly(n: int) -> int:
    """Smallest m >= n such that halving m down to <= 32 never lands on an odd > 32.

    Required by ``cumesh.remeshing.remesh_narrow_band_dc``, which asserts
    ``base_resolution % 2 == 0`` while the resolution is > 32.
    """

    def ok(x: int) -> bool:
        while x > 32:
            if x % 2 != 0:
                return False
            x //= 2
        return True

    while not ok(n):
        n += 1
    return n


def _seed_everything(seed: int) -> None:
    """Seed all global RNGs so the run is reproducible from --seed alone."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _save_plys(
    out_path: Path,
    scene_mesh,
    coords_list,
    coords_resolution: int,
    chunk_indices,
    *,
    mesh_transform: torch.Tensor,
    coords_transform,
    label: str,
) -> None:
    """Save the merged mesh + per-chunk coords as .ply under ``out_path``.

    ``mesh_transform`` lifts the mesh; ``coords_transform(chunk_idx)`` returns
    the per-chunk transform for its coords (identity for the chunk-local save,
    ``m_c2o[chunk_idx]`` for the world save).
    """
    save_mesh_to_original(out_path / "mesh.ply", scene_mesh, mesh_transform)
    print(label)
    for coords, chunk_idx in zip(coords_list, chunk_indices):
        save_coords_to_original(
            out_path / f"coords_{chunk_idx:03d}.ply", coords, coords_resolution, coords_transform(chunk_idx)
        )


def _save_to_glb_inputs(
    out_path: Path,
    scene_mesh,
    *,
    vertices: torch.Tensor,
    voxel_size: float,
    origin,
    label: str,
) -> None:
    """Build the chunked-GLB conversion inputs and save them to ``to_glb_inputs.pt``.

    The grid is padded up to satisfy the remesh halving constraint (see
    ``_next_halving_friendly``). ``vertices``/``voxel_size``/``origin`` must
    already be in the target frame (chunk-local or world); ``label`` is a prefix
    for the log line (e.g. ``"chunk-local "`` or ``""``).
    """
    gx, gy, gz = (int(v) for v in scene_mesh.voxel_shape[2:])
    gx_p, gy_p, gz_p = (_next_halving_friendly(v) for v in (gx, gy, gz))
    if (gx_p, gy_p, gz_p) != (gx, gy, gz):
        print(f"[chunked] padding grid ({gx}, {gy}, {gz}) → ({gx_p}, {gy_p}, {gz_p}) for remesh halving constraint")
    aabb = [
        list(origin),
        [origin[i] + (gx_p, gy_p, gz_p)[i] * voxel_size for i in range(3)],
    ]
    to_glb_inputs = {
        "vertices": vertices.detach().cpu(),
        "faces": scene_mesh.faces.detach().cpu(),
        "attr_volume": scene_mesh.attrs.detach().cpu(),
        "coords": scene_mesh.coords.detach().cpu(),
        "attr_layout": scene_mesh.layout,
        "aabb": aabb,
        "voxel_size": voxel_size,
    }
    torch.save(to_glb_inputs, out_path / "to_glb_inputs.pt")
    print(f"[chunked] saved {label}to_glb_inputs to {out_path / 'to_glb_inputs.pt'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=list(runner.SCENE_MODES))
    parser.add_argument("--path", required=True, help="Scene folder.")
    parser.add_argument("--output_path", required=True)
    runner.add_model_args(parser)
    runner.add_chunker_args(parser)
    runner.add_evidence_args(parser)
    parser.add_argument(
        "--scan_points",
        default=None,
        help="--scan_source file / vggt: the scene's point cloud file (.npz or .ply). Alternative to --scan_cache.",
    )
    parser.add_argument(
        "--scan_mesh",
        default=None,
        help="--scan_source raycast: scene mesh to cast depth from (default: the dataset's own mesh).",
    )
    parser.add_argument(
        "--colmap_subdir",
        default="colmap",
        help="Subdirectory under --path holding cameras.txt/images.txt/points3D.txt "
        "for mode=Iphone (e.g. colmap_mast3r, colmap_hloc). Ignored for other modes.",
    )
    parser.add_argument(
        "--stat_std_ratio",
        type=float,
        default=None,
        help="Iphone mode only. Override std_ratio for open3d statistical outlier "
        "removal in _get_clean_points (default 2.0). Larger = less aggressive.",
    )
    parser.add_argument(
        "--radius_nb_points",
        type=int,
        default=None,
        help="Iphone mode only. Override nb_points for open3d radius outlier "
        "removal in _get_clean_points (default 10). Smaller = less aggressive.",
    )
    parser.add_argument(
        "--radius_m",
        type=float,
        default=None,
        help="Iphone mode only. Override radius (meters) for open3d radius outlier "
        "removal in _get_clean_points (default 0.1). Larger = less aggressive.",
    )
    parser.add_argument(
        "--center_crop",
        action="store_true",
        help="iPhone modes only: revert to the legacy single-square crop around "
        "the principal point. Default (flag omitted) crops non-square frames "
        "into two square views along the longer axis, doubling the scene-wide "
        "input pool. Ignored for non-iPhone modes.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    scene_path = Path(args.path)
    out_path = Path(args.output_path)
    cameras_path, scene_mesh_path = runner.scene_files(args, args.mode, scene_path)
    runner.validate_evidence_args(parser, args, has_scene_mesh=scene_mesh_path is not None)
    if args.mode != "Iphone" and any(v is not None for v in (args.stat_std_ratio, args.radius_nb_points, args.radius_m)):
        parser.error("--stat_std_ratio/--radius_nb_points/--radius_m are Iphone-mode only.")

    _seed_everything(args.seed)
    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

    pipeline = runner.build_pipeline(parser, args)

    chunker = runner.make_chunker(parser, args, args.mode, scene_path)
    _, m_o2c, m_c2o, rel_t = chunker.get_chunks(scene_path, out_path)
    selecter = runner.make_selecter(args, args.mode)
    sel = selecter.get_images(
        m_o2c,
        cameras_path,
        args.num_imgs_per_scene,
        out_path,
        seed=args.seed,
    )
    rel_t_kept = [rel_t[i] for i in sel.chunk_indices]

    fused_inputs = runner.build_evidence(args, pipeline, sel, m_o2c, rel_t_kept, scene_path.name, scene_mesh_path)
    if args.save_imgs:
        runner.save_selected_images(sel, out_path)
    color_evidence = runner.make_color_evidence(args, selecter, cameras_path, m_o2c, m_c2o, out_path)

    scene_mesh, coords_list = runner.run_scene(
        args, pipeline, sel, m_o2c, m_c2o, rel_t_kept, fused_inputs, out_path, color_evidence=color_evidence
    )
    if scene_mesh is None:  # --ss_mesh_only: mesh.ply already written
        return

    coords_resolution = pipeline.models[f"shape_slat_flow_model_{args.pipeline}"].resolution

    # Joint frame = chunker's chunk-0 local frame, so m_c2o[0] lifts it to world.
    chunk_size = m_c2o[0][0, 0].item()
    chunk_center0 = m_c2o[0][:3, 3].to(scene_mesh.vertices.device, dtype=scene_mesh.vertices.dtype)
    _save_plys(
        out_path,
        scene_mesh,
        coords_list,
        coords_resolution,
        sel.chunk_indices,
        mesh_transform=m_c2o[0],
        coords_transform=lambda i: m_c2o[i],
        label="\n PLY saved!",
    )

    # ── Save inputs for chunked GLB conversion ──
    _save_to_glb_inputs(
        out_path,
        scene_mesh,
        vertices=scene_mesh.vertices * chunk_size + chunk_center0,
        voxel_size=scene_mesh.voxel_size * chunk_size,
        origin=[scene_mesh.origin[i].item() * chunk_size + chunk_center0[i].item() for i in range(3)],
        label="",
    )

    chunk_inputs = {
        "chunk_centers_world": torch.stack([m_c2o[i][:3, 3] for i in sel.chunk_indices]).detach().cpu(),
        "chunk_size_world": chunk_size,
        "chunk_indices": list(sel.chunk_indices),
    }
    torch.save(chunk_inputs, out_path / "chunk_inputs.pt")
    print(f"[chunked] saved chunk metadata to {out_path / 'chunk_inputs.pt'}")


if __name__ == "__main__":
    main()
