"""Shared logic of the reconstruction drivers (``reconstruct_scene.py`` for one scene,
``batch_reconstruct_scene.py`` for a scene list): the point-evidence command-line flags,
pipeline loading, per-scene evidence building and the call into the pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from complete3d.pipelines.full_scene_images_to_3d import FullSceneImagesTo3DPipeline

POINT_FILE_SUFFIXES = (".npz", ".ply")


# ─────────────────────────────────────────────────────────────────────────────
# Command line
# ─────────────────────────────────────────────────────────────────────────────


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Checkpoints and sampling flags shared by both drivers."""
    parser.add_argument(
        "--pretrained",
        default=None,
        help="Complete3D weights: a Hugging Face repo id or a local folder with pipeline.json and ckpts/ (TRELLIS "
        "layout). Sets the three stage checkpoints and --pipeline_config; a stage flag given explicitly replaces its "
        "stage (e.g. --tex_ckpt <GenRecon texture checkpoint> for the GenRecon appearance stage).",
    )
    parser.add_argument("--ss_ckpt", default=None, help="Sparse-structure (stage 1) checkpoint.")
    parser.add_argument("--shape_ckpt", default=None, help="Shape SLat (stage 2) checkpoint.")
    parser.add_argument("--tex_ckpt", default=None, help="Texture SLat (stage 3) checkpoint.")
    parser.add_argument(
        "--shape_evidence_ckpt",
        default=None,
        help="Shape checkpoint with the point-evidence path (EvidenceSLatFlowModel). Used in place of --shape_ckpt; the "
        "run's point evidence then also conditions the shape stage. Needs --use_scan.",
    )
    parser.add_argument(
        "--tex_evidence_ckpt",
        default=None,
        help="Texture checkpoint with the colour stream (ColorEvidenceSLatFlowModel). Used in place of --tex_ckpt; "
        "--color_evidence then defaults to project.",
    )
    parser.add_argument(
        "--ss_config",
        default=None,
        help="Config that builds the --ss_ckpt model. Default: config.json next to the checkpoint's ckpts/ directory.",
    )
    parser.add_argument(
        "--shape_config",
        default=None,
        help="Config that builds the shape model. Default: config.json next to the checkpoint's ckpts/ directory.",
    )
    parser.add_argument(
        "--tex_config",
        default=None,
        help="Config that builds the texture model. Default: config.json next to the checkpoint's ckpts/ directory.",
    )
    parser.add_argument("--pipeline", choices=["512"], default="512")
    parser.add_argument(
        "--pipeline_config",
        default=None,
        help="Path to a pipeline config .json (sampler configs etc). "
        "Defaults to ImagesTo3DPipeline.DEFAULT_PIPELINE_CONFIG_FILE "
        "(configs/pipelines/original.json).",
    )
    parser.add_argument("--num_imgs_per_scene", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_imgs",
        action="store_true",
        help="Save the selected scene images to <out>/scene/ and the per-chunk 2D cond views to <out>/chunk_<idx>/cond2d.png.",
    )
    parser.add_argument(
        "--boundary_sensitive_slat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable boundary-sensitive overlap aggregation for shape + tex SLat "
        "(on by default; disable with --no-boundary_sensitive_slat).",
    )
    parser.add_argument(
        "--boundary_width_slat",
        type=int,
        default=1,
        help="Boundary width (in latent voxels) for SLat aggregation.",
    )
    parser.add_argument(
        "--min_overlap_factor",
        type=int,
        default=4,
        help="Sets BaseChunker.min_overlap = min_overlap_factor * atomic_distance "
        "(atomic_distance = 1/16). Integer; default 4 -> 1/4 chunk overlap.",
    )
    parser.add_argument(
        "--occ_threshold",
        type=float,
        default=-1.0,
        help="Threshold applied to SS occupancy logits when extracting coords "
        "(default -1.0, more permissive than sigmoid > 0.5). Higher = more "
        "confident / sparser; lower = more permissive / denser.",
    )
    parser.add_argument(
        "--proj_batch_voxels",
        type=int,
        default=None,
        help="Override FullSceneImagesTo3DPipeline.proj_batch_voxels (default "
        "8192). Streams the voxel dim through the global projection+aggregator "
        "in chunks of this size; smaller = lower peak VRAM, more iterations. "
        "Pure performance knob, no numerical effect. Drop to 2048/1024 when "
        "running with very many views.",
    )


def add_evidence_args(parser: argparse.ArgumentParser) -> None:
    """Point, layout and colour evidence flags shared by both drivers."""
    parser.add_argument(
        "--use_scan",
        action="store_true",
        help="Condition on a point cloud of the scene (see --scan_source). Needs an --ss_ckpt with the fused evidence encoder.",
    )
    parser.add_argument(
        "--scan_source",
        choices=["file", "vggt", "raycast"],
        default="raycast",
        help="Where the points come from. 'file': a point cloud file per scene (.npz with points [, origins, conf], or "
        ".ply), in the frame of the camera poses; see inference/get_scan.py for the format. 'vggt': the same, for clouds "
        "written by tools/precompute_vggt_points.py (points estimated from the input images). 'raycast': depth ray-cast "
        "from the dataset's scene mesh at the selected input views, an idealized depth sensor (needs a dataset with a mesh).",
    )
    parser.add_argument(
        "--scan_cache",
        default=None,
        help="--scan_source file / vggt: directory holding one <scene>.npz (or <scene>.ply) per scene.",
    )
    parser.add_argument("--scan_seed", type=int, default=42, help="Seed for the point subsampling and voxelization.")
    parser.add_argument(
        "--scan_only",
        action="store_true",
        help="Zero the image conditioning of the sparse-structure stage; the points stay active. The shape and texture "
        "stages keep their image conditioning unless --shape_images_off / --slat_uncond are set. Requires --use_scan.",
    )
    parser.add_argument(
        "--scan_evidence_off",
        action="store_true",
        help="Image-only control on a checkpoint with the evidence encoder: the evidence inputs are built as usual but "
        "masked out (cond_mask 0), which is the image-only state such a checkpoint was trained with. Requires --use_scan.",
    )
    parser.add_argument(
        "--shape_images_off",
        action="store_true",
        help="Zero the image conditioning of the shape stage (points-only regime of the evidence shape model). "
        "Requires --shape_evidence_ckpt.",
    )
    parser.add_argument(
        "--slat_uncond",
        action="store_true",
        help="Run the shape and texture stages unconditionally (guidance strength 0 over the whole schedule): no image "
        "information enters them. With --scan_only the whole run is image-free.",
    )
    parser.add_argument(
        "--shape_guidance_strength",
        type=float,
        default=None,
        help="Override the shape stage's classifier-free guidance strength (the texture stage keeps its default).",
    )
    parser.add_argument(
        "--layout_boxes",
        default=None,
        help="Layout evidence: a directory with one <scene>.json of oriented object boxes per scene (or a single .json "
        "file); see inference/get_boxes.py for the format. Needs --use_scan and an --ss_ckpt with the layout stem.",
    )
    parser.add_argument(
        "--color_evidence",
        choices=["off", "project"],
        default=None,
        help="Colour evidence for the texture stage. 'project': after the shape stage, the input photos are projected "
        "onto the predicted surface (inference/color_projection.py) and given to a texture model with the colour "
        "stream (--tex_evidence_ckpt). Default: 'project' with a colour-stream texture model, otherwise 'off'.",
    )
    parser.add_argument(
        "--ss_mesh_only",
        action="store_true",
        help="Stop after the sparse-structure stage and write its thresholded occupancy as the scene mesh (coarse "
        "geometry, no shape or texture stage). Marching cubes if `mcubes` is importable, else voxel boundary faces.",
    )
    parser.add_argument(
        "--require_clean_ss_load",
        action="store_true",
        help="Abort unless the sparse-structure checkpoint loads with no missing and no unexpected keys.",
    )


def resolve_pretrained(parser: argparse.ArgumentParser, args) -> None:
    """Fill the stage checkpoints and the pipeline config from --pretrained (local folder or Hugging Face repo)."""
    if not getattr(args, "pretrained", None):
        return
    root = Path(args.pretrained)
    if not root.is_dir():
        try:
            from huggingface_hub import snapshot_download

            root = Path(snapshot_download(args.pretrained, allow_patterns=["pipeline.json", "ckpts/*"]))
        except Exception as e:  # noqa: BLE001 - report any download / lookup failure as a flag error
            parser.error(f"--pretrained {args.pretrained}: not a local folder and not downloadable from Hugging Face ({e}).")
    pipe_file = root / "pipeline.json"
    if not pipe_file.exists():
        parser.error(f"--pretrained: {pipe_file} not found.")
    refs = json.loads(pipe_file.read_text())["args"]["models"]

    def stage_file(model_key: str) -> str:
        ref = refs.get(model_key)
        if ref is None or not ref.startswith("ckpts/"):
            parser.error(f"--pretrained: {pipe_file} lists no local checkpoint for {model_key}.")
        f = root / f"{ref}.safetensors"
        if not f.exists():
            parser.error(f"--pretrained: {f} not found.")
        return str(f)

    if args.ss_ckpt is None:
        args.ss_ckpt = stage_file("sparse_structure_flow_model")
    if args.shape_ckpt is None and args.shape_evidence_ckpt is None:
        args.shape_evidence_ckpt = stage_file(f"shape_slat_flow_model_{args.pipeline}")
    if args.tex_ckpt is None and args.tex_evidence_ckpt is None:
        args.tex_evidence_ckpt = stage_file(f"tex_slat_flow_model_{args.pipeline}")
    if args.pipeline_config is None:
        args.pipeline_config = str(pipe_file)
    print(f"[load] Complete3D weights from {root}", flush=True)


def validate_evidence_args(parser: argparse.ArgumentParser, args, *, has_scene_mesh: bool) -> None:
    """Flag checks that need no model (after filling the checkpoints from --pretrained)."""
    resolve_pretrained(parser, args)
    if args.color_evidence is None:
        args.color_evidence = "project" if args.tex_evidence_ckpt else "off"
    missing = [n for n, v in [("--ss_ckpt", args.ss_ckpt)] if v is None]
    if args.shape_ckpt is None and args.shape_evidence_ckpt is None:
        missing.append("--shape_ckpt (or --shape_evidence_ckpt)")
    if args.tex_ckpt is None and args.tex_evidence_ckpt is None:
        missing.append("--tex_ckpt (or --tex_evidence_ckpt)")
    if missing:
        parser.error(f"{', '.join(missing)} required.")
    if args.use_scan and args.scan_source == "raycast" and not has_scene_mesh:
        parser.error("--scan_source raycast needs a dataset with a scene mesh; pass a point cloud with --scan_source file.")
    if args.use_scan and args.scan_source in ("file", "vggt") and not getattr(args, "scan_points", None):
        if not (args.scan_cache and Path(args.scan_cache).is_dir()):
            parser.error(f"--scan_source {args.scan_source} requires --scan_cache <directory of <scene>.npz / .ply>.")
    for flag in ("scan_only", "scan_evidence_off"):
        if getattr(args, flag) and not args.use_scan:
            parser.error(f"--{flag} requires --use_scan.")
    if args.shape_evidence_ckpt and not args.use_scan:
        parser.error("--shape_evidence_ckpt needs --use_scan (the shape stage reuses the run's point evidence).")
    if args.shape_images_off and not args.shape_evidence_ckpt:
        parser.error("--shape_images_off requires --shape_evidence_ckpt.")
    if args.shape_images_off and args.slat_uncond:
        parser.error("--shape_images_off and --slat_uncond are alternatives; pass one.")
    if args.layout_boxes:
        if not args.use_scan:
            parser.error("--layout_boxes needs --use_scan.")
        if args.scan_evidence_off:
            parser.error("--layout_boxes with --scan_evidence_off (layout without points) is not a supported input.")
        if not Path(args.layout_boxes).exists():
            parser.error(f"--layout_boxes not found: {args.layout_boxes}")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────


def _check_clean_load(parser, pipeline, model_key: str, flag: str) -> None:
    rep = (getattr(pipeline, "_checkpoint_load_report", None) or {}).get(model_key) or {}
    n_missing, n_unexpected = rep.get("missing_key_count"), rep.get("unexpected_key_count")
    print(f"[load] {model_key}: missing {n_missing}, unexpected {n_unexpected}", flush=True)
    if n_missing is None or n_unexpected is None or n_missing > 0 or n_unexpected > 0:
        parser.error(
            f"{flag}: checkpoint load is not clean (missing {n_missing}: {rep.get('missing_key_head')}; "
            f"unexpected {n_unexpected}: {rep.get('unexpected_key_head')})"
        )


def build_pipeline(parser: argparse.ArgumentParser, args) -> FullSceneImagesTo3DPipeline:
    """Load the three stages once and check them against the requested flags."""
    shape_key, tex_key = f"shape_slat_flow_model_{args.pipeline}", f"tex_slat_flow_model_{args.pipeline}"
    shape_ckpt = args.shape_evidence_ckpt or args.shape_ckpt
    tex_ckpt = args.tex_evidence_ckpt or args.tex_ckpt
    stage_models = {"sparse_structure_flow_model": args.ss_ckpt, shape_key: shape_ckpt, tex_key: tex_ckpt}
    stage_configs = {"sparse_structure_flow_model": args.ss_config, shape_key: args.shape_config, tex_key: args.tex_config}
    pipeline = FullSceneImagesTo3DPipeline.from_finetuned(
        stage_models=stage_models,
        pipeline_config_file=args.pipeline_config,
        stage_configs=stage_configs,
    )
    if args.require_clean_ss_load:
        _check_clean_load(parser, pipeline, "sparse_structure_flow_model", "--require_clean_ss_load")
    if args.shape_evidence_ckpt:
        _check_clean_load(parser, pipeline, shape_key, "--shape_evidence_ckpt")
        if getattr(pipeline.models[shape_key], "slat_evidence", None) is None:
            parser.error("--shape_evidence_ckpt: this checkpoint has no point-evidence path; pass it as --shape_ckpt.")
    if args.tex_evidence_ckpt:
        _check_clean_load(parser, pipeline, tex_key, "--tex_evidence_ckpt")
        if getattr(pipeline.models[tex_key], "color_evidence", None) is None:
            parser.error("--tex_evidence_ckpt: this checkpoint has no colour stream; pass it as --tex_ckpt.")
    if args.proj_batch_voxels is not None:
        pipeline.proj_batch_voxels = args.proj_batch_voxels

    ss_model = pipeline.models["sparse_structure_flow_model"]
    fused_encoder = getattr(ss_model, "fused_encoder", None)
    if args.use_scan and fused_encoder is None:
        parser.error("--use_scan: --ss_ckpt has no fused evidence encoder (an image-only checkpoint).")
    if args.layout_boxes and getattr(fused_encoder, "layout_stem", None) is None:
        parser.error("--layout_boxes: --ss_ckpt has no layout stem.")
    if args.scan_evidence_off:
        print("[run] image-only control: evidence inputs built, masked out with cond_mask 0")
    if args.ss_mesh_only:
        print("[run] sparse-structure mesh only: no shape or texture stage")
    pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return pipeline


# ─────────────────────────────────────────────────────────────────────────────
# Per scene
# ─────────────────────────────────────────────────────────────────────────────


def find_point_file(args, scene_name: str) -> Path:
    """The scene's point cloud file for --scan_source file / vggt."""
    explicit = getattr(args, "scan_points", None)
    if explicit:
        return Path(explicit)
    for suffix in POINT_FILE_SUFFIXES:
        p = Path(args.scan_cache) / f"{scene_name}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no {scene_name}.npz / .ply in --scan_cache {args.scan_cache}")


def build_evidence(args, pipeline, sel, m_o2c, rel_t_kept, scene_name: str, scene_mesh_path: Path | None):
    """Per-chunk evidence dicts for the run, or None without --use_scan."""
    if not args.use_scan:
        return None
    from complete3d.modules.cond_evidence.points_grid import M_WEIGHT

    from .get_scan import add_layout_boxes, build_fused_chunk_inputs, load_scan_points

    ss_model = pipeline.models["sparse_structure_flow_model"]
    kw = {"m_o2c_0": m_o2c[0]}
    if args.scan_source == "raycast":
        if scene_mesh_path is None or not Path(scene_mesh_path).exists():
            raise FileNotFoundError(f"--scan_source raycast: scene mesh not found: {scene_mesh_path}")
        kw.update(mesh_path=scene_mesh_path, sel=sel)
    else:
        kw.update(vggt_npz=find_point_file(args, scene_name))
    points, origins, conf = load_scan_points(args.scan_source, **kw)
    fused_inputs = build_fused_chunk_inputs(
        points, origins, conf, rel_t_kept, resolution=ss_model.resolution, seed=args.scan_seed
    )
    if all(float(d["m_grid"][M_WEIGHT].sum()) == 0.0 for d in fused_inputs):
        raise RuntimeError(
            f"--use_scan ({args.scan_source}): no observed voxels in any chunk. The point source produced no usable "
            "points; check that the cloud is in the frame of the camera poses."
        )
    if args.layout_boxes:
        from .get_boxes import chunk_layout_boxes, load_layout_boxes

        boxes = load_layout_boxes(args.layout_boxes, scene_name)
        info = add_layout_boxes(fused_inputs, chunk_layout_boxes(boxes, m_o2c[0], rel_t_kept))
        print(
            f"[layout] {len(boxes)} boxes, {info['chunk_entries']} chunk entries, {info['face_voxels']:,} face voxels on "
            f"a {info['grid']}^3 grid in {info['chunks_with_layout']}/{info['chunks']} chunks, "
            f"{info['near_observed']:.1%} within 1 voxel of observed points",
            flush=True,
        )
    return fused_inputs


def save_selected_images(sel, out_path: Path) -> None:
    scene_dir = out_path / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)
    for view_idx, img in enumerate(sel.scene_images_1024):
        arr = (img.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(arr).save(scene_dir / f"view_{view_idx:03d}.png")
    for chunk_idx, img in zip(sel.chunk_indices, sel.cond2d_images_1024):
        chunk_dir = out_path / f"chunk_{chunk_idx:03d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        arr = (img.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(arr).save(chunk_dir / "cond2d.png")


def _voxel_surface(occ: np.ndarray):
    """Boundary faces of an occupancy grid as a triangle mesh in index space (cell i spans
    [i-0.5, i+0.5]). Dependency-free fallback when no marching-cubes implementation is importable."""
    pad = np.pad(occ, 1)
    verts, faces = [], []
    n0 = 0
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for sign in (1, -1):
            nb = np.roll(pad, -sign, axis=axis)
            cells = np.argwhere(pad & ~nb) - 1  # cells with an exposed face on the `sign` side
            if len(cells) == 0:
                continue
            base = cells.astype(np.float64)
            base[:, axis] += 0.5 * sign
            quad = np.repeat(base[:, None, :], 4, axis=1)
            for k, (du, dv) in enumerate([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]):
                quad[:, k, u] += du
                quad[:, k, v] += dv
            verts.append(quad.reshape(-1, 3))
            idx = np.arange(len(cells)) * 4 + n0
            faces.append(np.stack([idx, idx + 1, idx + 2], 1))
            faces.append(np.stack([idx, idx + 2, idx + 3], 1))
            n0 += len(cells) * 4
    # winding is made consistent + outward by trimesh.fix_normals() on the closed surface
    return np.concatenate(verts), np.concatenate(faces)


def occupancy_mesh(logits_list: list[torch.Tensor], rel_t: list[torch.Tensor], ss_res: int, threshold: float):
    """Merge per-chunk occupancy logits onto the global chunk-0-frame grid (max over overlaps)
    and extract a surface mesh. Cell idx is centred at (idx + 0.5) / ss_res + (mins - 0.5), the
    same convention as the pipeline's joint decode."""
    import trimesh

    rel = torch.stack([t.float() for t in rel_t])
    mins = rel.min(dim=0).values
    offsets = ((rel - mins) * ss_res).round().long()
    dims = (((rel.max(dim=0).values - mins) * ss_res).round().long() + ss_res).tolist()
    grid = torch.full(dims, -1e4)
    for lg, off in zip(logits_list, offsets):
        x, y, z = off.tolist()
        view = grid[x : x + ss_res, y : y + ss_res, z : z + ss_res]
        torch.maximum(view, lg[0, 0].float(), out=view)
    occ = (grid > threshold).numpy()
    try:
        import mcubes

        v, f = mcubes.marching_cubes(grid.numpy().astype(np.float32), float(threshold))
        method = "marching_cubes"
    except ImportError:
        v, f = _voxel_surface(occ)
        method = "voxel_faces"
    verts = (np.asarray(v, np.float64) + 0.5) / ss_res + (mins.numpy() - 0.5)
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(f, np.int64), process=(method == "voxel_faces"))
    if method == "voxel_faces":
        mesh.fix_normals()
    return mesh, method, int(occ.sum())


def run_scene(args, pipeline, sel, m_o2c, m_c2o, rel_t_kept, fused_inputs, out_path: Path, color_evidence=None):
    """Run the pipeline for one scene.

    Returns ``(scene_mesh, coords_list)``, both in the joint (chunk-0) frame. With
    ``--ss_mesh_only`` the sparse-structure mesh is written to ``<out_path>/mesh.ply`` in the
    original scene frame here, and ``(None, None)`` is returned.
    """
    slat_sampler_params: dict = {}
    if args.boundary_sensitive_slat:
        slat_sampler_params = {"boundary_sensitive": True, "boundary_width": args.boundary_width_slat}
    if args.slat_uncond:
        # Guidance strength 0 queries the model with the unconditional branch only; the interval
        # [0, 1] keeps it at 0 for every step (outside the sampler's default interval the
        # strength would be forced to 1, i.e. conditional).
        slat_sampler_params = {**slat_sampler_params, "guidance_strength": 0.0, "guidance_interval": [0.0, 1.0]}
        print("[run] shape and texture stages run unconditionally (guidance strength 0)")
    shape_sampler_params = dict(slat_sampler_params)
    if args.shape_guidance_strength is not None:
        shape_sampler_params["guidance_strength"] = args.shape_guidance_strength
    run_kw = dict(
        seed=args.seed,
        pipeline_type=args.pipeline,
        sparse_structure_sampler_params={},
        shape_slat_sampler_params=shape_sampler_params,
        tex_slat_sampler_params=slat_sampler_params,
        occ_threshold=args.occ_threshold,
        scan_only=args.scan_only,
        fused_inputs=fused_inputs,
        fused_evidence_off=args.scan_evidence_off,
        shape_evidence=bool(args.shape_evidence_ckpt),
        shape_images_off=args.shape_images_off,
    )
    if color_evidence is not None:
        run_kw["color_evidence"] = color_evidence

    if not args.ss_mesh_only:
        return pipeline.run(sel, rel_t_kept, **run_kw)

    logits = [o.detach().float().cpu() for o in pipeline.run(sel, rel_t_kept, stop_after_ss=True, **run_kw)]
    ss_res = int(logits[0].shape[-1])
    mesh, method, n_occ = occupancy_mesh(logits, rel_t_kept, ss_res, args.occ_threshold)
    if len(mesh.faces) == 0:
        raise RuntimeError("--ss_mesh_only: empty occupancy, no surface to write")
    mesh.apply_transform(m_c2o[0].cpu().numpy().astype(np.float64))
    mesh.export(out_path / "mesh.ply")
    info = {
        "method": method,
        "ss_res": ss_res,
        "occupied_voxels": n_occ,
        "n_chunks": len(rel_t_kept),
        "occ_threshold": args.occ_threshold,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
    }
    with open(out_path / "ss_mesh_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"\n PLY saved (sparse structure only, {method}: {n_occ} occupied voxels, {len(mesh.faces)} faces)!")
    return None, None


def make_color_evidence(args, selecter, cameras_path, m_o2c, m_c2o, out_path: Path):
    """The colour-evidence callable for --color_evidence project, or None."""
    if args.color_evidence == "off" or args.ss_mesh_only:
        return None
    from .color_projection import make_color_evidence_fn

    return make_color_evidence_fn(
        selecter, cameras_path, m_o2c, m_c2o, args.num_imgs_per_scene, args.seed, log_path=out_path / "color_evidence.json"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Scene formats
# ─────────────────────────────────────────────────────────────────────────────

# mode -> (camera file of a scene, scene mesh for --scan_source raycast or None)
SCENE_MODES = {
    # ScanNet++ DSLR, chunk layout from the scan mesh extent.
    "Scannet_gt": (
        lambda p: p / "dslr" / "nerfstudio" / "transforms_undistorted.json",
        lambda p: p / "scans" / "mesh_aligned_0.05.ply",
    ),
    # ScanNet++ DSLR, chunk layout from the dataset's COLMAP points.
    "Scannet_colmap": (
        lambda p: p / "dslr" / "nerfstudio" / "transforms_undistorted.json",
        lambda p: p / "scans" / "mesh_aligned_0.05.ply",
    ),
    # ScanNet++ iPhone capture.
    "Scannet_iphone": (
        lambda p: p / "iphone" / "colmap" / "cameras.txt",
        lambda p: p / "scans" / "mesh_aligned_0.05.ply",
    ),
    # Smartphone video with a COLMAP model under <scene>/<colmap_subdir>/.
    "Iphone": (lambda p: p / "colmap" / "cameras.txt", None),
    # Your own capture: transforms.json + a point cloud file (chunk layout from the cloud's extent).
    "Custom": (lambda p: p / "transforms.json", None),
}

# batch driver names -> mode
DATASET_TO_MODE = {"scannetpp": "Scannet_colmap", "custom": "Custom"}


def add_chunker_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--chunk_source",
        choices=["auto", "points", "scene"],
        default="auto",
        help="What the chunk layout is tiled over. 'scene': the scene format's own source (the SfM / COLMAP points "
        "for ScanNet++ and smartphone captures, the scan mesh for Scannet_gt). 'points': the input "
        "point cloud (--use_scan with --scan_source file / vggt). 'auto' (default): the scene format's source when "
        "the scene has one, otherwise the input point cloud. Points estimated from a few images can be off by "
        "~10 cm in height, and the models expect the chunk bottom on the floor, so SfM points are preferred.",
    )
    parser.add_argument(
        "--chunk_size_factor",
        type=float,
        default=1.11,
        help="Override chunk_size = delta_z * chunk_size_factor (default 1.11). "
        "Applied to all scene formats.",
    )
    parser.add_argument(
        "--min_points_per_chunk",
        type=int,
        default=None,
        help="Override the chunker's min-points-per-chunk threshold (default 500). Lower it for sparse point sets.",
    )
    parser.add_argument(
        "--skip_point_cleaning",
        action="store_true",
        help="Skip the statistical + radius outlier filters on the points used for the chunk layout. Those filters "
        "are tuned for dense clouds and reject most points of a sparse one.",
    )


def scene_layout_source(args, mode: str, scene_path: Path) -> Path | None:
    """File the scene format's own chunk layout is read from (SfM points or scene mesh); None for Custom."""
    if mode == "Scannet_colmap":
        return scene_path / "dslr" / "colmap" / "points3D.txt"
    if mode == "Scannet_iphone":
        return scene_path / "iphone" / "colmap" / "points3D.txt"
    if mode == "Iphone":
        return scene_path / args.colmap_subdir / "points3D.txt"
    if mode == "Scannet_gt":
        return scene_path / "scans" / "mesh_aligned_0.05.ply"
    return None


def make_chunker(parser: argparse.ArgumentParser, args, mode: str, scene_path: Path):
    """Chunker of a scene for ``mode``."""
    from .get_chunks import (
        IphoneChunker,
        PointCloudChunker,
        ScannetChunker,
        ScannetGtChunker,
        ScannetIphoneChunker,
    )

    kwargs: dict = {"min_overlap_factor": args.min_overlap_factor}
    if args.chunk_size_factor is not None:
        kwargs["chunk_size_factor"] = args.chunk_size_factor
    # Layout source: the scene's own SfM points / mesh when it has them (auto, scene), else the input point cloud.
    has_cloud = bool(args.use_scan) and args.scan_source in ("file", "vggt")
    chunk_source = getattr(args, "chunk_source", "auto")
    source = scene_layout_source(args, mode, scene_path)
    has_source = source is not None and source.exists()
    if chunk_source == "scene" and not has_source:
        parser.error(f"--chunk_source scene: the scene has no layout source of its own ({source or 'none for ' + mode}).")
    from_points = chunk_source == "points" or (chunk_source == "auto" and not has_source)
    if from_points and not has_cloud:
        missing = f"the scene has no SfM points or mesh ({source} not found)" if source is not None else f"{mode} scenes have no SfM points"
        parser.error(f"No chunk layout source: {missing}, so the layout is taken from the input point cloud; "
                     "pass --use_scan with --scan_source file or vggt.")
    if from_points:
        # the cloud is subsampled and cleaned for the layout only; the evidence uses all points
        points_file = find_point_file(args, scene_path.name)
        print(f"[chunks] layout from the input point cloud {points_file}", flush=True)
        return PointCloudChunker(points_file, min_points_per_chunk=args.min_points_per_chunk, max_points=200_000,
                                 clean=not args.skip_point_cleaning, **kwargs)
    print(f"[chunks] layout from the scene's own source ({mode})", flush=True)
    if mode == "Iphone":
        kwargs["colmap_subdir"] = args.colmap_subdir
        for name in ("stat_std_ratio", "radius_nb_points", "radius_m"):
            if getattr(args, name, None) is not None:
                kwargs[name] = getattr(args, name)
    if args.min_points_per_chunk is not None:
        if mode not in ("Scannet_iphone", "Iphone"):
            parser.error(f"--min_points_per_chunk is not supported for {mode}.")
        kwargs["min_points_per_chunk"] = args.min_points_per_chunk
    if args.skip_point_cleaning:
        if mode != "Scannet_iphone":
            parser.error(f"--skip_point_cleaning is not supported for {mode}.")
        kwargs["skip_point_cleaning"] = True
    cls = {
        "Scannet_gt": ScannetGtChunker,
        "Scannet_colmap": ScannetChunker,
        "Scannet_iphone": ScannetIphoneChunker,
        "Iphone": IphoneChunker,
    }[mode]
    return cls(**kwargs)


def make_selecter(args, mode: str):
    """Image selecter for ``mode``."""
    from .get_images import IphoneImageSelecter, SageImageSelecter, ScannetImageSelecter, ScannetIphoneImageSelecter

    if mode in ("Scannet_iphone", "Iphone"):
        cls = ScannetIphoneImageSelecter if mode == "Scannet_iphone" else IphoneImageSelecter
        return cls(center_crop=getattr(args, "center_crop", False))
    if mode in ("Scannet_gt", "Scannet_colmap"):
        return ScannetImageSelecter()
    return SageImageSelecter()


def scene_files(args, mode: str, scene_path: Path) -> tuple[Path, Path | None]:
    """``(camera file, scene mesh or None)`` of a scene. ``--scan_mesh`` overrides the mesh."""
    cameras_of, mesh_of = SCENE_MODES[mode]
    cameras = cameras_of(scene_path)
    if mode == "Iphone":
        cameras = scene_path / args.colmap_subdir / "cameras.txt"
    mesh = getattr(args, "scan_mesh", None)
    if mesh is None and mesh_of is not None:
        mesh = mesh_of(scene_path)
    return cameras, (Path(mesh) if mesh is not None else None)
