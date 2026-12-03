"""Reconstruct and complete a list of scenes with one pipeline load.

Same per-scene flow as reconstruct_scene.py (chunk layout -> image selection -> point / layout
evidence -> generation), with the pipeline built once. Scenes whose
``<output_root>/<scene>/mesh.ply`` already exists are skipped, so re-running the same command
resumes an interrupted batch. A scene that raises is recorded in
``<output_root>/batch_summary.json`` and the batch continues (``--stop_on_error`` to abort).

Inputs:
    - ``--dataset``: scannetpp (ScanNet++ DSLR, chunk layout from the COLMAP points; see
      ``--chunk_source`` in reconstruct_scene.py) or custom (``transforms.json`` per scene plus a
      point cloud per scene in ``--scan_cache``; see data/README.md for the format)
    - ``--scenes id ...`` or ``--scene_list file`` (one id per line, '#' comments)
    - ``--path_template``: per-scene folder with a ``{scene}`` placeholder
    - ``--output_root``: per-scene outputs go to ``<output_root>/<scene>/``
    - the three stage checkpoints (``--pretrained wwwwzr409/complete3d`` or one flag per stage), and
      optionally point / layout / colour evidence

Example (ScanNet++, 32 input views, points estimated from the same views):
    python tools/precompute_vggt_points.py --dataset scannetpp --path_template "<scannetpp>/data/{scene}" \
        --scene_list scenes.txt --num_views 32 --ckpt <vggt_omega.pt> --out points_32views
    python batch_reconstruct_scene.py --dataset scannetpp --scene_list scenes.txt \
        --path_template "<scannetpp>/data/{scene}" --output_root out/scannetpp \
        --pretrained wwwwzr409/complete3d \
        --use_scan --scan_source vggt --scan_cache points_32views --num_imgs_per_scene 32
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from inference import runner
from inference.transform_to_original import save_mesh_to_original


def _seed_everything(seed: int) -> None:
    """Seed all global RNGs so each scene reproduces a single-scene run exactly."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_scene_list(path: str | Path) -> list[str]:
    """Scene ids from a text file; '#' comments and blank lines are skipped."""
    scenes = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            scenes.append(line)
    return scenes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(runner.DATASET_TO_MODE), help="Scene format.")
    parser.add_argument("--scenes", nargs="*", default=None, help="Explicit scene ids.")
    parser.add_argument("--scene_list", default=None, help="Text file of scene ids (one per line).")
    parser.add_argument(
        "--path_template",
        required=True,
        help="Per-scene input path with a {scene} placeholder, e.g. '<scannetpp>/data/{scene}'.",
    )
    parser.add_argument("--output_root", required=True, help="Per-scene outputs go to <output_root>/<scene>/.")
    parser.add_argument("--force", action="store_true", help="Re-run scenes whose mesh.ply already exists.")
    parser.add_argument("--stop_on_error", action="store_true", help="Abort the batch on first failure.")
    runner.add_model_args(parser)
    runner.add_chunker_args(parser)
    runner.add_evidence_args(parser)
    return parser


def reconstruct_one(args, parser, pipeline, mode: str, scene_path: Path, out_path: Path) -> None:
    """Per-scene flow: chunks -> images -> evidence -> pipeline -> mesh.ply."""
    cameras_path, scene_mesh_path = runner.scene_files(args, mode, scene_path)
    chunker = runner.make_chunker(parser, args, mode, scene_path)
    _, m_o2c, m_c2o, rel_t = chunker.get_chunks(scene_path, out_path)
    selecter = runner.make_selecter(args, mode)
    sel = selecter.get_images(m_o2c, cameras_path, args.num_imgs_per_scene, out_path, seed=args.seed)
    rel_t_kept = [rel_t[i] for i in sel.chunk_indices]

    fused_inputs = runner.build_evidence(args, pipeline, sel, m_o2c, rel_t_kept, scene_path.name, scene_mesh_path)
    if args.save_imgs:
        runner.save_selected_images(sel, out_path)
    color_evidence = runner.make_color_evidence(args, selecter, cameras_path, m_o2c, m_c2o, out_path)

    scene_mesh, _ = runner.run_scene(
        args, pipeline, sel, m_o2c, m_c2o, rel_t_kept, fused_inputs, out_path, color_evidence=color_evidence
    )
    if scene_mesh is None:  # --ss_mesh_only: mesh.ply already written
        return
    # Joint frame = chunker's chunk-0 local frame, so m_c2o[0] lifts it to world.
    save_mesh_to_original(out_path / "mesh.ply", scene_mesh, m_c2o[0])
    print("\n PLY saved!")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.scenes:
        scenes = args.scenes
    elif args.scene_list:
        scenes = load_scene_list(args.scene_list)
    else:
        parser.error("Provide --scenes or --scene_list.")
    if "{scene}" not in args.path_template:
        parser.error("--path_template must contain a {scene} placeholder.")

    mode = runner.DATASET_TO_MODE[args.dataset]
    runner.validate_evidence_args(parser, args, has_scene_mesh=runner.SCENE_MODES[mode][1] is not None)

    # ── Pipeline: built ONCE, reused for every scene ──
    pipeline = runner.build_pipeline(parser, args)

    output_root = Path(args.output_root)
    results: list[dict] = []
    n_done = n_skip = n_fail = 0

    for i, scene in enumerate(scenes, 1):
        scene_path = Path(args.path_template.format(scene=scene))
        out_path = output_root / scene
        if (out_path / "mesh.ply").exists() and not args.force:
            print(f"[{i}/{len(scenes)}] {scene}: skip (mesh.ply exists)")
            results.append({"scene": scene, "status": "skipped"})
            n_skip += 1
            continue

        print(f"[{i}/{len(scenes)}] {scene}", flush=True)
        # Reseed per scene so each scene's outputs match a single-scene
        # reconstruct_scene.py run with the same --seed.
        _seed_everything(args.seed)
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "args.json").open("w", encoding="utf-8") as f:
            json.dump({**vars(args), "scene": scene, "path": str(scene_path)}, f, indent=2, sort_keys=True)

        t0 = time.time()
        try:
            reconstruct_one(args, parser, pipeline, mode, scene_path, out_path)
            ok = (out_path / "mesh.ply").exists()
            detail = "ok" if ok else "finished but mesh.ply missing"
        except Exception:
            traceback.print_exc()
            ok, detail = False, "exception (see traceback above)"
        elapsed = time.time() - t0

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        results.append({"scene": scene, "status": "ok" if ok else "failed", "detail": detail, "seconds": round(elapsed, 1)})
        if ok:
            n_done += 1
            print(f"    ok in {elapsed/60:.1f} min", flush=True)
        else:
            n_fail += 1
            print(f"    FAILED: {detail}", flush=True)
            if args.stop_on_error:
                break

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "batch_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"command": sys.argv, "ok": n_done, "skipped": n_skip, "failed": n_fail, "scenes": results}, f, indent=2)
    print(f"\nbatch done: {n_done} ok, {n_skip} skipped, {n_fail} failed / {len(scenes)} scenes")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
