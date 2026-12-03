"""Directory layout and coordinate frames of the navigation pipeline.

Roots come from environment variables (run_navigation.sh sets them from its arguments):

  NAV_SCAN_ROOT    laser scans: <NAV_SCAN_ROOT>/<scene>/scans/mesh_aligned_0.05.ply (the ScanNet++ layout).
                   NAV_SCAN_MESH overrides the path below the scene directory.
  NAV_RECON_ROOT   reconstructions: <NAV_RECON_ROOT>/<scene>/mesh.ply, in the frame of the laser scan.
                   NAV_RECON_MESH overrides the file name.
  NAV_OUT          output root: stages/, episodes/, results/ are created below it.
  NAV_CKPTS        DD-PPO checkpoints (default <NAV_OUT>/ckpts; setup_env.sh downloads them).
  NAV_RECON_METRICS  optional: <dir>/<scene>.json written by eval/eval_scene.py; the Chamfer distance and
                   F-score found there are copied into the per-scene ledger.
  NAV_SCENE_TYPES  optional: a JSON mapping scene id -> scene type, shown in the report.

Every tool takes --run <name>: a label of the reconstruction under evaluation. Stages of arm R and
all results are stored under it, so several reconstructions can share one output root and one set
of scan stages and episodes. NAV_RECON_ROOT must point at the reconstruction that the label names.

Frames. The laser scan and the reconstructions are z-up, metres. Habitat is y-up with forward = -z.
The stage config declares the asset as `up=[0,0,1], front=[0,1,0]`, which makes Habitat rotate the
asset so that  p_habitat = (x, z, -y)  of the laser frame. Every position that crosses the boundary
(episodes, navmesh rasters) goes through the two helpers below.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _env_path(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v) if v else None


def _require(path: Path | None, name: str) -> Path:
    if path is None:
        raise RuntimeError(f"environment variable {name} is not set (see applications/navigation/README.md)")
    return path


SCAN_ROOT = _env_path("NAV_SCAN_ROOT")
SCAN_MESH = os.environ.get("NAV_SCAN_MESH", "scans/mesh_aligned_0.05.ply")
RECON_ROOT = _env_path("NAV_RECON_ROOT")
RECON_MESH = os.environ.get("NAV_RECON_MESH", "mesh.ply")
OUT = _env_path("NAV_OUT") or Path("nav_out")
STAGES = OUT / "stages"
EPISODES = OUT / "episodes"
RESULTS = OUT / "results"
CKPTS = _env_path("NAV_CKPTS") or OUT / "ckpts"
RECON_METRICS = _env_path("NAV_RECON_METRICS")
SCENE_TYPES = _env_path("NAV_SCENE_TYPES")
RUN_DEFAULT = os.environ.get("NAV_RUN", "recon")

CKPT_FILES = {
    "ddppo_depth": CKPTS / "gibson-2plus-resnet50.pth",
    "ddppo_rgb": CKPTS / "gibson-2plus-mp3d-train-val-test-se-resneXt50-rgb.pth",
    "ddppo_depth_4plus": CKPTS / "gibson-4plus-mp3d-train-val-test-resnet50.pth",
}

# p_h = LASER_TO_HAB @ p  (x, y, z) -> (x, z, -y); orthonormal, inverse = transpose
LASER_TO_HAB = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def laser_to_habitat(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ LASER_TO_HAB.T


def habitat_to_laser(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ LASER_TO_HAB


def arm_tag(arm: str, run: str | None = None) -> str:
    """Directory tag: 'S' for the laser scan, 'R_<run>' for a reconstruction."""
    if arm == "S":
        return "S"
    if arm.startswith("R_"):
        return arm
    return f"R_{run or RUN_DEFAULT}"


def laser_mesh(scene: str) -> Path:
    return _require(SCAN_ROOT, "NAV_SCAN_ROOT") / scene / SCAN_MESH


def pred_mesh(run: str, scene: str) -> Path:
    return _require(RECON_ROOT, "NAV_RECON_ROOT") / scene / RECON_MESH


def recon_result(run: str, scene: str) -> Path | None:
    """Optional 3D metrics of the reconstruction (eval/eval_scene.py output), or None if not configured."""
    return RECON_METRICS / f"{scene}.json" if RECON_METRICS is not None else None


def stage_dir(tag: str, scene: str) -> Path:
    return STAGES / tag / scene


def stage_config(tag: str, scene: str) -> Path:
    return stage_dir(tag, scene) / f"{scene}.stage_config.json"


def navmesh_path(tag: str, scene: str) -> Path:
    return stage_dir(tag, scene) / f"{scene}.navmesh"


def episodes_path(tag: str, scene: str) -> Path:
    return EPISODES / scene / f"{tag}.json.gz"


def results_path(run: str, scene: str, tag: str, agent: str) -> Path:
    return RESULTS / run / scene / f"{tag}_{agent}.json"


def dump_json(obj, path: Path, indent: int | None = 1) -> None:
    """Atomic JSON write (temporary file + replace), so an interrupted or repeated export never leaves a partial file."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_scene_list(path: str | os.PathLike | None = None) -> list[str]:
    """Scene ids from a text file ('#' comments and blank lines skipped). Without a file: every scene
    that already has a scan stage, or else every scene directory under NAV_SCAN_ROOT that holds a scan mesh."""
    if path:
        out = []
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line)
        return out
    staged = sorted(p.name for p in (STAGES / "S").glob("*") if p.is_dir()) if (STAGES / "S").is_dir() else []
    if staged:
        return staged
    root = _require(SCAN_ROOT, "NAV_SCAN_ROOT")
    return sorted(p.name for p in root.iterdir() if (p / SCAN_MESH).is_file())


def scenes_with_mesh(run: str, scenes: list[str]) -> list[str]:
    return [s for s in scenes if pred_mesh(run, s).is_file()]
