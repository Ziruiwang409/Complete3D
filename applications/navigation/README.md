# Point-goal navigation in completed scenes

This application tests whether a reconstructed scene can serve as a drop-in simulation
environment. The laser scan of a scene (arm **S**) and a reconstruction of the same scene
(arm **R**) are loaded into [Habitat](https://github.com/facebookresearch/habitat-sim), the same
frozen navigation agents run the same point-goal episodes in both, and success rate and SPL are
compared. A small gap means the reconstruction preserves the geometry and appearance that
navigation depends on; episodes where R does better reflect holes in the raw scan that the
reconstruction fills.

## Protocol

| Item | Setting |
| --- | --- |
| Simulator | Habitat-Sim 0.3.3, headless (EGL); Habitat-Lab 0.3.3 |
| Navmesh | recast, baked with the Gibson PointNav agent: radius 0.1 m, height 1.5 m, max climb 0.2 m, max slope 45°, cell 5 cm |
| Observations | 256 × 256 depth or RGB from a camera at 1.25 m, horizontal field of view 90°; GPS + compass with the goal as a relative polar coordinate |
| Actions | move forward 0.25 m, turn left / right 10°, stop; sliding on |
| Success | stop within 0.2 m of the goal within 500 steps |
| Agents | DD-PPO depth (ResNet50, trained on Gibson), DD-PPO RGB (SE-ResNeXt50, trained on Gibson and Matterport3D), and an oracle shortest-path follower that uses the navmesh only. Greedy actions, seed 42. |
| Episodes | 50 per scene, sampled on the laser scan with Habitat-Lab's PointNav rules: geodesic distance 1–30 m, geodesic / Euclidean ratio ≥ 1.1, island radius ≥ 1.5 m; floor level only |
| Metrics | success rate (SR), SPL, soft SPL, distance to goal. The shortest-path reference of SPL is the geodesic on the laser scan for both arms, so the two arms are scored against the same reference. |

Both meshes go through one exporter: positions and vertex colours only, flat shading, faces made
double-sided, walkable surfaces above 1.8 m removed so that no episode lands on a roof. The
reconstruction is cropped to the scan's bounding box plus 0.5 m and decimated to the scan's face
count, so mesh density and rendering cost match.

The episodes are sampled once on S and carried to R: start and goal are snapped to R's navmesh.
An episode whose start or goal moves by more than 0.25 m, or whose goal is not reachable on R,
cannot be run on R and **counts as a failure** in the main aggregation (success 0, SPL 0). A
second aggregation over the runnable episodes only is reported next to it. Scores are averaged
per scene first, then over scenes; the 95 % interval of the difference R − S is a paired
bootstrap over scenes.

Map-level metrics compare the two navmeshes on one 5 cm raster and explain differences in agent
performance: navigable-area IoU, free space that exists only on R (split into space where the
scan had a hole and space where it had floor or an obstacle), free space lost on R, number of
islands, and the ratio of shortest-path lengths.

## Requirements

- A machine with an NVIDIA GPU and EGL for the agent rollouts; stage export, episodes and map
  metrics run on CPU.
- conda, and internet access for the one-time setup.
- Laser scans: `<scan_root>/<scene>/scans/mesh_aligned_0.05.ply` (the ScanNet++ layout).
  ScanNet++ is distributed under its own terms of use.
- Reconstructions: `<reconstruction dir>/<scene>/mesh.ply`, **in the frame of the laser scan**
  and in metres, with vertex colours. Complete3D reconstructions of ScanNet++ scenes are written
  in this frame (see the [main README](../../README.md)). The alignment is checked, never fitted:
  a point-to-plane ICP from identity is recorded per scene, and scenes that move by more than
  5 cm or 1° are flagged in `meta.json`.

## Setup

```sh
bash applications/navigation/setup_env.sh <nav_out>/ckpts
conda activate habitat
```

This creates the conda env `habitat` (Python 3.9, Habitat-Sim 0.3.3 headless with Bullet,
Habitat-Lab and Habitat-Baselines 0.3.3, PyTorch 2.6) and downloads the released DD-PPO PointNav
checkpoints `gibson-2plus-resnet50.pth` (depth) and
`gibson-2plus-mp3d-train-val-test-se-resneXt50-rgb.pth` (RGB) from the Habitat model zoo. Set
`TORCH_INDEX_URL` if your CUDA runtime needs a different PyTorch wheel index.

The navigation environment is separate from the Complete3D environment; nothing here imports the
reconstruction code.

## Run

```sh
bash applications/navigation/run_navigation.sh \
    --scan_root <scannetpp>/data \
    --recon_root <reconstruction dir> \
    --out <nav_out> \
    --run <name> \
    --scene_list scenes.txt
```

| Option | Meaning |
| --- | --- |
| `--run` | a label for the reconstruction; its stages and results are stored under it, so several reconstructions can share one `--out` and the same scan stages and episodes |
| `--scene_list` / `--scenes "id1 id2"` | scenes to process; default: every scene under `--scan_root` that has a scan mesh |
| `--agents` | default `"ddppo_depth ddppo_rgb oracle"` |
| `--ckpts` | DD-PPO checkpoint directory; default `<nav_out>/ckpts` |
| `--stage` | `all` (default), `prep` (stages, episodes, map metrics; CPU), `agents` (rollouts and report; GPU), `report` |
| `--gpu` | GPU index for rendering and the policies |
| `--force` | redo work whose outputs exist |

Every stage skips outputs that already exist, so an interrupted run can be restarted with the
same command. The stages can also be called one by one; each tool documents its arguments in its
module docstring and reads the roots from the environment variables listed in `paths.py`:

| Order | Tool | What it does |
| --- | --- | --- |
| 1 | `export_stage.py --arm S`, then `--arm R --run <name>` | mesh → Habitat stage (GLB, stage config, navmesh, top-down view, alignment check) |
| 2 | `episodes.py --run <name>` | samples the episodes on S and carries them to R |
| 3 | `map_metrics.py --run <name>` | navmesh comparison per scene |
| 4 | `run_agent.py --arm S\|R --agent <agent> --run <name>` | runs one agent on one arm and records every episode |
| 5 | `report.py --run <name>` | tables and the per-scene ledger |

## Outputs

```
<nav_out>/
  stages/S/<scene>/                 <scene>.glb, .stage_config.json, .navmesh, meta.json, topdown.png
  stages/R_<name>/<scene>/          the same for the reconstruction
  episodes/<scene>/                 S.json.gz, R_<name>.json.gz, snap_ledger_R_<name>.json
  results/<name>/<scene>/           <arm>_<agent>.json (one record per episode), map_metrics.json, navmesh_overlay.png
  results/<name>/report.md          SR / SPL per agent on S and R with the difference and its interval,
                                    the slice of episodes longer than 5 m, map-level medians,
                                    and the scenes where R is better or worse than S
  results/<name>/report.json, ledger.csv
```

A scene whose laser scan has no floor-level navmesh for this agent (very small or cluttered
rooms) yields no episodes and is listed as dropped. In `navmesh_overlay.png`, white is navigable
on both arms, red only on the scan, green is free space on R where the scan had a hole, and blue
is free space on R where the scan had floor or an obstacle.

## Acknowledgements

The simulator, the PointNav task definition and the DD-PPO agents come from
[Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and
[Habitat-Lab](https://github.com/facebookresearch/habitat-lab) (DD-PPO: Wijmans et al., ICLR 2020).
Their code and pretrained models are subject to their own licences.
