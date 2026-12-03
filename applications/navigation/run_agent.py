"""Agent runner — run one frozen agent over one arm's episodes, scene by scene, recording every episode.

Own loop on `habitat.Env` (the habitat_baselines trainer path needs the checkpoint's config, gives no
per-episode records and wraps a VectorEnv). Config = the Gibson PointNav benchmark the DD-PPO agents were
trained under (256² rgb/depth, hfov 90, forward 0.25 m, turn 10°, success 0.2 m, 500 steps, sliding on)
with the episode files and stages of this pipeline and the saved navmesh (`default_agent_navmesh=False`). Actions are
greedy (`deterministic=True`) so a policy is a deterministic function of what it sees.

  python applications/navigation/run_agent.py --arm S|R --agent ddppo_depth|ddppo_rgb|oracle --scenes ... [--run <name>]

Output: <NAV_OUT>/results/<run>/<scene>/<tag>_<agent>.json — one record per episode (success, spl, soft_spl,
distance_to_goal, steps, stop_called, collisions, path length, path in the habitat frame, S/R geodesics).
Skips result files that exist (--force to redo).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P  # noqa: E402

MAX_STEPS = 500
SEED = 42


def make_env(episodes_file: Path, gpu: int, extra_sensors: dict | None = None):
    import habitat
    from habitat.config import read_write
    from habitat.config.default_structured_configs import CollisionsMeasurementConfig, SoftSPLMeasurementConfig

    cfg = habitat.get_config("benchmark/nav/pointnav/pointnav_gibson.yaml", overrides=[
        f"habitat.dataset.data_path={episodes_file}", f"habitat.dataset.scenes_dir={P.STAGES}", "habitat.dataset.split=val",
        f"habitat.simulator.habitat_sim_v0.gpu_device_id={gpu}", f"habitat.environment.max_episode_steps={MAX_STEPS}",
        f"habitat.seed={SEED}", "habitat.simulator.default_agent_navmesh=False",
        "habitat.environment.iterator_options.shuffle=False", "habitat.environment.iterator_options.cycle=True",
        "habitat.environment.iterator_options.group_by_scene=False",
    ])
    with read_write(cfg):
        cfg.habitat.task.measurements.update({"soft_spl": SoftSPLMeasurementConfig(), "collisions": CollisionsMeasurementConfig()})
        if extra_sensors:  # visualisation-only cameras; the policies never read them
            cfg.habitat.simulator.agents.main_agent.sim_sensors.update(extra_sensors)
    return habitat.Env(config=cfg)


def run_scene(scene: str, tag: str, run: str, agent: str, policy, device, gpu: int, force: bool) -> dict:
    out_p = P.results_path(run, scene, tag, agent)
    if out_p.is_file() and not force:
        return json.load(out_p.open())
    import agents as AG

    eps_file = P.episodes_path(tag, scene)
    if not eps_file.is_file():
        raise FileNotFoundError(eps_file)
    env = make_env(eps_file, gpu)
    records = []
    t0 = time.time()
    try:
        n = len(env.episodes)
        runner = AG.OracleRunner(env.sim, 0.2) if agent == "oracle" else AG.PolicyRunner(agent, policy, device)
        seen = set()
        for _ in range(n):
            obs = env.reset()
            ep = env.current_episode
            if ep.episode_id in seen:
                break
            seen.add(ep.episode_id)
            if agent == "oracle":
                runner.reset(ep.goals[0].position)
            else:
                runner.reset()
            pos = [np.asarray(env.sim.get_agent_state().position, np.float32)]
            acts, steps = [], 0
            while not env.episode_over:
                a = runner.act(obs)
                acts.append(a)
                obs = env.step(a)
                steps += 1
                pos.append(np.asarray(env.sim.get_agent_state().position, np.float32))
            m = env.get_metrics()
            coll = m.get("collisions", {})
            coll = coll.get("count") if isinstance(coll, dict) else coll
            path = np.stack(pos)
            records.append({
                "episode_id": ep.episode_id, "success": float(m.get("success", 0.0)), "spl": float(m.get("spl", 0.0)),
                "soft_spl": float(m.get("soft_spl", 0.0)) if m.get("soft_spl") is not None else None,
                "distance_to_goal": float(m.get("distance_to_goal", np.nan)), "steps": steps, "stop_called": bool(acts and acts[-1] == 0),
                "collisions": int(coll) if coll is not None else None,
                "path_length_m": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                "geodesic_S": float(ep.info.get("geodesic_distance", np.nan)), "geodesic_R": ep.info.get("geodesic_distance_R"),
                "actions": np.bincount(np.asarray(acts, int), minlength=4).tolist() if acts else [0, 0, 0, 0],
                "path_h": path.round(3).tolist(),
            })
    finally:
        env.close()
    n_ep = len(records)
    summary = {"scene": scene, "arm": tag, "run": run, "agent": agent, "n": n_ep,
               "sr": float(np.mean([r["success"] for r in records])) if n_ep else None,
               "spl": float(np.mean([r["spl"] for r in records])) if n_ep else None,
               "seconds": round(time.time() - t0, 1), "episodes": records}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    P.dump_json(summary, out_p, indent=None)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["S", "R"], required=True)
    ap.add_argument("--run", default=P.RUN_DEFAULT, help="Label of the reconstruction (arm R).")
    ap.add_argument("--agent", choices=["ddppo_depth", "ddppo_rgb", "oracle", "ddppo_depth_4plus"], required=True)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--scene_list", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import torch

    tag = P.arm_tag(args.arm, args.run)
    scenes = args.scenes or P.load_scene_list(args.scene_list)
    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")
    policy = None
    if args.agent != "oracle":
        import agents as AG

        policy = AG.build_policy(args.agent, P.CKPT_FILES[args.agent], device)
    n_fail = 0
    for i, s in enumerate(scenes, 1):
        ep_file = P.episodes_path(tag, s)
        if not ep_file.is_file():
            print(f"[{i}/{len(scenes)}] {s}: no episode file for {tag} (dropped or unexported) — skip", flush=True)
            continue
        import gzip

        with gzip.open(ep_file, "rt") as fh:
            if not json.load(fh).get("episodes"):
                print(f"[{i}/{len(scenes)}] {s}: empty episode file for {tag} (scene dropped / not navigable on this arm) — skip", flush=True)
                continue
        try:
            m = run_scene(s, tag, args.run, args.agent, policy, device, args.gpu, args.force)
            print(f"[{i}/{len(scenes)}] {tag} {args.agent} {s}: n {m['n']} SR {m['sr']} SPL {m['spl']} ({m['seconds']} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"[{i}/{len(scenes)}] {s}: FAILED {type(e).__name__}: {e}", flush=True)
            n_fail += 1
    print(f"run_agent {tag} {args.agent}: {len(scenes) - n_fail} ok, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
