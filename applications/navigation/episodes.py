"""Episodes — PointNav episodes sampled on S (the laser scan), reused on R with recorded snapping.

Sampling follows habitat-lab's `generate_pointnav_episode` rules (closest 1 m, furthest 30 m,
geodesic/euclid >= 1.1 with its stochastic rejection, island radius >= 1.5 m, 10 start retries per
target) but with a bounded draw budget (the upstream loop never returns on a scene without a compatible
pair). Everything is computed on the saved `.navmesh` files through `habitat_sim.nav.PathFinder`
(CPU, no renderer). Seeds are fixed per scene.

Reuse on R: every S episode is carried over with the same id, rotation and goal radius; start and goal
are `snap_point`-ed to R's navmesh. Categories: `runnable` (both snaps within SNAP_TOL_M horizontally
and 0.5 m vertically, finite geodesic on R), `snap_fail`, `disconnected`. R's episode file holds the
runnable episodes; `info.geodesic_distance` stays S's value (the reference path of the ORIGINAL scene,
so SPL is comparable), with R's own geodesic in `info.geodesic_distance_R`. `snap_ledger.json` records
every episode. Habitat frame (y-up) throughout — the navmeshes live there.

  python applications/navigation/episodes.py --scenes ... | --scene_list ... [--run <name>] [--n 50] [--force]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P  # noqa: E402

N_EPISODES = 50
CLOSEST_M, FURTHEST_M, RATIO_MIN = 1.0, 30.0, 1.1
RETRIES_PER_TARGET, MAX_TARGET_DRAWS = 10, 2000
ISLAND_RADIUS_LIMIT_M = 1.5
GOAL_RADIUS_M = 0.2
SNAP_TOL_M, SNAP_TOL_SENS_M, SNAP_DY_MAX_M = 0.25, 0.5, 0.5
SEED = 42


def _ratio_sample_rate(ratio: float, ratio_threshold: float) -> float:
    """habitat-lab: aggressive rejection of near-straight episodes just below the ratio threshold."""
    return 20 * (ratio - 0.98) ** 2


def load_pathfinder(navmesh: Path):
    import habitat_sim

    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(navmesh))
    if not pf.is_loaded:
        raise RuntimeError(f"navmesh failed to load: {navmesh}")
    return pf


def geodesic(pf, a, b) -> float:
    import habitat_sim

    sp = habitat_sim.ShortestPath()
    sp.requested_start = np.asarray(a, np.float32)
    sp.requested_end = np.asarray(b, np.float32)
    return float(sp.geodesic_distance) if pf.find_path(sp) else float("inf")


def compatible(pf, s, t, rng) -> tuple[bool, float, float]:
    """(ok, geodesic, euclidean) per habitat-lab's is_compatible_episode."""
    e = float(np.linalg.norm(np.asarray(s) - np.asarray(t)))
    if abs(float(s[1]) - float(t[1])) > 0.5:
        return False, float("nan"), e
    d = geodesic(pf, s, t)
    if not np.isfinite(d) or d < CLOSEST_M or d > FURTHEST_M:
        return False, d, e
    ratio = d / max(e, 1e-6)
    if ratio < RATIO_MIN and rng.random() >= _ratio_sample_rate(ratio, RATIO_MIN):
        return False, d, e
    if float(pf.island_radius(np.asarray(s, np.float32))) < ISLAND_RADIUS_LIMIT_M:
        return False, d, e
    return True, d, e


FLOOR_TOL_M = 0.6  # a start / goal must sit within this of the scan's floor height (the roof of a closed mesh is walkable too)


def floor_islands(meta: dict) -> list[tuple[int, float]]:
    """(island index, area) of the navmesh islands at floor height (export_stage flags them; roofs are excluded)."""
    return [(int(i["index"]), float(i["area_m2"])) for i in meta["navmesh"].get("islands", []) if i.get("floor")]


def random_floor_point(pf, rng, islands: list[tuple[int, float]], y0: float | None):
    """A random navigable point on a floor island (area-weighted), or anywhere if no island list is given."""
    if islands:
        w = np.array([a for _, a in islands], float)
        idx = islands[int(rng.choice(len(islands), p=w / w.sum()))][0]
        p = np.asarray(pf.get_random_navigable_point(10, idx), np.float32)
    else:
        p = np.asarray(pf.get_random_navigable_point(), np.float32)
    if y0 is not None and np.isfinite(p).all() and abs(float(p[1]) - y0) > FLOOR_TOL_M:
        return np.full(3, np.nan, np.float32)
    return p


def sample_on_S(pf, n: int, seed: int, scene_id_rel: str, islands: list[tuple[int, float]] | None = None, floor_y_h: float | None = None) -> tuple[list[dict], dict]:
    """Episodes on the FLOOR of S only. The stages are double-sided, so a closed mesh's roof is a walkable island
    of the saved navmesh, and sampling the whole navmesh would put episodes on roofs.
    Starts and goals are drawn from the floor-height islands (flagged by export_stage.py)
    and rejected if they sit more than FLOOR_TOL_M from the scan's floor height."""
    rng = np.random.default_rng(seed)
    pf.seed(seed)
    islands = islands or []
    eps, draws, drop_reason = [], 0, None
    n_radius_fail = 0
    while len(eps) < n and draws < MAX_TARGET_DRAWS:
        t = random_floor_point(pf, rng, islands, floor_y_h)
        draws += 1
        if not np.isfinite(t).all():
            continue
        if float(pf.island_radius(t)) < ISLAND_RADIUS_LIMIT_M:
            n_radius_fail += 1
            continue
        for _ in range(RETRIES_PER_TARGET):
            s = random_floor_point(pf, rng, islands, floor_y_h)
            if not np.isfinite(s).all():
                continue
            ok, d, e = compatible(pf, s, t, rng)
            if ok:
                a = rng.uniform(0, 2 * np.pi)
                eps.append({
                    "episode_id": str(len(eps)), "scene_id": scene_id_rel,
                    "start_position": s.tolist(), "start_rotation": [0.0, float(np.sin(a / 2)), 0.0, float(np.cos(a / 2))],
                    "info": {"geodesic_distance": d, "euclidean_distance": e},
                    "goals": [{"position": t.tolist(), "radius": GOAL_RADIUS_M}],
                    "shortest_paths": None, "start_room": None,
                })
                break
    if not eps:
        drop_reason = "no navigable point with island radius >= 1.5 m" if n_radius_fail == draws else "no compatible (start, goal) pair within the draw budget"
    return eps, {"target_draws": draws, "island_radius_rejections": n_radius_fail, "dropped": drop_reason}


def carry_to_R(eps_S: list[dict], pf_R, scene_id_rel_R: str, floor_y_h: float | None = None) -> tuple[list[dict], list[dict]]:
    out, ledger = [], []
    for ep in eps_S:
        s0, g0 = np.asarray(ep["start_position"], np.float32), np.asarray(ep["goals"][0]["position"], np.float32)
        s1, g1 = np.asarray(pf_R.snap_point(s0), np.float32), np.asarray(pf_R.snap_point(g0), np.float32)
        rec = {"episode_id": ep["episode_id"], "geodesic_S": ep["info"]["geodesic_distance"], "euclid_S": ep["info"]["euclidean_distance"]}
        fin = np.isfinite(s1).all() and np.isfinite(g1).all()
        if fin:
            rec["snap_start_m"] = float(np.linalg.norm((s1 - s0)[[0, 2]]))
            rec["snap_goal_m"] = float(np.linalg.norm((g1 - g0)[[0, 2]]))
            rec["dy_start_m"], rec["dy_goal_m"] = float(abs(s1[1] - s0[1])), float(abs(g1[1] - g0[1]))
            rec["island_start"], rec["island_goal"] = int(pf_R.get_island(s1)), int(pf_R.get_island(g1))
            rec["geodesic_R"] = geodesic(pf_R, s1, g1)
            # the snapped points must stay on R's floor (same frame, same floor height as S): a snap onto R's roof or a
            # furniture top is not a placement
            off_floor = floor_y_h is not None and max(abs(float(s1[1]) - floor_y_h), abs(float(g1[1]) - floor_y_h)) > FLOOR_TOL_M
            rec["off_floor_R"] = bool(off_floor)
            within = max(rec["snap_start_m"], rec["snap_goal_m"]) <= SNAP_TOL_M and max(rec["dy_start_m"], rec["dy_goal_m"]) <= SNAP_DY_MAX_M and not off_floor
            rec["within_sens_tol"] = bool(max(rec["snap_start_m"], rec["snap_goal_m"]) <= SNAP_TOL_SENS_M and max(rec["dy_start_m"], rec["dy_goal_m"]) <= SNAP_DY_MAX_M and not off_floor)
            if not within:
                rec["category"] = "snap_fail"
            elif not np.isfinite(rec["geodesic_R"]):
                rec["category"] = "disconnected"
            else:
                rec["category"] = "runnable"
        else:
            rec.update({"snap_start_m": None, "snap_goal_m": None, "geodesic_R": float("inf"), "category": "snap_fail", "within_sens_tol": False})
        rec["path_ratio_R_over_S"] = (rec["geodesic_R"] / rec["geodesic_S"]) if np.isfinite(rec.get("geodesic_R", np.inf)) else None
        ledger.append(rec)
        if rec["category"] == "runnable":
            e2 = json.loads(json.dumps(ep))
            e2["scene_id"] = scene_id_rel_R
            e2["start_position"], e2["goals"][0]["position"] = s1.tolist(), g1.tolist()
            e2["info"].update({"geodesic_distance_R": rec["geodesic_R"], "snap_start_m": rec["snap_start_m"], "snap_goal_m": rec["snap_goal_m"]})
            out.append(e2)
    return out, ledger


def write_dataset(path: Path, episodes: list[dict]) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump({"episodes": episodes}, f)
    os.replace(tmp, path)


def make_scene(scene: str, run: str, n: int, force: bool) -> dict:
    tag_R = P.arm_tag("R", run)
    ledger_p = P.EPISODES / scene / f"snap_ledger_{tag_R}.json"
    if ledger_p.is_file() and not force:
        return json.load(ledger_p.open())
    nav_S, nav_R = P.navmesh_path("S", scene), P.navmesh_path(tag_R, scene)
    meta_S = P.stage_dir("S", scene) / "meta.json"
    meta_R = P.stage_dir(tag_R, scene) / "meta.json"
    for p in (meta_S, meta_R):
        if not p.is_file():
            raise FileNotFoundError(p)
    rel = lambda tag: str(P.stage_config(tag, scene).relative_to(P.STAGES))  # noqa: E731
    s_ok = nav_S.is_file() and not json.load(meta_S.open()).get("no_floor_navmesh")
    r_ok = nav_R.is_file() and not json.load(meta_R.open()).get("no_floor_navmesh")
    if not s_ok:  # the scan itself is not navigable for the Gibson agent -> scene dropped
        write_dataset(P.episodes_path("S", scene), [])
        write_dataset(P.episodes_path(tag_R, scene), [])
        summary = {"scene": scene, "run": run, "n_S": 0, "target_draws": 0, "island_radius_rejections": 0,
                   "dropped": "no floor-level navmesh on S (not navigable for the Gibson agent)", "n_R_runnable": 0, "n_snap_fail": 0, "n_disconnected": 0, "episodes": []}
        ledger_p.parent.mkdir(parents=True, exist_ok=True)
        P.dump_json(summary, ledger_p)
        return summary
    meta_S_d = json.load(meta_S.open())
    floor_y_h = meta_S_d["navmesh"].get("floor_y_h")
    s_file = P.episodes_path("S", scene)
    if s_file.is_file() and not force:
        # S episodes are shared by every R arm: reuse the file that the first arm sampled (identical ids,
        # positions and geodesics), never re-sample for a new run
        with gzip.open(s_file, "rt") as f:
            eps_S = json.load(f).get("episodes", [])
        stats = {"target_draws": None, "island_radius_rejections": None, "dropped": None if eps_S else "no episodes in the shared S file", "s_episodes_reused": True}
    else:
        pf_S = load_pathfinder(nav_S)
        eps_S, stats = sample_on_S(pf_S, n, SEED, rel("S"), islands=floor_islands(meta_S_d), floor_y_h=floor_y_h)
        stats["floor_only"] = True
        if floor_y_h is not None:  # hard guard: no episode may leave the floor band
            off = [e["episode_id"] for e in eps_S if max(abs(e["start_position"][1] - floor_y_h), abs(e["goals"][0]["position"][1] - floor_y_h)) > FLOOR_TOL_M]
            if off:
                raise RuntimeError(f"{scene}: {len(off)} sampled episodes are off the floor band: {off[:10]}")
        write_dataset(s_file, eps_S)
    summary = {"scene": scene, "run": run, "n_S": len(eps_S), **stats}
    if eps_S and not r_ok:  # S navigable, R not: every episode is unrunnable on R (a reconstruction failure)
        write_dataset(P.episodes_path(tag_R, scene), [])
        ledger = [{"episode_id": ep["episode_id"], "geodesic_S": ep["info"]["geodesic_distance"], "euclid_S": ep["info"]["euclidean_distance"],
                   "snap_start_m": None, "snap_goal_m": None, "geodesic_R": float("inf"), "category": "snap_fail", "within_sens_tol": False,
                   "path_ratio_R_over_S": None} for ep in eps_S]
        geo = np.array([r["geodesic_S"] for r in ledger])
        summary.update({"r_no_floor_navmesh": True, "n_R_runnable": 0, "n_snap_fail": len(ledger), "n_disconnected": 0, "n_runnable_at_0p5m": 0,
                        "geodesic_S_median_m": float(np.median(geo)), "n_hard_gt5m": int((geo > 5).sum()), "path_ratio_median": None, "episodes": ledger})
    elif eps_S:
        pf_R = load_pathfinder(nav_R)
        eps_R, ledger = carry_to_R(eps_S, pf_R, rel(tag_R), floor_y_h=floor_y_h)
        write_dataset(P.episodes_path(tag_R, scene), eps_R)
        cats = [r["category"] for r in ledger]
        geo = np.array([r["geodesic_S"] for r in ledger])
        ratios = np.array([r["path_ratio_R_over_S"] for r in ledger if r["path_ratio_R_over_S"] is not None])
        summary.update({
            "n_R_runnable": cats.count("runnable"), "n_snap_fail": cats.count("snap_fail"), "n_disconnected": cats.count("disconnected"),
            "n_runnable_at_0p5m": sum(1 for r in ledger if r["within_sens_tol"] and np.isfinite(r.get("geodesic_R", np.inf))),
            "geodesic_S_median_m": float(np.median(geo)), "n_hard_gt5m": int((geo > 5).sum()),
            "path_ratio_median": float(np.median(ratios)) if len(ratios) else None,
            "episodes": ledger,
        })
    else:
        write_dataset(P.episodes_path(tag_R, scene), [])
        summary.update({"n_R_runnable": 0, "n_snap_fail": 0, "n_disconnected": 0, "episodes": []})
    ledger_p.parent.mkdir(parents=True, exist_ok=True)
    P.dump_json(summary, ledger_p)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=P.RUN_DEFAULT, help="Label of the reconstruction (arm R).")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--scene_list", default=None)
    ap.add_argument("--n", type=int, default=N_EPISODES)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    scenes = args.scenes or P.load_scene_list(args.scene_list)
    n_fail = 0
    for i, s in enumerate(scenes, 1):
        if not (P.stage_dir(P.arm_tag("R", args.run), s) / "meta.json").is_file():
            print(f"[{i}/{len(scenes)}] {s}: no R stage (no reconstruction for this scene) — skip", flush=True)
            continue
        try:
            m = make_scene(s, args.run, args.n, args.force)
            print(f"[{i}/{len(scenes)}] {s}: S {m['n_S']} episodes (draws {m['target_draws']}), R runnable {m.get('n_R_runnable')} "
                  f"snap_fail {m.get('n_snap_fail')} disconnected {m.get('n_disconnected')}, geo median {m.get('geodesic_S_median_m')}, "
                  f"path ratio median {m.get('path_ratio_median')}" + (f" — DROPPED: {m['dropped']}" if m.get("dropped") else ""), flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"[{i}/{len(scenes)}] {s}: FAILED {type(e).__name__}: {e}", flush=True)
            n_fail += 1
    print(f"episodes: {len(scenes) - n_fail} ok, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
