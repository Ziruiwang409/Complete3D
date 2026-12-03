"""Map metrics — map-level comparison of the S and R navmeshes of one scene (the maps the agents walk on).

One shared 5 cm top-down raster in the habitat frame (x_h, z_h) over the union of both navmesh bounds,
at S's floor height; a cell is navigable on an arm iff `PathFinder.is_navigable` says so there.
  IoU, precision_R (1 - P = PHANTOM free space: navigable on R only), recall_R (1 - R = LOST free space:
  navigable on S only); hole attribution — S-floor cells = S mesh vertices within ±10 cm of the floor;
  S-hole = cells inside the 0.5 m morphological closing of (S_nav ∪ S_floor) that have no S floor
  geometry and are not S-navigable; phantom ∩ S-hole = HOLE-FILLED (the scan had no floor there),
  phantom \\ S-hole = HALLUCINATED (the scan had floor/obstacle there); connectivity — islands per arm,
  largest-island share, same-island agreement of random S pairs on R, fraction of S episodes with a
  finite geodesic on R; shortest-path ratio geodesic_R / geodesic_S from the snap ledger.

  python applications/navigation/map_metrics.py --scenes ... [--run <name>] [--force]
Output: <NAV_OUT>/results/<run>/<scene>/map_metrics.json + navmesh_overlay.png (white both, red S-only, blue
phantom-hallucinated, green phantom-hole-filled).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P  # noqa: E402

CELL_M = 0.05
FLOOR_BAND_M = 0.10
CLOSING_M = 0.5
N_PAIRS = 1000
SEED = 0


def load_pf(navmesh: Path):
    import habitat_sim

    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(navmesh))
    assert pf.is_loaded, navmesh
    return pf


def raster(pf, xs: np.ndarray, zs: np.ndarray, y0: float) -> np.ndarray:
    out = np.zeros((len(zs), len(xs)), bool)
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            out[i, j] = pf.is_navigable(np.array([x, y0, z], np.float32), 0.5)
    return out


def floor_raster(glb_S: Path, xs: np.ndarray, zs: np.ndarray, floor_z_laser: float) -> np.ndarray:
    import trimesh

    m = trimesh.load(str(glb_S), force="mesh", process=False)
    v = np.asarray(m.vertices)
    near = np.abs(v[:, 2] - floor_z_laser) < FLOOR_BAND_M
    vh = P.laser_to_habitat(v[near])
    j = np.round((vh[:, 0] - xs[0]) / CELL_M).astype(int)
    i = np.round((vh[:, 2] - zs[0]) / CELL_M).astype(int)
    ok = (i >= 0) & (i < len(zs)) & (j >= 0) & (j < len(xs))
    out = np.zeros((len(zs), len(xs)), bool)
    out[i[ok], j[ok]] = True
    return out


def connectivity_pairs(pf_S, pf_R, n: int, seed: int) -> dict:
    import habitat_sim

    rng = np.random.default_rng(seed)
    pf_S.seed(seed)
    same_R, fin_R, tried = 0, 0, 0
    for _ in range(n):
        a = np.asarray(pf_S.get_random_navigable_point(), np.float32)
        b = np.asarray(pf_S.get_random_navigable_point(), np.float32)
        if not (np.isfinite(a).all() and np.isfinite(b).all()) or pf_S.get_island(a) != pf_S.get_island(b):
            continue
        tried += 1
        a2, b2 = np.asarray(pf_R.snap_point(a), np.float32), np.asarray(pf_R.snap_point(b), np.float32)
        if not (np.isfinite(a2).all() and np.isfinite(b2).all()):
            continue
        if pf_R.get_island(a2) == pf_R.get_island(b2):
            same_R += 1
        sp = habitat_sim.ShortestPath()
        sp.requested_start, sp.requested_end = a2, b2
        if pf_R.find_path(sp) and np.isfinite(sp.geodesic_distance):
            fin_R += 1
    return {"n_pairs_S_same_island": tried, "frac_same_island_on_R": same_R / tried if tried else None, "frac_connected_on_R": fin_R / tried if tried else None}


def scene_metrics(scene: str, run: str, force: bool) -> dict:
    tag_R = P.arm_tag("R", run)
    out_dir = P.RESULTS / run / scene
    out_p = out_dir / "map_metrics.json"
    if out_p.is_file() and not force:
        return json.load(out_p.open())
    meta_S = json.load((P.stage_dir("S", scene) / "meta.json").open())
    meta_R = json.load((P.stage_dir(tag_R, scene) / "meta.json").open())
    if meta_S.get("no_floor_navmesh") or meta_R.get("no_floor_navmesh"):
        m = {"scene": scene, "run": run, "skipped": "no floor-level navmesh on " + ("S" if meta_S.get("no_floor_navmesh") else "R"),
             "s_no_floor_navmesh": bool(meta_S.get("no_floor_navmesh")), "r_no_floor_navmesh": bool(meta_R.get("no_floor_navmesh")),
             "iou": None if meta_S.get("no_floor_navmesh") else 0.0, "recall_R": None if meta_S.get("no_floor_navmesh") else 0.0}
        for key in ("recon", "icp"):
            if key in meta_R:
                m[key] = meta_R[key]
        out_dir.mkdir(parents=True, exist_ok=True)
        P.dump_json(m, out_p)
        return m
    pf_S, pf_R = load_pf(P.navmesh_path("S", scene)), load_pf(P.navmesh_path(tag_R, scene))
    y0 = float(meta_S["navmesh"]["floor_y_h"])
    lo = np.minimum(pf_S.get_bounds()[0], pf_R.get_bounds()[0])
    hi = np.maximum(pf_S.get_bounds()[1], pf_R.get_bounds()[1])
    xs = np.arange(lo[0] - CELL_M, hi[0] + 2 * CELL_M, CELL_M)
    zs = np.arange(lo[2] - CELL_M, hi[2] + 2 * CELL_M, CELL_M)
    S, R = raster(pf_S, xs, zs, y0), raster(pf_R, xs, zs, y0)
    floor = floor_raster(P.stage_dir("S", scene) / f"{scene}.glb", xs, zs, floor_z_laser=y0)
    from scipy import ndimage

    k = int(round(CLOSING_M / CELL_M))
    disk = (np.add.outer(np.arange(-k, k + 1) ** 2, np.arange(-k, k + 1) ** 2) <= k * k)
    interior = ndimage.binary_closing(S | floor, structure=disk, iterations=1)
    hole = interior & ~floor & ~S
    both, phantom, lost = S & R, R & ~S, S & ~R
    filled, halluc = phantom & hole, phantom & ~hole
    a = CELL_M * CELL_M
    m = {
        "scene": scene, "run": run, "cell_m": CELL_M, "floor_y_h": y0, "grid": [int(len(zs)), int(len(xs))],
        "area_S_m2": float(S.sum() * a), "area_R_m2": float(R.sum() * a),
        "navigable_area_S_pf_m2": meta_S["navmesh"]["navigable_area_m2"], "navigable_area_R_pf_m2": meta_R["navmesh"]["navigable_area_m2"],
        "iou": float(both.sum() / max((S | R).sum(), 1)),
        "precision_R": float(both.sum() / max(R.sum(), 1)), "recall_R": float(both.sum() / max(S.sum(), 1)),
        "phantom_frac_of_R": float(phantom.sum() / max(R.sum(), 1)), "lost_frac_of_S": float(lost.sum() / max(S.sum(), 1)),
        "phantom_m2": float(phantom.sum() * a), "lost_m2": float(lost.sum() * a),
        "hole_filled_m2": float(filled.sum() * a), "hallucinated_m2": float(halluc.sum() * a),
        "hole_filled_frac_of_phantom": float(filled.sum() / max(phantom.sum(), 1)),
        "s_hole_m2": float(hole.sum() * a),
        "islands_S": meta_S["navmesh"]["num_islands_floor"], "islands_R": meta_R["navmesh"]["num_islands_floor"], "islands_R_all": meta_R["navmesh"]["num_islands"],
        "largest_island_share_S": meta_S["navmesh"]["largest_island_share"], "largest_island_share_R": meta_R["navmesh"]["largest_island_share"],
        **connectivity_pairs(pf_S, pf_R, N_PAIRS, SEED),
    }
    ledger_p = P.EPISODES / scene / f"snap_ledger_{tag_R}.json"
    if ledger_p.is_file():
        led = json.load(ledger_p.open())
        eps = led.get("episodes", [])
        ratios = np.array([e["path_ratio_R_over_S"] for e in eps if e.get("path_ratio_R_over_S") is not None])
        m.update({"n_episodes_S": len(eps), "frac_episodes_connected_on_R": (sum(1 for e in eps if e["category"] != "disconnected" and np.isfinite(e.get("geodesic_R", np.inf))) / len(eps)) if eps else None,
                  "frac_episodes_runnable_on_R": (sum(1 for e in eps if e["category"] == "runnable") / len(eps)) if eps else None,
                  "path_ratio_median": float(np.median(ratios)) if len(ratios) else None,
                  "path_ratio_mean": float(np.mean(ratios)) if len(ratios) else None,
                  "path_ratio_frac_below_1": float((ratios < 0.99).mean()) if len(ratios) else None,
                  "path_ratio_frac_above_1p1": float((ratios > 1.1).mean()) if len(ratios) else None})
    for key in ("recon", "icp"):
        if key in meta_R:
            m[key] = meta_R[key]
    out_dir.mkdir(parents=True, exist_ok=True)
    P.dump_json(m, out_p)
    import imageio.v2 as imageio

    img = np.zeros((len(zs), len(xs), 3), np.uint8)
    img[both] = 255
    img[lost] = (220, 60, 60)
    img[halluc] = (60, 90, 230)
    img[filled] = (60, 200, 90)
    imageio.imwrite(str(out_dir / "navmesh_overlay.png"), img[::-1])
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=P.RUN_DEFAULT, help="Label of the reconstruction (arm R).")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--scene_list", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    scenes = args.scenes or P.load_scene_list(args.scene_list)
    n_fail = 0
    for i, s in enumerate(scenes, 1):
        if not (P.stage_dir(P.arm_tag("R", args.run), s) / "meta.json").is_file() or not (P.stage_dir("S", s) / "meta.json").is_file():
            print(f"[{i}/{len(scenes)}] {s}: stage meta missing — skip", flush=True)
            continue
        try:
            m = scene_metrics(s, args.run, args.force)
            if m.get("skipped"):
                print(f"[{i}/{len(scenes)}] {s}: {m['skipped']}", flush=True)
                continue
            print(f"[{i}/{len(scenes)}] {s}: IoU {m['iou']:.3f} P {m['precision_R']:.3f} R {m['recall_R']:.3f} | phantom {m['phantom_m2']:.1f} m² "
                  f"(hole-filled {m['hole_filled_frac_of_phantom']:.2f}) lost {m['lost_m2']:.1f} m² | islands {m['islands_S']}/{m['islands_R']} "
                  f"| connected on R {m.get('frac_episodes_connected_on_R')} | path ratio median {m.get('path_ratio_median')}", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"[{i}/{len(scenes)}] {s}: FAILED {type(e).__name__}: {e}", flush=True)
            n_fail += 1
    print(f"map_metrics: {len(scenes) - n_fail} ok, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
