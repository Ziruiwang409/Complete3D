"""Report — SR / SPL of each frozen agent on S vs R, map-level explanation, per-scene ledger.

Primary R aggregation: over ALL S episodes — an episode that is not runnable on R (start/goal snap failed
or disconnected) counts as a failure (success 0, SPL 0). Secondary: over the runnable episodes only.
Scene means first, then the mean over scenes; the 95 % CI of Δ = R − S is a paired bootstrap over scenes.

  python applications/navigation/report.py --run <name> [--scene_list ...]
Writes <NAV_OUT>/results/<run>/{report.md, report.json, ledger.csv}.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P  # noqa: E402

AGENTS = ["ddppo_depth", "ddppo_rgb", "oracle"]
AGENT_LABEL = {"ddppo_depth": "DD-PPO depth (ResNet50, Gibson 2+)", "ddppo_rgb": "DD-PPO RGB (SE-ResNeXt50, Gibson 2+ & MP3D)", "oracle": "oracle shortest-path follower (navmesh only)"}
HARD_M = 5.0


def boot_ci(a: np.ndarray, b: np.ndarray, B: int = 4000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    if n == 0:
        return [float("nan"), float("nan")]
    d = np.array([(b[i] - a[i]).mean() for i in (rng.integers(0, n, n) for _ in range(B))])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def load(run: str, scenes: list[str]):
    tag_R = P.arm_tag("R", run)
    data = {}
    for s in scenes:
        d = {"agents": {}, "map": None, "ledger": None}
        mp = P.RESULTS / run / s / "map_metrics.json"
        if mp.is_file():
            d["map"] = json.load(mp.open())
        lp = P.EPISODES / s / f"snap_ledger_{tag_R}.json"
        if lp.is_file():
            d["ledger"] = json.load(lp.open())
        for ag in AGENTS:
            pS, pR = P.results_path(run, s, "S", ag), P.results_path(run, s, tag_R, ag)
            if pS.is_file():
                d["agents"][ag] = {"S": json.load(pS.open()), "R": json.load(pR.open()) if pR.is_file() else None}
        if d["agents"]:
            data[s] = d
    return data


def agent_table(data: dict, ag: str, hard_only: bool = False) -> dict:
    rows = []
    for s, d in data.items():
        if ag not in d["agents"] or d["ledger"] is None:
            continue
        S = {r["episode_id"]: r for r in d["agents"][ag]["S"]["episodes"]}
        R = {r["episode_id"]: r for r in (d["agents"][ag]["R"] or {"episodes": []})["episodes"]}
        led = {e["episode_id"]: e for e in d["ledger"].get("episodes", [])}
        ids = [i for i in S if (not hard_only or S[i]["geodesic_S"] > HARD_M)]
        if not ids:
            continue
        sr_S = np.mean([S[i]["success"] for i in ids])
        spl_S = np.mean([S[i]["spl"] for i in ids])
        # primary: every S episode; non-runnable on R = failure
        sr_R = np.mean([R[i]["success"] if i in R else 0.0 for i in ids])
        spl_R = np.mean([R[i]["spl"] if i in R else 0.0 for i in ids])
        run_ids = [i for i in ids if i in R]
        sr_R2 = np.mean([R[i]["success"] for i in run_ids]) if run_ids else np.nan
        spl_R2 = np.mean([R[i]["spl"] for i in run_ids]) if run_ids else np.nan
        sr_S2 = np.mean([S[i]["success"] for i in run_ids]) if run_ids else np.nan
        spl_S2 = np.mean([S[i]["spl"] for i in run_ids]) if run_ids else np.nan
        rows.append({"scene": s, "n": len(ids), "n_runnable": len(run_ids), "sr_S": sr_S, "spl_S": spl_S, "sr_R": sr_R, "spl_R": spl_R,
                     "sr_R_runnable": sr_R2, "spl_R_runnable": spl_R2, "sr_S_runnable": sr_S2, "spl_S_runnable": spl_S2,
                     "soft_spl_S": np.mean([S[i].get("soft_spl") or 0 for i in ids]), "soft_spl_R": np.mean([(R[i].get("soft_spl") or 0) if i in R else 0 for i in ids]),
                     "dtg_S": np.mean([S[i]["distance_to_goal"] for i in ids]), "dtg_R": np.mean([R[i]["distance_to_goal"] for i in run_ids]) if run_ids else np.nan,
                     "n_unrunnable": sum(1 for i in ids if i not in R),
                     "cat_counts": {c: sum(1 for i in ids if led.get(i, {}).get("category") == c) for c in ("runnable", "snap_fail", "disconnected")}})
    if not rows:
        return {"n_scenes": 0}
    A = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    out = {"agent": ag, "label": AGENT_LABEL.get(ag, ag), "hard_only": hard_only, "n_scenes": len(rows), "n_episodes": int(A("n").sum()),
           "n_unrunnable": int(A("n_unrunnable").sum()),
           "SR_S": float(A("sr_S").mean()), "SR_R": float(A("sr_R").mean()), "SPL_S": float(A("spl_S").mean()), "SPL_R": float(A("spl_R").mean()),
           "softSPL_S": float(A("soft_spl_S").mean()), "softSPL_R": float(A("soft_spl_R").mean()),
           "dSR": float((A("sr_R") - A("sr_S")).mean()), "dSPL": float((A("spl_R") - A("spl_S")).mean()),
           "dSR_ci95": boot_ci(A("sr_S"), A("sr_R")), "dSPL_ci95": boot_ci(A("spl_S"), A("spl_R")),
           "SR_R_runnable": float(np.nanmean(A("sr_R_runnable"))), "SPL_R_runnable": float(np.nanmean(A("spl_R_runnable"))),
           "SR_S_runnable": float(np.nanmean(A("sr_S_runnable"))), "SPL_S_runnable": float(np.nanmean(A("spl_S_runnable"))),
           "DTG_S": float(A("dtg_S").mean()), "DTG_R": float(np.nanmean(A("dtg_R"))), "per_scene": rows}
    return out


def fmt(x, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=P.RUN_DEFAULT, help="Label of the reconstruction (arm R).")
    ap.add_argument("--scene_list", default=None)
    args = ap.parse_args()
    run = args.run
    scenes = P.load_scene_list(args.scene_list)
    data = load(run, scenes)
    types = json.load(P.SCENE_TYPES.open()) if P.SCENE_TYPES is not None and P.SCENE_TYPES.is_file() else {}
    tables = {ag: agent_table(data, ag) for ag in AGENTS}
    hard = {ag: agent_table(data, ag, hard_only=True) for ag in AGENTS}
    maps = [d["map"] for d in data.values() if d["map"]]
    med = lambda k: float(np.nanmedian([m[k] for m in maps if m.get(k) is not None])) if maps else float("nan")  # noqa: E731
    map_summary = {k: med(k) for k in ("iou", "precision_R", "recall_R", "phantom_m2", "lost_m2", "hole_filled_frac_of_phantom", "hallucinated_m2",
                                         "path_ratio_median", "frac_episodes_connected_on_R", "frac_same_island_on_R", "largest_island_share_S", "largest_island_share_R")}
    map_summary["n_scenes"] = len(maps)
    map_summary["islands_S_median"], map_summary["islands_R_median"] = med("islands_S"), med("islands_R")
    # per-scene ledger + correlations (depth agent)
    ledger = []
    dep = {r["scene"]: r for r in tables["ddppo_depth"].get("per_scene", [])}
    orc = {r["scene"]: r for r in tables["oracle"].get("per_scene", [])}
    rgb = {r["scene"]: r for r in tables["ddppo_rgb"].get("per_scene", [])}
    for s, d in data.items():
        m = d["map"] or {}
        rec = {"scene": s, "type": types.get(s, ""), "n_episodes": dep.get(s, {}).get("n"), "n_runnable_R": dep.get(s, {}).get("n_runnable"),
               "chamfer": (m.get("recon") or {}).get("chamfer"), "fscore": (m.get("recon") or {}).get("fscore"),
               "icp_t_cm": 100 * (m.get("icp") or {}).get("translation_m", np.nan) if m.get("icp") else None, "icp_pass": (m.get("icp") or {}).get("pass"),
               "iou": m.get("iou"), "precision_R": m.get("precision_R"), "recall_R": m.get("recall_R"), "phantom_m2": m.get("phantom_m2"),
               "hole_filled_frac": m.get("hole_filled_frac_of_phantom"), "hallucinated_m2": m.get("hallucinated_m2"), "lost_m2": m.get("lost_m2"),
               "path_ratio_median": m.get("path_ratio_median"), "connected_on_R": m.get("frac_episodes_connected_on_R"),
               "islands_S": m.get("islands_S"), "islands_R": m.get("islands_R")}
        for ag, tab in (("depth", dep), ("rgb", rgb), ("oracle", orc)):
            r = tab.get(s, {})
            rec.update({f"sr_S_{ag}": r.get("sr_S"), f"sr_R_{ag}": r.get("sr_R"), f"spl_S_{ag}": r.get("spl_S"), f"spl_R_{ag}": r.get("spl_R"),
                        f"dspl_{ag}": (r["spl_R"] - r["spl_S"]) if r else None})
        ledger.append(rec)
    corr = {}
    try:
        from scipy.stats import spearmanr

        keys = {"1-iou": lambda r: 1 - r["iou"] if r["iou"] is not None else None, "phantom_m2": lambda r: r["phantom_m2"], "hallucinated_m2": lambda r: r["hallucinated_m2"],
                "lost_m2": lambda r: r["lost_m2"], "path_ratio_median": lambda r: r["path_ratio_median"], "dspl_oracle": lambda r: r["dspl_oracle"],
                "icp_t_cm": lambda r: r["icp_t_cm"], "chamfer": lambda r: r["chamfer"], "connected_on_R": lambda r: r["connected_on_R"]}
        for k, f in keys.items():
            pairs = [(f(r), r["dspl_depth"]) for r in ledger if r["dspl_depth"] is not None and f(r) is not None and np.isfinite(f(r))]
            if len(pairs) >= 5:
                x, y = zip(*pairs)
                rho, p = spearmanr(x, y)
                corr[k] = {"rho": float(rho), "p": float(p), "n": len(pairs)}
    except Exception as e:  # noqa: BLE001
        corr["error"] = str(e)
    gains = sorted([r for r in ledger if r["dspl_depth"] is not None and r["dspl_depth"] > 0.05], key=lambda r: -r["dspl_depth"])
    losses = sorted([r for r in ledger if r["dspl_depth"] is not None], key=lambda r: r["dspl_depth"])[:10]
    out_dir = P.RESULTS / run
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"run": run, "note": "Arms S (laser scan) and R (reconstruction); same episodes, same frozen agents.",
              "agents": {ag: {k: v for k, v in t.items() if k != "per_scene"} for ag, t in tables.items()},
              "agents_hard_gt5m": {ag: {k: v for k, v in t.items() if k != "per_scene"} for ag, t in hard.items()},
              "map": map_summary, "correlations_dSPL_depth": corr, "R_better": gains[:15], "R_worse": losses, "ledger": ledger}
    P.dump_json(report, out_dir / "report.json")
    with (out_dir / "ledger.csv").open("w", newline="") as f:
        if ledger:
            w = csv.DictWriter(f, fieldnames=list(ledger[0].keys()))
            w.writeheader()
            w.writerows(ledger)
    L = [f"# PointNav in Habitat: laser scan (S) vs reconstruction (R), run `{run}`", "", report["note"], "",
         "| agent | n scenes | n episodes (unrunnable on R) | SR_S | SR_R | ΔSR [95 % CI] | SPL_S | SPL_R | ΔSPL [95 % CI] | SR_R / SPL_R runnable-only | DTG_S / DTG_R (m) |",
         "|---|---:|---:|---:|---:|---|---:|---:|---|---|---|"]
    for ag in AGENTS:
        t = tables[ag]
        if t.get("n_scenes"):
            L.append(f"| {t['label']} | {t['n_scenes']} | {t['n_episodes']} ({t['n_unrunnable']}) | {fmt(t['SR_S'])} | {fmt(t['SR_R'])} | {100*t['dSR']:+.1f} [{100*t['dSR_ci95'][0]:+.1f}, {100*t['dSR_ci95'][1]:+.1f}] | "
                     f"{fmt(t['SPL_S'])} | {fmt(t['SPL_R'])} | {100*t['dSPL']:+.1f} [{100*t['dSPL_ci95'][0]:+.1f}, {100*t['dSPL_ci95'][1]:+.1f}] | {fmt(t['SR_R_runnable'])} / {fmt(t['SPL_R_runnable'])} | {t['DTG_S']:.2f} / {t['DTG_R']:.2f} |")
    L += ["", f"Hard slice (geodesic > {HARD_M:.0f} m):", "", "| agent | n scenes | n episodes | SR_S | SR_R | SPL_S | SPL_R | ΔSPL [95 % CI] |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for ag in AGENTS:
        t = hard[ag]
        if t.get("n_scenes"):
            L.append(f"| {t['label']} | {t['n_scenes']} | {t['n_episodes']} | {fmt(t['SR_S'])} | {fmt(t['SR_R'])} | {fmt(t['SPL_S'])} | {fmt(t['SPL_R'])} | {100*t['dSPL']:+.1f} [{100*t['dSPL_ci95'][0]:+.1f}, {100*t['dSPL_ci95'][1]:+.1f}] |")
    ms = map_summary
    L += ["", f"## Map level (medians over {ms['n_scenes']} scenes)", "",
          f"- navigable-area IoU {ms['iou']:.3f}; precision_R {ms['precision_R']:.3f} (phantom free space {100*(1-ms['precision_R']):.1f} % of R, median {ms['phantom_m2']:.1f} m², of which hole-filled {100*ms['hole_filled_frac_of_phantom']:.0f} %); recall_R {ms['recall_R']:.3f} (lost free space {100*(1-ms['recall_R']):.1f} % of S, median {ms['lost_m2']:.1f} m²)",
          f"- islands S / R median {ms['islands_S_median']:.0f} / {ms['islands_R_median']:.0f}; largest-island share {ms['largest_island_share_S']:.2f} / {ms['largest_island_share_R']:.2f}; S episodes connected on R {100*ms['frac_episodes_connected_on_R']:.1f} %; random same-island S pairs same-island on R {100*ms['frac_same_island_on_R']:.1f} %",
          f"- shortest-path ratio geodesic_R / geodesic_S median {ms['path_ratio_median']:.3f} (< 1 = holes filled, > 1 = detours)",
          "", "## What explains ΔSPL (depth agent), Spearman ρ over scenes", ""]
    for k, v in corr.items():
        if isinstance(v, dict):
            L.append(f"- {k}: ρ = {v['rho']:+.2f} (p = {v['p']:.3f}, n = {v['n']})")
    L += ["", "## R > S scenes (depth ΔSPL > +5 pp)", "", "| scene | type | ΔSPL | hole-filled frac of phantom | phantom m² | lost m² | path ratio | IoU |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in gains[:15]:
        L.append(f"| {r['scene']} | {r['type']} | {100*r['dspl_depth']:+.1f} | {fmt(r['hole_filled_frac'])} | {r['phantom_m2']:.1f} | {r['lost_m2']:.1f} | {fmt(r['path_ratio_median'], False)} | {fmt(r['iou'], False)} |")
    L += ["", "## Worst R < S scenes (depth ΔSPL)", "", "| scene | type | ΔSPL | unrunnable on R | hallucinated m² | lost m² | path ratio | IoU | ICP t (cm) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in losses:
        L.append(f"| {r['scene']} | {r['type']} | {100*r['dspl_depth']:+.1f} | {(r['n_episodes'] or 0) - (r['n_runnable_R'] or 0)} | {r['hallucinated_m2']:.1f} | {r['lost_m2']:.1f} | {fmt(r['path_ratio_median'], False)} | {fmt(r['iou'], False)} | {fmt((r['icp_t_cm'] or 0)/100*100, False) if r['icp_t_cm'] is not None else '—'} |")
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out_dir}/report.md, report.json, ledger.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
