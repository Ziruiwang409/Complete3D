"""Stage export — one Habitat stage per (scene, arm), produced by the same recipe for both arms.

Arms: S = the laser scan of the scene, R = a reconstruction of the same scene.

  <NAV_OUT>/stages/<S | R_<run>>/<scene>/
      <scene>.glb                  clean vertex-coloured mesh (xyz + rgb; R cropped to S's bounding box + 0.5 m
                                   and decimated to S's face count so density and cost match)
      <scene>.stage_config.json    render / collision / nav asset, up=[0,0,1] front=[0,1,0], flat shading
      <scene>.navmesh              recast navmesh with the Gibson PointNav agent (radius 0.1 m, height 1.5 m,
                                   max climb 0.2 m, max slope 45 deg)
      meta.json                    face counts, navmesh statistics, floor height, alignment check
      topdown.png                  navmesh top-down view at the floor height

Alignment is checked, never fitted: both arms must already be in the frame of the laser scan.
Point-to-plane ICP from identity between R and S is recorded, and a scene whose ICP moves by more than
5 cm or 1 deg is flagged (`icp.pass == false`). Skips scenes whose meta.json exists (--force to redo).
Needs habitat-sim, trimesh, open3d; CPU only (no renderer).

  python applications/navigation/export_stage.py --arm S [--scene_list ...]
  python applications/navigation/export_stage.py --arm R --run <name> [--scenes ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P  # noqa: E402

NAVMESH = dict(cell_size=0.05, cell_height=0.2, agent_height=1.5, agent_radius=0.1, agent_max_climb=0.2, agent_max_slope=45.0)
ICP_T_MAX_M, ICP_ROT_MAX_DEG = 0.05, 1.0  # flag threshold on the 5 cm-radius ICP (drift of the reconstruction itself)
CROP_MARGIN_M = 0.5


# ---------------------------------------------------------------- mesh handling (laser frame)
def load_clean_mesh(path: Path) -> trimesh.Trimesh:
    """xyz + rgb only (drops metallic / roughness / alpha vertex attributes); geometry untouched."""
    m = trimesh.load(str(path), force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float32)
    f = np.asarray(m.faces, dtype=np.int64)
    vc = getattr(m.visual, "vertex_colors", None)
    if vc is None or len(vc) != len(v):
        rgb = np.full((len(v), 3), 128, np.uint8)
    else:
        rgb = np.asarray(vc)[:, :3].astype(np.uint8)
    out = trimesh.Trimesh(vertices=v, faces=f, process=False)
    out.visual.vertex_colors = np.c_[rgb, np.full((len(v), 1), 255, np.uint8)]
    return out


def crop_to_bbox(mesh: trimesh.Trimesh, lo: np.ndarray, hi: np.ndarray) -> tuple[trimesh.Trimesh, float]:
    c = mesh.triangles_center
    keep = np.all((c >= lo) & (c <= hi), axis=1)
    if keep.all():
        return mesh, 0.0
    sub = mesh.submesh([np.flatnonzero(keep)], append=True, repair=False)
    return sub, float(1.0 - keep.mean())


def decimate_to(mesh: trimesh.Trimesh, n_faces: int) -> trimesh.Trimesh:
    """Quadric decimation keeping vertex colours (open3d); no-op if already at or below n_faces."""
    if len(mesh.faces) <= n_faces:
        return mesh
    import open3d as o3d

    om = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, np.int32)),
    )
    om.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0)
    if len(mesh.faces) > 3 * n_faces:
        # quadric decimation of a 9 M-face mesh needs ~50 GB; a 1 cm vertex-clustering pre-pass (far below the
        # 5 cm navmesh cell and the 256² sensors) brings it to a few M faces cheaply first
        om = om.simplify_vertex_clustering(voxel_size=0.01, contraction=o3d.geometry.SimplificationContraction.Average)
        om.remove_unreferenced_vertices()
    om = om.simplify_quadric_decimation(target_number_of_triangles=int(n_faces))
    om.remove_unreferenced_vertices()
    out = trimesh.Trimesh(vertices=np.asarray(om.vertices), faces=np.asarray(om.triangles), process=False)
    cols = (np.asarray(om.vertex_colors) * 255).round().clip(0, 255).astype(np.uint8)
    out.visual.vertex_colors = np.c_[cols, np.full((len(cols), 1), 255, np.uint8)]
    return out


def write_glb(mesh: trimesh.Trimesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path), file_type="glb")


def write_stage_config(stage_path: Path, asset_name: str, nav_name: str | None) -> None:
    cfg = {
        "render_asset": asset_name,
        "collision_asset": asset_name,
        "up": [0.0, 0.0, 1.0],
        "front": [0.0, 1.0, 0.0],
        "shader_type": "flat",
        "units_to_meters": 1.0,
    }
    if nav_name:
        cfg["nav_asset"] = nav_name
    stage_path.write_text(json.dumps(cfg, indent=1))


# ---------------------------------------------------------------- habitat side (habitat frame)
def navmesh_settings():
    import habitat_sim

    ns = habitat_sim.NavMeshSettings()
    ns.set_defaults()
    for k, v in NAVMESH.items():
        setattr(ns, k, v)
    ns.include_static_objects = False
    return ns


def make_sim(stage_cfg: Path, renderer: bool = False, gpu: int = 0, sensors: bool = False):
    import habitat_sim

    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = str(stage_cfg)
    cfg.scene_dataset_config_file = "default"
    cfg.gpu_device_id = gpu
    cfg.create_renderer = renderer
    cfg.enable_physics = False
    agent = habitat_sim.agent.AgentConfiguration()
    agent.height, agent.radius = NAVMESH["agent_height"], NAVMESH["agent_radius"]
    specs = []
    if sensors:
        for uuid, st in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
            s = habitat_sim.CameraSensorSpec()
            s.uuid, s.sensor_type = uuid, st
            s.resolution = [256, 256]
            s.position = [0.0, 1.25, 0.0]
            s.hfov = 90
            specs.append(s)
    agent.sensor_specifications = specs
    return habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))


FLOOR_BAND_M = (-0.3, 0.6)  # navmesh y relative to the scan's floor surface that counts as "the floor"


def compute_navmesh(stage_cfg: Path, out: Path | None, floor_ref_y_h: float, seed: int = 0, pts_per_island: int = 40) -> dict:
    """Recompute (and save) the navmesh for a stage; statistics restricted to the islands that sit at the
    scan's floor height (closed reconstructed meshes also expose a walkable roof, which must not count)."""
    sim = make_sim(stage_cfg, renderer=False)
    try:
        ok = sim.recompute_navmesh(sim.pathfinder, navmesh_settings())
        if not ok or not sim.pathfinder.is_loaded:
            return {"ok": False, "navigable_area_m2": 0.0, "navigable_area_floor_m2": 0.0, "num_islands": 0, "num_islands_floor": 0}
        pf = sim.pathfinder
        sim.seed(seed)
        n_isl = int(pf.num_islands)
        islands = []
        for i in range(n_isl):
            pts = np.array([pf.get_random_navigable_point(10, i) for _ in range(pts_per_island)])
            pts = pts[np.isfinite(pts).all(1)]
            y = float(np.median(pts[:, 1])) if len(pts) else float("nan")
            islands.append({"index": i, "area_m2": float(pf.island_area(i)), "y_h": y,
                            "floor": bool(np.isfinite(y) and FLOOR_BAND_M[0] <= y - floor_ref_y_h <= FLOOR_BAND_M[1])})
        floor = sorted((x for x in islands if x["floor"]), key=lambda x: -x["area_m2"])
        floor_area = sum(x["area_m2"] for x in floor)
        if out is not None:
            pf.save_nav_mesh(str(out))
        lo, hi = pf.get_bounds()
        ys = [x["y_h"] for x in floor]
        return {
            "ok": True,
            "navigable_area_m2": float(pf.navigable_area),
            "navigable_area_floor_m2": float(floor_area),
            "num_islands": n_isl,
            "num_islands_floor": len(floor),
            "largest_island_area_m2": floor[0]["area_m2"] if floor else 0.0,
            "largest_island_share": (floor[0]["area_m2"] / floor_area) if floor and floor_area > 0 else 0.0,
            "floor_y_h": float(np.average(ys, weights=[x["area_m2"] for x in floor])) if floor else None,
            "floor_ref_y_h": float(floor_ref_y_h),
            "islands": islands,
            "bounds_h": [list(map(float, lo)), list(map(float, hi))],
        }
    finally:
        sim.close()


def floor_reference_y_h(mesh_s: trimesh.Trimesh) -> float:
    """Height of the scan's floor surface in the habitat frame (2nd percentile of vertex z = laser up)."""
    return float(np.percentile(np.asarray(mesh_s.vertices)[:, 2], 2))


ROOF_CUT_M, ROOF_SLOPE_DEG = 1.8, 45.0  # everything walkable above floor + 1.8 m is a roof / ceiling / loft, never a floor


def remove_roof(mesh: trimesh.Trimesh, floor_ref_z: float, height: float = ROOF_CUT_M, max_slope_deg: float = ROOF_SLOPE_DEG) -> tuple[trimesh.Trimesh, float]:
    """Drop every face recast could walk on above head height: lowest vertex above floor + `height` (laser z)
    AND normal within `max_slope_deg` of vertical (either sign — double-siding makes both windings walkable).
    Walls (steep) stay at full height; ceilings, the roof of a closed mesh and lofts go, so the navmesh has no
    roof island on which episodes could be sampled."""
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    zmin = v[f][:, :, 2].min(1)
    horiz = np.abs(np.asarray(mesh.face_normals)[:, 2]) >= np.cos(np.deg2rad(max_slope_deg))
    drop = (zmin > floor_ref_z + height) & horiz
    if not drop.any():
        return mesh, 0.0
    out = trimesh.Trimesh(vertices=v, faces=f[~drop], process=False)
    out.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)
    return out, float(drop.mean())


def make_double_sided(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Append every face with reversed winding. Recast marks only upward-facing triangles walkable and
    neither the laser scans (winding varies per scene) nor the reconstructed meshes are
    consistently oriented; double-siding makes floors walkable on every mesh identically, and rendering
    is unaffected (coincident faces, same colours). Roofs/ceilings become walkable too — the floor-height
    island filter removes them."""
    f = np.asarray(mesh.faces)
    out = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.concatenate([f, f[:, ::-1]]), process=False)
    out.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)
    return out


def build_stage(mesh: trimesh.Trimesh, d: Path, scene: str, floor_ref_y_h: float) -> dict:
    """Write <scene>.glb (roof removed, double-sided), the stage config and the navmesh; return navmesh statistics."""
    glb, cfg, nav = d / f"{scene}.glb", P.stage_config(d.parent.name, scene), P.navmesh_path(d.parent.name, scene)
    mesh, roof_frac = remove_roof(mesh, floor_ref_y_h)
    write_glb(make_double_sided(mesh), glb)
    write_stage_config(cfg, glb.name, None)
    stats = compute_navmesh(cfg, nav, floor_ref_y_h)
    stats["roof_faces_removed_frac"] = roof_frac
    stats["num_islands_non_floor"] = int(sum(1 for i in stats.get("islands", []) if not i["floor"]))
    stats["non_floor_area_m2"] = float(sum(i["area_m2"] for i in stats.get("islands", []) if not i["floor"]))
    write_stage_config(cfg, glb.name, nav.name if nav.is_file() else None)  # nav_asset only once it exists
    return stats


def topdown_png(navmesh: Path, floor_y: float, out: Path, meters_per_pixel: float = 0.05) -> None:
    import habitat_sim
    import imageio.v2 as imageio

    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(navmesh))
    view = pf.get_topdown_view(meters_per_pixel, float(floor_y))
    imageio.imwrite(str(out), (np.asarray(view) * 255).astype(np.uint8))


# ---------------------------------------------------------------- alignment gate (laser frame)
def icp_check(mesh_r: trimesh.Trimesh, mesh_s: trimesh.Trimesh, n: int = 100_000, seed: int = 0) -> dict:
    """Alignment DIAGNOSTIC (nothing is applied): R->S nearest-surface distances and point-to-plane ICP
    from identity at 5 cm and 10 cm radii. The frame is exact by construction; what this measures is the
    reconstruction's own drift / deformation, which is part of arm R."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    ps, _ = trimesh.sample.sample_surface(mesh_s, n, seed=seed)
    pr, _ = trimesh.sample.sample_surface(mesh_r, n, seed=seed + 1)
    d, _ = cKDTree(ps).query(pr)
    out = {"nn_median_m": float(np.median(d)), "nn_within_3cm": float((d < 0.03).mean()), "nn_within_5cm": float((d < 0.05).mean()),
           "nn_within_10cm": float((d < 0.10).mean())}
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pr))
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ps))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=20))
    for tag, mc in (("icp05", 0.05), ("icp10", 0.10)):
        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, mc, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        T = np.asarray(reg.transformation)
        t = float(np.linalg.norm(T[:3, 3]))
        ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
        out[tag] = {"translation_m": t, "rotation_deg": ang, "fitness": float(reg.fitness), "inlier_rmse_m": float(reg.inlier_rmse)}
    out["translation_m"], out["rotation_deg"] = out["icp05"]["translation_m"], out["icp05"]["rotation_deg"]
    out["pass"] = bool(out["translation_m"] < ICP_T_MAX_M and out["rotation_deg"] < ICP_ROT_MAX_DEG)
    return out


# ---------------------------------------------------------------- per-scene export
def export_scene(arm: str, scene: str, run: str | None, force: bool = False, no_decimate: bool = False) -> dict:
    tag = P.arm_tag(arm, run)
    run = run or P.RUN_DEFAULT
    d = P.stage_dir(tag, scene)
    meta_p = d / "meta.json"
    if meta_p.is_file() and not force:
        return json.load(meta_p.open())
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mesh_s = load_clean_mesh(P.laser_mesh(scene))
    info = {"scene": scene, "arm": tag, "run": None if tag == "S" else run, "s_faces": int(len(mesh_s.faces))}
    if tag == "S":
        mesh, info["source"] = mesh_s, str(P.laser_mesh(scene))
    else:
        src = P.pred_mesh(run, scene)
        if not src.is_file():
            raise FileNotFoundError(src)
        mesh = load_clean_mesh(src)
        info.update({"source": str(src), "r_faces_raw": int(len(mesh.faces)), "r_verts_raw": int(len(mesh.vertices))})
        lo, hi = mesh_s.bounds[0] - CROP_MARGIN_M, mesh_s.bounds[1] + CROP_MARGIN_M
        mesh, info["r_crop_removed_frac"] = crop_to_bbox(mesh, lo, hi)
        info["icp"] = icp_check(mesh, mesh_s)
        if not no_decimate:
            mesh = decimate_to(mesh, len(mesh_s.faces))
    info["faces"], info["verts"] = int(len(mesh.faces)), int(len(mesh.vertices))
    info["bounds_laser"] = [mesh.bounds[0].round(3).tolist(), mesh.bounds[1].round(3).tolist()]
    floor_ref = floor_reference_y_h(mesh_s)  # the SCAN's floor height, used for both arms
    info["navmesh"] = build_stage(mesh, d, scene, floor_ref)
    info["double_sided"] = True
    info["roof_removed"] = {"cut_above_floor_m": ROOF_CUT_M, "max_slope_deg": ROOF_SLOPE_DEG, "faces_removed_frac": info["navmesh"].pop("roof_faces_removed_frac")}
    glb, nav = d / f"{scene}.glb", P.navmesh_path(tag, scene)
    info["glb_mb"] = round(glb.stat().st_size / 1e6, 1)
    if not info["navmesh"]["ok"] or info["navmesh"]["navigable_area_floor_m2"] <= 0:
        # legitimately non-navigable for the Gibson agent (tiny / cluttered rooms: ~1 m² of free floor once
        # furniture and the 0.1 m erosion are applied) — recorded, not an error. On S the scene is dropped;
        # on R every S episode becomes unrunnable (a failure in the primary aggregation).
        info["no_floor_navmesh"] = True
        info["navmesh"]["floor_y_h"] = None
    else:
        info["no_floor_navmesh"] = False
        topdown_png(nav, info["navmesh"]["floor_y_h"], d / "topdown.png")
    res = P.recon_result(run, scene) if tag != "S" else None
    if res and res.is_file():
        m = json.load(res.open()).get("metrics", {})
        info["recon"] = {k: m.get(k) for k in ("chamfer", "accuracy", "completeness", "fscore", "normal_consistency")}
    info["seconds"] = round(time.time() - t0, 1)
    P.dump_json(info, meta_p)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["S", "R"], required=True)
    ap.add_argument("--run", default=P.RUN_DEFAULT, help="Label of the reconstruction (arm R); results are stored under it.")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--scene_list", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no_decimate", action="store_true", help="R only: keep the full-resolution mesh.")
    args = ap.parse_args()
    scenes = args.scenes or P.load_scene_list(args.scene_list)
    if args.arm == "R":
        scenes = P.scenes_with_mesh(args.run, scenes)
    n_fail = 0
    for i, s in enumerate(scenes, 1):
        try:
            m = export_scene(args.arm, s, args.run, args.force, args.no_decimate)
            nv = m["navmesh"]
            icp = m.get("icp", {})
            print(f"[{i}/{len(scenes)}] {m['arm']} {s}: {m['faces']} faces (x2 double-sided), "
                  + (f"floor nav {nv['navigable_area_floor_m2']:.1f} m² in {nv['num_islands_floor']}/{nv['num_islands']} islands "
                     f"(largest {nv['largest_island_share']:.2f}), floor y {nv['floor_y_h']:.2f} (ref {nv['floor_ref_y_h']:.2f})"
                     if not m.get("no_floor_navmesh") else f"NO FLOOR NAVMESH (islands {[(round(x['area_m2'], 1), round(x['y_h'], 2)) for x in nv.get('islands', [])][:4]}) — dropped")
                  + (f", NN median {100*icp['nn_median_m']:.1f} cm, ICP@5cm t {100*icp['translation_m']:.1f} cm rot {icp['rotation_deg']:.2f}° {'PASS' if icp['pass'] else 'WARN'}" if icp else "")
                  + f" ({m['seconds']} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"[{i}/{len(scenes)}] {s}: FAILED {type(e).__name__}: {e}", flush=True)
            n_fail += 1
    print(f"export {args.arm}: {len(scenes) - n_fail} ok, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
