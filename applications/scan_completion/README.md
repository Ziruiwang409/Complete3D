# Partial scan completion

Complete a partial laser scan of a scene: the scan is kept exactly as measured, and generated
geometry is added only in regions the scanner could not see. The geometry is generated from the
scan alone, without image conditioning.

The pipeline has three steps:

1. **Partial scan** — take the first share `p` of a ScanNet++ scene's laser stations as the
   input point cloud, with the station positions as ray origins.
2. **Completion** — run Complete3D on the point cloud, with image conditioning switched off.
3. **Merge** — keep the scan surface verbatim and add the generated surface only in space the
   scan left unknown.

## Requirements

- The Complete3D environment and checkpoints (see the [main README](../../README.md)).
- `numpy`, `scipy`, `plyfile`, `open3d`, `trimesh`.
- `vdbfusion` for `--write_mesh` in step 1. Its latest release (0.1.6) crashes with NumPy 2, which
  the Complete3D environment uses, so install it in a separate environment with `numpy<2` and run
  step 1 there (steps 2 and 3 run in the Complete3D environment):

  ```sh
  conda create -y -n complete3d_fusion python=3.10
  conda activate complete3d_fusion
  pip install "numpy<2" vdbfusion plyfile trimesh
  ```
- ScanNet++ with the per-station laser scans: `<scannetpp>/data/<scene>/scans/separate/*.ply`,
  `scans/poses/*.txt` and `scans/1mm/transform.txt`, in addition to the standard scene files.
  ScanNet++ is distributed under its own terms of use; request access from its authors.

## Step 1: make the partial scan

```sh
python applications/scan_completion/make_partial_scans.py \
    --scannetpp_root <scannetpp>/data \
    --out_dir <partial_scans> \
    --percent 0.5 \
    --scenes <scene> \
    --write_mesh
```

Writes, per scene:

| File | Content |
| --- | --- |
| `<scene>.npz` | `points` and `origins` (`[M, 3]`, aligned frame, metres), `conf` (ones), `view_idx` (station index) — the point-cloud input of step 2 |
| `<scene>.ply` | the same stations fused into a triangle mesh (TSDF, 1.1 cm voxels, space carving) — the scan surface kept in step 3 |
| `<scene>.json` | station ids and point counts |

The mesh fusion runs on one CPU core and takes most of the time: about 40 minutes for a scene
at `--percent 0.5`.

The stations are the first `max(1, floor(p * N))` of the scene's `N` stations, sorted by id,
which matches the `fusion_p_{p}` partial scans of Seen2Scene. Points are thinned to one per
1.1 cm voxel and capped at 1,000,000.

## Step 2: complete the scene

Run the reconstruction driver with the partial scan as the point source and image conditioning
off. See the [main README](../../README.md) for the checkpoints and the full list of options.

```sh
python batch_reconstruct_scene.py --dataset scannetpp \
    --scenes <scene> \
    --path_template "<scannetpp>/data/{scene}" \
    --output_root <recon> \
    --pretrained wwwwzr409/complete3d \
    --use_scan --scan_source vggt --scan_cache <partial_scans> \
    --scan_only --shape_images_off
```

- `--use_scan --scan_source vggt --scan_cache <partial_scans>` reads `<partial_scans>/<scene>.npz`
  as the point cloud (any cloud in this format works, not only one predicted from images).
- `--scan_only` removes the image conditioning from the structure stage and `--shape_images_off`
  from the geometry stage, so the geometry is driven by the points alone. The appearance stage
  still colours the result from the scene's images; the merge in step 3 uses geometry only.
- The scene directory is still needed: the driver reads the camera poses from it, and the chunk
  layout from the scene's COLMAP points (the default whenever a scene has SfM points; a scene
  without them is chunked over the scan itself).

The completed scene is written to `<recon>/<scene>/mesh.ply`, in the frame of the scan.

## Step 3: merge scan and completion

```sh
python applications/scan_completion/merge_scan_prediction.py \
    --pred <recon>/<scene>/mesh.ply \
    --scan_points <partial_scans>/<scene>.npz \
    --scan_mesh <partial_scans>/<scene>.ply \
    --out_dir <merged>/<scene>
```

| Output | Content |
| --- | --- |
| `mesh.ply` | scan mesh plus the generated faces that survive the rule below |
| `labels.npz` | `vertex_label` per vertex: 0 = scan, 1 = generated (use it to highlight the completion) |
| `merge.json` | face counts and the leakage: the share of the raw predicted surface area that lies in observed free space |

Merge rule, applied to each predicted vertex:

| Test | Removes the vertex when |
| --- | --- |
| Free space | it lies in space the laser saw empty, with 3 cm clearance. Free space is the set of 2 cm voxels crossed by a station-to-point ray, stopping 4 cm before the measured point. |
| Seam | it is within 1.5 cm of a scan face, so it would duplicate the scan surface. |

A predicted face is kept if at least one of its vertices is kept, so faces at the seam overlap
the scan edge instead of leaving a gap. CPU only.

The merged mesh can be scored with the tools in [`eval/`](../../eval/README.md).

## Using your own scan

Steps 2 and 3 work with any scan that provides, in one metric frame:

- an `.npz` with `points [M, 3]`, `origins [M, 3]` (the sensor position each point was measured
  from) and `conf [M]` (ones if unknown);
- a triangle mesh of the same scan for `--scan_mesh`.

Ray origins matter: they are what lets the model and the merge tell observed free space from
unknown space.
