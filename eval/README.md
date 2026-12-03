# 3D evaluation

Geometry metrics for a reconstructed scene mesh against a ground-truth mesh. Both meshes must be
in the same frame, in metres. The protocol follows GenRecon (arXiv 2605.23888), plus a split of
the ground truth into the part the input views observed and the part they did not.

Requirements: `numpy`, `scipy`, `trimesh`; `eval_split.py` also needs `open3d`. No GPU.

## Protocol

| Step | Setting |
| --- | --- |
| Culling of the prediction | ScanNet++: scanner envelope — occupied 1.1 cm voxels of the full scanner fusion, dilated by 15 cm; a face is kept only if all three vertices are inside. Synthetic scenes (e.g. Replica): ground-truth bounding box inflated by 20 %. The ground truth is never culled. |
| Sampling | 200,000 area-weighted surface samples from each mesh (seed 0) |
| Chamfer distance | mean of the two directional mean nearest-neighbour distances (m) |
| F-score | precision and recall at 10 cm, harmonic mean |
| Normal consistency | mean absolute normal dot product over nearest-neighbour pairs, both directions; pairs farther apart than 20 cm count as 0 |

## Tools

### `build_envelope.py` — culling envelope of a scene (once per scene)

```sh
python eval/build_envelope.py --fusion_ply <scene fusion>.ply --out <envelopes>/<scene>.npz
```

`--fusion_ply` is the scanner fusion of the scene in the ground-truth frame (a point cloud or
mesh PLY; only vertices are read). `--voxel` sets the grid size (default 0.011 m).

### `eval_scene.py` — one prediction against one ground truth

```sh
# ScanNet++
python eval/eval_scene.py \
    --pred <out_dir>/mesh.ply \
    --gt <scannetpp>/data/<scene>/scans/mesh_aligned_0.05.ply \
    --envelope_npz <envelopes>/<scene>.npz \
    --out metrics.json

# synthetic scenes
python eval/eval_scene.py --pred mesh.ply --gt gt_mesh.ply --culling bbox --out metrics.json
```

Prints and writes Chamfer distance, accuracy, completeness, precision, recall, F-score, normal
consistency and the share of predicted faces kept by the culling. Without `--envelope_npz`,
envelope culling falls back to an envelope sampled from the ground-truth surface, which is an
approximation. `--save_culled <ply>` exports the culled prediction for inspection.

### `eval_split.py` — observed / unobserved regions

```sh
python eval/eval_split.py \
    --pred <out_dir>/mesh.ply \
    --gt <scannetpp>/data/<scene>/scans/mesh_aligned_0.05.ply \
    --cameras <scene cameras>.npz \
    --envelope_npz <envelopes>/<scene>.npz \
    --mask_cache <masks>/<scene>.npz \
    --out split.json
```

A ground-truth sample is **observed** if it projects inside at least one input view and is the
first surface hit along that camera ray (within 2 cm). Everything else is **unobserved**. The mask
depends only on the ground truth and the input cameras; pass the same `--mask_cache` when scoring
several methods so they share the identical split. A predicted sample is assigned to the region
of its nearest ground-truth sample.

Reported per region: accuracy and precision of the predicted samples, completeness and recall of
the ground-truth samples, at 10 cm and additionally at 2 cm and 5 cm. Observed-region accuracy
and precision measure fidelity to what was captured; unobserved-region completeness and recall
measure completion. The region Chamfer distance (`obs_chamfer`, `unobs_chamfer`) is the mean of
that region's accuracy and completeness; dataset-level numbers are the per-scene values averaged
over scenes.

`--cameras` is an `.npz` with the input views used for the reconstruction:

| Key | Shape | Meaning |
| --- | --- | --- |
| `c2w` | `[V, 4, 4]` | camera-to-world, OpenGL convention (x right, y up, z back), ground-truth frame, metres |
| `K` | `[V, 3, 3]` | pinhole intrinsics in pixels |
| `height`, `width` | scalars | image size the intrinsics refer to |
