# Data

Each scene is one folder of posed images. The drivers find the folders with `--path_template "<root>/{scene}"`.

## ScanNet++

1. Request access on the [ScanNet++ website](https://scannetpp.mlsg.cit.tum.de/scannetpp/) and get its download script.
2. In the script's config, download only these assets:

   ```yaml
   download_assets: [dslr_resized_undistorted_dir, dslr_nerfstudio_transform_undistorted_path, dslr_colmap_dir, scan_mesh_path]
   ```

3. Run the script. A scene then looks like this:

   ```
   <scannetpp>/data/<scene>/
   ├── dslr/
   │   ├── resized_undistorted_images/          # input images
   │   ├── nerfstudio/transforms_undistorted.json   # camera poses
   │   └── colmap/                              # used to place the chunks
   └── scans/mesh_aligned_0.05.ply              # ground truth, for evaluation only
   ```

Use it with `--dataset scannetpp --path_template "<scannetpp>/data/{scene}"`.

## Your own data

You need photos of a room and the camera pose of every photo. A depth or laser scan is optional; without one, the points are estimated from the photos.

### 1. Get the camera poses

Complete3D does not estimate camera poses, and it needs them **in metres with z pointing up**. Two common ways to get them:

- **A phone app that records AR poses** (ARKit on iPhone, ARCore on Android). These poses are already in metres; their world has y up, so rotate it to z up by left-multiplying every camera-to-world matrix with `[[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]`.
- **COLMAP** on the photos. Its result has an arbitrary scale and orientation: scale it to metres (for example from one known distance) and rotate it so that z points up. COLMAP cameras look along +z with y down; flip them to the convention below by right-multiplying each camera-to-world matrix with `diag(1, -1, -1, 1)`.

### 2. Make the scene folder

Up to 32 photos per scene (the default number of input views), of any size, without lens distortion:

```
<root>/<scene>/
├── images/
│   ├── 000.jpg
│   └── ...
└── transforms.json
```

```json
{
  "fl_x": 1500.0, "fl_y": 1500.0, "cx": 960.0, "cy": 720.0,
  "frames": [
    {"file_path": "images/000.jpg", "transform_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
  ]
}
```

- `fl_x`, `fl_y`, `cx`, `cy`: focal lengths and principal point in pixels. Put them at the top level if all photos share one camera, or inside each frame. Instead of them, `camera_angle_x` (horizontal field of view in radians) also works when the principal point is the image centre.
- `transform_matrix`: camera-to-world, camera looking along -z with y up (the Blender / NeRF convention).

### 3. Get the points

Without a scan, estimate the points from the photos with [VGGT-Omega](https://github.com/facebookresearch/vggt-omega):

```sh
python tools/precompute_vggt_points.py --dataset custom \
    --path_template "<root>/{scene}" --scenes <scene> \
    --ckpt <vggt_omega.pt> --out <points>
```

With a scan, put it in the same frame as the poses and save it as `<points>/<scene>.npz` or `<points>/<scene>.ply` (format in [`inference/get_scan.py`](../inference/get_scan.py)).

### 4. Reconstruct

```sh
python batch_reconstruct_scene.py --dataset custom \
    --path_template "<root>/{scene}" --scenes <scene> \
    --output_root <out> \
    --pretrained wwwwzr409/complete3d \
    --use_scan --scan_source vggt --scan_cache <points>
```

For your own scan, use `--scan_source file` instead of `--scan_source vggt`. The result is `<out>/<scene>/mesh.ply`.
