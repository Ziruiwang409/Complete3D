<div align="center">

# Complete3D: Unified 3D Scene Reconstruction and Completion

[Zirui Wang](https://ziruiwang409.github.io/)<sup>1</sup>, &nbsp;
[Weikai Huang](https://weikaih04.github.io/)<sup>2</sup>, &nbsp;
[Jieyu Zhang](https://jieyuz2.github.io/)<sup>2</sup>, &nbsp;
[Xiang Li](https://ryanxli.github.io/)<sup>1</sup>, &nbsp;
[James M. Rehg](https://rehg.org/)<sup>1</sup>, &nbsp;
[Zhongzheng (Jason) Ren](https://jason718.github.io/)<sup>3</sup>

<sup>1</sup> University of Illinois Urbana-Champaign &nbsp;&nbsp; <sup>2</sup> University of Washington &nbsp;&nbsp; <sup>3</sup> University of North Carolina at Chapel Hill

[![Project Page](https://img.shields.io/badge/Project-Page-blue?logo=googlechrome&logoColor=white)](https://complete-3d.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.03578-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.03578)
[![Weights](https://img.shields.io/badge/Hugging%20Face-Weights-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/wwwwzr409/complete3d)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

![Complete3D teaser: partial points, optional images and layouts go in; a complete textured scene mesh that supports robot navigation comes out](assets/teaser.png)

</div>

**TL;DR:** Complete3D turns posed images and a partial point cloud, captured or predicted from the images, into a complete, textured scene mesh. It reconstructs what was observed faithfully and plausibly completes what was not.

## 📰 News

- 2026.12: The [paper](https://arxiv.org/abs/2612.03578), the inference code with the two applications, and the [pretrained weights](https://huggingface.co/wwwwzr409/complete3d) are released.
- 2026.12: The [project page](https://complete-3d.github.io/) is online.

## ✨ Abstract

Robot simulation and embodied AI require complete, faithful 3D environments, yet occlusions and limited viewpoint coverage leave real-world captures incomplete. Reconstruction methods recover observed surfaces but offer limited completion, while completion methods risk altering observed geometry. We present Complete3D, a unified framework for reconstruction and completion from captured or image-predicted point clouds, with optional posed images and layout guidance. Complete3D combines three innovations. First, it integrates spatially aligned multimodal evidence to distinguish observed surfaces, observed free space, and unknown regions. Second, decoded-space preservation objectives constrain structure, geometry, and appearance generation in observation-supported regions while allowing learned priors to complete unknown space, without additional inference-time optimization. Third, privileged teacher–student adaptation uses predictions from richer observations to train on sparse real captures without treating incomplete scans as complete ground truth. Using image-predicted point clouds, Complete3D reduces observed-region Chamfer distance relative to GenRecon by 22.6% on ScanNet++ and 44.4% on Replica, while increasing unobserved-region recall by 7.1 and 7.2 percentage points, respectively. By enabling point-goal navigation in completed scenes, Complete3D turns incomplete captures into functional simulation environments for embodied AI.

## 🔍 Method

<p align="center">
  <img src="assets/method.png" width="95%" alt="Overview of Complete3D: multimodal conditioning, training with flow matching and preservation losses, and inference">
</p>

Partial point clouds, posed images, and layout boxes are encoded into spatially aligned features and fused to condition scene generation. During training, the flow transformer learns from complete scenes through flow matching. We additionally decode its predicted clean latent with a frozen decoder and apply preservation supervision within observation-supported regions, encouraging agreement with captured geometry and appearance while leaving unknown regions free for completion. At inference, the learned conditioning guides generation from noise to produce completed, textured scene chunks, with no preservation optimization or decoder evaluations during sampling.

## 📅 Timeline

- ✅ Project page
- ✅ Paper release
- ✅ Inference code and pretrained checkpoints
- ✅ Applications: partial scan completion and point-goal navigation in completed scenes
- ⬜ Training code and data preparation toolkit

## 🛠️ Installation

1. Clone the repo:
```sh
git clone https://github.com/Ziruiwang409/Complete3D.git --recursive
cd Complete3D
```

2. Set up the environment. The bundled script creates the conda env and installs PyTorch, Flash-Attention, and the CUDA extensions. It expects a CUDA 12.x toolkit and a GCC version that toolkit supports (tested: CUDA 12.4 with GCC 12.4); for background and troubleshooting see [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2).
```sh
export CUDA_HOME=/usr/local/cuda    # path to your CUDA 12.x toolkit
export TORCH_CUDA_ARCH_LIST="9.0"   # adjust for your GPU
. ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm
```

3. The first run downloads these models from Hugging Face: [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) and [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B). Accept their terms on the model pages first where required.

## 📦 Pretrained Weights

The weights are on Hugging Face at [wwwwzr409/complete3d](https://huggingface.co/wwwwzr409/complete3d), in the layout of [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B): a `pipeline.json` and one `<name>.json` + `<name>.safetensors` pair per model under `ckpts/`.

| Stage | Model | Conditioned on |
| --- | --- | --- |
| Sparse structure | `ckpts/ss_flow_imgpts_dit_1_3B_64_bf16` | images, points, optional layout boxes |
| Geometry | `ckpts/slat_flow_imgpts2shape_dit_1_3B_512_bf16` | images, points, sparse structure |
| Appearance | `ckpts/slat_flow_imgshapecolor2tex_dit_1_3B_512_bf16` | images, geometry, colours projected from the images |

Pass `--pretrained wwwwzr409/complete3d` to the drivers and the weights are downloaded on the first run; a local copy of the folder works the same way. The decoders and the image encoder are loaded from [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B), [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) and [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).

## 🚀 Inference

A scene is reconstructed from posed images plus a partial point cloud of the same scene. The point cloud can be estimated from the images themselves, or come from a depth sensor or laser scan.

To prepare ScanNet++ or your own scenes, see [`data/README.md`](data/README.md).

### 1. Estimate points from the images (skip if you have a scan)

Requires [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) and its checkpoint.
```sh
python tools/precompute_vggt_points.py --dataset scannetpp \
    --path_template "${SCANNETPP}/data/{scene}" --scene_list scenes.txt \
    --num_views 32 --ckpt "${VGGT_OMEGA_CKPT}" --out points_32views
```

### 2. Reconstruct and complete

```sh
python batch_reconstruct_scene.py --dataset scannetpp \
    --scene_list scenes.txt --path_template "${SCANNETPP}/data/{scene}" \
    --output_root "${OUT_DIR}" \
    --pretrained wwwwzr409/complete3d \
    --use_scan --scan_source vggt --scan_cache points_32views \
    --num_imgs_per_scene 32
```

Each scene is written to `${OUT_DIR}/<scene>/mesh.ply`. Use the same `--num_views` / `--num_imgs_per_scene` and `--seed` in both steps so the points come from the views the reconstruction uses.

Options:
- `--scan_source file --scan_cache <dir>`: your own point clouds (`<scene>.npz` with `points`, `origins`, `conf`, or a `.ply`); format in [`inference/get_scan.py`](inference/get_scan.py).
- `--layout_boxes <dir>`: optional object boxes as layout guidance; format in [`inference/get_boxes.py`](inference/get_boxes.py).
- Chunk layout: by default the scene is cut into chunks over its SfM points (ScanNet++: the COLMAP model) when it has them, otherwise over the input point cloud. `--chunk_source points` or `--chunk_source scene` forces one of the two.
- `--tex_ckpt <GenRecon texture checkpoint>` replaces the Complete3D appearance stage with GenRecon's; `--ss_ckpt`, `--shape_evidence_ckpt` and `--tex_evidence_ckpt` replace single stages the same way.
- `--dataset custom` reads your own scenes (images + `transforms.json`, see [`data/README.md`](data/README.md)).

[`reconstruct_scene.py`](reconstruct_scene.py) runs a single scene and documents the supported capture formats, including smartphone video with COLMAP poses.

### 3. Export a GLB (optional)

The GLB export reads two files that only the single-scene driver writes (`to_glb_inputs.pt`, a few hundred MB, and `chunk_inputs.pt`), so reconstruct the scene with [`reconstruct_scene.py`](reconstruct_scene.py) first:

```sh
python reconstruct_scene.py --mode Scannet_colmap \
    --path "${SCANNETPP}/data/<scene>" --output_path "${OUT_DIR}/<scene>" \
    --pretrained wwwwzr409/complete3d \
    --use_scan --scan_source vggt --scan_points points_32views/<scene>.npz \
    --num_imgs_per_scene 32

python chunked_to_glb.py \
    --inputs "${OUT_DIR}/<scene>/to_glb_inputs.pt" \
    --chunk_inputs "${OUT_DIR}/<scene>/chunk_inputs.pt" \
    --output_dir "${OUT_DIR}/<scene>"
```

## 🧩 Applications

- **[Partial scan completion](applications/scan_completion/README.md)**: complete a partial laser scan, keeping the scan as measured and adding generated geometry only in unknown space.
- **[Point-goal navigation](applications/navigation/README.md)**: load a completed scene into Habitat and run the same navigation episodes on the original scan and on the reconstruction.

## 📏 Evaluation

[`eval/`](eval/README.md) scores a reconstruction against a ground-truth mesh: Chamfer distance, precision, recall, F-score and normal consistency, plus the same metrics split into observed and unobserved regions.

## 🏋️ Training

Training code and the data preparation toolkit will follow in a later release.

## 🙏 Acknowledgements

Complete3D builds on the following open-source projects, and we thank their authors and contributors. Parts of this repository are adapted from them; both are released under the MIT License, the same terms as this repository (see [LICENSE](LICENSE)).

- [GenRecon](https://github.com/kasothaphie/GenRecon): Copyright (c) 2026 Katharina Schmid.
- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), including the bundled [`o-voxel`](o-voxel): Copyright (c) Microsoft Corporation.

## ⚖️ License

This code and the [pretrained weights](https://huggingface.co/wwwwzr409/complete3d) are released under the **[MIT License](LICENSE)**. Dependencies and datasets, including those used for training, are governed by their own licenses and terms of use.

## 📚 Citation

If you find Complete3D useful, please consider citing:

```bibtex
@misc{wang2026complete3dunified3dscene,
  title         = {Complete3D: Unified 3D Scene Reconstruction and Completion},
  author        = {Zirui Wang and Weikai Huang and Jieyu Zhang and Xiang Li and James M. Rehg and Zhongzheng Ren},
  year          = {2026},
  eprint        = {2612.03578},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.03578},
}
```
