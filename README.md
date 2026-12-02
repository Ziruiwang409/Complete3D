<div align="center">

# Complete3D: Unified 3D Scene Reconstruction and Completion

[Zirui Wang](https://ziruiwang409.github.io/)<sup>1</sup>, &nbsp;
[Weikai Huang](https://weikaih04.github.io/)<sup>2</sup>, &nbsp;
[Jieyu Zhang](https://jieyuz2.github.io/)<sup>2</sup>, &nbsp;
[Xiang Li](https://ryanxli.github.io/)<sup>1</sup>, &nbsp;
[James Matthew Rehg](https://rehg.org/)<sup>1</sup>, &nbsp;
[Jason Ren](https://jason718.github.io/)<sup>3</sup>

<sup>1</sup> University of Illinois at Urbana-Champaign &nbsp;&nbsp; <sup>2</sup> University of Washington &nbsp;&nbsp; <sup>3</sup> University of North Carolina at Chapel Hill

[![Project Page](https://img.shields.io/badge/Project-Page-blue?logo=googlechrome&logoColor=white)](https://complete-3d.github.io/)
![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey?logo=arxiv&logoColor=white)
![Code](https://img.shields.io/badge/Code-coming%20soon-lightgrey?logo=github&logoColor=white)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

![Complete3D teaser: partial points, optional images and layouts go in; a complete textured scene mesh that supports robot navigation comes out](assets/teaser.png)

</div>

**TL;DR:** Complete3D turns posed images and a partial point cloud, captured or predicted from the images, into a complete, textured scene mesh. It reconstructs what was observed faithfully and plausibly completes what was not.

## 📰 News

- 2026.12: The [project page](https://complete-3d.github.io/) is online. Paper, code, and checkpoints are coming soon.

## ✨ Abstract

Robot simulation and embodied AI require complete, faithful 3D environments, yet occlusions and limited viewpoint coverage leave real-world captures incomplete. Reconstruction methods recover observed surfaces but offer limited completion, while completion methods risk altering observed geometry. We present Complete3D, a unified framework for reconstruction and completion from captured or image-predicted point clouds, with optional posed images and layout guidance. Complete3D combines three innovations. First, it integrates spatially aligned multimodal evidence to distinguish observed surfaces, observed free space, and unknown regions. Second, decoded-space preservation objectives constrain structure, geometry, and appearance generation in observation-supported regions while allowing learned priors to complete unknown space, without additional inference-time optimization. Third, privileged teacher–student adaptation uses predictions from richer observations to train on sparse real captures without treating incomplete scans as complete ground truth. Using image-predicted point clouds, Complete3D reduces observed-region Chamfer distance relative to GenRecon by 22.6% on ScanNet++ and 44.4% on Replica, while increasing unobserved-region recall by 7.1 and 7.2 percentage points, respectively. By enabling point-goal navigation in completed scenes, Complete3D turns incomplete captures into functional simulation environments for embodied AI.

## 🔍 Method

<p align="center">
  <img src="assets/method.png" width="95%" alt="Overview of Complete3D: multimodal conditioning, training with flow matching and preservation losses, and inference">
</p>

Partial point clouds, posed images, and layout boxes are encoded into spatially aligned features and fused to condition scene generation. During training, the flow transformer learns from complete scenes through flow matching. We additionally decode its predicted clean latent with a frozen decoder and apply preservation supervision within observation-supported regions, encouraging agreement with captured geometry and appearance while leaving unknown regions free for completion. At inference, the learned conditioning guides generation from noise to produce completed, textured scene chunks, with no preservation optimization or decoder evaluations during sampling.

## 📅 Timeline

- ✅ Project page
- ⬜ Paper release
- ⬜ Inference code and pretrained checkpoints
- ⬜ Training code and data preparation toolkit
- ⬜ Evaluation code

## 🛠️ Installation

Coming with the code release.

## 📦 Pretrained Weights

Coming with the code release.

## 🚀 Inference

Coming with the code release.

## 🏋️ Training

Coming with the code release.

## 🙏 Acknowledgements

Complete3D builds on the following open-source projects, and we thank their authors and contributors.

- [GenRecon](https://github.com/kasothaphie/GenRecon)
- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2)

## ⚖️ License

This code is released under the **[MIT License](LICENSE)**. Dependencies and datasets are governed by their own license terms.

## 📚 Citation

If you find Complete3D useful, please consider citing:

```bibtex
@article{wang2026complete3d,
  title  = {Complete3D: Unified 3D Scene Reconstruction and Completion},
  author = {Wang, Zirui and Huang, Weikai and Zhang, Jieyu and Li, Xiang and Rehg, James Matthew and Ren, Jason},
  year   = {2026}
}
```
