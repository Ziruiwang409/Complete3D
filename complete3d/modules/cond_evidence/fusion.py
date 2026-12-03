"""Point / layout evidence for the sparse-structure stage: F_cond = F_img + W0 · [ E(occupancy) ‖ M ].

OccupancyEvidenceEncoder wraps the pretrained dense sparse-structure encoder
(SparseStructureEncoder: 64^3 occupancy -> 16^3 features, the network that
produced the stage's latent targets). The binary occupancy of the partial point
cloud goes in exactly as the pretrained encoder saw occupancy; the pre-latent
features (middle block -> the head's norm + SiLU, before the latent conv) come
out on the latent lattice, are concatenated per voxel with
M = {observation weight, observed-free}, and a zero-initialised linear W0
projects them to cond_channels. The result is added to the projected image
features F_img before the per-block projection linears consume it, so a model
with a freshly attached encoder equals the image-only model exactly.

Layout boxes enter as a second 0/1 grid through a bias-free, zero-initialised
conv in parallel with the encoder stem; an absent or all-zero layout grid adds
exact zeros.
"""

import json
import os
from typing import Optional

import torch
import torch.nn as nn

DEFAULT_PRETRAINED = "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"


def _resolve_pretrained(path: str) -> tuple[str, str]:
    """`{path}.json` / `{path}.safetensors`, local or from the Hugging Face cache."""
    if os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors"):
        return f"{path}.json", f"{path}.safetensors"
    from huggingface_hub import hf_hub_download

    parts = path.split("/")
    repo_id, name = f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    return hf_hub_download(repo_id, f"{name}.json"), hf_hub_download(repo_id, f"{name}.safetensors")


class OccupancyEvidenceEncoder(nn.Module):
    """[B, 1, F, F, F] occupancy + [B, m, R, R, R] M -> [B, R^3, out_channels], exactly zero at init."""

    def __init__(
        self,
        out_channels: int,
        pretrained: Optional[str] = DEFAULT_PRETRAINED,
        encoder_args: Optional[dict] = None,
        m_channels: int = 2,
        layout_channel: bool = False,
    ):
        super().__init__()
        from ...models.sparse_structure_vae import SparseStructureEncoder

        if pretrained is not None:
            cfg_path, weights_path = _resolve_pretrained(pretrained)
            with open(cfg_path) as f:
                args = json.load(f)["args"]
            args["use_fp16"] = False  # fp32 master weights; autocast handles the compute dtype
            args.update(encoder_args or {})
            self.encoder = SparseStructureEncoder(**args)
            from safetensors.torch import load_file

            self.encoder.load_state_dict(load_file(weights_path), strict=True)
        else:
            args = dict(in_channels=1, latent_channels=8, num_res_blocks=1, channels=[8, 16, 32])
            args.update(encoder_args or {})
            self.encoder = SparseStructureEncoder(**args)
        # Keep only the norm + SiLU of the head; the latent conv (mean / logvar) is never
        # used for features, so it is dropped rather than carried as an unused parameter.
        self.encoder.out_layer = nn.Sequential(self.encoder.out_layer[0], self.encoder.out_layer[1])
        self.pretrained = pretrained
        self.downsample = 2 ** (len(self.encoder.channels) - 1)
        self.feature_channels = self.encoder.channels[-1]
        self.m_channels = m_channels
        self.out_channels = out_channels
        self.out = nn.Linear(self.feature_channels + m_channels, out_channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # Layout boxes as a second 0/1 input channel on the occupancy grid: a bias-free
        # zero-init conv in parallel with the stem, summed into its output. Off => no
        # extra state-dict keys.
        self.layout_stem = None
        if layout_channel:
            self.layout_stem = nn.Conv3d(1, self.encoder.channels[0], 3, padding=1, bias=False)
            nn.init.zeros_(self.layout_stem.weight)

    def features(self, occupancy: torch.Tensor, layout: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pre-latent features [B, C, R, R, R] (pretrained norm + SiLU; no latent conv)."""
        enc = self.encoder
        h = enc.input_layer(occupancy)
        if self.layout_stem is not None and layout is not None:
            h = h + self.layout_stem(layout.to(h.dtype))
        for block in enc.blocks:
            h = block(h)
        h = enc.middle_block(h)
        return enc.out_layer(h)

    def forward(self, occupancy: torch.Tensor, m_grid: torch.Tensor, layout: Optional[torch.Tensor] = None) -> torch.Tensor:
        f = self.features(occupancy, layout)
        assert f.shape[2:] == m_grid.shape[2:], (
            f"encoder features {tuple(f.shape[2:])} and M {tuple(m_grid.shape[2:])} must share the lattice"
        )
        x = torch.cat([f, m_grid.to(f.dtype)], dim=1)
        B, C = x.shape[:2]
        x = x.reshape(B, C, -1).permute(0, 2, 1)  # [B, R^3, C]
        return self.out(x)
