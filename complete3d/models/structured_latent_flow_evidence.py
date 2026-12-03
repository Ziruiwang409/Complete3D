"""Point / layout evidence for the shape (geometry) stage.

The image condition of this stage is cond_3D = the per-token projected image features
(1024 ch), consumed by the zero-initialised per-block projection linears. Here every
active token adds

    cond_mask[b] * W0 · [ E(occ) ‖ s2d(occ) ‖ up(M) ]

to cond_3D before those linears, where (all from the same per-chunk `build_fused_inputs`
output the sparse-structure stage uses):
  - E is the pretrained sparse-structure encoder, truncated at the stage whose lattice
    equals the token lattice (64^3 occupancy -> 32^3, 128 ch);
  - s2d(occ) is the token's own fine occupancy sub-cells (2^3 = 8 channels at 64 -> 32);
  - up(M) is the {observation weight, observed-free} grid repeated onto the token lattice.
W0 is zero at init, so a model with a freshly attached encoder equals the image-only
model; cond_mask = 0 (no points / classifier-free-guidance negative) zeroes the
contribution exactly. Without `use_fused_condition` in the config there are no extra
state-dict keys.

Layout boxes (`cond["layout_occ"]`, [B, 1, F^3] box faces on the same 64^3 chunk grid,
`modules.cond_evidence.layout_grid.raster_boxes`) enter through a bias-free zero-init conv in parallel with
the encoder stem; an absent or all-zero grid leaves the encoder output unchanged.
"""

import json
import math
from typing import Optional

import torch
import torch.nn as nn

from ..modules.cond_evidence.fusion import DEFAULT_PRETRAINED, _resolve_pretrained
from .structured_latent_flow import ElasticSLatFlowModel


class SLatEvidenceEncoder(nn.Module):
    """[B, 1, F^3] occupancy + [B, m, Rm^3] M + token coords [N, 4] -> [N, out_channels], zero at init."""

    def __init__(
        self,
        out_channels: int,
        lattice: int,
        occ_resolution: int = 64,
        m_resolution: int = 16,
        pretrained: Optional[str] = DEFAULT_PRETRAINED,
        encoder_args: Optional[dict] = None,
        m_channels: int = 2,
        layout_channel: bool = False,
    ):
        super().__init__()
        from .sparse_structure_vae import DownsampleBlock3d, SparseStructureEncoder

        assert occ_resolution % lattice == 0 and lattice % m_resolution == 0, (
            f"need occ {occ_resolution} = k*lattice {lattice} and lattice = j*M {m_resolution}"
        )
        n_down = int(round(math.log2(occ_resolution // lattice)))
        assert 2**n_down == occ_resolution // lattice, "occupancy / lattice ratio must be a power of 2"

        if pretrained is not None:
            cfg_path, weights_path = _resolve_pretrained(pretrained)
            with open(cfg_path) as f:
                args = json.load(f)["args"]
            args["use_fp16"] = False  # fp32 master weights; autocast handles the compute dtype
            args.update(encoder_args or {})
            enc = SparseStructureEncoder(**args)
            from safetensors.torch import load_file

            enc.load_state_dict(load_file(weights_path), strict=True)
        else:
            args = dict(in_channels=1, latent_channels=8, num_res_blocks=1, channels=[8, 16, 32])
            args.update(encoder_args or {})
            enc = SparseStructureEncoder(**args)
        assert n_down < len(enc.channels), f"encoder has only {len(enc.channels) - 1} downsamples, need {n_down}"

        # keep the stem and every block up to (not including) the (n_down+1)-th downsample;
        # the unused tail of the encoder is dropped
        kept, seen = [], 0
        for block in enc.blocks:
            if isinstance(block, DownsampleBlock3d):
                if seen == n_down:
                    break
                seen += 1
            kept.append(block)
        self.stem = enc.input_layer
        self.blocks = nn.ModuleList(kept)
        # bias-free zero-init layout conv in parallel with the stem (absent / zero grid adds exact zeros)
        self.layout_stem = None
        if layout_channel:
            self.layout_stem = nn.Conv3d(1, enc.channels[0], 3, padding=1, bias=False)
            nn.init.zeros_(self.layout_stem.weight)
        self.feature_channels = enc.channels[n_down]
        self.lattice, self.occ_resolution, self.m_resolution = lattice, occ_resolution, m_resolution
        self.sub = occ_resolution // lattice  # occupancy sub-cells per token edge
        self.m_up = lattice // m_resolution
        self.m_channels = m_channels
        self.pretrained = pretrained

        self.in_features = self.feature_channels + self.sub**3 + m_channels
        self.out = nn.Linear(self.in_features, out_channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def grid(self, occupancy: torch.Tensor, m_grid: torch.Tensor, layout: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Dense per-lattice-cell features [B, in_features, L, L, L]."""
        B = occupancy.shape[0]
        L, r = self.lattice, self.sub
        assert occupancy.shape[1:] == (1, self.occ_resolution, self.occ_resolution, self.occ_resolution), (
            f"occupancy must be [B, 1, {self.occ_resolution}^3], got {tuple(occupancy.shape)}"
        )
        assert m_grid.shape[1:] == (self.m_channels, self.m_resolution, self.m_resolution, self.m_resolution), (
            f"m_grid must be [B, {self.m_channels}, {self.m_resolution}^3], got {tuple(m_grid.shape)}"
        )
        h = self.stem(occupancy)
        if self.layout_stem is not None and layout is not None:
            assert layout.shape == occupancy.shape, f"layout grid {tuple(layout.shape)} vs occupancy {tuple(occupancy.shape)}"
            h = h + self.layout_stem(layout.to(h.dtype))
        for block in self.blocks:
            h = block(h)
        assert h.shape[2:] == (L, L, L), f"truncated encoder gives {tuple(h.shape[2:])}, lattice {L}"
        s2d = (
            occupancy.reshape(B, 1, L, r, L, r, L, r)
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .reshape(B, r**3, L, L, L)
        )
        f = self.m_up
        m = m_grid.repeat_interleave(f, 2).repeat_interleave(f, 3).repeat_interleave(f, 4)
        return torch.cat([h, s2d.to(h.dtype), m.to(h.dtype)], dim=1)

    def forward(self, occupancy: torch.Tensor, m_grid: torch.Tensor, coords: torch.Tensor,
                layout: Optional[torch.Tensor] = None) -> torch.Tensor:
        g = self.grid(occupancy, m_grid, layout)
        b, i, j, k = coords.long().unbind(-1)
        return self.out(g[b, :, i, j, k])  # [N, out_channels]


class EvidenceSLatFlowModel(ElasticSLatFlowModel):
    """ElasticSLatFlowModel + the zero-init point / layout evidence path into cond_3D."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.slat_evidence = None

    def add_fused_condition(
        self,
        pretrained_encoder: Optional[str] = DEFAULT_PRETRAINED,
        encoder_args: Optional[dict] = None,
        m_channels: int = 2,
        occ_resolution: Optional[int] = None,
        m_resolution: int = 16,
        layout_channel: bool = False,
        **unused,  # training-only options stored in checkpoint configs (e.g. init_from, freeze_encoder)
    ):
        assert self.proj_linears is not None, (
            "the evidence path rides the projection pathway — config must enable `projection` "
            "before `use_fused_condition`"
        )
        self.slat_evidence = SLatEvidenceEncoder(
            out_channels=self.cond_channels,
            lattice=self.resolution,
            occ_resolution=occ_resolution or 2 * self.resolution,
            m_resolution=m_resolution,
            pretrained=pretrained_encoder,
            encoder_args=encoder_args,
            m_channels=m_channels,
            layout_channel=layout_channel,
        )

    def evidence_feats(self, x, cond: dict) -> Optional[torch.Tensor]:
        """cond_mask-gated evidence contribution per token [N, cond_channels], or None."""
        if self.slat_evidence is None or not isinstance(cond, dict) or cond.get("occupancy") is None:
            return None
        occ = cond["occupancy"].to(device=x.device, dtype=torch.float32)
        m = cond["m_grid"].to(device=x.device, dtype=torch.float32)
        cond_mask = cond.get("cond_mask")
        if cond_mask is None:
            cond_mask = torch.ones(occ.shape[0], device=x.device)
        lay = cond.get("layout_occ")  # [B, 1, F^3] box faces; absent = no layout
        if lay is not None:
            lay = lay.to(device=x.device, dtype=torch.float32)
        e = self.slat_evidence(occ, m, x.coords, lay)
        tok_mask = cond_mask.to(device=x.device, dtype=e.dtype)[x.coords[:, 0].long()].unsqueeze(-1)
        return e * tok_mask

    def forward(self, x, t, cond: dict, concat_cond=None, **kwargs):
        e = self.evidence_feats(x, cond)
        if e is not None:
            cond_3D = cond["cond_3D"]
            assert cond_3D is not None and cond_3D.feats.shape[0] == x.feats.shape[0], (
                "the evidence path needs the projected cond_3D on the same tokens as x"
            )
            cond = dict(cond)
            cond["cond_3D"] = cond_3D.replace(cond_3D.feats + e.to(cond_3D.feats.dtype))
        return super().forward(x, t, cond, concat_cond=concat_cond, **kwargs)
