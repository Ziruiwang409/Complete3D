"""Colour evidence for the texture (appearance) stage.

The image condition of this stage is cond_3D = the per-token projected image features (1024 ch),
consumed by the zero-initialised per-block projection linears; the shape latent rides `concat_cond`.
Here every active token adds

    color_mask[b] * W0 · stem( s2d(color_grid) )[token]

to cond_3D before those linears, where color_grid [B, 4, G^3] (G = 128 = 4x the 32^3 token lattice) is
`modules.cond_evidence.color_grid.build_color_grid` (mean sRGB + observed mask per fine cell), s2d = space-to-depth onto
the token lattice (4 x 4^3 = 256 ch), stem = a small dense conv stack. Only W0 is zero-initialised (a
zero stem followed by a zero W0 would leave both without gradient). color_mask = 0 (no colour /
classifier-free-guidance negative) zeroes the contribution exactly; without `use_color_condition` in
the config there are no extra state-dict keys.
"""

from typing import Optional

import torch
import torch.nn as nn

from ..modules.cond_evidence.color_grid import GRID_CHANNELS
from .structured_latent_flow import ElasticSLatFlowModel


class ColorGridEncoder(nn.Module):
    """[B, C, G^3] colour grid + token coords [N, 4] -> [N, out_channels], zero at init."""

    def __init__(self, out_channels: int, lattice: int, grid_resolution: int = 128, in_channels: int = GRID_CHANNELS,
                 hidden: int = 128):
        super().__init__()
        assert grid_resolution % lattice == 0, f"grid {grid_resolution} must be a multiple of the lattice {lattice}"
        self.lattice, self.grid_resolution, self.in_channels = lattice, grid_resolution, in_channels
        self.sub = grid_resolution // lattice
        cin = in_channels * self.sub**3
        self.stem = nn.Sequential(
            nn.Conv3d(cin, hidden, 1), nn.SiLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.SiLU(),
        )
        self.out = nn.Linear(hidden, out_channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def grid(self, color_grid: torch.Tensor) -> torch.Tensor:
        """Dense per-token features [B, hidden, L, L, L]."""
        B, C = color_grid.shape[:2]
        L, r = self.lattice, self.sub
        assert color_grid.shape[1:] == (self.in_channels,) + (self.grid_resolution,) * 3, (
            f"color_grid must be [B, {self.in_channels}, {self.grid_resolution}^3], got {tuple(color_grid.shape)}"
        )
        s2d = (
            color_grid.reshape(B, C, L, r, L, r, L, r)
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .reshape(B, C * r**3, L, L, L)
        )
        return self.stem(s2d)

    def forward(self, color_grid: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        g = self.grid(color_grid)
        b, i, j, k = coords.long().unbind(-1)
        return self.out(g[b, :, i, j, k])  # [N, out_channels]


class ColorEvidenceSLatFlowModel(ElasticSLatFlowModel):
    """ElasticSLatFlowModel (in = noisy texture latent ‖ shape latent) + the zero-init colour evidence path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.color_evidence = None

    def add_color_condition(self, grid_resolution: int = 128, hidden: int = 128, in_channels: int = GRID_CHANNELS):
        assert self.proj_linears is not None, (
            "the colour path rides the projection pathway — config must enable `projection` before "
            "`use_color_condition`"
        )
        self.color_evidence = ColorGridEncoder(
            out_channels=self.cond_channels, lattice=self.resolution, grid_resolution=grid_resolution,
            in_channels=in_channels, hidden=hidden,
        )

    def color_feats(self, x, cond: dict) -> Optional[torch.Tensor]:
        """color_mask-gated colour contribution per token [N, cond_channels], or None."""
        if self.color_evidence is None or not isinstance(cond, dict) or cond.get("color_grid") is None:
            return None
        g = cond["color_grid"].to(device=x.device, dtype=torch.float32)
        mask = cond.get("color_mask")
        if mask is None:
            mask = torch.ones(g.shape[0], device=x.device)
        e = self.color_evidence(g, x.coords)
        tok = mask.to(device=x.device, dtype=e.dtype)[x.coords[:, 0].long()].unsqueeze(-1)
        return e * tok

    def forward(self, x, t, cond: dict, concat_cond=None, **kwargs):
        e = self.color_feats(x, cond)
        if e is not None:
            cond_3D = cond["cond_3D"]
            assert cond_3D is not None and cond_3D.feats.shape[0] == x.feats.shape[0], (
                "the colour path needs the projected cond_3D on the same tokens as x"
            )
            cond = dict(cond)
            cond["cond_3D"] = cond_3D.replace(cond_3D.feats + e.to(cond_3D.feats.dtype))
        return super().forward(x, t, cond, concat_cond=concat_cond, **kwargs)
