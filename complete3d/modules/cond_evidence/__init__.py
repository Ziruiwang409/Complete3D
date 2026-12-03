"""Conditioning evidence: every input modality is brought onto the chunk's 3D grid, then fused into
the condition the generation stages read. Files are named ``<modality>_<what>.py``.

Images (all three stages): multi-view image tokens projected onto the voxel grid and aggregated
per voxel; dense grid for the sparse-structure stage, sparse tokens for the two latent stages.
    image_projection.py / image_aggregation.py                 dense
    image_projection_sparse.py / image_aggregation_sparse.py   sparse
Points (sparse-structure and shape stages):
    points_grid.py    point cloud (+ sensor origins) -> occupancy + observation state, free space
                      carved along the sensor rays (``build_fused_inputs``)
Layout boxes (sparse-structure and shape stages):
    layout_grid.py    oriented boxes rasterised on the fine chunk grid
Colour (appearance stage):
    color_grid.py     coloured surface points -> per-chunk colour grid
Fusion:
    fusion.py         sparse-structure stage: F_cond = F_img + W0 · [E(occupancy) ‖ M]
The shape and appearance stages fuse their evidence in their model classes
(``models/structured_latent_flow_evidence.py``, ``models/structured_latent_flow_color.py``).

The dense and sparse image variants share class names (``Projection``, ``MultiViewFeatAggregator``),
so nothing is re-exported here; import from the submodules explicitly:

    from .cond_evidence.image_projection import Projection          # dense grid
    from .cond_evidence.image_projection_sparse import Projection   # sparse tokens
    from .cond_evidence.points_grid import build_fused_inputs
"""
