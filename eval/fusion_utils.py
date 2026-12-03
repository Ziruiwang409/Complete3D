"""Low-level helpers for scanner-fusion data: PLY reading, voxelization, envelope IO.

The ScanNet++ fusion/laser PLYs are large (up to ~1 GB), so `load_ply_xyz`
reads only the vertex block with a numpy structured dtype instead of going
through a full mesh loader. Envelope files cache the occupied-voxel centers of
a fusion at the canonical grid so evaluation never re-reads the fusion PLY.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_PLY_DTYPES = {
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
}


def load_ply_xyz(path: str | Path) -> np.ndarray:
    """Read only the x/y/z vertex columns of a PLY file as float64 [N, 3].

    Handles binary little/big-endian PLYs whose first element is `vertex` with
    plain (non-list) properties — which covers the ScanNet++ scan and fusion
    files. Falls back to trimesh for ASCII or unusual layouts.
    """
    with open(path, "rb") as f:
        header_lines: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unterminated PLY header: {path}")
            header_lines.append(line.decode("ascii", errors="replace").strip())
            if header_lines[-1] == "end_header":
                break

        fmt = next((l.split()[1] for l in header_lines if l.startswith("format ")), None)
        elements: list[tuple[str, int, list[tuple[str, str]]]] = []
        for l in header_lines:
            parts = l.split()
            if parts[0] == "element":
                elements.append((parts[1], int(parts[2]), []))
            elif parts[0] == "property" and elements:
                prop = (parts[-1], "list" if parts[1] == "list" else parts[1])
                elements[-1][2].append(prop)

        simple = (
            fmt in ("binary_little_endian", "binary_big_endian")
            and elements
            and elements[0][0] == "vertex"
            and all(t != "list" for _, t in elements[0][2])
            and {"x", "y", "z"} <= {n for n, _ in elements[0][2]}
        )
        if not simple:
            import trimesh

            loaded = trimesh.load(str(path), process=False)
            return np.asarray(loaded.vertices, dtype=np.float64)

        _, count, props = elements[0]
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(n, endian + _PLY_DTYPES[t]) for n, t in props])
        data = np.fromfile(f, dtype=dtype, count=count)

    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Centers of the voxels (edge length `voxel`) occupied by `points`."""
    ijk = np.floor(points / voxel).astype(np.int64)
    origin = ijk.min(axis=0)
    ijk -= origin
    dims = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    uniq = np.unique(keys)
    i, rem = np.divmod(uniq, dims[1] * dims[2])
    j, k = np.divmod(rem, dims[2])
    return (np.stack([i, j, k], axis=1) + origin + 0.5) * voxel


def build_envelope(fusion_ply: str | Path, voxel: float) -> np.ndarray:
    """Occupied-voxel centers of a scanner-fusion PLY at grid size `voxel`."""
    return voxel_downsample(load_ply_xyz(fusion_ply), voxel)


def save_envelope(path: str | Path, points: np.ndarray, voxel: float, source: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, points=points.astype(np.float32), voxel=np.float64(voxel), source=str(source)
    )


def load_envelope(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return data["points"].astype(np.float64)
