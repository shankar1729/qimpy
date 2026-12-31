"""Pure-NumPy Surface Nets isosurface extractor for dependency-free X3D rendering."""

from __future__ import annotations

import numpy as np

# 12 cube edges as (corner0_xyz, corner1_xyz) offsets in {0, 1}^3
_CUBE_EDGES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((0, 0, 0), (1, 0, 0)),
    ((0, 1, 0), (1, 1, 0)),
    ((0, 0, 1), (1, 0, 1)),
    ((0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (1, 1, 0)),
    ((0, 0, 1), (0, 1, 1)),
    ((1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1)),
    ((1, 0, 0), (1, 0, 1)),
    ((0, 1, 0), (0, 1, 1)),
    ((1, 1, 0), (1, 1, 1)),
)


def surface_nets(field: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract triangulated `(verts, faces)` at isovalue `level` via 3D Surface Nets.

    Returns vertex coordinates `(n_verts, 3)` in `[0, shape - 1]` grid index units
    and triangle indices `(n_faces, 3)`, matching `skimage.measure.marching_cubes`.
    """
    inside = field >= level
    # Count how many of the 8 corners of each grid voxel are inside:
    corner_sum = np.zeros(tuple(s - 1 for s in field.shape), dtype=np.int8)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                sx = slice(dx, field.shape[0] - 1 + dx)
                sy = slice(dy, field.shape[1] - 1 + dy)
                sz = slice(dz, field.shape[2] - 1 + dz)
                corner_sum += inside[sx, sy, sz]

    active_mask = (corner_sum > 0) & (corner_sum < 8)
    ci, cj, ck = np.nonzero(active_mask)
    n_verts = len(ci)
    if n_verts == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=np.int64)

    cell_to_vert = np.full(active_mask.shape, -1, dtype=np.int64)
    cell_to_vert[ci, cj, ck] = np.arange(n_verts, dtype=np.int64)

    # Average crossing positions along active edges in each surface cell:
    verts_sum = np.zeros((n_verts, 3), dtype=float)
    edge_counts = np.zeros(n_verts, dtype=np.int64)
    for (x0, y0, z0), (x1, y1, z1) in _CUBE_EDGES:
        v0 = field[ci + x0, cj + y0, ck + z0]
        v1 = field[ci + x1, cj + y1, ck + z1]
        cross = (v0 >= level) != (v1 >= level)
        if not np.any(cross):
            continue
        dv = v1[cross] - v0[cross]
        t = np.where(dv != 0.0, (level - v0[cross]) / dv, 0.5)
        verts_sum[cross, 0] += x0 + t * (x1 - x0)
        verts_sum[cross, 1] += y0 + t * (y1 - y0)
        verts_sum[cross, 2] += z0 + t * (z1 - z0)
        edge_counts[cross] += 1

    verts = np.stack((ci, cj, ck), axis=1).astype(float) + (
        verts_sum / edge_counts[:, None]
    )

    # Build two triangles per interior crossing edge along each axis:
    face_chunks: list[np.ndarray] = []
    for axis in range(3):
        a1 = (axis + 1) % 3
        a2 = (axis + 2) % 3
        # Permute so `axis` is dim 0, spanning [0..S_axis-1], while dims 1, 2 span [1..S-2]:
        in_p = np.moveaxis(inside, (axis, a1, a2), (0, 1, 2))
        c2v_p = np.moveaxis(cell_to_vert, (axis, a1, a2), (0, 1, 2))
        e0 = in_p[:-1, 1:-1, 1:-1]
        e1 = in_p[1:, 1:-1, 1:-1]
        ei, ej, ek = np.nonzero(e0 != e1)
        if len(ei) == 0:
            continue
        ej = ej + 1
        ek = ek + 1
        # 4 cells surrounding edge (ei..ei+1, ej, ek):
        v_a = c2v_p[ei, ej - 1, ek - 1]
        v_b = c2v_p[ei, ej, ek - 1]
        v_c = c2v_p[ei, ej, ek]
        v_d = c2v_p[ei, ej - 1, ek]
        flip = e0[ei, ej - 1, ek - 1]
        tri1 = np.where(
            flip[:, None], np.stack((v_a, v_b, v_c), 1), np.stack((v_a, v_c, v_b), 1)
        )
        tri2 = np.where(
            flip[:, None], np.stack((v_a, v_c, v_d), 1), np.stack((v_a, v_d, v_c), 1)
        )
        face_chunks.append(tri1)
        face_chunks.append(tri2)

    faces = np.vstack(face_chunks) if face_chunks else np.zeros((0, 3), dtype=np.int64)
    return verts, faces
