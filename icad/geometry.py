"""Coordinate maths: voxel ↔ world (mm) and the isotropic resampling grid.

An affine A maps a voxel index to a world position in mm:
    world = A @ [i, j, k, 1]
Its inverse maps world back to voxel indices of that grid. Moving a point from
one grid to another is therefore:  voxel_src → world → voxel_dst.
"""

from typing import Sequence

import numpy as np


def isotropic_affine(
    affine: np.ndarray, spacing: Sequence[float], target_spacing: float
) -> np.ndarray:
    """Affine of the grid produced by resampling to `target_spacing` mm.

    Each column (one per array axis) is scaled by target/original spacing, so
    the axis directions stay the same and voxel (0, 0, 0) keeps its position.
    Steps 2 and 3 both call this, which keeps annotations and images aligned.
    """
    new_affine = affine.copy()
    scale = np.asarray(target_spacing, dtype=float) / np.asarray(spacing, dtype=float)
    for axis in range(3):
        new_affine[:3, axis] = affine[:3, axis] * scale[axis]
    return new_affine


def voxel_to_world(affine: np.ndarray, ijk: Sequence[float]) -> np.ndarray:
    return (affine @ np.array([*ijk, 1.0]))[:3]


def world_to_voxel(affine: np.ndarray, xyz: Sequence[float]) -> np.ndarray:
    return (np.linalg.inv(affine) @ np.array([*xyz, 1.0]))[:3]


def map_voxel(
    ijk: Sequence[float], src_affine: np.ndarray, dst_affine: np.ndarray
) -> np.ndarray:
    """Re-express a voxel index of the source grid in the destination grid."""
    return world_to_voxel(dst_affine, voxel_to_world(src_affine, ijk))
