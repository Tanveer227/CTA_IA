"""Vessel extraction: isotropic resampling, Frangi vesselness and masking.

Arrays here are in nibabel order (x, y, z) = (R, A, S) after RAS loading.
"""

import logging
from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, generate_binary_structure, label, zoom
from skimage.filters import frangi

from . import config


def resample_to_isotropic(volume: np.ndarray, spacing: Sequence[float], target: float) -> np.ndarray:
    """Linear resampling so every voxel is `target` mm on each side."""
    factors = [s / target for s in spacing]
    return zoom(volume, factors, order=1).astype(np.float32)


def vesselness(volume: np.ndarray) -> np.ndarray:
    """Frangi bright-tube score, normalised to [0, 1].

    Divides by the 99.5th percentile instead of the max, so a few extreme
    voxels don't squash everything else; then clips to [0, 1].
    """
    v = frangi(
        volume,
        sigmas=config.FRANGI_SIGMAS,
        alpha=config.FRANGI_ALPHA,
        beta=config.FRANGI_BETA,
        gamma=config.FRANGI_GAMMA,
        black_ridges=False,          # contrast-filled vessels are bright
    ).astype(np.float32)
    top = np.percentile(v, 99.5)
    if top > 0:
        v /= top
    return np.clip(v, 0, 1)


def vesselness_memory_safe(volume: np.ndarray) -> np.ndarray:
    """Run Frangi directly, or on a 2× downsampled copy for huge volumes.

    Frangi holds several float copies of the volume (Hessian components), so
    very large scans can run out of RAM. The coarse result is upsampled back
    to the original grid. Note: on the coarse copy the sigmas double in mm.
    """
    if volume.size <= config.LARGE_VOLUME_VOXELS:
        return vesselness(volume)

    logging.info(f"Large volume ({volume.size:,} voxels) → Frangi on 2× downsampled copy")
    small = zoom(volume, 0.5, order=1).astype(np.float32)
    v_small = vesselness(small)
    del small
    factors = np.array(volume.shape) / np.array(v_small.shape)
    return zoom(v_small, factors, order=1).astype(np.float32)


def central_roi(shape: Tuple[int, int, int], half_width: int) -> np.ndarray:
    """Boolean mask: a square box around the x/y centre, spanning all z.

    Bounds are clamped to the volume so small fields of view still work.
    """
    roi = np.zeros(shape, dtype=bool)
    xm, ym = shape[0] // 2, shape[1] // 2
    roi[max(xm - half_width, 0):xm + half_width, max(ym - half_width, 0):ym + half_width, :] = True
    return roi


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop connected components (6-connectivity) smaller than `min_size` voxels.

    Matches skimage < 0.26 remove_small_objects(mask, min_size). Done by hand
    because skimage 0.26 deprecated `min_size` and changed it to also drop
    components of exactly `min_size` voxels.
    """
    labels, _ = label(mask)
    too_small = np.bincount(labels.ravel()) < min_size
    return mask & ~too_small[labels]


def keep_largest_components(mask: np.ndarray, n: int) -> np.ndarray:
    """Keep the `n` largest connected components of a binary mask."""
    labels, count = label(mask)
    if count == 0:
        return mask.astype(np.uint8)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                                   # background is never kept
    keep = np.argsort(sizes)[::-1][:n]
    keep = keep[sizes[keep] > 0]
    return np.isin(labels, keep).astype(np.uint8)


def vessel_mask(v: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Binary vessel mask from vesselness + raw HU image.

    A voxel is vessel if it is tube-like, has contrast-blood intensity and
    lies in the central box. Then: drop small specks, smooth with one
    opening + closing, keep only the largest components.
    """
    mask = (v > config.VESSEL_THRESHOLD)
    mask &= (image > config.HU_MIN) & (image < config.HU_MAX)
    mask &= central_roi(image.shape, config.ROI_HALF_WIDTH)

    mask = remove_small_components(mask, config.MIN_COMPONENT_SIZE)
    structure = generate_binary_structure(3, 2)    # 18-connectivity
    mask = binary_opening(mask, structure=structure, iterations=1)
    mask = binary_closing(mask, structure=structure, iterations=1)
    return keep_largest_components(mask, config.MAX_COMPONENTS)
