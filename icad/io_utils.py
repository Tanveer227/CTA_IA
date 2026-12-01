"""Small file-system, JSON, logging and NIfTI helpers shared by all steps."""

import json
import logging
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import nibabel as nib
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

def setup_logging(level: int = logging.INFO) -> None:
    """Configure a simple '[LEVEL] message' logger for the step scripts."""
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


# ──────────────────────────────────────────────────────────────────────────────
# Files and folders
# ──────────────────────────────────────────────────────────────────────────────

def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def find_one(folder: Path, patterns: Iterable[str]) -> Optional[Path]:
    """Return the first file in `folder` matching any glob pattern, in order.

    Lets each step prefer the canonical file name (e.g. "{uid}.nii.gz") but
    still accept data produced by the older scripts with different names.
    """
    if not folder.is_dir():
        return None
    for pattern in patterns:
        hits = sorted(folder.glob(pattern))
        if hits:
            return hits[0]
    return None


def series_dirs(root: Path) -> List[Path]:
    """Sorted list of per-series sub-folders (one per SeriesInstanceUID)."""
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def find_nifti(series_dir: Path) -> Optional[Path]:
    """Locate the CTA volume inside a 01_nifti/{uid}/ folder."""
    uid = series_dir.name
    return find_one(series_dir, [f"{uid}.nii.gz", "*.nii.gz", "*.nii"])


def find_annotation_json(series_dir: Path) -> Optional[Path]:
    """Locate the annotation JSON inside an 01_nifti or 02_annotations folder."""
    uid = series_dir.name
    return find_one(series_dir, [f"{uid}.annotations.json", "*.annotations.json"])


def find_vesselness(series_dir: Path) -> Optional[Path]:
    """Locate the vesselness map inside a 03_vessels/{all,curated}/{uid}/ folder."""
    return find_one(series_dir, ["*_vesselness.nii.gz"])


# ──────────────────────────────────────────────────────────────────────────────
# NIfTI
# ──────────────────────────────────────────────────────────────────────────────

def load_nifti_ras(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI and reorient it to RAS+ (no-op if it already is)."""
    return nib.as_closest_canonical(nib.load(str(path)))


def nifti_spacing(img: nib.Nifti1Image) -> np.ndarray:
    """Voxel size (mm) along the three array axes."""
    return np.array(img.header.get_zooms()[:3], dtype=float)


def save_nifti(
    data: np.ndarray,
    affine: np.ndarray,
    path: Path,
    spacing: Optional[Tuple[float, float, float]] = None,
) -> None:
    """Write `data` with `affine`; optionally set the header voxel size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data, affine)
    if spacing is not None:
        img.header.set_zooms(spacing)
    nib.save(img, str(path))
