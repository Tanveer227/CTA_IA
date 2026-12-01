"""Radiologist annotations: CSV loading and DICOM-pixel → NIfTI-voxel mapping.

Each CSV row is a click (x, y) on one 2D DICOM slice. To place it in the
3D NIfTI we go through physical space (mm), which both files share:

    (x, y) on slice k ──DICOM geometry──▶ world mm ──inverse NIfTI affine──▶ (i, j, k')
"""

import ast
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
import SimpleITK as sitk

from .dicom_utils import read_series_volume


def load_annotation_csv(path: Path) -> pd.DataFrame:
    """Load the annotation CSV and unpack the `coordinates` column.

    Expected columns: SeriesInstanceUID (or SeriesUID), SOPInstanceUID,
    location, coordinates — the latter a dict string like "{'x': 250, 'y': 300}"
    with an optional frame index 'f' for multi-frame files.
    Adds columns dicom_x, dicom_y, dicom_f (−1 if no frame index).
    """
    df = pd.read_csv(path)
    if "SeriesUID" in df.columns and "SeriesInstanceUID" not in df.columns:
        df = df.rename(columns={"SeriesUID": "SeriesInstanceUID"})
    if "coordinates" not in df.columns:
        logging.warning(f"No 'coordinates' column in {path}; annotations will be skipped")
        return df.iloc[0:0]

    coords = df["coordinates"].apply(ast.literal_eval)
    df["dicom_x"] = coords.apply(lambda c: float(c["x"]))
    df["dicom_y"] = coords.apply(lambda c: float(c["y"]))
    df["dicom_f"] = coords.apply(lambda c: int(c.get("f", -1)))
    return df


def load_skip_list(path: Path) -> Set[str]:
    """SeriesInstanceUIDs listed in the problematic-series CSV (column
    `series_instanceUID`). Missing file → empty set."""
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if "series_instanceUID" not in df.columns:
        logging.warning(f"Column 'series_instanceUID' missing in {path}")
        return set()
    return set(df["series_instanceUID"].dropna().astype(str).str.strip())


def uv_from_xy(x: float, y: float, rows: int, cols: int, mode: str) -> Tuple[float, float]:
    """Convert the annotation tool's (x, y) into a SimpleITK continuous index.

    In SimpleITK, integer index 0 is the *centre* of the first pixel.
      pixel_center_0 : (x, y) already uses that convention
      pixel_corner_0 : original pipeline's mode; adds +0.5
                       (NOTE: a true corner→centre shift would be −0.5)
      pixel_*_1      : 1-based variants
      norm_*         : (x, y) given as a fraction of the image size
    """
    shifts = {
        "pixel_corner_0": (x + 0.5, y + 0.5),
        "pixel_center_0": (x, y),
        "pixel_corner_1": (x - 0.5, y - 0.5),
        "pixel_center_1": (x - 1.0, y - 1.0),
        "norm_corner": (x * cols + 0.5, y * rows + 0.5),
        "norm_center": (x * cols, y * rows),
    }
    if mode not in shifts:
        raise ValueError(f"Unknown coordinate mode: {mode}")
    return shifts[mode]


def convert_series_annotations(
    rows: pd.DataFrame,
    dicom_dir: Path,
    series_uid: str,
    nifti_path: Path,
    coord_mode: str,
) -> Tuple[List[Dict], List[str]]:
    """Map every annotation row of one series into NIfTI voxel coordinates.

    Returns (list of annotation dicts, list of error messages).
    """
    errors: List[str] = []
    try:
        dicom_img, sop_to_slice = read_series_volume(dicom_dir, series_uid)
        nifti_img = sitk.ReadImage(str(nifti_path))
    except Exception as e:
        return [], [f"{series_uid}: could not load volumes for annotation mapping: {e}"]

    cols, rows_px = dicom_img.GetSize()[:2]
    out = []
    for _, r in rows.iterrows():
        sop = str(r.get("SOPInstanceUID", "")).strip()
        frame = int(r["dicom_f"])
        try:
            # Which slice was clicked: explicit frame index, else look up the file
            if frame >= 0:
                k = frame
            elif sop in sop_to_slice:
                k = sop_to_slice[sop]
            else:
                raise KeyError(f"SOPInstanceUID {sop} not in series")

            u, v = uv_from_xy(r["dicom_x"], r["dicom_y"], rows_px, cols, coord_mode)
            world = dicom_img.TransformContinuousIndexToPhysicalPoint((u, v, float(k)))
            i, j, kk = nifti_img.TransformPhysicalPointToContinuousIndex(world)
        except Exception as e:
            errors.append(f"{series_uid}: annotation on {sop} failed: {e}")
            continue

        out.append({
            "SOPInstanceUID": sop,
            "location": str(r.get("location", "")).strip(),
            "dicom_x": float(r["dicom_x"]),
            "dicom_y": float(r["dicom_y"]),
            "dicom_f": frame if frame >= 0 else None,
            # NIfTI voxel index (array axes 0, 1, 2 = R, A, S after RAS reorientation)
            "nifti_x": float(i),
            "nifti_y": float(j),
            "nifti_z": float(kk),
        })
    return out, errors
