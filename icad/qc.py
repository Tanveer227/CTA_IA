"""Automatic quality-control checks on converted NIfTI volumes.

Checks only flag problems (written to suspects.csv); nothing is deleted.
"""

from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np

from . import config
from .io_utils import read_json


def qc_record(nifti: Path) -> Dict:
    """Shape, spacing, intensity stats and QC flags for one volume.

    Flags:
      slab            too few slices or too short in z (localiser, not a CTA)
      xy_anisotropic  in-plane pixel sizes differ noticeably
      derived_only    ImageType is DERIVED without ORIGINAL (post-processed)
      flat_intensity  (almost) constant image — blank or corrupt
      json_missing    no dcm2niix sidecar found
      load_failed     the file could not be read
    """
    rec: Dict = {"nifti_path": str(nifti), "flags": []}
    try:
        img = nib.load(str(nifti))
        nx, ny, nz = (int(s) for s in img.shape[:3])
        dx, dy, dz = (float(z) for z in img.header.get_zooms()[:3])
        data = img.get_fdata(dtype=np.float32)
    except Exception as e:
        rec.update(error=str(e), flags=["load_failed"])
        return rec

    lo, med, hi = np.percentile(data, [0.5, 50, 99.5])
    mn, mx = float(np.nanmin(data)), float(np.nanmax(data))
    aniso = abs(dx - dy) / max(1e-6, 0.5 * (dx + dy))
    rec.update(
        Nx=nx, Ny=ny, Nz=nz, dx=dx, dy=dy, dz=dz,
        min=mn, p0_5=float(lo), median=float(med), p99_5=float(hi), max=mx,
        xy_aniso=float(aniso),
        long_volume=bool(nz >= config.QC_MIN_SLICES and dz <= config.QC_MAX_DZ_MM),
    )

    flags = []
    if nz < config.QC_SLAB_SLICES or nz * dz < config.QC_Z_SPAN_MIN_MM:
        flags.append("slab")
    if aniso > config.QC_XY_ANISO_TOL:
        flags.append("xy_anisotropic")
    if mx - mn < 1e-3:
        flags.append("flat_intensity")

    sidecar = nifti.with_name(nifti.name.removesuffix(".gz").removesuffix(".nii") + ".json")
    if sidecar.exists():
        image_type = [t.upper() for t in read_json(sidecar).get("ImageType", [])]
        if "DERIVED" in image_type and "ORIGINAL" not in image_type:
            flags.append("derived_only")
    else:
        flags.append("json_missing")

    rec["flags"] = flags
    return rec
