"""Convert one DICOM series folder into a single RAS-oriented 3D NIfTI.

Flow for one series:
    1. keep only the majority acquisition (+ drop abnormal slice gaps)
    2. dcm2niix  (fallback: gdcmconv --raw, then dcm2niix again)
    3. if several NIfTIs come out, keep the primary one
    4. make sure it is 3D; on an "orthonormal" error, redo step 1 with
       orientation included in the majority key and convert again
    5. rename to {uid}.nii.gz and reorient to RAS+
"""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import nibabel as nib
import SimpleITK as sitk

from . import config
from .dicom_utils import audit_folder, prepare_majority_subset, run_dcm2niix, run_gdcmconv_raw
from .io_utils import read_json, write_json


@dataclass
class ConversionResult:
    nifti: Optional[Path]          # final {uid}.nii.gz, or None on failure
    dicom_dir: Path                # folder actually converted (needed for annotations)
    logs: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class OrthonormalError(RuntimeError):
    """SimpleITK refused the volume because slice orientations were mixed."""


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _sidecar(nifti: Path) -> Path:
    """dcm2niix JSON sidecar that belongs to a .nii / .nii.gz file."""
    name = nifti.name.removesuffix(".gz").removesuffix(".nii")
    return nifti.with_name(name + ".json")


def _convert(dicom_dir: Path, out_dir: Path, work_dir: Path, gdcm_first: bool, res: ConversionResult) -> bool:
    """dcm2niix with a gdcmconv fallback. Returns True if a NIfTI was written."""
    raw_dir = work_dir / "raw"
    if gdcm_first:
        ok, log = run_gdcmconv_raw(dicom_dir, raw_dir)
        res.logs.append(log)
        ok, log = run_dcm2niix(raw_dir, out_dir, config.DCM2NIIX_FLAGS)
    else:
        ok, log = run_dcm2niix(dicom_dir, out_dir, config.DCM2NIIX_FLAGS)
        if not ok:
            res.logs.append("dcm2niix failed; retrying via gdcmconv --raw")
            gdcm_ok, gdcm_log = run_gdcmconv_raw(dicom_dir, raw_dir)
            res.logs.append(gdcm_log)
            if gdcm_ok:
                ok, log2 = run_dcm2niix(raw_dir, out_dir, config.DCM2NIIX_FLAGS)
                log += "\n" + log2
    if not ok:
        res.errors.append("dcm2niix conversion failed:\n" + log)
    return ok


def _select_primary(out_dir: Path, res: ConversionResult) -> Optional[Path]:
    """Keep one NIfTI when dcm2niix splits a series; delete the rest.

    dcm2niix adds suffixes like "_e2" or "_ROI1" to secondary outputs, so a
    file without "_" in its name is preferred.
    """
    files = sorted(out_dir.glob("*.nii*"), key=lambda p: p.name)
    if len(files) <= 1:
        return files[0] if files else None

    plain = [f for f in files if "_" not in f.name.split(".")[0]]
    primary = (plain or files)[0]
    for f in files:
        if f != primary:
            f.unlink(missing_ok=True)
            _sidecar(f).unlink(missing_ok=True)
            res.logs.append(f"Removed secondary output: {f.name}")
    res.logs.append(f"Selected primary NIfTI: {primary.name}")
    return primary


def _ensure_3d(nifti: Path) -> bool:
    """Collapse a 4D file with a single time point to 3D (in place)."""
    try:
        img = sitk.ReadImage(str(nifti))
    except RuntimeError as e:
        if "orthonormal direction cosines" in str(e):
            raise OrthonormalError(str(e)) from e
        logging.warning(f"SimpleITK could not read {nifti}: {e}")
        return False
    if img.GetDimension() == 3:
        return True
    sx, sy, sz, st = img.GetSize()
    if img.GetDimension() == 4 and st == 1:
        sitk.WriteImage(sitk.Extract(img, size=[sx, sy, sz, 0], index=[0, 0, 0, 0]), str(nifti))
        return True
    logging.warning(f"Unsupported image shape {img.GetSize()} in {nifti}")
    return False


def _finalise(nifti: Path, uid: str, to_ras: bool) -> Path:
    """Rename to {uid}.nii.gz (+ sidecar) and reorient to RAS+."""
    final = nifti.with_name(f"{uid}.nii.gz")
    sidecar = _sidecar(nifti)

    # Write to a temporary name first: nibabel reads lazily, so saving over
    # the file it is still reading from could corrupt it.
    img = nib.load(str(nifti))
    if to_ras:
        img = nib.as_closest_canonical(img)
    tmp = final.with_name(f"{uid}.tmp.nii.gz")
    nib.save(img, str(tmp))
    nifti.unlink(missing_ok=True)
    tmp.replace(final)

    if sidecar.exists():
        meta = read_json(sidecar)
        if to_ras:
            meta.update({"Orientation": "RAS", "OrientationConverted": True})
        write_json(final.with_name(f"{uid}.json"), meta)
        if sidecar != final.with_name(f"{uid}.json"):
            sidecar.unlink(missing_ok=True)
    return final


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def convert_series(
    src_dir: Path,
    out_dir: Path,
    work_dir: Path,
    uid: str,
    *,
    use_majority: bool = True,
    spacing_filter: bool = True,
    gdcm_first: bool = False,
    to_ras: bool = True,
) -> ConversionResult:
    """Convert one series folder. `work_dir` must stay alive until the
    caller is done with `result.dicom_dir` (annotation conversion uses it)."""
    res = ConversionResult(nifti=None, dicom_dir=src_dir)

    # Start from a clean output folder so stale files from a previous run
    # can't be picked up as the "primary" NIfTI.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # 1) Majority acquisition subset
    audit = audit_folder(src_dir)
    res.logs.append(f"Audit: {audit.dicom_files} DICOM, majority={audit.majority_key}, series={audit.n_series}")
    if audit.dicom_files == 0:
        res.errors.append("No DICOM files found")
        return res

    subset_dir = work_dir / "subset"
    if use_majority and audit.majority_key is not None:
        n, msg = prepare_majority_subset(
            src_dir, subset_dir, audit.majority_key,
            spacing_filter, config.SLICE_SPACING_TOLERANCE,
        )
        res.logs.append(f"Majority subset: {n} files")
        if msg:
            res.logs.append(msg)
        if n > 0:
            res.dicom_dir = subset_dir

    # 2–3) Convert and pick the primary output
    if not _convert(res.dicom_dir, out_dir, work_dir, gdcm_first, res):
        return res
    nifti = _select_primary(out_dir, res)
    if nifti is None:
        res.errors.append("No NIfTI produced")
        return res

    # 4) Ensure 3D; recover from mixed-orientation series
    try:
        ok = _ensure_3d(nifti)
    except OrthonormalError as e:
        res.logs.append(f"{e} → retrying with orientation-aware majority subset")
        audit = audit_folder(src_dir, with_orientation=True)
        if audit.majority_key is None:
            res.errors.append("No majority found with orientation filtering")
            return res
        shutil.rmtree(subset_dir, ignore_errors=True)
        n, msg = prepare_majority_subset(
            src_dir, subset_dir, audit.majority_key,
            spacing_filter, config.SLICE_SPACING_TOLERANCE,
        )
        if n == 0:
            res.errors.append("Orientation-aware subset is empty")
            return res
        res.dicom_dir = subset_dir
        shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        ok, log = run_dcm2niix(subset_dir, out_dir, config.DCM2NIIX_FLAGS)
        nifti = _select_primary(out_dir, res) if ok else None
        if nifti is None:
            res.errors.append("Orientation-aware re-conversion failed:\n" + log)
            return res
        try:
            ok = _ensure_3d(nifti)
        except OrthonormalError as e2:
            res.errors.append(f"Still not orthonormal after re-conversion: {e2}")
            return res
        res.logs.append("Recovered with orientation-aware subset")
    if not ok:
        res.errors.append("Could not produce a 3D volume")
        return res

    # 5) Canonical name + RAS orientation
    res.nifti = _finalise(nifti, uid, to_ras)
    return res
