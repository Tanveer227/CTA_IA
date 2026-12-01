"""DICOM folder inspection, slice filtering and external converter calls.

A hospital "series folder" can mix slices from several acquisitions (e.g. a
localiser plus the diagnostic CTA). Before conversion we keep only the
majority acquisition and drop slices with abnormal spacing.
"""

import logging
import os
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pydicom
import SimpleITK as sitk

DICOM_EXTS = (".dcm", "")   # hospital exports often have no extension


# ──────────────────────────────────────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────────────────────────────────────

def read_header(path: Path) -> Optional[pydicom.Dataset]:
    """Read a DICOM header (no pixels); None if the file isn't DICOM."""
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    except Exception:
        return None


def is_dicom_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in DICOM_EXTS
        and read_header(path) is not None
    )


def first_header(folder: Path) -> Optional[pydicom.Dataset]:
    """Header of the first DICOM file in a folder (used for series metadata)."""
    for p in sorted(folder.iterdir()):
        if is_dicom_file(p):
            return read_header(p)
    return None


def find_series_dirs(root: Path, skip: Set[str]) -> List[Path]:
    """All folders under `root` that directly contain DICOM files.

    Folders whose name is in `skip` (known problematic series) are ignored.
    """
    found = []
    for dirpath, _, filenames in os.walk(root):
        folder = Path(dirpath)
        if folder.name in skip:
            logging.info(f"Skipping problematic series: {folder.name}")
            continue
        if any(is_dicom_file(folder / name) for name in filenames):
            found.append(folder)
    return sorted(found, key=lambda p: p.name)


# ──────────────────────────────────────────────────────────────────────────────
# Majority-acquisition filtering
# ──────────────────────────────────────────────────────────────────────────────

def acquisition_key(ds: pydicom.Dataset, with_orientation: bool) -> tuple:
    """Key identifying which acquisition a slice belongs to.

    (Rows, Columns, PixelSpacing row/col) and optionally the rounded
    ImageOrientationPatient. Slices sharing the key belong together.
    """
    rows = int(ds.get("Rows", -1))
    cols = int(ds.get("Columns", -1))
    ps = ds.get("PixelSpacing", None)
    ps_row, ps_col = (round(float(ps[0]), 2), round(float(ps[1]), 2)) if ps and len(ps) >= 2 else (None, None)
    key = (rows, cols, ps_row, ps_col)
    if with_orientation:
        iop = ds.get("ImageOrientationPatient", None)
        orient = tuple(round(float(x), 3) for x in iop) if iop and len(iop) == 6 else None
        key = key + (orient,)
    return key


@dataclass
class FolderAudit:
    dicom_files: int
    majority_key: Optional[tuple]
    n_series: int


def audit_folder(folder: Path, with_orientation: bool = False) -> FolderAudit:
    """Count DICOM files and find the most common acquisition key."""
    keys: Counter = Counter()
    series: Set[Tuple[str, str]] = set()
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() not in DICOM_EXTS:
            continue
        ds = read_header(p)
        if ds is None:
            continue
        keys[acquisition_key(ds, with_orientation)] += 1
        series.add((str(ds.get("PatientID", "")), str(ds.get("SeriesInstanceUID", ""))))
    majority = keys.most_common(1)[0][0] if keys else None
    return FolderAudit(sum(keys.values()), majority, len(series))


def filter_by_slice_spacing(
    slices: List[Tuple[Path, pydicom.Dataset]],
    tolerance: float,
) -> Tuple[List[Tuple[Path, pydicom.Dataset]], int, Optional[float]]:
    """Drop slices whose gap to the previous kept slice is abnormal.

    The stacking axis is the patient axis most slice normals point along.
    A gap is "normal" if it lies within [median / tol, median × tol]. After
    three consecutive outliers the next slice is accepted anyway, so a real
    change in spacing does not wipe out the rest of the stack.

    Returns (kept slices, number removed, median spacing).
    """
    # 1) Which patient axis (x/y/z) is the stacking direction?
    axis_votes = Counter()
    for _, ds in slices:
        iop = ds.get("ImageOrientationPatient", None)
        if iop and len(iop) >= 6:
            normal = np.cross([float(v) for v in iop[:3]], [float(v) for v in iop[3:6]])
            if np.linalg.norm(normal) > 1e-6:
                axis_votes[int(np.argmax(np.abs(normal)))] += 1
    axis = axis_votes.most_common(1)[0][0] if axis_votes else 2

    # 2) Sort by position along that axis
    positioned = []
    for p, ds in slices:
        pos = ds.get("ImagePositionPatient", None)
        if pos and len(pos) >= 3:
            try:
                positioned.append((p, ds, float(pos[axis])))
            except (TypeError, ValueError):
                continue
    if len(positioned) <= 2:
        return slices, 0, None
    positioned.sort(key=lambda t: t[2])

    gaps = [b[2] - a[2] for a, b in zip(positioned, positioned[1:]) if abs(b[2] - a[2]) > 1e-3]
    if not gaps:
        return slices, 0, None
    median = float(np.median(np.abs(gaps)))
    lo, hi = median / tolerance, median * tolerance

    # 3) Walk the stack, keeping slices with a normal gap to the last kept one
    kept, removed, streak, prev = [], 0, 0, None
    for p, ds, z in positioned:
        if prev is None or lo <= abs(z - prev) <= hi or streak >= 2:
            kept.append((p, ds))
            prev, streak = z, 0
        else:
            removed += 1
            streak += 1
    return kept, removed, median


def prepare_majority_subset(
    src: Path,
    dst: Path,
    majority_key: tuple,
    spacing_filter: bool = True,
    spacing_tolerance: float = 2.0,
) -> Tuple[int, Optional[str]]:
    """Symlink (or copy) the majority-acquisition slices of `src` into `dst`.

    The key length tells whether orientation is part of the match.
    Returns (number of files placed, optional log message).
    """
    dst.mkdir(parents=True, exist_ok=True)
    with_orientation = len(majority_key) == 5

    matching = []
    for p in src.iterdir():
        if not p.is_file():
            continue
        ds = read_header(p)
        if ds is not None and acquisition_key(ds, with_orientation) == majority_key:
            matching.append((p, ds))

    msg = None
    if spacing_filter and len(matching) > 2:
        matching, removed, median = filter_by_slice_spacing(matching, spacing_tolerance)
        if removed:
            msg = f"Slice-spacing filter removed {removed} slices (median gap {median:.2f} mm)"

    for p, _ in matching:
        target = dst / p.name
        try:
            target.symlink_to(p)
        except OSError:
            shutil.copy2(p, target)
    return len(matching), msg


# ──────────────────────────────────────────────────────────────────────────────
# External converters
# ──────────────────────────────────────────────────────────────────────────────

def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(f"'{name}' not found in PATH")
    return path


def run_cmd(cmd: List[str]) -> Tuple[int, str]:
    """Run a command; return (exit code, stdout + stderr)."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout + "\n" + proc.stderr


def run_dcm2niix(src: Path, out: Path, flags: Iterable[str]) -> Tuple[bool, str]:
    """Convert a DICOM folder; success = exit 0 and at least one NIfTI written."""
    out.mkdir(parents=True, exist_ok=True)
    code, log = run_cmd([require_tool("dcm2niix"), *flags, "-o", str(out), str(src)])
    return code == 0 and any(out.glob("*.nii*")), log


def run_gdcmconv_raw(src: Path, dst: Path) -> Tuple[bool, str]:
    """Decompress every DICOM in `src` into `dst` (fallback for odd encodings)."""
    gdcm = require_tool("gdcmconv")
    dst.mkdir(parents=True, exist_ok=True)
    done, errors = 0, []
    for p in src.iterdir():
        if not p.is_file() or read_header(p) is None:
            continue
        code, log = run_cmd([gdcm, "--raw", str(p), str(dst / p.name)])
        if code == 0:
            done += 1
        else:
            errors.append(f"{p.name}: {log.strip()}")
    return done > 0, f"gdcmconv processed {done} files" + ("\n" + "\n".join(errors) if errors else "")


# ──────────────────────────────────────────────────────────────────────────────
# SimpleITK series reading (used for annotation coordinates)
# ──────────────────────────────────────────────────────────────────────────────

def read_series_volume(folder: Path, series_uid: str) -> Tuple[sitk.Image, Dict[str, int]]:
    """Load a DICOM series as one 3D SimpleITK image.

    SimpleITK sorts the slices by physical position. Also returns
    {SOPInstanceUID: slice index} so a click on a given slice file can be
    placed at the right depth in the volume.
    """
    reader = sitk.ImageSeriesReader()
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()

    # The series may sit in a sub-folder; search for it if not found directly.
    if series_uid not in reader.GetGDCMSeriesIDs(str(folder)):
        for sub in folder.rglob("*"):
            if sub.is_dir() and series_uid in reader.GetGDCMSeriesIDs(str(sub)):
                folder = sub
                break

    files = reader.GetGDCMSeriesFileNames(str(folder), series_uid)
    if not files:
        raise RuntimeError(f"No DICOM files for SeriesInstanceUID={series_uid}")
    reader.SetFileNames(files)
    img = reader.Execute()

    # Some readers return 4D with a single time point; drop that axis.
    if img.GetDimension() == 4:
        sx, sy, sz, st = img.GetSize()
        if st != 1:
            raise RuntimeError(f"4D series with T={st} not supported: {series_uid}")
        img = sitk.Extract(img, size=[sx, sy, sz, 0], index=[0, 0, 0, 0])

    sop_to_slice = {}
    for i, f in enumerate(files):
        try:
            sop = reader.GetMetaData(i, "0008|0018")
        except Exception:
            ds = read_header(Path(f))
            sop = str(ds.get("SOPInstanceUID", "")) if ds else ""
        sop_to_slice[sop.strip()] = i
    return img, sop_to_slice


# ──────────────────────────────────────────────────────────────────────────────
# Metadata
# ──────────────────────────────────────────────────────────────────────────────

METADATA_TAGS = [
    "PatientID", "PatientAge", "PatientSex", "StudyInstanceUID", "SeriesInstanceUID",
    "SOPInstanceUID", "Modality", "StudyDate", "SeriesDescription", "BodyPartExamined",
    "SliceThickness", "Rows", "Columns", "Manufacturer", "ManufacturerModelName", "KVP",
    "XRayTubeCurrent", "ConvolutionKernel", "NumberOfFrames", "ImageType",
    "AcquisitionNumber", "SeriesNumber",
]


def extract_metadata(ds: pydicom.Dataset) -> Dict:
    """Flat, JSON-serialisable dict of useful header fields."""
    meta: Dict = {"metadata_version": 1}
    for tag in METADATA_TAGS:
        val = ds.get(tag, None)
        if val is None:
            meta[tag] = None
        elif hasattr(val, "__iter__") and not isinstance(val, str):
            meta[tag] = [str(v) for v in val]
        else:
            meta[tag] = str(val)
    for tag in ("PixelSpacing", "ImageOrientationPatient"):
        val = ds.get(tag, None)
        try:
            meta[tag] = [float(v) for v in val] if val else None
        except Exception:
            meta[tag] = None
    return meta
