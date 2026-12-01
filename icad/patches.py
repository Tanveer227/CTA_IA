"""Fixed-size 3D patch cropping, negative mining and label files.

Axis convention
---------------
Vesselness volumes are loaded with nibabel and transposed to (Z, Y, X):

    patch array axis 0 (Z) = nibabel axis 2 = nifti_z_resampled  (superior)
    patch array axis 1 (Y) = nibabel axis 1 = nifti_y_resampled  (anterior)
    patch array axis 2 (X) = nibabel axis 0 = nifti_x_resampled  (right)

This is the same layout SimpleITK's GetArrayFromImage returns, so patches
are identical to those of the original pipeline.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np

from . import config
from .classes import location_to_id

PZ, PY, PX = config.PATCH_SHAPE_ZYX
HZ, HY, HX = PZ // 2, PY // 2, PX // 2


def load_zyx(path: Path) -> np.ndarray:
    """Load a NIfTI as float32 in (Z, Y, X) order (see module docstring)."""
    data = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    return np.ascontiguousarray(data.transpose(2, 1, 0))


def load_aneurysms(annotation_json: Path) -> List[Dict]:
    """Aneurysm centres (resampled voxel coords) with class ids.

    Annotations with an unknown location or no resampled coordinates are
    skipped. x/y/z here are nibabel axes 0/1/2 on the 0.5 mm grid.
    """
    with open(annotation_json) as f:
        data = json.load(f)

    out = []
    for a in data.get("annotations", []):
        cls = location_to_id(a.get("location", ""))
        if cls == 0 or a.get("nifti_x_resampled") is None:
            continue
        out.append({
            "class": cls,
            "location": a["location"].strip(),
            "x": float(a["nifti_x_resampled"]),
            "y": float(a["nifti_y_resampled"]),
            "z": float(a["nifti_z_resampled"]),
        })
    return out


def extract_patch(volume: np.ndarray, cx: float, cy: float, cz: float) -> Tuple[np.ndarray, int, int, int]:
    """Crop a (PZ, PY, PX) patch around (cx, cy, cz).

    The centre is clamped so the patch fits inside the volume; near a
    border the patch is therefore shifted, not padded. Returns the patch and
    the centre actually used (needed to place the label inside the patch).
    """
    Z, Y, X = volume.shape
    cx = int(np.clip(round(cx), HX, X - HX - 1))
    cy = int(np.clip(round(cy), HY, Y - HY - 1))
    cz = int(np.clip(round(cz), HZ, Z - HZ - 1))

    patch = np.zeros(config.PATCH_SHAPE_ZYX, dtype=np.float32)
    crop = volume[cz - HZ:cz + HZ, cy - HY:cy + HY, cx - HX:cx + HX]
    patch[:crop.shape[0], :crop.shape[1], :crop.shape[2]] = crop
    return patch, cx, cy, cz


def make_label(aneurysms: List[Dict], cx: int, cy: int, cz: int, positive: bool) -> Dict:
    """Label dict; box centres are given relative to the patch corner."""
    boxes = [{
        "class": a["class"],
        "location": a["location"],
        "cx": round(a["x"] - cx + HX, 2),
        "cy": round(a["y"] - cy + HY, 2),
        "cz": round(a["z"] - cz + HZ, 2),
        "w": 10.0, "h": 10.0, "d": 10.0,     # nominal box size (voxels)
    } for a in aneurysms]
    return {"has_aneurysm": positive, "boxes": boxes}


def save_patch(patch: np.ndarray, label: Dict, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{stem}.npy", patch)
    with open(out_dir / f"{stem}.json", "w") as f:
        json.dump(label, f, indent=2)


def _far_from_aneurysms(cx: int, cy: int, cz: int, aneurysms: List[Dict]) -> bool:
    """False if the point is within the exclusion box of any aneurysm."""
    for a in aneurysms:
        if (abs(cx - a["x"]) < config.NEG_MIN_DIST_XY
                and abs(cy - a["y"]) < config.NEG_MIN_DIST_XY
                and abs(cz - a["z"]) < config.NEG_MIN_DIST_Z):
            return False
    return True


def mine_negative_centres(
    volume: np.ndarray, aneurysms: List[Dict], n_needed: int, rng: random.Random
) -> List[Tuple[int, int, int]]:
    """Random (x, y, z) centres on vessel tissue, away from aneurysms.

    Candidates: vesselness > threshold, and far enough from the border for
    a full patch. May return fewer than `n_needed` if candidates run out.
    """
    if n_needed <= 0:
        return []
    Z, Y, X = volume.shape
    mz, my, mx = HZ + 2, HY + 2, HX + 2

    cand = np.argwhere(volume > config.VESSEL_THRESHOLD)            # rows of (z, y, x)
    inside = (
        (cand[:, 0] >= mz) & (cand[:, 0] < Z - mz)
        & (cand[:, 1] >= my) & (cand[:, 1] < Y - my)
        & (cand[:, 2] >= mx) & (cand[:, 2] < X - mx)
    )
    cand = cand[inside]
    if len(cand) == 0:
        return []

    centres = []
    for _ in range(n_needed * config.NEG_MAX_TRIES):
        if len(centres) == n_needed:
            break
        z, y, x = (int(v) for v in cand[rng.randint(0, len(cand) - 1)])
        if _far_from_aneurysms(x, y, z, aneurysms):
            centres.append((x, y, z))
    return centres
