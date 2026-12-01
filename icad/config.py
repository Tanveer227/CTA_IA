"""Central configuration: every data path and every tunable parameter.

All data lives under one root folder, with one sub-folder per pipeline step:

    <DATA_ROOT>/
    ├── 00_raw/
    │   ├── dicom/{SeriesInstanceUID}/*.dcm   raw DICOM, one folder per series
    │   ├── annotations.csv                    radiologist clicks (pixel coords)
    │   └── problematic_series.csv             series to skip
    ├── 01_nifti/{uid}/                        step 1: 3D volume + NIfTI-space annotations
    ├── 02_annotations/{uid}/                  step 2: annotations on the 0.5 mm grid
    ├── 03_vessels/all/{uid}/                  step 3: vesselness + mask for every scan
    ├── 03_vessels/curated/{uid}/              manual: scans that passed visual review
    ├── 04_labels/labels.csv                   step 4: 13-class label row per scan
    ├── 05_folds/fold{N}.csv                   step 5: stratified fold split
    ├── 06_patches/fold{N}/{positive,negative} step 6: training patches
    └── tmp/                                   scratch space for step 1

Override the root without editing code:  export CTA_IA_ROOT=/some/other/path
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

DATA_ROOT = Path(os.environ.get("CTA_IA_ROOT", "/data1/2022eeb1220/CTA_IA"))

# Inputs (placed here by hand)
RAW_DIR = DATA_ROOT / "00_raw"
DICOM_DIR = RAW_DIR / "dicom"
ANNOTATIONS_CSV = RAW_DIR / "annotations.csv"
PROBLEMATIC_CSV = RAW_DIR / "problematic_series.csv"

# Step outputs
NIFTI_DIR = DATA_ROOT / "01_nifti"
ANNOT_DIR = DATA_ROOT / "02_annotations"
VESSEL_DIR = DATA_ROOT / "03_vessels"
VESSEL_ALL_DIR = VESSEL_DIR / "all"
VESSEL_CURATED_DIR = VESSEL_DIR / "curated"
LABELS_CSV = DATA_ROOT / "04_labels" / "labels.csv"
FOLDS_DIR = DATA_ROOT / "05_folds"
PATCH_DIR = DATA_ROOT / "06_patches"
TMP_DIR = DATA_ROOT / "tmp"

# ──────────────────────────────────────────────────────────────────────────────
# Shared
# ──────────────────────────────────────────────────────────────────────────────

# Isotropic voxel size (mm) used by steps 2, 3 and 6. Steps 2 and 3 must agree.
TARGET_SPACING = 0.5

SEED = 42

# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — DICOM → NIfTI
# ──────────────────────────────────────────────────────────────────────────────

# dcm2niix: gzip output, write JSON sidecar, keep all slices, name by series no.
DCM2NIIX_FLAGS = ("-z", "y", "-b", "y", "-i", "n", "-f", "%s")

# How the annotation tool defines pixel (x, y). See annotations.uv_from_xy().
# NOTE: "pixel_corner_0" adds +0.5, which is what the original pipeline used.
COORD_MODE = "pixel_corner_0"

# Slices whose gap differs from the median gap by more than this factor are
# dropped before conversion (catches stray localiser slices).
SLICE_SPACING_TOLERANCE = 2.0

# Quality-control thresholds (flags only; nothing is deleted)
QC_MIN_SLICES = 80          # "long_volume" requires at least this many slices
QC_MAX_DZ_MM = 1.5          # ... and slice spacing at most this
QC_SLAB_SLICES = 32         # fewer slices than this → "slab"
QC_Z_SPAN_MIN_MM = 30.0     # shorter z-extent than this → "slab"
QC_XY_ANISO_TOL = 0.12      # |dx − dy| / mean > this → "xy_anisotropic"

# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — vessel extraction
# ──────────────────────────────────────────────────────────────────────────────

FRANGI_SIGMAS = (1, 2, 3)   # voxels at 0.5 mm → vessel radii ≈ 0.5–1.5 mm
FRANGI_ALPHA = 0.5          # plate suppression
FRANGI_BETA = 0.5           # blob suppression (note: aneurysm sacs are blob-like)
FRANGI_GAMMA = 15           # noise suppression, in raw HU units

VESSEL_THRESHOLD = 0.12     # vesselness cut-off (also used for negative mining)
HU_MIN = 120                # contrast-filled lumen lower bound
HU_MAX = 650                # excludes dense bone
ROI_HALF_WIDTH = 150        # voxels; keep only the central x/y box (±75 mm)
MIN_COMPONENT_SIZE = 1000   # voxels; drop smaller connected blobs
MAX_COMPONENTS = 50         # keep only the N largest connected components

# Volumes larger than this run Frangi on a 2× downsampled copy to save RAM.
LARGE_VOLUME_VOXELS = 80_000_000

# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — folds
# ──────────────────────────────────────────────────────────────────────────────

N_FOLDS = 5

# ──────────────────────────────────────────────────────────────────────────────
# Step 6 — patch extraction
# ──────────────────────────────────────────────────────────────────────────────

PATCH_SHAPE_ZYX = (32, 64, 64)   # 16 × 32 × 32 mm at 0.5 mm

MIN_POS_NONZERO = 50       # reject a positive patch with fewer non-zero voxels
MIN_NEG_NONZERO = 5        # same for negatives
NEG_PER_POS = 2            # negatives mined per positive (1:2 ratio)
NEG_MAX_TRIES = 1000       # sampling attempts per required negative

# A negative centre is rejected only if it is within BOTH distances of an
# aneurysm. NOTE: NEG_MIN_DIST_Z (10) < half patch depth (16), so a negative
# patch can still contain an aneurysm above/below it. Kept as in the original.
NEG_MIN_DIST_XY = 40
NEG_MIN_DIST_Z = 10
