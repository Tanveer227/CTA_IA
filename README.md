# ICAD — CTA preprocessing for intracranial aneurysm detection

Turns raw hospital CTA DICOMs plus radiologist click annotations into
fixed-size 3D vesselness patches for training an aneurysm classifier.

```
DICOM ─1─▶ NIfTI (RAS) ─────────────3─▶ vesselness + mask (0.5 mm) ─▶ manual curation
clicks ─1─▶ NIfTI voxel ─2─▶ 0.5 mm voxel ─────────────┐                   │
                                                       ▼                   ▼
                                     4 labels ─▶ 5 folds ─▶ 6 patches (32×64×64)
```

| Step | Script | What it does |
|---|---|---|
| 1 | `01_dicom_to_nifti.py` | DICOM series → 3D NIfTI (RAS+); clicks → NIfTI voxel coords; QC flags |
| 2 | `02_resample_annotations.py` | Maps annotation coords onto the 0.5 mm isotropic grid (header only) |
| 3 | `03_extract_vessels.py` | Resamples to 0.5 mm, Frangi vesselness, vessel mask |
| — | *manual* | Review step 3 output; copy good scans to `03_vessels/curated/` |
| 4 | `04_build_labels.py` | One row per curated scan with 13 location labels |
| 5 | `05_make_folds.py` | Multilabel-stratified 5-fold split by scan |
| 6 | `06_extract_patches.py` | Positive patches at aneurysms, 2× negatives from vessel tissue |

## Setup

```bash
pip install -e .                     # installs the `icad` package + dependencies
# dcm2niix and gdcmconv must be on PATH (step 1), e.g.
conda install -c conda-forge dcm2niix gdcm
```

## Data layout

All paths live in [`icad/config.py`](icad/config.py). The data root defaults
to `/data1/2022eeb1220/CTA_IA` and can be overridden with `CTA_IA_ROOT`.

```
<DATA_ROOT>/
├── 00_raw/
│   ├── dicom/{SeriesInstanceUID}/*.dcm    input
│   ├── annotations.csv                    input: SeriesInstanceUID, SOPInstanceUID, location, coordinates
│   └── problematic_series.csv             input: series_instanceUID column (skip-list)
├── 01_nifti/{uid}/                        {uid}.nii.gz, {uid}.annotations.json, qc_summary.csv
├── 02_annotations/{uid}/                  {uid}.annotations.json with *_resampled coords
├── 03_vessels/all/{uid}/                  {uid}_vesselness.nii.gz, {uid}_vessel_mask.nii.gz
├── 03_vessels/curated/{uid}/              hand-picked subset of all/
├── 04_labels/labels.csv
├── 05_folds/fold{1..5}.csv
└── 06_patches/fold{N}/{positive,negative}/*.npy + *.json
```

## Running

```bash
./run_pipeline.sh          # steps 1–3
# ... curate 03_vessels/all → 03_vessels/curated ...
./run_pipeline.sh 4 6      # steps 4–6
```

or step by step: `python scripts/03_extract_vessels.py --overwrite`.

## Conventions

- **Coordinates.** NIfTI volumes are RAS+. Annotation fields `nifti_x/y/z`
  are voxel indices along nibabel axes 0/1/2 (Right/Anterior/Superior).
- **Grid.** Steps 2 and 3 share `geometry.isotropic_affine()`, so
  `nifti_*_resampled` index directly into the step 3 volumes.
- **Patches** are saved as `(Z, Y, X)` arrays: axis 0 = `nifti_z_resampled`,
  axis 2 = `nifti_x_resampled`.
- **Classes.** Ids 1–13 are defined once in [`icad/classes.py`](icad/classes.py); 0 = negative.

## Package layout

```
icad/
├── config.py       paths and parameters
├── classes.py      the 13 locations and their ids
├── io_utils.py     file finding, JSON, NIfTI helpers
├── geometry.py     voxel ↔ world, isotropic grid affine
├── dicom_utils.py  DICOM audit, slice filtering, dcm2niix/gdcmconv
├── conversion.py   one series → one NIfTI
├── annotations.py  CSV loading, pixel → voxel mapping
├── qc.py           quality flags
├── vessels.py      Frangi + vessel mask
└── patches.py      patch cropping, negative mining
scripts/            the six numbered steps
```
