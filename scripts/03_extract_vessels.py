"""Step 3 — resample each CTA to 0.5 mm and extract a vessel map.

Per scan: resample → Frangi vesselness → mask (score, HU range, central box)
→ clean-up → save. Both outputs use geometry.isotropic_affine(), the same
grid step 2 mapped the annotations onto.

Input : 01_nifti/{uid}/{uid}.nii.gz
Output: 03_vessels/all/{uid}/{uid}_vesselness.nii.gz  float32 in [0, 1], 0 outside mask
        03_vessels/all/{uid}/{uid}_vessel_mask.nii.gz uint8 binary

Afterwards, review the results by eye and copy the good scan folders into
03_vessels/curated/ — steps 4–6 only use the curated set.
"""

import argparse
import gc
import logging

import numpy as np
from tqdm import tqdm

from icad import config
from icad.geometry import isotropic_affine
from icad.io_utils import find_nifti, load_nifti_ras, nifti_spacing, save_nifti, series_dirs, setup_logging
from icad.vessels import resample_to_isotropic, vessel_mask, vesselness_memory_safe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true", help="redo scans that already have outputs")
    args = p.parse_args()
    setup_logging()

    folders = series_dirs(config.NIFTI_DIR)
    logging.info(f"{len(folders)} scans in {config.NIFTI_DIR}")
    spacing_out = (config.TARGET_SPACING,) * 3

    for folder in tqdm(folders, desc="Extracting vessels", unit="scan"):
        uid = folder.name
        out_dir = config.VESSEL_ALL_DIR / uid
        v_path = out_dir / f"{uid}_vesselness.nii.gz"
        m_path = out_dir / f"{uid}_vessel_mask.nii.gz"
        if v_path.exists() and m_path.exists() and not args.overwrite:
            continue

        nifti = find_nifti(folder)
        if nifti is None:
            tqdm.write(f"[MISS] {uid}: no NIfTI")
            continue

        try:
            img = load_nifti_ras(nifti)
            spacing = nifti_spacing(img)
            image = resample_to_isotropic(img.get_fdata(dtype=np.float32), spacing, config.TARGET_SPACING)

            v = vesselness_memory_safe(image)
            mask = vessel_mask(v, image)
            del image

            affine = isotropic_affine(img.affine, spacing, config.TARGET_SPACING)
            save_nifti((v * mask).astype(np.float32), affine, v_path, spacing_out)
            save_nifti(mask.astype(np.uint8), affine, m_path, spacing_out)
            tqdm.write(f"[OK] {uid}: shape={mask.shape}, mask voxels={int(mask.sum()):,}")
        except Exception as e:
            tqdm.write(f"[ERROR] {uid}: {e}")
        finally:
            gc.collect()   # volumes are large; free them before the next scan

    logging.info(f"Done → {config.VESSEL_ALL_DIR}")
    logging.info(f"Next: review and copy good scans into {config.VESSEL_CURATED_DIR}")


if __name__ == "__main__":
    main()
