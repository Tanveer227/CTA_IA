"""Step 2 — express annotation coordinates on the 0.5 mm isotropic grid.

No image is resampled here. We only compute the affine that step 3's
resampled image *will* have (same formula, geometry.isotropic_affine) and
map each annotation through it:

    native voxel ──original affine──▶ world mm ──inverse 0.5 mm affine──▶ new voxel

Input : 01_nifti/{uid}/{uid}.annotations.json  (+ the NIfTI header)
Output: 02_annotations/{uid}/{uid}.annotations.json
        = same file + nifti_{x,y,z}_resampled and target_spacing per annotation
"""

import logging

from icad import config
from icad.geometry import isotropic_affine, map_voxel
from icad.io_utils import (
    find_annotation_json, find_nifti, load_nifti_ras, nifti_spacing,
    read_json, series_dirs, setup_logging, write_json,
)


def main() -> None:
    setup_logging()
    folders = series_dirs(config.NIFTI_DIR)
    logging.info(f"{len(folders)} series in {config.NIFTI_DIR}")

    done = 0
    for folder in folders:
        ann_path = find_annotation_json(folder)
        if ann_path is None:
            continue                      # series without annotations

        ann = read_json(ann_path)
        nifti = folder / ann["nifti_file"] if ann.get("nifti_file") else None
        if nifti is None or not nifti.exists():
            nifti = find_nifti(folder)
        if nifti is None:
            logging.warning(f"{folder.name}: annotation JSON but no NIfTI — skipped")
            continue

        # Same RAS loading as step 3, so both see identical affines
        img = load_nifti_ras(nifti)
        src_affine = img.affine
        dst_affine = isotropic_affine(src_affine, nifti_spacing(img), config.TARGET_SPACING)

        for a in ann.get("annotations", []):
            if any(a.get(k) is None for k in ("nifti_x", "nifti_y", "nifti_z")):
                continue
            x, y, z = map_voxel((a["nifti_x"], a["nifti_y"], a["nifti_z"]), src_affine, dst_affine)
            a.update(
                nifti_x_resampled=float(x),
                nifti_y_resampled=float(y),
                nifti_z_resampled=float(z),
                target_spacing=config.TARGET_SPACING,
            )

        uid = ann.get("SeriesInstanceUID") or folder.name
        write_json(config.ANNOT_DIR / uid / f"{uid}.annotations.json", ann)
        done += 1

    logging.info(f"Wrote {done} annotation files → {config.ANNOT_DIR}")


if __name__ == "__main__":
    main()
