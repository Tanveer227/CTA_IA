"""Step 6 — cut positive and negative training patches, fold by fold.

Positive: a (32, 64, 64) patch centred on each aneurysm.
Negative: NEG_PER_POS patches per positive, centred on random vessel voxels
          of the same scan, away from any aneurysm.

Input : 05_folds/fold{N}.csv
        03_vessels/curated/{uid}/{uid}_vesselness.nii.gz
        02_annotations/{uid}/{uid}.annotations.json
Output: 06_patches/fold{N}/positive/{uid}_z{z}_cls{c}_{i}.npy + .json
        06_patches/fold{N}/negative/{uid}_z{z}_cls0_neg{i}.npy + .json
Patch arrays are (Z, Y, X); see icad/patches.py for the axis convention.
"""

import argparse
import logging
import random
from collections import Counter

import numpy as np
import pandas as pd

from icad import config
from icad.classes import ID_TO_LOCATION
from icad.io_utils import find_annotation_json, find_vesselness, setup_logging
from icad.patches import extract_patch, load_aneurysms, load_zyx, make_label, mine_negative_centres, save_patch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folds", type=int, nargs="+", default=list(range(1, config.N_FOLDS + 1)))
    args = p.parse_args()
    setup_logging()

    rng = random.Random(config.SEED)   # one generator across folds → reproducible
    per_class, per_fold = Counter(), {}
    skipped_pos = 0

    for fold in args.folds:
        fold_df = pd.read_csv(config.FOLDS_DIR / f"fold{fold}.csv")
        pos_dir = config.PATCH_DIR / f"fold{fold}" / "positive"
        neg_dir = config.PATCH_DIR / f"fold{fold}" / "negative"
        n_pos = n_neg = 0
        logging.info(f"fold{fold}: {len(fold_df)} scans")

        for uid in fold_df["SeriesInstanceUID"].astype(str).str.strip():
            v_path = find_vesselness(config.VESSEL_CURATED_DIR / uid)
            a_path = find_annotation_json(config.ANNOT_DIR / uid)
            if v_path is None or a_path is None:
                logging.warning(f"{uid}: missing {'vesselness' if v_path is None else 'annotations'} — skipped")
                continue

            volume = load_zyx(v_path)
            aneurysms = load_aneurysms(a_path)

            # Positives
            pos_here = 0
            for i, a in enumerate(aneurysms):
                patch, cx, cy, cz = extract_patch(volume, a["x"], a["y"], a["z"])
                if np.count_nonzero(patch) < config.MIN_POS_NONZERO:
                    # Almost empty: the centre likely falls outside the vessel mask
                    skipped_pos += 1
                    logging.warning(f"{uid}: sparse positive patch at {a['location']} — skipped")
                    continue
                stem = f"{uid}_z{int(round(a['z']))}_cls{a['class']}_{i}"
                save_patch(patch, make_label([a], cx, cy, cz, True), pos_dir, stem)
                per_class[a["class"]] += 1
                pos_here += 1

            # Negatives: NEG_PER_POS for every positive kept from this scan
            need = pos_here * config.NEG_PER_POS
            centres = mine_negative_centres(volume, aneurysms, need, rng)
            if len(centres) < need:
                logging.warning(f"{uid}: only {len(centres)}/{need} negative centres found")
            neg_here = 0
            for i, (x, y, z) in enumerate(centres):
                patch, cx, cy, cz = extract_patch(volume, x, y, z)
                if np.count_nonzero(patch) < config.MIN_NEG_NONZERO:
                    continue
                save_patch(patch, make_label([], cx, cy, cz, False), neg_dir, f"{uid}_z{z}_cls0_neg{i}")
                neg_here += 1

            per_class[0] += neg_here
            n_pos += pos_here
            n_neg += neg_here

        per_fold[fold] = (n_pos, n_neg)

    # Summary
    print("\nfold   positive  negative")
    for fold, (n_pos, n_neg) in per_fold.items():
        print(f"fold{fold}  {n_pos:8d}  {n_neg:8d}")
    print(f"\nSparse positives skipped: {skipped_pos}\n\nPer class:")
    for cls in sorted(ID_TO_LOCATION):
        print(f"  {cls:2d}  {ID_TO_LOCATION[cls]:45s} {per_class[cls]:5d}")
    logging.info(f"Patches → {config.PATCH_DIR}")


if __name__ == "__main__":
    main()
