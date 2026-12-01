"""Step 4 — one row per curated scan: which aneurysm locations are present.

Input : 03_vessels/curated/{uid}/        (defines which scans are used)
        02_annotations/{uid}/{uid}.annotations.json
Output: 04_labels/labels.csv
        columns: SeriesInstanceUID, annotation_json, num_aneurysms, class_1 … class_13
        class_k = 1 if the scan has ≥1 aneurysm at location k (see icad/classes.py)
"""

import logging

import pandas as pd

from icad import config
from icad.classes import CLASS_COLUMNS, ID_TO_LOCATION, NUM_CLASSES, location_to_id
from icad.io_utils import find_annotation_json, read_json, series_dirs, setup_logging


def main() -> None:
    setup_logging()
    curated = series_dirs(config.VESSEL_CURATED_DIR)
    logging.info(f"Curated scans: {len(curated)}")

    rows = []
    for folder in curated:
        uid = folder.name
        ann_path = find_annotation_json(config.ANNOT_DIR / uid)
        if ann_path is None:
            logging.warning(f"{uid}: no annotation file — skipped")
            continue

        annotations = read_json(ann_path).get("annotations", [])
        labels = [0] * NUM_CLASSES
        for a in annotations:
            cls = location_to_id(a.get("location", ""))
            if cls == 0:
                logging.warning(f"{uid}: unknown location '{a.get('location')}'")
                continue
            labels[cls - 1] = 1

        rows.append({
            "SeriesInstanceUID": uid,
            "annotation_json": str(ann_path),
            "num_aneurysms": len(annotations),
            **dict(zip(CLASS_COLUMNS, labels)),
        })

    df = pd.DataFrame(rows)
    config.LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.LABELS_CSV, index=False)

    # Class frequencies — a quick sanity check for typos in location strings
    logging.info(f"Saved {len(df)} scans → {config.LABELS_CSV}")
    for i, col in enumerate(CLASS_COLUMNS, start=1):
        print(f"  {i:2d}. {ID_TO_LOCATION[i]:45s} {int(df[col].sum()):4d}")
    print(f"  Scans with >1 location: {int((df[CLASS_COLUMNS].sum(axis=1) > 1).sum())}")


if __name__ == "__main__":
    main()
