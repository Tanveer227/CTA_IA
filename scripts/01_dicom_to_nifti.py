"""Step 1 — DICOM series → RAS NIfTI, plus annotation coordinates in NIfTI space.

Input : 00_raw/dicom/{uid}/*.dcm, 00_raw/annotations.csv, 00_raw/problematic_series.csv
Output: 01_nifti/{uid}/{uid}.nii.gz            3D CTA volume, RAS+, native spacing
        01_nifti/{uid}/{uid}.json              dcm2niix sidecar
        01_nifti/{uid}/{uid}.annotations.json  clicks as NIfTI voxel coords (nifti_x/y/z)
        01_nifti/{uid}/series_metadata.json    selected DICOM header fields
        01_nifti/qc_summary.csv, suspects.csv  QC results (suspects = flagged or failed)

Requires dcm2niix and gdcmconv on PATH.
"""

import argparse
import concurrent.futures as futures
import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from tqdm import tqdm

from icad import config
from icad.annotations import convert_series_annotations, load_annotation_csv, load_skip_list
from icad.conversion import convert_series
from icad.dicom_utils import extract_metadata, find_series_dirs, first_header, require_tool
from icad.io_utils import setup_logging, write_json
from icad.qc import qc_record


def process_series(src_dir: Path, annotations: Optional[pd.DataFrame], args) -> Dict:
    """Convert one series folder and map its annotations. Never raises."""
    header = first_header(src_dir)
    uid = str(header.get("SeriesInstanceUID", "")).strip() if header else ""
    uid = uid or src_dir.name
    out_dir = config.NIFTI_DIR / uid

    record: Dict = {
        "SeriesInstanceUID": uid,
        "PatientID": str(header.get("PatientID", "")) if header else "",
        "StudyInstanceUID": str(header.get("StudyInstanceUID", "")) if header else "",
        "input_dir": str(src_dir),
        "output_dir": str(out_dir),
    }
    logs, errors = [], []

    try:
        # The scratch folder must outlive both the conversion and the
        # annotation mapping, which reads the filtered DICOM subset.
        with tempfile.TemporaryDirectory(dir=args.tmp_dir) as work:
            res = convert_series(
                src_dir, out_dir, Path(work), uid,
                spacing_filter=not args.no_slice_spacing_filter,
                gdcm_first=args.gdcm_first,
                to_ras=not args.no_ras,
            )
            logs += res.logs
            errors += res.errors

            if res.nifti is None:
                record.update(ok=False, flags="conversion_failed")
                return {"record": record, "logs": logs, "errors": errors}

            record.update(qc_record(res.nifti))
            record["flags"] = ",".join(record["flags"])
            record["ok"] = "load_failed" not in record["flags"]

            if header is not None:
                write_json(out_dir / "series_metadata.json", extract_metadata(header))

            # Annotation clicks for this series → NIfTI voxel coordinates
            if annotations is not None:
                rows = annotations[annotations["SeriesInstanceUID"] == uid]
                if not rows.empty:
                    ann, ann_errors = convert_series_annotations(
                        rows, res.dicom_dir, uid, res.nifti, config.COORD_MODE
                    )
                    errors += ann_errors
                    if ann:
                        write_json(out_dir / f"{uid}.annotations.json", {
                            "SeriesInstanceUID": uid,
                            "nifti_file": res.nifti.name,
                            "annotations": ann,
                        })
                    record["n_annotations"] = len(ann)
    except Exception as e:
        errors.append(f"{uid}: unhandled error: {e}")
        record.update(ok=False, flags="conversion_failed")

    return {"record": record, "logs": logs, "errors": errors}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-workers", type=int, default=16, help="parallel series (I/O bound)")
    p.add_argument("--tmp-dir", type=Path, default=config.TMP_DIR, help="scratch space")
    p.add_argument("--gdcm-first", action="store_true", help="always decompress with gdcmconv first")
    p.add_argument("--no-slice-spacing-filter", action="store_true")
    p.add_argument("--no-ras", action="store_true", help="keep scanner orientation")
    args = p.parse_args()
    setup_logging()

    try:
        require_tool("dcm2niix")
        require_tool("gdcmconv")
    except FileNotFoundError as e:
        sys.exit(f"[ERROR] {e}")

    config.NIFTI_DIR.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    skip = load_skip_list(config.PROBLEMATIC_CSV)
    logging.info(f"Skip-list: {len(skip)} series")

    annotations = None
    if config.ANNOTATIONS_CSV.exists():
        annotations = load_annotation_csv(config.ANNOTATIONS_CSV)
        logging.info(f"Annotations: {len(annotations)} rows")
    else:
        logging.warning(f"{config.ANNOTATIONS_CSV} not found — converting without annotations")

    series = find_series_dirs(config.DICOM_DIR, skip)
    if not series:
        sys.exit(f"[ERROR] No DICOM series found under {config.DICOM_DIR}")
    logging.info(f"Found {len(series)} series folders")

    records, all_errors = [], []
    with futures.ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        jobs = [pool.submit(process_series, s, annotations, args) for s in series]
        for job in tqdm(futures.as_completed(jobs), total=len(jobs), desc="Converting"):
            out = job.result()
            records.append(out["record"])
            all_errors += out["errors"]

    # Summaries: every series, and the subset that needs a human look
    df = pd.DataFrame(records).sort_values("SeriesInstanceUID")
    df.to_csv(config.NIFTI_DIR / "qc_summary.csv", index=False)
    suspects = df[(df["ok"] != True) | (df["flags"].fillna("") != "")]  # noqa: E712
    suspects.to_csv(config.NIFTI_DIR / "suspects.csv", index=False)

    for e in all_errors:
        logging.warning(e)
    logging.info(f"Converted {int((df['ok'] == True).sum())}/{len(df)} series "  # noqa: E712
                 f"({len(suspects)} suspects) → {config.NIFTI_DIR}")


if __name__ == "__main__":
    main()
