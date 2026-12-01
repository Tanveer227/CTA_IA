"""Step 5 — split scans into class-balanced folds.

MultilabelStratifiedKFold balances all 13 location classes at once, so rare
locations are spread across folds instead of landing in one. Splitting is by
scan, so patches of one patient never end up in both train and test.

Input : 04_labels/labels.csv
Output: 05_folds/fold{1..N}.csv      rows of labels.csv belonging to each fold
        05_folds/fold_summary.csv    per-class counts per fold
"""

import logging

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from icad import config
from icad.classes import CLASS_COLUMNS
from icad.io_utils import setup_logging


def main() -> None:
    setup_logging()
    df = pd.read_csv(config.LABELS_CSV)
    logging.info(f"{len(df)} scans, {len(CLASS_COLUMNS)} classes, {config.N_FOLDS} folds")

    splitter = MultilabelStratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    config.FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    # Each split's test indices form one fold
    for fold, (_, idx) in enumerate(splitter.split(df, df[CLASS_COLUMNS].values), start=1):
        fold_df = df.iloc[idx].reset_index(drop=True)
        fold_df.to_csv(config.FOLDS_DIR / f"fold{fold}.csv", index=False)
        counts = fold_df[CLASS_COLUMNS].sum()
        summary += [{"fold": fold, "class": c, "count": int(n)} for c, n in counts.items()]
        logging.info(f"fold{fold}: {len(fold_df)} scans")

    pd.DataFrame(summary).to_csv(config.FOLDS_DIR / "fold_summary.csv", index=False)
    print(pd.DataFrame(summary).pivot(index="class", columns="fold", values="count").loc[CLASS_COLUMNS])
    logging.info(f"Saved → {config.FOLDS_DIR}")


if __name__ == "__main__":
    main()
