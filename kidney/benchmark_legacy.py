#!/usr/bin/env python3
"""Run the original pca_icp pipeline (unchanged) CT -> US on the TRUSTED data, for comparison.

Writes summary.csv with the same TRE columns as kidney.run_registration:
  python -m kidney.benchmark_legacy --data-root D:/TRUSTED/preprocessed_350_0p625mm --out-dir out/legacy
"""

import argparse
import csv
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from globalreg.io import read_landmarks_txt
from globalreg.landmarks import target_registration_errors

from .trusted import find_cases

PAPER_LANDMARKS = (3, 4, 5)  # lateral cortical border, superior pole, inferior pole (1-based)


def run_legacy_case(case):
    from pca_icp.pipeline import register_nii_segmentations
    from pca_icp.types import RegistrationConfig

    start = time.perf_counter()
    result = register_nii_segmentations(str(case.ct_mask), str(case.us_mask), RegistrationConfig())
    seconds = time.perf_counter() - start
    errors = target_registration_errors(result.final_matrix, read_landmarks_txt(case.ct_landmarks),
                                        read_landmarks_txt(case.us_landmarks))
    subset = [i - 1 for i in PAPER_LANDMARKS]
    return {"case": case.case_id, "side": case.side, "selected": result.best_candidate_name,
            "tre_mean_mm": round(float(errors.mean()), 3), "tre_max_mm": round(float(errors.max()), 3),
            "tre_subset_mean_mm": round(float(errors[subset].mean()), 3),
            "seconds": round(seconds, 2), "transform": json.dumps(result.final_matrix.round(6).tolist())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cases = [c for c in find_cases(args.data_root, args.cases, args.exclude) if c.has_landmarks]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        rows = list(executor.map(run_legacy_case, cases))
    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    errors = np.array([r["tre_mean_mm"] for r in rows])
    logging.info("Legacy TRE mean %.2f mm, median %.2f mm, >20 mm: %d, %.1f s/case (n=%d)", errors.mean(),
                 np.median(errors), (errors > 20).sum(), np.mean([r["seconds"] for r in rows]), len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
