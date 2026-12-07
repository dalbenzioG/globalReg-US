#!/usr/bin/env python3
"""Turn a kidney registration run into a MONAI deformable-registration dataset (multiReg-MONAI layout).

Reads the outputs of kidney.run_registration (CT image, mask and landmarks already in US space) and the
US data from the TRUSTED data root, and writes:

    out_dir/{train,val,test}/{moving_images,fixed_images,moving_labels,fixed_labels}/{case}.nii.gz
    out_dir/landmarks/{case}_moving_in_fixed.txt, {case}_fixed.txt      (RAS, mm)
    out_dir/dataset.json

moving = CT after the global registration (on the US grid), fixed = US. Labels: channel 0 = kidney mask,
channels 1-7 = TRUSTED landmarks 1-7 as 2 mm spheres (the paper subset 3, 4, 5 = channels 3, 4, 5).

Example (from the repository root):
  python -m kidney.export_multireg --run-dir out/kidney --data-root D:/TRUSTED/preprocessed_350_0p625mm \
      --out-dir D:/TRUSTED/multireg_kidney
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from globalreg.io import read_landmarks_txt
from globalreg.monai_export import SUBFOLDERS, export_pair, write_dataset_card

from .trusted import TrustedCase

DEFAULT_SPLIT = Path(__file__).with_name("trusted_split.json")
logger = logging.getLogger("kidney.export")


def export_case(job):
    case_id, split, run_dir, data_root, out_dir, radius_mm = job
    case = TrustedCase(case_id, data_root)
    moved_points = run_dir / f"{case_id}_ldkCT_in_US.txt"
    has_points = moved_points.is_file() and case.us_landmarks.is_file()
    export_pair(out_dir, split, case_id,
                moving_image_in_fixed=run_dir / f"{case_id}_imgCT_in_US.nii.gz", fixed_image=case.us_image,
                moving_mask_in_fixed=run_dir / f"{case_id}_maskCT_in_US.nii.gz", fixed_mask=case.us_mask,
                moving_points_in_fixed=read_landmarks_txt(moved_points) if has_points else None,
                fixed_points=read_landmarks_txt(case.us_landmarks) if has_points else None, radius_mm=radius_mm)
    return case_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Output folder of kidney.run_registration")
    parser.add_argument("--data-root", type=Path, required=True, help="TRUSTED preprocessed data root (US side)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT,
                        help='JSON {"train": [...], "val": [...], "test": [...]} (default: kidney/trusted_split.json)')
    parser.add_argument("--landmark-radius-mm", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    split = {k: v for k, v in json.loads(args.split.read_text(encoding="utf-8")).items() if isinstance(v, list)}
    jobs = [(case_id, name, args.run_dir, args.data_root, args.out_dir, args.landmark_radius_mm)
            for name, ids in split.items() for case_id in ids
            if (args.run_dir / f"{case_id}_imgCT_in_US.nii.gz").is_file()]
    missing = sorted({c for ids in split.values() for c in ids} - {j[0] for j in jobs})
    if missing:
        logger.warning("No registration output for %s: skipped", missing)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for case_id in executor.map(export_case, jobs):
            logger.info("Exported %s", case_id)

    settings_file = args.run_dir / "run_settings.json"
    write_dataset_card(args.out_dir, {
        "description": "TRUSTED kidney CT (moving) -> US (fixed) after global registration, on the US grid",
        "layout": {name: list(SUBFOLDERS) for name in split},
        "cases": {name: [j[0] for j in jobs if j[1] == name] for name in split},
        "labels": {"format": "4D channels-last uint8 0/1", "channel_0": "kidney mask",
                   "channels_1_to_7": "TRUSTED landmarks 1-7 as spheres; paper subset (lateral border, superior "
                                      "pole, inferior pole) = channels 3, 4, 5",
                   "landmark_radius_mm": args.landmark_radius_mm},
        "images": "moving_images = CT resampled on the US grid (HU, background -1024); fixed_images = US",
        "registration_run": str(args.run_dir),
        "registration_settings": json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.is_file() else None,
        "split_file": str(args.split),
    })
    logger.info("Wrote %d cases to %s", len(jobs), args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
