#!/usr/bin/env python3
"""Turn a kidney registration run into a MONAI deformable-registration dataset (multiReg-MONAI layout).

Reads the outputs of kidney.run_registration (transforms, CT landmarks in US space) and the TRUSTED data
root, and writes:

    out_dir/{train,val,test}/{moving_images,fixed_images,moving_labels,fixed_labels}/{case}.nii.gz
    out_dir/landmarks/{case}_moving_in_fixed.txt, {case}_fixed.txt      (RAS, mm)
    out_dir/dataset.json

moving = CT after the global registration, fixed = US, both on the US grid. Labels: channel 0 = kidney
mask, channels 1-7 = TRUSTED landmarks 1-7 as spheres (paper subset 3, 4, 5 = channels 3, 4, 5).
Cases listed under "landmarks_unreliable" in the split file keep 7 empty landmark channels.

By default the native US grid of the run is used (preprocessed: 350^3 at 0.625 mm). With --spacing and
--size, every volume is resampled once, directly from the original CT/US, onto a grid with the same
centre and orientation as the US volume (e.g. --spacing 1.25 --size 176: 220 mm cube).

Example (from the repository root):
  python -m kidney.export_multireg --run-dir out/kidney --data-root D:/TRUSTED/preprocessed_350_0p625mm \
      --out-dir D:/TRUSTED/multireg_kidney
  python -m kidney.export_multireg ... --out-dir D:/TRUSTED/multireg_kidney_1p25mm --spacing 1.25 --size 176
"""

import argparse
import csv
import json
import logging
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from globalreg.io import read_landmarks_txt, read_slicer_transform
from globalreg.monai_export import SUBFOLDERS, export_pair, write_dataset_card
from globalreg.resample import reference_grid, resample_to_reference

from .trusted import TrustedCase

DEFAULT_SPLIT = Path(__file__).with_name("trusted_split.json")
LANDMARKS = 7
logger = logging.getLogger("kidney.export")


def export_case(job):
    case_id, split, run_dir, data_root, out_dir, radius_mm, use_landmarks, spacing, size = job
    case = TrustedCase(case_id, data_root)
    moved_points_file = run_dir / f"{case_id}_ldkCT_in_US.txt"
    has_points = use_landmarks and moved_points_file.is_file() and case.us_landmarks.is_file()
    points = dict(moving_points_in_fixed=read_landmarks_txt(moved_points_file) if has_points else None,
                  fixed_points=read_landmarks_txt(case.us_landmarks) if has_points else None,
                  radius_mm=radius_mm, landmark_channels=LANDMARKS)
    if spacing is None:
        export_pair(out_dir, split, case_id, run_dir / f"{case_id}_imgCT_in_US.nii.gz", case.us_image,
                    run_dir / f"{case_id}_maskCT_in_US.nii.gz", case.us_mask, **points)
        return case_id
    grid = reference_grid(case.us_image, spacing, size)
    ct_to_us = read_slicer_transform(run_dir / f"{case_id}_CT_to_US.tfm")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        resample_to_reference(case.ct_image, grid, ct_to_us, folder / "ct.nii.gz", default_value=-1024)
        resample_to_reference(case.ct_mask, grid, ct_to_us, folder / "ct_mask.nii.gz", is_label=True)
        resample_to_reference(case.us_image, grid, None, folder / "us.nii.gz")
        resample_to_reference(case.us_mask, grid, None, folder / "us_mask.nii.gz", is_label=True)
        export_pair(out_dir, split, case_id, folder / "ct.nii.gz", folder / "us.nii.gz",
                    folder / "ct_mask.nii.gz", folder / "us_mask.nii.gz", **points)
    return case_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Output folder of kidney.run_registration")
    parser.add_argument("--data-root", type=Path, required=True, help="TRUSTED preprocessed data root")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT,
                        help='JSON {"train": [...], "val": [...], "test": [...], "landmarks_unreliable": [...]} '
                             "(default: kidney/trusted_split.json)")
    parser.add_argument("--test-csv", type=Path,
                        help="CSV with a case_id column listing the test cases; every other case of the split file "
                             "(train, val and test) goes to train, so there is no val folder")
    parser.add_argument("--spacing", type=float, help="Resample to this isotropic spacing (mm)")
    parser.add_argument("--size", type=int, help="Grid size (voxels per side) with --spacing")
    parser.add_argument("--landmark-radius-mm", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if (args.spacing is None) != (args.size is None):
        parser.error("--spacing and --size go together")

    content = json.loads(args.split.read_text(encoding="utf-8"))
    unreliable = set(content.get("landmarks_unreliable", []))
    split = {k: v for k, v in content.items() if isinstance(v, list) and k != "landmarks_unreliable"}
    if args.test_csv:
        with open(args.test_csv, newline="", encoding="utf-8-sig") as file:
            test = [row["case_id"].strip() for row in csv.DictReader(file) if row.get("case_id", "").strip()]
        cases = sorted({c for ids in split.values() for c in ids} | set(test))
        split = {"train": [c for c in cases if c not in test], "test": test}
    jobs = [(case_id, name, args.run_dir, args.data_root, args.out_dir, args.landmark_radius_mm,
             case_id not in unreliable, args.spacing, args.size)
            for name, ids in split.items() for case_id in ids
            if (args.run_dir / f"{case_id}_CT_to_US.tfm").is_file()]
    missing = sorted({c for ids in split.values() for c in ids} - {j[0] for j in jobs})
    if missing:
        logger.warning("No registration output for %s: skipped", missing)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for case_id in executor.map(export_case, jobs):
            logger.info("Exported %s", case_id)

    for name in split:  # one CSV per split, columns as in the TRUSTED_reg split files
        rows = [j[0] for j in jobs if j[1] == name]
        with open(args.out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["case_id", "ct_image", "ct_mask", "us_image", "us_mask"])
            for case_id in rows:
                writer.writerow([case_id] + [f"{name}/{folder}/{case_id}.nii.gz" for folder in
                                             ("moving_images", "moving_labels", "fixed_images", "fixed_labels")])

    settings_file = args.run_dir / "run_settings.json"
    grid = (f"{args.size}^3 at {args.spacing} mm, centred on the US volume" if args.spacing
            else "native US grid of the registration run")
    write_dataset_card(args.out_dir, {
        "description": "TRUSTED kidney CT (moving) -> US (fixed) after global registration, on the US grid",
        "grid": grid,
        "layout": {name: list(SUBFOLDERS) for name in split},
        "cases": {name: [j[0] for j in jobs if j[1] == name] for name in split},
        "labels": {"format": "4D channels-last uint8 0/1", "channel_0": "kidney mask",
                   "channels_1_to_7": "TRUSTED landmarks 1-7 as spheres; paper subset (lateral border, superior "
                                      "pole, inferior pole) = channels 3, 4, 5",
                   "landmark_radius_mm": args.landmark_radius_mm,
                   "empty_landmark_channels": sorted(unreliable & {j[0] for j in jobs})},
        "images": "moving_images = CT after global registration (HU, background -1024); fixed_images = US",
        "registration_run": str(args.run_dir),
        "registration_settings": json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.is_file() else None,
        "split_file": str(args.split), "split_note": content.get("note"),
    })
    logger.info("Wrote %d cases to %s", len(jobs), args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
