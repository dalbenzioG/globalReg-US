#!/usr/bin/env python3
"""Global CT -> US kidney registration for the TRUSTED dataset.

For each case writes, in --out-dir:
  {case}_CT_to_US.tfm             Slicer transform: put the CT (image, mask, landmarks) under it
  {case}_ldkCT_in_US.txt          CT landmarks mapped into US space (RAS, same format as the input)
  {case}_ldkCT_in_US.mrk.json     the same points as a Slicer point list
  {case}_report.json              selected pose, candidate costs, ambiguity flag, TRE
  {case}_imgCT_in_US.nii.gz       CT image resampled on the US grid (unless --no-resample)
  {case}_maskCT_in_US.nii.gz      CT mask resampled on the US grid (unless --no-resample)
and summary.csv with one row per case.

Example (from the repository root):
  python -m kidney.run_registration --data-root D:/TRUSTED/preprocessed_350_0p625mm --out-dir out/kidney
"""

import argparse
import csv
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from globalreg import RegistrationParameters, register_masks
from globalreg.cost import FieldOfView
from globalreg.io import (read_landmarks_txt, read_mask, to_jsonable, write_landmarks_txt, write_markups_json,
                          write_slicer_transform)
from globalreg.landmarks import rigid_fit, target_registration_errors
from globalreg.priors import AxisDirectionPrior
from globalreg.resample import resample_to_reference
from globalreg.transforms import apply_transform

from .trusted import US_PROBE_AXIS_RAS, find_cases, probe_axis_direction_in_ct

DEFAULT_PARAMETERS = Path(__file__).with_name("parameters.json")
logger = logging.getLogger("kidney")


def load_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    return (RegistrationParameters.from_dict(settings.get("registration", {})),
            settings.get("probe_prior", {}), settings.get("use_field_of_view", True))


def register_case(case, parameters, probe_direction, use_field_of_view, out_dir, resample=True):
    """Register one case and write its outputs. probe_direction: expected US probe axis in CT, or None."""
    ct_mask, ct_ijk_to_ras = read_mask(case.ct_mask)
    us_mask, us_ijk_to_ras = read_mask(case.us_mask)
    field_of_view = None
    if use_field_of_view and case.us_fan_mask.is_file():
        field_of_view = FieldOfView(*read_mask(case.us_fan_mask))
    prior = AxisDirectionPrior(US_PROBE_AXIS_RAS, probe_direction) if probe_direction is not None else None

    result = register_masks(ct_mask, ct_ijk_to_ras, us_mask, us_ijk_to_ras, parameters, prior, field_of_view)
    ct_to_us = result.transform

    write_slicer_transform(out_dir / f"{case.case_id}_CT_to_US.tfm", ct_to_us)
    row = {"case": case.case_id, "side": case.side, "selected": result.selected.name,
           "cost_mm": round(result.selected.cost_mm, 3), "tied_poses": result.tied_poses,
           "ambiguous": result.ambiguous, "cost_margin": round(result.cost_margin, 4),
           "prior_score": None if result.selected.prior_score is None else round(result.selected.prior_score, 3),
           "seconds": round(result.seconds, 2)}

    report = result.to_dict()
    if case.ct_landmarks.is_file():
        ct_landmarks = read_landmarks_txt(case.ct_landmarks)
        ct_landmarks_in_us = apply_transform(ct_to_us, ct_landmarks)
        write_landmarks_txt(out_dir / f"{case.case_id}_ldkCT_in_US.txt", ct_landmarks_in_us)
        write_markups_json(out_dir / f"{case.case_id}_ldkCT_in_US.mrk.json", ct_landmarks_in_us,
                           name=f"{case.case_id}_ldkCT_in_US")
        if case.us_landmarks.is_file():
            us_landmarks = read_landmarks_txt(case.us_landmarks)
            errors = target_registration_errors(ct_to_us, ct_landmarks, us_landmarks)
            floor = target_registration_errors(rigid_fit(ct_landmarks, us_landmarks), ct_landmarks, us_landmarks)
            row.update(tre_mean_mm=round(float(errors.mean()), 3), tre_max_mm=round(float(errors.max()), 3),
                       rigid_floor_mm=round(float(floor.mean()), 3))
            report["tre_mm"] = errors.tolist()
            report["landmark_rigid_floor_mm"] = float(floor.mean())

    if resample:
        if case.ct_image.is_file() and case.us_image.is_file():
            resample_to_reference(case.ct_image, case.us_image, ct_to_us,
                                  out_dir / f"{case.case_id}_imgCT_in_US.nii.gz", default_value=-1024)
        resample_to_reference(case.ct_mask, case.us_mask, ct_to_us,
                              out_dir / f"{case.case_id}_maskCT_in_US.nii.gz", is_label=True)

    report.update(case=case.case_id, parameters=parameters.to_dict(),
                  ct_mask=str(case.ct_mask), us_mask=str(case.us_mask))
    (out_dir / f"{case.case_id}_report.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    return row


def _register_case_safely(arguments):
    case = arguments[0]
    try:
        return register_case(*arguments)
    except Exception as error:  # keep the batch going, report the failure in the summary
        logging.getLogger("kidney").exception("Case %s failed", case.case_id)
        return {"case": case.case_id, "side": case.side, "error": str(error)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--cases", nargs="*", help="Case ids to run (default: all with CT and US masks)")
    parser.add_argument("--exclude", nargs="*", default=[], help="Case ids to skip")
    parser.add_argument("--prior", choices=["parameters", "leave-one-out", "none"], default="parameters",
                        help="Probe-direction prior: from the parameters file (default), estimated from the "
                             "landmarks of all other cases of the same side (evaluation only), or none")
    parser.add_argument("--field-of-view", action=argparse.BooleanOptionalAction, default=None,
                        help="Restrict the cost to the US fan mask (default: as in the parameters file)")
    parser.add_argument("--no-resample", action="store_true", help="Only write transforms and landmarks")
    parser.add_argument("--split", type=Path,
                        help="JSON file {\"train\": [...], \"test\": [...]} of case ids; TRE is summarized per split")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parameters, probe_prior, use_field_of_view = load_settings(args.parameters)
    if args.field_of_view is not None:
        use_field_of_view = args.field_of_view
    split = json.loads(args.split.read_text(encoding="utf-8")) if args.split else {}
    cases = find_cases(args.data_root, args.cases, args.exclude)
    if not cases:
        logger.error("No cases found under %s", args.data_root)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.prior == "leave-one-out":
        directions = {c.case_id: probe_axis_direction_in_ct(c) for c in cases if c.has_landmarks}
    jobs = []
    for case in cases:
        if args.prior == "none":
            direction = None
        elif args.prior == "leave-one-out":
            others = [d for cid, d in directions.items() if cid != case.case_id and cid[-1] == case.side]
            direction = np.mean(others, axis=0) if others else None
        else:
            direction = probe_prior.get(case.side)
        jobs.append((case, parameters, direction, use_field_of_view, args.out_dir, not args.no_resample))

    logger.info("Registering %d cases (prior: %s, field of view: %s)", len(cases), args.prior, use_field_of_view)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        rows = []
        for row in executor.map(_register_case_safely, jobs):
            row["split"] = next((name for name, ids in split.items() if row["case"] in ids), "")
            rows.append(row)
            logger.info("%s", row)

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "run_settings.json").write_text(json.dumps(to_jsonable({
        "data_root": str(args.data_root), "prior": args.prior, "split": split, "use_field_of_view": use_field_of_view,
        "excluded": args.exclude, "parameters": parameters.to_dict(), "probe_prior": probe_prior}), indent=2),
        encoding="utf-8")

    for name in ["all", *split]:
        errors = np.array([r["tre_mean_mm"] for r in rows
                           if "tre_mean_mm" in r and (name == "all" or r["split"] == name)])
        if len(errors):
            logger.info("TRE (%s) mean %.2f mm, median %.2f mm, >10 mm: %d, >20 mm: %d (n=%d)", name,
                        errors.mean(), np.median(errors), (errors > 10).sum(), (errors > 20).sum(), len(errors))
    failed = [r["case"] for r in rows if "error" in r]
    if failed:
        logger.error("Failed cases: %s", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
