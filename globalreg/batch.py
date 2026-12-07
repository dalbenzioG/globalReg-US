#!/usr/bin/env python3
"""Register any list of mask pairs with the shared method (prostate, liver, carotid, ...).

Input is a manifest (CSV with a header, or JSON list of objects), one row per case:

    case,moving_mask,fixed_mask,moving_image,fixed_image,moving_landmarks,fixed_landmarks
    P001,mr/P001_mask.nii.gz,us/P001_mask.nii.gz,mr/P001.nii.gz,us/P001.nii.gz,,

Only case, moving_mask and fixed_mask are required. Relative paths are relative to the manifest.
Landmarks are RAS text files (N x 3) and are only used for evaluation (TRE), never for the fit.

Settings come from a parameters JSON file:

    {"registration": {"preset": "robust", "candidate_strategy": "axis_permutations", ...},
     "prior": {"type": "minimum_rotation"}}

"registration" takes any globalreg.RegistrationParameters field, plus "preset" ("simple" or "robust").
"prior" is optional (see globalreg.priors.prior_from_dict); it only breaks ties between poses that fit
equally well (robust preset).

For each case writes, in --out-dir:
  {case}_moving_to_fixed.tfm         Slicer transform (put the moving image/mask under it)
  {case}_moving_to_fixed_rigid.tfm   rigid pose before final scaling (only when scaling is on)
  {case}_report.json                 transforms, candidates, scales, TRE if landmarks are given
  {case}_image_in_fixed.nii.gz       moving image on the fixed grid (if images are given)
  {case}_mask_in_fixed.nii.gz        moving mask on the fixed grid
  {case}_landmarks_in_fixed.txt      moving landmarks mapped into fixed space (if given)
and summary.csv. With --monai-dir and --split, also a MONAI deformable-registration dataset
(see globalreg.monai_export).

Example (from the repository root):
  python -m globalreg.batch --manifest pairs.csv --parameters prostate/parameters.json --out-dir out/prostate
  python -m globalreg.batch --manifest pairs.csv --parameters prostate/parameters.json --method simple \
      --scaling anisotropic --out-dir out/prostate_simple_aicp
"""

import argparse
import csv
import dataclasses
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import PRESETS, RegistrationParameters, register_masks
from .icp import SCALING_MODES
from .io import read_landmarks_txt, read_mask, to_jsonable, write_landmarks_txt, write_slicer_transform
from .landmarks import rigid_fit, target_registration_errors
from .monai_export import export_pair
from .priors import prior_from_dict
from .resample import resample_to_reference
from .transforms import apply_transform

logger = logging.getLogger("globalreg.batch")
OPTIONAL_COLUMNS = ("moving_image", "fixed_image", "moving_landmarks", "fixed_landmarks")


def read_manifest(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        rows = rows.get("cases", rows) if isinstance(rows, dict) else rows
    else:
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    cases = []
    for row in rows:
        missing = [k for k in ("case", "moving_mask", "fixed_mask") if not row.get(k)]
        if missing:
            raise ValueError(f"Manifest row {row} lacks {missing}")
        case = {"case": str(row["case"])}
        for key in ("moving_mask", "fixed_mask", *OPTIONAL_COLUMNS):
            value = (row.get(key) or "").strip()
            case[key] = (path.parent / value) if value else None
        cases.append(case)
    return cases


def load_parameters(path, method=None, scaling=None):
    settings = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    parameters = RegistrationParameters.from_dict(settings.get("registration", {}))
    if method:
        # Switch method but keep the scaling settings and, for robust, the organ's candidate strategy.
        keep = ["final_scaling", "scale_min", "scale_max"] + (["candidate_strategy"] if method == "robust" else [])
        parameters = RegistrationParameters.from_preset(method, **{k: getattr(parameters, k) for k in keep})
    if scaling:
        parameters = dataclasses.replace(parameters, final_scaling=scaling)
    prior = settings.get("prior") if parameters.tie_tolerance > 0 else None
    return parameters, prior


def run_case(case, parameters, prior_settings, out_dir, resample=True):
    case_id = case["case"]
    moving_mask, moving_affine = read_mask(case["moving_mask"])
    fixed_mask, fixed_affine = read_mask(case["fixed_mask"])
    result = register_masks(moving_mask, moving_affine, fixed_mask, fixed_affine, parameters,
                            prior_from_dict(prior_settings))
    transform = result.transform
    write_slicer_transform(out_dir / f"{case_id}_moving_to_fixed.tfm", transform)
    if result.scaling is not None:
        write_slicer_transform(out_dir / f"{case_id}_moving_to_fixed_rigid.tfm", result.rigid_transform)
    row = {"case": case_id, "selected": result.selected.name, "cost_mm": round(result.selected.cost_mm, 3),
           "tied_poses": result.tied_poses, "seconds": round(result.seconds, 2)}
    if result.scaling is not None:
        row["scales"] = " ".join(f"{s:.3f}" for s in result.scaling["scales"])
    report = result.to_dict()

    if case["moving_landmarks"] is not None:
        moving_points = read_landmarks_txt(case["moving_landmarks"])
        write_landmarks_txt(out_dir / f"{case_id}_landmarks_in_fixed.txt", apply_transform(transform, moving_points))
        if case["fixed_landmarks"] is not None:
            fixed_points = read_landmarks_txt(case["fixed_landmarks"])
            errors = target_registration_errors(transform, moving_points, fixed_points)
            floor = target_registration_errors(rigid_fit(moving_points, fixed_points), moving_points, fixed_points)
            row.update(tre_mean_mm=round(float(errors.mean()), 3), rigid_floor_mm=round(float(floor.mean()), 3))
            report["tre_mm"] = errors.tolist()
    if resample:
        if case["moving_image"] is not None and case["fixed_image"] is not None:
            resample_to_reference(case["moving_image"], case["fixed_image"], transform,
                                  out_dir / f"{case_id}_image_in_fixed.nii.gz")
        resample_to_reference(case["moving_mask"], case["fixed_mask"], transform,
                              out_dir / f"{case_id}_mask_in_fixed.nii.gz", is_label=True)
    report.update(case=case_id, parameters=parameters.to_dict(), prior=prior_settings,
                  **{k: None if v is None else str(v) for k, v in case.items() if k != "case"})
    (out_dir / f"{case_id}_report.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    return row


def _job(arguments):
    try:
        return run_case(*arguments)
    except Exception as error:  # keep the batch going
        logger.exception("Case %s failed", arguments[0]["case"])
        return {"case": arguments[0]["case"], "error": str(error)}


def export_monai(cases, out_dir, monai_dir, split, radius_mm=2.0):
    for case in cases:
        case_id = case["case"]
        name = next((n for n, ids in split.items() if case_id in ids), None)
        image = out_dir / f"{case_id}_image_in_fixed.nii.gz"
        if name is None or not image.is_file():
            continue
        moved = out_dir / f"{case_id}_landmarks_in_fixed.txt"
        has_points = moved.is_file() and case["fixed_landmarks"] is not None
        export_pair(monai_dir, name, case_id, image, case["fixed_image"], out_dir / f"{case_id}_mask_in_fixed.nii.gz",
                    case["fixed_mask"], read_landmarks_txt(moved) if has_points else None,
                    read_landmarks_txt(case["fixed_landmarks"]) if has_points else None, radius_mm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, help="Parameters JSON (default: robust preset, no prior)")
    parser.add_argument("--method", choices=sorted(PRESETS), help="simple (plain PCA + ICP) or robust")
    parser.add_argument("--scaling", choices=SCALING_MODES, help="Final scaling after the rigid pose")
    parser.add_argument("--no-resample", action="store_true")
    parser.add_argument("--monai-dir", type=Path, help="Also write a MONAI deformable-registration dataset here")
    parser.add_argument("--split", type=Path, help='JSON {"train": [...], "val": [...], "test": [...]} for --monai-dir')
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.monai_dir and (not args.split or args.no_resample):
        parser.error("--monai-dir needs --split and resampling")

    cases = read_manifest(args.manifest)
    parameters, prior = load_parameters(args.parameters, args.method, args.scaling)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        rows = list(executor.map(_job, [(c, parameters, prior, args.out_dir, not args.no_resample) for c in cases]))
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "run_settings.json").write_text(json.dumps(to_jsonable({
        "manifest": str(args.manifest), "parameters": parameters.to_dict(), "prior": prior}), indent=2),
        encoding="utf-8")
    errors = np.array([r["tre_mean_mm"] for r in rows if "tre_mean_mm" in r])
    if len(errors):
        logger.info("TRE mean %.2f mm, median %.2f mm (n=%d)", errors.mean(), np.median(errors), len(errors))
    if args.monai_dir:
        split = {k: v for k, v in json.loads(args.split.read_text(encoding="utf-8")).items() if isinstance(v, list)}
        export_monai(cases, args.out_dir, args.monai_dir, split)
    failed = [r["case"] for r in rows if "error" in r]
    if failed:
        logger.error("Failed cases: %s", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
