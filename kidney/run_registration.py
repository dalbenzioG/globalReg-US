#!/usr/bin/env python3
"""Global CT -> US kidney registration for the TRUSTED dataset.

For each case writes, in --out-dir:
  {case}_CT_to_US.tfm             Slicer transform: put the CT (image, mask, landmarks) under it
                                  (affine if final scaling is on, rigid otherwise)
  {case}_CT_to_US_rigid.tfm       the rigid pose before final scaling (only written when scaling is on)
  {case}_ldkCT_in_US.txt          CT landmarks mapped into US space (RAS, same format as the input)
  {case}_ldkCT_in_US.mrk.json     the same points as a Slicer point list
  {case}_report.json              selected pose, candidate costs, ambiguity flag, TRE
  {case}_imgCT_in_US.nii.gz       CT image resampled on the US grid (unless --no-resample)
  {case}_maskCT_in_US.nii.gz      CT mask resampled on the US grid (unless --no-resample)
and summary.csv with one row per case.

Method (--method, default: the "preset" in the parameters file):
  simple   plain PCA + ICP: 4 PCA sign flips, ICP on all points, lowest surface distance wins, no prior
  robust   long-axis roll candidates, trimmed ICP, probe-direction prior, final untrimmed + symmetric passes
Final scaling (--scaling, default: final_scaling in the parameters file, "anisotropic" for the kidney):
  none | isotropic | long_axis | anisotropic (A-ICP, one scale per principal axis, bounds 0.8-1.25)

Probe-direction prior (--prior), used only to choose between poses that fit the shape equally well:
  rule           fixed anatomical rule from the parameters file (probe on the kidney's flank)
  self           learned from this dataset without landmarks: the probe directions of the cases
                 whose pose the shape alone decides are used to choose for the ambiguous ones
  learned        learned directions read from --prior-file (written by --save-prior on another run)
  leave-one-out  learned from the landmarks of all other cases (evaluation only)
  none           shape only
Learned priors keep every example direction (kernel density), so a dataset scanned from another probe
position (e.g. from the back) is handled without changing the code. If one dataset mixes positions for
the same kidney side, give each case's position with --probe-positions: the beam direction alone cannot
tell a flipped kidney from one scanned from another position.

Example (from the repository root):
  python -m kidney.run_registration --data-root D:/TRUSTED/preprocessed_350_0p625mm --out-dir out/kidney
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

from globalreg import PRESETS, RegistrationParameters, register_masks
from globalreg.icp import SCALING_MODES
from globalreg.cost import FieldOfView
from globalreg.io import (read_landmarks_txt, read_mask, to_jsonable, write_landmarks_txt, write_markups_json,
                          write_slicer_transform)
from globalreg.landmarks import rigid_fit, target_registration_errors
from globalreg.priors import AxisDirectionPrior, LearnedDirectionPrior, moving_direction
from globalreg.resample import resample_to_reference
from globalreg.transforms import apply_transform

from .trusted import US_PROBE_AXIS_RAS, find_cases, probe_axis_direction_in_ct, to_left_frame

DEFAULT_PARAMETERS = Path(__file__).with_name("parameters.json")
PRIOR_MODES = ("rule", "self", "learned", "leave-one-out", "none")
logger = logging.getLogger("kidney")


def load_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    prior = {"mode": "rule", "rule_direction_left": [-1.0, 0.0, 0.0], "concentration": 4.0, "min_examples": 10}
    prior.update(settings.get("probe_prior", {}))
    return (RegistrationParameters.from_dict(settings.get("registration", {})), prior,
            settings.get("use_field_of_view", False))


def read_prior_file(path):
    """Example probe directions (left-kidney frame) written by --save-prior."""
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray(content["directions_left"], dtype=float), content.get("concentration")


def write_prior_file(path, directions_left, concentration, source):
    Path(path).write_text(json.dumps({
        "fixed_axis_ras": list(US_PROBE_AXIS_RAS),
        "frame": "left kidney (right-kidney directions mirrored x -> -x)",
        "source": source, "concentration": concentration,
        "directions_left": np.round(directions_left, 6).tolist()}, indent=2), encoding="utf-8")


def make_prior(side, mode, settings, examples_left=None):
    """Prior for one case. examples_left: example directions in the left-kidney frame (learned modes)."""
    if mode == "none":
        return None
    if mode == "rule":
        return AxisDirectionPrior(US_PROBE_AXIS_RAS, to_left_frame(settings["rule_direction_left"], side))
    directions = np.array([to_left_frame(d, side) for d in examples_left])
    return LearnedDirectionPrior(US_PROBE_AXIS_RAS, directions, settings["concentration"])


# --- Per-case work (runs in worker processes) ---------------------------------------------------------

def register_case(case, parameters, use_field_of_view):
    """Refine all candidate poses. The prior-based selection is done afterwards (see choose_priors)."""
    ct_mask, ct_ijk_to_ras = read_mask(case.ct_mask)
    us_mask, us_ijk_to_ras = read_mask(case.us_mask)
    field_of_view = None
    if use_field_of_view and case.us_fan_mask.is_file():
        field_of_view = FieldOfView(*read_mask(case.us_fan_mask))
    return register_masks(ct_mask, ct_ijk_to_ras, us_mask, us_ijk_to_ras, parameters, None, field_of_view)


def write_case(case, result, parameters, out_dir, resample=True, tre_landmarks=()):
    """Write transform, landmarks, resampled images and report; return the summary row.

    tre_landmarks: 1-based landmark numbers for an extra TRE on a subset (e.g. 3 4 5 = lateral
    cortical border, superior pole, inferior pole), reported as tre_subset_*.
    """
    ct_to_us = result.transform
    write_slicer_transform(out_dir / f"{case.case_id}_CT_to_US.tfm", ct_to_us)
    if result.scaling is not None:
        write_slicer_transform(out_dir / f"{case.case_id}_CT_to_US_rigid.tfm", result.rigid_transform)
    row = {"case": case.case_id, "side": case.side, "selected": result.selected.name,
           "cost_mm": round(result.selected.cost_mm, 3), "tied_poses": result.tied_poses,
           "ambiguous": result.ambiguous, "cost_margin": round(result.cost_margin, 4),
           "prior_score": None if result.selected.prior_score is None else round(result.selected.prior_score, 3),
           "seconds": round(result.seconds, 2)}
    if result.scaling is not None:
        row.update(scaling=result.scaling["mode"], scales=" ".join(f"{s:.3f}" for s in result.scaling["scales"]))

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
            if result.scaling is not None:
                rigid_errors = target_registration_errors(result.rigid_transform, ct_landmarks, us_landmarks)
                row["tre_before_scaling_mm"] = round(float(rigid_errors.mean()), 3)
                report["tre_before_scaling_mm"] = rigid_errors.tolist()
            report["landmark_rigid_floor_mm"] = float(floor.mean())
            if tre_landmarks:
                subset = [i - 1 for i in tre_landmarks]
                row.update(tre_subset_mean_mm=round(float(errors[subset].mean()), 3),
                           tre_subset_max_mm=round(float(errors[subset].max()), 3),
                           rigid_floor_subset_mm=round(float(floor[subset].mean()), 3))
                report["tre_subset_landmarks"] = list(tre_landmarks)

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


def _safely(function, case, *arguments):
    try:
        return function(case, *arguments)
    except Exception as error:  # keep the batch going, report the failure in the summary
        logging.getLogger("kidney").exception("Case %s failed", case.case_id)
        return error


def _register_job(arguments):
    return _safely(register_case, *arguments)


def _write_job(arguments):
    return _safely(write_case, *arguments)


# --- Prior selection -------------------------------------------------------------------------------------

def self_learned_examples(results, cases):
    """Probe directions (left frame) of the cases whose pose the shape alone decided. No landmarks needed."""
    return {case.case_id: to_left_frame(moving_direction(result.transform, US_PROBE_AXIS_RAS), case.side)
            for case, result in zip(cases, results) if not result.ambiguous}


def choose_priors(cases, results, mode, settings, prior_file=None, positions=None):
    """Return (results with the prior applied, example directions used, mode actually used).

    positions: optional {case_id: probe position label} (e.g. "flank", "back"). When a dataset mixes
    probe positions, learned priors then only use examples scanned from the same position.
    """
    positions = positions or {}
    examples = {}
    if mode == "self":
        examples = self_learned_examples(results, cases)
        if len(examples) < settings["min_examples"]:
            logger.warning("Only %d unambiguous cases (< %d): falling back to the anatomical rule",
                           len(examples), settings["min_examples"])
            mode, examples = "rule", {}
    elif mode == "leave-one-out":
        examples = {c.case_id: to_left_frame(probe_axis_direction_in_ct(c), c.side) for c in cases if c.has_landmarks}
    elif mode == "learned":
        directions, concentration = read_prior_file(prior_file)
        examples = {f"example{i}": d for i, d in enumerate(directions)}
        if concentration:
            settings = dict(settings, concentration=concentration)

    chosen = []
    for case, result in zip(cases, results):
        position = positions.get(case.case_id)
        others = [d for case_id, d in examples.items()
                  if case_id != case.case_id and (mode == "learned" or positions.get(case_id) == position)]
        if mode in ("self", "leave-one-out", "learned") and not others:
            raise ValueError(f"No example directions for case {case.case_id} (probe position: {position})")
        prior = make_prior(case.side, mode, settings, others)
        chosen.append(result if prior is None else result.with_prior(prior, settings["tie_tolerance"],
                                                                      settings["prior_min_angle_degrees"]))
    logger.info("Prior: %s (%d example directions)", mode, len(examples))
    return chosen, examples, mode


# --- Command line ---------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--method", choices=sorted(PRESETS),
                        help="simple (plain PCA + ICP) or robust (default: the preset in the parameters file)")
    parser.add_argument("--scaling", choices=SCALING_MODES,
                        help="Final scaling after the rigid pose (default: final_scaling in the parameters file)")
    parser.add_argument("--cases", nargs="*", help="Case ids to run (default: all with CT and US masks)")
    parser.add_argument("--exclude", nargs="*", default=[], help="Case ids to skip")
    parser.add_argument("--prior", choices=PRIOR_MODES, help="Probe-direction prior (default: parameters file)")
    parser.add_argument("--prior-file", type=Path, help="Example directions for --prior learned")
    parser.add_argument("--save-prior", type=Path,
                        help="Write the probe directions of this dataset for reuse with --prior learned "
                             "(from the landmarks if every case has them, otherwise self-learned)")
    parser.add_argument("--probe-positions", type=Path,
                        help="JSON {case_id: label} of probe positions (e.g. flank, back) for datasets that mix "
                             "them; learned priors (self, leave-one-out) then use same-position examples only")
    parser.add_argument("--field-of-view", action=argparse.BooleanOptionalAction, default=None,
                        help="Restrict the cost to the US fan mask (default: as in the parameters file)")
    parser.add_argument("--no-resample", action="store_true", help="Only write transforms and landmarks")
    parser.add_argument("--split", type=Path,
                        help="JSON file {\"train\": [...], \"val\": [...], \"test\": [...]} of case ids; TRE is summarized "
                             "per split (e.g. kidney/trusted_split.json)")
    parser.add_argument("--tre-landmarks", type=int, nargs="*", default=[3, 4, 5],
                        help="1-based landmark numbers for an additional subset TRE (default: 3 4 5 = lateral "
                             "cortical border, superior pole, inferior pole); pass no numbers to skip")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parameters, prior_settings, use_field_of_view = load_settings(args.parameters)
    if args.method:
        parameters = RegistrationParameters.from_preset(args.method, final_scaling=parameters.final_scaling,
                                                        scale_min=parameters.scale_min, scale_max=parameters.scale_max)
    if args.scaling:
        parameters = dataclasses.replace(parameters, final_scaling=args.scaling)
    prior_settings.update(tie_tolerance=parameters.tie_tolerance,
                          prior_min_angle_degrees=parameters.prior_min_angle_degrees)
    mode = args.prior or prior_settings["mode"]
    if parameters.tie_tolerance == 0 and mode != "none":
        logger.info("No tied poses with tie_tolerance 0 (simple method): prior not used")
        mode = "none"
    if mode not in PRIOR_MODES:
        parser.error(f"Unknown prior mode in parameters file: {mode}")
    if mode == "learned" and not args.prior_file:
        parser.error("--prior learned needs --prior-file")
    if args.field_of_view is not None:
        use_field_of_view = args.field_of_view
    split = json.loads(args.split.read_text(encoding="utf-8")) if args.split else {}
    split = {name: ids for name, ids in split.items() if isinstance(ids, list)}  # skip e.g. a "note" entry
    cases = find_cases(args.data_root, args.cases, args.exclude)
    if not cases:
        logger.error("No cases found under %s", args.data_root)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Registering %d cases (prior: %s, field of view: %s)", len(cases), mode, use_field_of_view)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        registered = list(executor.map(_register_job, [(c, parameters, use_field_of_view) for c in cases]))
        failed = [(c, r) for c, r in zip(cases, registered) if isinstance(r, Exception)]
        cases = [c for c, r in zip(cases, registered) if not isinstance(r, Exception)]
        results = [r for r in registered if not isinstance(r, Exception)]

        positions = json.loads(args.probe_positions.read_text(encoding="utf-8")) if args.probe_positions else {}
        results, examples, mode = choose_priors(cases, results, mode, prior_settings, args.prior_file, positions)
        rows = []
        jobs = [(c, r, parameters, args.out_dir, not args.no_resample, tuple(args.tre_landmarks))
                for c, r in zip(cases, results)]
        for case, row in zip(cases, executor.map(_write_job, jobs)):
            if isinstance(row, Exception):
                failed.append((case, row))
                continue
            row["split"] = next((name for name, ids in split.items() if row["case"] in ids), "")
            rows.append(row)
            logger.info("%s", row)
    rows += [{"case": c.case_id, "side": c.side, "error": str(e)} for c, e in failed]

    if args.save_prior:
        if cases and all(c.has_landmarks for c in cases):
            directions = [to_left_frame(probe_axis_direction_in_ct(c), c.side) for c in cases]
            source = "landmarks"
        else:
            directions, source = list(self_learned_examples(results, cases).values()), "self-learned"
        write_prior_file(args.save_prior, np.array(directions), prior_settings["concentration"], source)
        logger.info("Saved %d %s probe directions to %s", len(directions), source, args.save_prior)

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["case"]))
    (args.out_dir / "run_settings.json").write_text(json.dumps(to_jsonable({
        "data_root": str(args.data_root), "prior": mode, "prior_settings": prior_settings,
        "prior_file": str(args.prior_file) if args.prior_file else None, "prior_examples": len(examples),
        "split": split, "use_field_of_view": use_field_of_view, "method": args.method, "excluded": args.exclude,
        "parameters": parameters.to_dict()}), indent=2), encoding="utf-8")

    for name in ["all", *split]:
        for column, label in [("tre_mean_mm", "all landmarks"), ("tre_subset_mean_mm", f"landmarks {args.tre_landmarks}")]:
            errors = np.array([r[column] for r in rows if column in r and (name == "all" or r["split"] == name)])
            if len(errors):
                logger.info("TRE (%s, %s) mean %.2f mm, median %.2f mm, >10 mm: %d, >20 mm: %d (n=%d)", name, label,
                            errors.mean(), np.median(errors), (errors > 10).sum(), (errors > 20).sum(), len(errors))
    if failed:
        logger.error("Failed cases: %s", [c.case_id for c, _ in failed])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
