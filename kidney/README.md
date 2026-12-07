# Kidney CT -> US global registration (TRUSTED)

Rigid initial alignment of the CT kidney mask (moving) to the US kidney mask
(fixed), built on [`globalreg`](../globalreg/README.md). Landmarks are used only
for evaluation.

## Run

From the repository root:

```bash
python -m kidney.run_registration \
  --data-root C:/Users/gabridal/Documents/TRUSTED_dataset/preprocessed_350_0p625mm \
  --out-dir   C:/Users/gabridal/Documents/TRUSTED_dataset/global_registration_ct_to_us \
  --exclude 314L 329L 794R 466L 283L --workers 8
```

`--exclude` skips cases whose original US landmarks are off the kidney mask.
Use `--no-resample` to only write transforms and landmarks, and `--prior` to
choose the orientation prior (below).

## Outputs (per case)

| File | Content |
| --- | --- |
| `{case}_CT_to_US.tfm` | Rigid transform for 3D Slicer: put the CT image, segmentation or landmarks under it to align them with the US |
| `{case}_ldkCT_in_US.txt` | CT landmarks mapped into US space, RAS, same format as the input `.txt` |
| `{case}_ldkCT_in_US.mrk.json` | Same points as a Slicer point list |
| `{case}_imgCT_in_US.nii.gz` | CT image resampled on the US grid (linear, background -1024) |
| `{case}_maskCT_in_US.nii.gz` | CT mask resampled on the US grid (nearest neighbour) |
| `{case}_report.json` | Selected pose, all distinct poses with cost and prior score, ambiguity flag, TRE |

`summary.csv` has one row per case: TRE (mean, max), the landmark rigid floor,
`tied_poses` and `ambiguous` (the shape alone could not decide), cost margin
and run time.

## Orientation prior (which way the beam points)

A kidney is close to symmetric under a 180 degree flip, so the correct and the
flipped pose fit the surfaces almost equally well (1-3% cost difference). When
poses are tied within 5%, a prior on the direction of the US beam axis (US RAS
+y, towards the probe) in CT chooses. `--prior` (default: `probe_prior.mode` in
`parameters.json`):

| Mode | What it knows | Needs |
| --- | --- | --- |
| `rule` (default) | The probe is on the kidney's own flank: the beam axis points laterally in CT (RAS -x for a left kidney, +x for a right one) | nothing |
| `self` | Learned from the same dataset: the beam directions of the cases the shape alone decides (35 of 54 here) are used for the ambiguous ones | nothing, at least `min_examples` unambiguous cases |
| `learned` | Beam directions saved from another dataset with `--save-prior` | `--prior-file` |
| `leave-one-out` | Learned from the landmarks of all other cases | landmarks (evaluation only) |
| `none` | Shape only | |

Learned priors keep every example direction (a kernel density on the sphere,
`concentration` 4 is about 30 degrees wide), so a dataset scanned from another
position, e.g. from the back, needs no code change: `self` learns it. If one
dataset mixes positions for the same side, pass `--probe-positions` (a JSON
`{case_id: label}`), because the beam direction alone cannot tell a flipped
kidney from one scanned from another position. Directions are pooled across
sides by mirroring right kidneys (x -> -x).
`trusted_probe_directions.json` holds the 54 TRUSTED directions (from landmarks)
for `--prior learned` on a new dataset.

## Results (54 cases, 2026-12-07)

TRE in mm (mean, median in brackets) after global alignment. "7" = all 7
landmarks; "3" = the paper's subset (landmark 3 lateral cortical border, 4
superior pole, 5 inferior pole; `--tre-landmarks`, `tre_subset_*` in
`summary.csv`). Test = 206L, 258R, 348L, 371R, 641R, 721L (reporting only; the
method is not trained).

| Cases | Landmarks | Original `pca_icp` | `globalreg` | Rigid fit to landmarks (lower bound) |
| --- | --- | --- | --- | --- |
| All 54 | 7 | 10.89 (6.91) | 7.82 (6.97) | 4.48 (4.16) |
| All 54 | 3 | 13.10 (7.28) | 8.63 (7.12) | 4.76 (3.87) |
| 53 without 510R | 7 | 10.12 (6.88) | 6.99 (6.97) | 4.44 (4.16) |
| 53 without 510R | 3 | 11.89 (7.16) | 7.34 (7.11) | 4.70 (3.80) |
| Test 6 | 7 | 16.81 (6.33) | 6.36 (6.34) | 4.21 (4.22) |
| Test 6 | 3 | 20.93 (6.68) | 6.72 (6.65) | 4.60 (4.76) |

Cases above 20 mm: original 4, `globalreg` 1 (510R). About 6 s per case
(original 33-38 s). The prior modes (`rule`, `self`, `leave-one-out`) give the
same poses on TRUSTED; `--prior none` flips 8 kidneys.

The shape was ambiguous in 19 of 54 cases. 510R is still flipped: the wrong
pose points the beam laterally and the right one posterolaterally, both common
in this dataset, so no beam-direction prior can choose; it is reported with
`ambiguous = True`. The remaining errors of the other cases are mostly a 10-30
degree roll about the kidney's long axis; at the landmark-based pose the CT and
US masks fit worse than at the estimated one, so the masks alone cannot remove
it. Reproduce the original-method column with
`python -m kidney.benchmark_legacy --data-root ... --out-dir ...`.
