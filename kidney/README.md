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

## Results (54 cases, 2026-12-04)

TRE in mm after global alignment, mean over the 7 landmarks of each case.

| Method | Mean | Median | > 10 mm | > 20 mm | s / case |
| --- | --- | --- | --- | --- | --- |
| Original `pca_icp` | 10.9 | 6.9 | 8 | 4 | 38.5 |
| `globalreg`, shape only (`--prior none`) | 14.2 | 7.4 | 15 | 8 | 3.5 |
| `globalreg` + rule (default) | 8.0 | 7.0 | 7 | 1 | 3.5 |
| `globalreg` + self-learned | 8.0 | 7.0 | 7 | 1 | 3.5 |
| `globalreg` + learned from landmarks, leave-one-out | 8.0 | 7.0 | 7 | 1 | 3.5 |
| Rigid fit to the landmarks (lower bound) | 4.5 | 4.2 | 0 | 0 | |

On the landmark subset used in the paper (landmarks 3, 4, 5: lateral cortical
border, superior pole, inferior pole; `--tre-landmarks`, reported as
`tre_subset_*` in `summary.csv`), 53 cases without 510R:

| Method | Mean | Median | > 10 mm | > 20 mm |
| --- | --- | --- | --- | --- |
| Original `pca_icp` | 11.9 | 7.2 | 10 | 3 |
| `globalreg`, shape only | 16.8 | 7.7 | 14 | 7 |
| `globalreg` + rule / self-learned / leave-one-out | 7.6 | 7.1 | 9 | 0 |
| Rigid fit to all 7 landmarks, evaluated on 3, 4, 5 | 4.7 | 3.8 | 3 | 0 |

Without 510R (53 cases, all 7 landmarks): original 10.1 / 6.9 mm with 3 cases > 20 mm, new 7.2 /
7.0 mm with none. The shape was ambiguous in 19 of 54 cases. 510R is still
flipped: the wrong pose points the beam laterally and the right one
posterolaterally, both common in this dataset, so no beam-direction prior can
choose; it is reported with `ambiguous = True`. Reproduce the original-method
row with `python -m kidney.benchmark_legacy --data-root ... --out-dir ...`.
