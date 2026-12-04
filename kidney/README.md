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
Use `--no-resample` to only write transforms and landmarks, `--prior none` to
see shape-only results, and `--prior leave-one-out` to use a direction learned
from the other cases' landmarks (evaluation only).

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

## Orientation prior

A kidney is close to symmetric under a 180 degree flip, so the correct and the
flipped pose fit the surfaces almost equally well (1-3% cost difference). When
poses are tied within 5%, the one consistent with the acquisition is chosen:
the transducer side of the US volume (RAS +y) points laterally in CT, toward
the kidney's own flank (RAS -x for a left kidney, +x for a right kidney). This
rule is fixed, not learned (`parameters.json`), so it applies to every case.

## Results (54 cases, 2026-12-04)

TRE in mm after global alignment, mean over the 7 landmarks of each case.

| Method | Mean | Median | > 10 mm | > 20 mm | s / case |
| --- | --- | --- | --- | --- | --- |
| Original `pca_icp` | 10.9 | 6.9 | 8 | 4 | 38.5 |
| `globalreg`, shape only (`--prior none`) | 14.7 | 8.1 | 15 | 8 | 3 |
| `globalreg` + anatomical rule (default) | 8.5 | 7.5 | 11 | 1 | 3 |
| `globalreg` + learned direction, leave-one-out | 8.6 | 7.5 | 10 | 1 | 3 |
| Rigid fit to the landmarks (lower bound) | 4.5 | 4.2 | 0 | 0 | |

The shape was ambiguous in 19 of 54 cases; the prior resolved 18. 510R is still
flipped: it was scanned from the back rather than the flank. It is reported
with `ambiguous = True`. Reproduce the original-method row with
`python -m kidney.benchmark_legacy --data-root ... --out-dir ...`.
