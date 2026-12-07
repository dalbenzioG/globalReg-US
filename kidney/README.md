# Kidney CT -> US global registration (TRUSTED)

This aligns the CT kidney (moving) to the US kidney (fixed) from their masks, using the shared
[`globalreg`](../globalreg/README.md) method. Landmarks are used only for evaluation.

Default (`parameters.json`): the `robust` method followed by per-axis scaling (A-ICP).

## Data

TRUSTED preprocessed release (`preprocessed_350_0p625mm`):

```text
CT/images/{case}_imgCT.nii.gz   CT/masks/{case}_maskCT.nii.gz   CT/landmarks/{case}_ldkCT.txt
US/images/{case}_imgUS.nii.gz   US/masks/{case}_maskUS.nii.gz   US/landmarks/{case}_ldkUS.txt
```

Landmarks are 7 RAS points per case. Landmarks 3, 4 and 5 are the paper subset: lateral cortical
border, superior pole and inferior pole. TRUSTED has 59 US/CT kidney pairs; the other CT kidneys have
no US scan. TRE is reported on 54 of them: 314L, 329L, 794R, 466L and 283L are left out of TRE because
their US landmarks lie off the kidney mask in the original annotation.

`trusted_split.json` holds the deformable-registration split, 58 pairs:
- test: the 6 TRUSTED_reg test cases (206L, 258R, 348L, 371R, 641R, 721L);
- val: 5 cases drawn at random with seed 0;
- train: the remaining 47. 283L, 314L, 466L and 794R are included for their images and masks, with
  empty landmark channels.
- 329L is left out. Its US mask is about a third smaller than the CT mask (127 vs 190 ml, likely cut
  by the US field of view), and the global registration fails on it (TRE 59 mm).

The global step itself is not trained, so it runs the same way on every case.

## Run

From the repository root:

```bash
python -m kidney.run_registration \
  --data-root C:/Users/gabridal/Documents/TRUSTED_dataset/preprocessed_350_0p625mm \
  --out-dir   C:/Users/gabridal/Documents/TRUSTED_dataset/global_registration_ct_to_us_aicp \
  --split kidney/trusted_split.json --workers 6

python -m kidney.export_multireg \
  --run-dir   C:/Users/gabridal/Documents/TRUSTED_dataset/global_registration_ct_to_us_aicp \
  --data-root C:/Users/gabridal/Documents/TRUSTED_dataset/preprocessed_350_0p625mm \
  --out-dir   C:/Users/gabridal/Documents/TRUSTED_dataset/multireg_monai_kidney_aicp

# Lower resolution: 1.25 mm, 176^3 (a 220 mm cube centred on the US volume), resampled once from the originals
python -m kidney.export_multireg --run-dir ... --data-root ... \
  --out-dir C:/Users/gabridal/Documents/TRUSTED_dataset/multireg_monai_kidney_aicp_1p25mm_176 --spacing 1.25 --size 176
```

The log's TRE summary covers every registered case. To reproduce the results below, add
`--exclude 314L 329L 794R 466L 283L`.

| Option | Use |
| --- | --- |
| `--method simple` | Plain PCA + ICP (4 sign flips, no prior) |
| `--method robust` | Default |
| `--scaling none` | Rigid only |
| `--scaling isotropic` / `long_axis` / `anisotropic` | Final scaling; the default is `anisotropic` |
| `--prior rule` / `self` / `learned` / `leave-one-out` / `none` | Beam-direction prior (see below) |
| `--tre-landmarks 3 4 5` | Landmarks for the subset TRE (default 3 4 5) |
| `--no-resample` | Write only transforms and landmarks |

## Outputs (per case)

| File | Content |
| --- | --- |
| `{case}_CT_to_US.tfm` | Final transform for 3D Slicer (affine when scaling is on): put the CT image, segmentation or landmarks under it |
| `{case}_CT_to_US_rigid.tfm` | Rigid pose before scaling |
| `{case}_ldkCT_in_US.txt` / `.mrk.json` | CT landmarks in US space (RAS text, and a Slicer point list) |
| `{case}_imgCT_in_US.nii.gz` | CT image on the US grid (linear interpolation, background -1024) |
| `{case}_maskCT_in_US.nii.gz` | CT mask on the US grid (nearest neighbour) |
| `{case}_report.json` | Selected pose, all distinct poses, scales, TRE before and after scaling |

`summary.csv` has one row per case:
- TRE: `tre_mean_mm` (7 landmarks), `tre_subset_mean_mm` (3), `tre_before_scaling_mm`;
- `rigid_floor_mm`: the best rigid fit to the landmarks;
- `scales`: along the long, middle and short axes;
- `tied_poses`, `ambiguous`, and `split`.

The multiReg-MONAI dataset is described in the [main README](../README.md#monai-dataset-for-deformable-registration).
Its label channel 0 is the kidney and channels 1-7 are landmarks 1-7. The paper subset is channels 3-5.

## Beam-direction prior

A kidney is nearly symmetric under a 180 degree flip, so a correct pose and a flipped pose can fit
the masks equally well (within 1-3%). When poses are tied within 5%, the direction of the US beam
axis (US RAS +y) in CT decides.

| `--prior` | What it uses |
| --- | --- |
| `rule` (default) | The probe is on the kidney's own flank, so the beam points laterally in CT |
| `self` | Learns the direction from the cases the shape alone decides. No landmarks needed. |
| `learned` | Directions saved from another dataset with `--save-prior`, read with `--prior-file` |
| `leave-one-out` | Learns from the landmarks of all other cases (evaluation only) |
| `none` | Shape only |

Learned priors keep every example direction, so a dataset scanned from another position, such as
the back, needs no code change. If one dataset mixes probe positions, pass `--probe-positions`.

## Results (54 cases, latest version: robust + A-ICP)

Mean TRE in mm:

| Cases | 7 landmarks | 3 landmarks (paper subset) |
| --- | --- | --- |
| All 54 | 6.85 | 7.28 |
| 53, without 510R | 5.98 | 5.93 |
| Test (6) | 5.24 | 4.66 |

- Run time is about 5 s per case.
- 510R is still flipped. Its wrong and right poses both point the beam in common directions, so it is
  reported with `ambiguous = True`.
- The median scales are 1.00, 0.92 and 0.97 along the long, middle and short axes. The US kidney
  masks are about 9% smaller than the CT masks.
- 5 of the 54 cases reach a scale bound (0.8 or 1.25).
- Use `--scaling none` for a strictly rigid result.
- `python -m kidney.benchmark_legacy` reproduces the original `pca_icp` method for comparison.
