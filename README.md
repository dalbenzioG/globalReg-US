# Initial Registration

This repository is the initial (global) registration step of our ASMUS paper, *Global to Local
Registration: Transferring Pretrained Registration Models to CT/MR–Ultrasound via Anatomical Supervision*. If you use it, please cite that paper (see [Citation](#citation)).

Global (initial) registration of organ segmentations between two modalities, e.g. CT -> US for the
kidney and MR -> TRUS for the prostate. The result is the starting point for deformable registration
(for example [multiReg-MONAI](https://github.com/dalbenzioG/multiReg-MONAI) or uniGradICON).

Every organ uses the same code, [`globalreg`](globalreg/README.md). An organ folder only holds its
parameters, its orientation prior and its data layout.

| Folder | What it is |
| --- | --- |
| `globalreg/` | Shared method: PCA candidates, ICP, pose selection, optional final scaling (A-ICP), batch runner, MONAI dataset export |
| `kidney/` | TRUSTED kidney CT -> US: runner, parameters, train/val/test split, multiReg-MONAI export. See [kidney/README.md](kidney/README.md) |
| `prostate/` | Prostate MR -> TRUS with the same method. See [prostate/README.md](prostate/README.md) |
| `tests/` | Synthetic tests for `globalreg`, no data needed |

## Install

Python 3.10+.

```bash
pip install numpy scipy scikit-image nibabel SimpleITK
python -m unittest discover -s tests -v     # from the repository root
```

## Methods and options

Everything is chosen in a parameters JSON file (`kidney/parameters.json`, `prostate/parameters.json`)
or on the command line.

| Option | Values | What it does |
| --- | --- | --- |
| `--method` (`"preset"` in the file) | `simple` | Plain PCA + ICP. Aligns the principal axes, tries the 4 sign flips, runs ICP on all points and keeps the lowest surface distance. No prior. Fast, but can flip near-symmetric organs. |
| | `robust` | PCA candidates (24 long-axis rolls for elongated organs, or 24 axis permutations for compact ones), trimmed ICP, a prior that chooses among poses that fit equally well, then untrimmed and symmetric ICP passes. Kidney default. |
| `--scaling` (`"final_scaling"`) | `none` | Rigid output (6 parameters). |
| | `isotropic` | Adds one scale factor (scaled ICP). |
| | `long_axis` | Adds a scale along the organ's longest axis only. |
| | `anisotropic` | Adds one scale per principal axis (A-ICP, Chen et al. 2015). This is a 9-parameter affine. Kidney default. |
| `scale_min`, `scale_max` | default 0.8 and 1.25 | Bounds on each scale factor. |
| `--prior` (kidney) / `"prior"` (file) | see the organ README | Breaks ties between poses that fit equally well (robust method only). |

Scaling runs after the rigid pose is chosen, so it never changes which pose wins. It corrects organs
that are segmented longer or shorter in one modality: on TRUSTED the US kidney masks are about 9%
smaller than the CT masks. When scaling is on, the rigid pose is also saved (`*_rigid.tfm` and
`rigid_transform_moving_to_fixed_ras` in the report).

All transforms are 4x4 matrices in RAS that map moving to fixed (`p_fixed = T @ p_moving`). The
`.tfm` files open in 3D Slicer: put the moving image, segmentation or landmarks under the transform.

## Quick start

**Kidney (TRUSTED).** Registration, then the multiReg-MONAI dataset:

```bash
python -m kidney.run_registration --data-root D:/TRUSTED/preprocessed_350_0p625mm --out-dir D:/TRUSTED/global_registration_ct_to_us_aicp \
    --split kidney/trusted_split.json --workers 6
python -m kidney.export_multireg --run-dir D:/TRUSTED/global_registration_ct_to_us_aicp \
    --data-root D:/TRUSTED/preprocessed_350_0p625mm --out-dir D:/TRUSTED/multireg_monai_kidney_aicp
# Optional lower resolution: add --spacing 1.25 --size 176 and use another --out-dir
```

Add `--method simple` for plain PCA + ICP, or `--scaling none` for a rigid result.

**Prostate, or any other dataset.** Write a manifest with one row per case, then run:

```text
case,moving_mask,fixed_mask,moving_image,fixed_image,moving_landmarks,fixed_landmarks
P001,mr/P001_mask.nii.gz,us/P001_mask.nii.gz,mr/P001.nii.gz,us/P001.nii.gz,,
```

```bash
python -m prostate.run_registration --manifest pairs.csv --out-dir out/prostate --scaling anisotropic
python -m globalreg.batch --manifest pairs.csv --parameters my_organ.json --out-dir out/my_organ \
    --monai-dir out/my_organ_monai --split split.json
```

Only `case`, `moving_mask` and `fixed_mask` are required. Landmarks (RAS text files, N x 3) are used
only for evaluation and are never used for fitting.

## MONAI dataset for deformable registration

`kidney.export_multireg` and `globalreg.batch --monai-dir` write the layout that multiReg-MONAI reads:

```text
out/{train,val,test}/{moving_images,fixed_images,moving_labels,fixed_labels}/{case}.nii.gz
out/landmarks/{case}_moving_in_fixed.txt, {case}_fixed.txt
out/dataset.json
```

- Moving data (CT or MR) is already globally aligned and resampled on the fixed (US) grid.
- Labels are 4D, channels last, uint8. Channel 0 is the organ mask. Channels 1..N hold one 2 mm sphere
  per landmark, in file order, so the training code computes TRE from label centroids.
- Files share the case name in every folder, so pairing by sorted filename works.
- multiReg-MONAI pads or crops each volume to `--img-size` (default 128) around its centre. Check that
  the organ and its landmarks survive the crop. For the kidney, use one of these:
  - the 1.25 mm, 176³ export with `--img-size 192` (176 is padded to 192);
  - the native 0.625 mm, 350³ export with `--img-size 352`.

## Using another dataset (e.g. carotid)

1. Segment the structure in both modalities and write a manifest. The masks drive everything.
2. Copy `prostate/parameters.json` and choose the candidates:
   - Elongated structure (kidney, liver lobe, carotid): `"candidate_strategy": "long_axis_roll"`.
   - Compact structure (prostate): `"axis_permutations"`.
3. Choose a prior for poses that fit equally well:
   - `{"type": "minimum_rotation"}` when both images share the patient orientation.
   - `{"type": "axis_direction", "fixed_axis": [0, 1, 0], "expected_moving_direction": [...]}` when you
     know where the US beam points in the other modality.
   - The kidney runner can also learn the beam direction from the data (`--prior self`).
4. Carotid notes:
   - A vessel segment is close to a cylinder, so its roll about the vessel axis is not defined by the
     shape. Include the bifurcation (common, internal and external carotid) in both masks: it is the
     asymmetric part that fixes the roll and the up-down direction.
   - If the US shows only part of the vessel, crop the CT/MR mask to a similar length. Otherwise PCA
     and scaling see different extents.
   - Start with `final_scaling` `none` or `isotropic`. Per-axis scaling along a truncated vessel, or
     across a lumen whose diameter pulses, fits noise rather than anatomy.
5. Run once with `--method simple` and once with `robust`. If you have landmarks, compare the TRE in
   `summary.csv`. Freeze the settings on development cases before reporting test results.

## Kidney results (TRUSTED, latest version: robust + A-ICP)

Mean TRE in mm after global registration, 54 cases. "3 landmarks" is the paper subset (lateral cortical
border, superior pole, inferior pole).

| Cases | 7 landmarks | 3 landmarks |
| --- | --- | --- |
| All 54 | 6.85 | 7.28 |
| 53, without 510R (still flipped) | 5.98 | 5.93 |

The run takes about 5 s per case. Details are in [kidney/README.md](kidney/README.md).

## Citation

If you use this code, please cite our ASMUS paper:

> G. d'Albenzio et al., "Global to Local Registration: Transferring Pretrained Registration Models to
> CT/MR–Ultrasound via Anatomical Supervision", ASMUS (MICCAI Workshop), 2026.

```bibtex
@inproceedings{dAlbenzio2026GlobalToLocal,
  title     = {Global to Local Registration: Transferring Pretrained Registration Models to {CT/MR}--Ultrasound via Anatomical Supervision},
  author    = {d'Albenzio, Gabriella and Liu, Mengting and Ma, Shixing and Yang, Chunna and Wei, Yuhao and
               Vasu, Shrisharanyan and Vijesh, Aniketh and Ma, Xihan and Taylor, Zachary P. and Pias, Tanmoy Sarkar and
               Demir, Ba{\c{s}}ar and Gy{\"o}ngy, Mikl{\'o}s and Ceran, Yasin and Niethammer, Marc and Kapur, Tina and
               Aylward, Stephen and Fichtinger, Gabor and Min, Zhe and Rusu, Mirabela},
  booktitle = {Advances in Simplifying Medical Ultrasound (ASMUS), MICCAI Workshop},
  year      = {2026}
}
```
