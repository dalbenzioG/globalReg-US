# globalreg: shared global registration of organ masks

This is the one implementation that every organ folder uses (`kidney/`, `prostate/`, and later the
liver or the carotid). An organ folder only provides parameters, a prior and its data layout.

## Method

1. **Surface.** Marching cubes on each binary mask, with optional Gaussian smoothing
   (`surface_smoothing_mm`). Points are in world RAS coordinates, with outward normals;
   `surface_points` of them are sampled.
2. **Candidates** from the principal axes of both surfaces (`candidate_strategy`):
   - `pca_sign_flips`: the 4 sign flips (simple method).
   - `long_axis_roll`: the long axes aligned both ways, with 12 roll angles each (elongated organs).
   - `axis_permutations`: all 24 axis matchings (compact organs).
3. **Refinement.** Trimmed point-to-plane ICP from every candidate (Chen and Medioni 1992;
   Chetverikov et al. 2002).
4. **Selection.**
   - Poses are scored by a symmetric (trimmed) mean closest-point distance.
   - Poses closer than `same_pose_degrees` / `same_pose_mm` are merged.
   - Poses within `tie_tolerance` of the best cost count as tied, and the prior chooses among them.
5. **Final rigid passes** (robust):
   - An untrimmed ICP pass (`final_inlier_fraction`) removes the slide that trimming allows.
   - Symmetric point-to-point ICP (`final_symmetric_iterations`) reduces the roll about the long axis.
6. **Final scaling** (`final_scaling`, optional): symmetric ICP that also estimates a scale.
   - `isotropic`: one scale (Zinsser et al. 2005; Du et al. 2010).
   - `long_axis`: a scale along the long axis only.
   - `anisotropic`: one scale per principal axis (A-ICP, Chen et al. 2015).

   Scales are bounded by `scale_min` and `scale_max`. The pose choice and the prior stay rigid.
   `result.rigid_transform` keeps the rigid pose, and `result.scaling` holds the scales and axes.

### Presets

`RegistrationParameters.from_preset("simple" | "robust", **overrides)`, or `"preset"` in a
parameters file:

| | `simple` | `robust` |
| --- | --- | --- |
| Candidates | 4 PCA sign flips | 24 long-axis rolls (organs may switch to `axis_permutations`) |
| ICP / cost trimming | none (all points) | 90% |
| Prior among tied poses | no | yes (`tie_tolerance` 0.05) |
| Final untrimmed and symmetric passes | no | yes |
| Final scaling | optional | optional |

## Priors (`priors.py`)

- `AxisDirectionPrior`: a fixed-image axis should point along a known direction in the moving image.
  For example, the US beam points towards the kidney's flank in CT.
- `LearnedDirectionPrior`: the same, learned from example directions as a kernel density on the
  sphere, so several probe positions are allowed.
- `MinimumRotationPrior`: prefer small rotations, for images that are already roughly aligned.

`RegistrationResult.with_prior(prior, tie_tolerance)` re-selects among the refined poses without
registering again. If final scaling is on, it is recomputed for the newly selected pose.

## Batch runner and MONAI export

- `python -m globalreg.batch --manifest pairs.csv --parameters params.json --out-dir out` registers any
  list of mask pairs; see the module docstring for the manifest columns.
- `--method` and `--scaling` override the parameters file.
- `--monai-dir` and `--split` also write a deformable-registration dataset in the
  multiReg-MONAI / ProMA-Net layout (`monai_export.py`):
  - moving data is resampled on the fixed grid;
  - labels are 4D, channels last: channel 0 is the organ, then one sphere per landmark.

## Conventions

- Transforms are 4x4 matrices in RAS, moving to fixed: `p_fixed = T @ p_moving`. They are rigid, or
  affine when final scaling is on.
- `io.write_slicer_transform` writes a `.tfm` that 3D Slicer applies as moving to fixed. The file
  stores the inverse in LPS, as ITK expects; the function handles that.
- `io.write_markups_json` writes a Slicer point list (stored in LPS).

## Use from Python

```python
from globalreg import RegistrationParameters, register_masks
from globalreg.io import read_mask
from globalreg.priors import AxisDirectionPrior

moving, moving_ijk_to_ras = read_mask("ct_mask.nii.gz")
fixed, fixed_ijk_to_ras = read_mask("us_mask.nii.gz")
parameters = RegistrationParameters.from_preset("robust", final_scaling="anisotropic")
result = register_masks(moving, moving_ijk_to_ras, fixed, fixed_ijk_to_ras, parameters,
                        prior=AxisDirectionPrior((0, 1, 0), (-1, 0, 0)))
print(result.transform, result.rigid_transform, result.scaling, result.ambiguous)
```

Dependencies: numpy, scipy and scikit-image, plus nibabel and SimpleITK for file IO. There is no VTK.
Tests: `python -m unittest discover -s tests -v` from the repository root.
