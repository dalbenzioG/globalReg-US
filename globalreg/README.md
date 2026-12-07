# globalreg: shared global rigid registration of organ masks

One implementation used by every organ folder (`kidney/`, later `prostate/` and
`liver/`). Organ folders only provide parameters, an orientation prior and their
data layout.

## Method

1. **Surface.** Marching cubes on each binary mask (optionally Gaussian-smoothed
   by `surface_smoothing_mm` to remove voxel staircase), world RAS coordinates,
   outward normals, `surface_points` random samples.
2. **Candidates.** Principal axes of both surfaces. `long_axis_roll` aligns the
   long axes in both directions and samples the roll around it (24 rotations by
   default): for elongated organs whose long-axis sign and shorter axes are
   ambiguous. `axis_permutations` gives all 24 proper axis matchings for compact
   organs.
3. **Refinement.** Trimmed point-to-plane ICP from every candidate
   (Chen and Medioni 1992; Chetverikov et al. 2002; Rusinkiewicz and Levoy 2001).
4. **Selection.** Symmetric trimmed mean closest-point distance (two KD-trees
   built once). Refined poses closer than `same_pose_degrees`/`same_pose_mm` are
   merged. All distinct poses within `tie_tolerance` of the best cost are
   considered tied, and the organ prior chooses among them.
5. **Final pass.** With `final_inlier_fraction` > 0, the chosen pose gets a last
   ICP pass on (almost) all points. Trimming makes the choice between poses
   robust, but lets a near-symmetric organ slide 3-15 degrees; the untrimmed
   pass removes that bias (kidney: mean TRE 8.5 -> 8.0 mm, median 7.5 -> 7.0 mm).
   `final_symmetric_iterations` then adds symmetric point-to-point ICP
   (closest points both ways, all points), which reduces the residual roll of a
   near-symmetric organ about its long axis (kidney: 8.0 -> 7.8 mm).
6. **Diagnostics.** `tied_poses` (> 1 means the shape alone was ambiguous) and
   `cost_margin` are reported so near-ties can be reviewed.

Why the prior: a kidney is close to symmetric under a 180 degree flip. On the
TRUSTED data, the wrong and the correct pose differ by only 1-3% in surface
distance, below the noise from CT/US segmentation differences, so no shape-only
cost can choose reliably.

## Priors (`priors.py`)

- `AxisDirectionPrior`: a fixed-image axis should point along one known
  direction in the moving image (a rule, e.g. the US beam axis points to the
  kidney's flank in CT).
- `LearnedDirectionPrior`: the same, learned from example directions of
  correctly registered cases, scored as a kernel density on the sphere, so
  several clusters (several probe positions) are allowed.
- `MinimumRotationPrior`: prefer small rotations (images already roughly aligned).

`RegistrationResult.with_prior(prior, tie_tolerance)` re-selects among the
refined poses without registering again, so a prior can be learned after a first
pass, e.g. from the cases whose pose the shape alone decided (no landmarks).

## Conventions

- Transforms are 4x4 matrices in RAS, moving to fixed: `p_fixed = T @ p_moving`.
- `io.write_slicer_transform` writes a `.tfm` that 3D Slicer applies as moving to
  fixed: put the moving image, segmentation or point list under it. (ITK files
  store the inverse, resampling direction in LPS; the function handles that.)
- `io.write_markups_json` writes a Slicer point list (stored in LPS).

## Use

```python
from globalreg import RegistrationParameters, register_masks
from globalreg.io import read_mask
from globalreg.priors import AxisDirectionPrior

moving, moving_ijk_to_ras = read_mask("ct_mask.nii.gz")
fixed, fixed_ijk_to_ras = read_mask("us_mask.nii.gz")
result = register_masks(moving, moving_ijk_to_ras, fixed, fixed_ijk_to_ras,
                        RegistrationParameters(surface_smoothing_mm=1.0),
                        prior=AxisDirectionPrior((0, 1, 0), (0.95, 0.30, 0.05)))
print(result.transform, result.ambiguous)
```

Dependencies: numpy, scipy, scikit-image; nibabel and SimpleITK for file IO. No
VTK, so it also runs in 3D Slicer's Python.

Tests: `python -m unittest discover -s tests -v` from the repository root.
