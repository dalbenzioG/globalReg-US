# Prostate MR -> TRUS global registration (shared method)

This uses the same `globalreg` code as the kidney. Only the settings in `parameters.json` differ:

- **Candidates.** All 24 PCA axis permutations (`axis_permutations`). The prostate is compact, so
  even its longest axis can be ambiguous.
- **Prior.** `minimum_rotation`: among poses that fit equally well, the smallest rotation wins, since
  MR and TRUS share the patient orientation.
- **Scaling.** None by default. Set `final_scaling` to `anisotropic` for A-ICP, or pass `--scaling anisotropic`.

## Run

From the repository root, with a manifest CSV (see the [main README](../README.md#quick-start)):

```bash
python -m prostate.run_registration --manifest pairs.csv --out-dir out/prostate
python -m prostate.run_registration --manifest pairs.csv --out-dir out/prostate_simple --method simple
python -m prostate.run_registration --manifest pairs.csv --out-dir out/prostate_aicp --scaling anisotropic \
    --monai-dir out/prostate_monai --split split.json
```

`split.json` is `{"train": [...], "val": [...], "test": [...]}`.

## Outputs, per case

| File | Content |
| --- | --- |
| `{case}_moving_to_fixed.tfm` | Slicer transform, MR to US |
| `{case}_moving_to_fixed_rigid.tfm` | Rigid pose before scaling (only written when scaling is on) |
| `{case}_image_in_fixed.nii.gz`, `{case}_mask_in_fixed.nii.gz` | MR image and mask on the US grid |
| `{case}_landmarks_in_fixed.txt` | MR landmarks in US space, if the manifest gives them |
| `{case}_report.json` | Transforms, candidates, scales, TRE |

The run also writes `summary.csv`.

## Status

The settings have not been tuned on prostate data in this repository. The published MuReg and TCIA
results come from the separate package `prostate_global_registration/`. That package is kept unchanged
so its results stay reproducible. To compare the two, run both on the same development cases.
