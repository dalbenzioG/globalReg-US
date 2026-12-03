# MONAI TCIA Rigid Alignment

Register prostate MRI to transrectal ultrasound in physical millimetres and export paired volumes for MONAI. Each case contains the resampled MR, fixed US, prostate masks, optional numbered lesion masks and both rigid transforms. Direct input requires no CSV. The optional batch exporter writes a relative-path `dataset.json` for existing train, validation and test splits.

[Input CSV schema](tcia/DATA_FORMAT.md) · [Raw TCIA conversion](tcia/RAW_TCIA.md) · [Geometry](tcia/GEOMETRY.md)

## Dataset source

Download the dataset from [TCIA Prostate-MRI-US-Biopsy](https://www.cancerimagingarchive.net/collection/prostate-mri-us-biopsy/).
Prepare the downloaded images and masks according to the input instructions below.

## Register your own native images directly

Input is **native, unregistered MR/US images and binary gland masks**, with
optional Target masks. No CSV, patient table or dataset conversion is needed
for 3D NIfTI (`.nii`/`.nii.gz`) or NRRD (`.nrrd`) volumes.

```bash
tcia-rigid --mr-image mr.nii.gz --us-image us.nii.gz --mr-prostate-mask mr_gland.nii.gz --us-prostate-mask us_gland.nii.gz --output outputs/case001
```

For one optional corresponding Target in each modality, add:

```bash
--mr-target-mask mr_target.nii.gz --us-target-mask us_target.nii.gz
```

For multiple Targets, repeat each option with matching IDs, for example
`--mr-target-mask 1=mr_target1.nii.gz --mr-target-mask 2=mr_target2.nii.gz`
and the corresponding `--us-target-mask` options. Targets are not required for
registration. They are resampled/exported when supplied; TRE uses matching IDs
only and is null when no matched Targets are available.

Images must be scalar3D volumes. Masks must be nonempty3D binary volumes with
background0 and foreground1 or255, on their modality's original image grid.
MR and US may have different grids. Preserve origin, orientation and physical
spacing; do not resize masks independently or supply already registered MR.
DICOM series and STL surfaces use the separate raw preparation workflow.

MR is moving and US is fixed. The output contains registered MR and fixed US,
gland masks and optional Targets on the same128-cubed,0.8-mm grid, plus forward
and inverse transforms and `registration.json`. Output images already include
the rigid transform. A direct case does not require or generate a split manifest;
use `batch --monai` when you need a train/validation/test `dataset.json`.

The explicit `pair` subcommand and old `--mr`, `--us`, `--mr-mask`, `--us-mask`,
`--mr-target` and `--us-target` names remain supported.

## Try it with synthetic data

From the repository root, using Python 3.10+ in a virtual environment:

```bash
python -m pip install ".[tcia]"
tcia-rigid demo --output outputs/demo
tcia-rigid batch --monai --pairs outputs/demo/input/pairs.csv --output outputs/example
```

Open `outputs/example/dataset.json`. Its test split contains one synthetic case. The registration runs on CPU. For the library versions used in the reference experiment, use Python 3.11 and install with `python -m pip install -c requirements-tcia-tested.txt ".[tcia,dicom]"`.

## Export an existing split dataset

```bash
tcia-rigid batch --monai \
  --pairs registration_dataset/pairs.csv --data-root registration_dataset \
  --output outputs/MONAI_TCIA_Rigid_Alignment --workers 8
```

Supply the **native** moving MR and fixed US images and binary gland masks in NRRD or NIfTI. Within each modality, image and masks must share their grid. MR and US can have different native grids. Each row identifies one pair, its patient and a split (`train`, `val` or `test`). Use the same patient ID across all of that patient's pairs. The exporter rejects patients assigned to multiple splits. Relative input paths resolve against `--data-root`; optional matching Target IDs enable TRE evaluation. [Example manifest generator](../examples/tcia/write_manifest.py)

For original [TCIA Prostate-MRI-US-Biopsy data](https://www.cancerimagingarchive.net/collection/prostate-mri-us-biopsy/), install `python -m pip install '.[tcia,dicom]'`, then use `prepare` to convert the official pairings, DICOM and STL masks. If a split is needed:

```bash
tcia-rigid split --pairs data/prepared/pairs.csv --output data/splits --ratios .6 .1 .3 --seed 42
tcia-rigid batch --monai --pairs data/splits/pairs.csv --data-root data/prepared --output outputs/registered --workers 8
```

A new random split can have different patient membership from the reference experiment. Use an existing split manifest to preserve its assignments. Each worker uses one computation thread by default. Monitor `progress.json`; rerun the same command to resume verified case outputs when their settings, input hashes, environment and implementation match. Review any failures in `summary.json`. [Raw preparation commands](tcia/RAW_TCIA.md)

## Registration profile

| Parameter | TCIA default |
|---|---:|
| PCA rotation gain | 0.1 |
| Mesh smoothing iterations | 0 |
| Maximum ICP surface samples | 10000 |
| Maximum ICP iterations | 150 |
| Mesh decimation reduction | 10% |
| US-centred grid | 128 × 128 × 128 at 0.8 mm isotropic |

Initialization applies 10% of the selected PCA rotation and recomputes translation to align gland mesh centroids. Rigid ICP then refines rotation and translation. The native gland surfaces drive the fit. Numbered Targets are reserved for evaluation. Images use linear interpolation and masks use nearest neighbour. The exported MR already includes the transform. The forward ITK transform maps native MR points into US in LPS millimetres. A rotation above 30° sets a review flag and the case is retained. CLI options override the [JSON profile](../configs/tcia.json). For one case, use `tcia-rigid pair --help` or the [Python API example](../examples/tcia/register_one.py).

## Output and loading

```text
outputs/registered/
  dataset.json                      # training / validation / test
  pairs.csv                         # successful case index
  progress.json, summary.json, export_check.json
  metrics/{metric_summary,pair_metrics,target_metrics}.csv
  <train|val|test>/<patient>/<pair_id>/
    mr/  us/                        # image.nii.gz, prostate_label.nii.gz
                                    # optional target_N_label.nii.gz and targets_label.nii.gz
    MR_to_US_LPS.tfm
    US_to_MR_LPS_for_resampling.tfm
    registration.json
```

Paths in `dataset.json` are relative to its parent. Each record uses explicit moving/fixed modality keys. To read the first training pair with MONAI installed in your downstream environment:

```python
import json
from pathlib import Path
from monai.transforms import LoadImaged

root = Path("outputs/registered")
case = json.loads((root / "dataset.json").read_text())["training"][0]
keys = ["mr_image", "us_image", "mr_prostate_label", "us_prostate_label"]
sample = LoadImaged(keys=keys, ensure_channel_first=True)(
    {k: str(root / case[k]) for k in keys}
)
```

For the synthetic example use `outputs/example` and the `test` key. The datalist is written after all requested cases pass export checks. Additional keys include per-modality Target paths (when present), transforms and a review flag.

## Reference results

Defaults were selected by the lowest patient-equal validation Target TRE among
**480 completed configurations**, evaluated on **83 validation patients and 124
MR-to-US pairs**, with smoothing fixed at zero and a **128-cubed, 0.8-mm isotropic
grid**. Patients are separated between training, validation and test; preserve the
existing split manifest instead of regenerating splits to reproduce this cohort.

| Validation metric | Selected configuration |
| --- | ---: |
| Patient-equal Target TRE | 7.120 mm |
| Target-equal TRE | 6.828 mm |
| Mean gland Dice | 0.829 |
| Mean ASD | 2.256 mm |
| Mean HD95 | 5.884 mm |

All 124 pairs completed registration; 123 pairs had matched Targets (164 Targets).
The 30-degree angle threshold was met by 34/124 pairs. It is a review flag in
this package, not a rejection gate: the metrics above include all completed pairs,
including large-angle fits. Four pairs had an MR bounding-box-outside flag; inspect
case-level export checks before using cropped outputs for training.

These are validation results used for parameter selection. No new held-out test
metrics are available for these defaults. Earlier test results from another
profile and grid are not measurements of this configuration.
[Selection details and definitions](tcia/EXPERIMENTS.md)

## Tests and attribution

Run `python -m unittest discover -s tests -v` after installation. For the optional DICOM tests install the dicom extra. The repository distributes code and synthetic examples. Obtain research data from TCIA under the collection's terms. Code is licensed under Apache-2.0; the vendored mesh/PCA/ICP routines and their upstream revision are credited in [NOTICE](../NOTICE) and [UPSTREAM.json](../UPSTREAM-TCIA.json). [License](../LICENSE)

## Parameter sensitivity figure

[View the vector PDF](figures/TCIA_validation_parameter_sensitivity.pdf), covering
480 validation configurations. Curves average configurations at each parameter value.
