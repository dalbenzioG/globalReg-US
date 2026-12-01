# Working on the prostate integration

This project lives in dalbenzioG/Initial_Registration under
prostate_global_registration/. SOURCE_REPOSITORY.json records its source
snapshot. Preserve LICENSE, NOTICE and UPSTREAM*.json.

From the Initial_Registration repository root:

    git switch prostate_features
    cd prostate_global_registration
    python -m pip install ".[tcia,dicom]"
    python -m unittest discover -s tests -v
    python -m pip wheel . --no-deps --wheel-dir dist

Use a dedicated virtual environment when developing alongside the kidney
workflow. The repository root pca_icp/ remains the kidney implementation.
The CI workflow is ../.github/workflows/prostate-tests.yml relative to this
project folder. It tests Linux/Python 3.10 and Windows/Python 3.12.
Patient datasets and experimental outputs are not part of this contribution.

Submit a pull request to main. Install with pip install . from this folder,
or pip install ./prostate_global_registration from repository root. Keep the
existing kidney and landmark workflows in their current directories.
