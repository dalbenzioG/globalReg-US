#!/usr/bin/env python3
"""Prostate MR -> TRUS global registration with the shared method (same code as the kidney).

Thin wrapper around globalreg.batch with the prostate parameters (prostate/parameters.json).
All globalreg.batch options apply: --manifest, --out-dir, --method simple|robust,
--scaling none|isotropic|long_axis|anisotropic, --monai-dir/--split, --workers.

Example (from the repository root):
  python -m prostate.run_registration --manifest pairs.csv --out-dir out/prostate --scaling anisotropic
"""

import sys
from pathlib import Path

from globalreg import batch

DEFAULT_PARAMETERS = Path(__file__).with_name("parameters.json")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--parameters" not in argv:
        argv += ["--parameters", str(DEFAULT_PARAMETERS)]
    return batch.main(argv)


if __name__ == "__main__":
    sys.exit(main())
