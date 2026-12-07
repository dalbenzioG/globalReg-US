"""TRUSTED dataset layout (preprocessed release) and kidney-specific prior.

Expected layout under the data root (as written by preprocess_us_ct_kidney.py):

    CT/images/{case}_imgCT.nii.gz      US/images/{case}_imgUS.nii.gz
    CT/masks/{case}_maskCT.nii.gz      US/masks/{case}_maskUS.nii.gz
    CT/landmarks/{case}_ldkCT.txt      US/landmarks/{case}_ldkUS.txt
                                       US/fan_masks/{case}_fanUS.nii.gz

Case ids are patient number + side, e.g. 206L. Landmark files hold RAS points.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from globalreg.io import read_landmarks_txt
from globalreg.landmarks import rigid_fit

CASE_PATTERN = re.compile(r"^(\d+[LR])_")

# The US volume's anterior (RAS +y) axis points towards the probe. Where it points
# in CT depends on where the probe was placed (flank, back, ...); a 180 degree
# kidney flip reverses it.
US_PROBE_AXIS_RAS = (0.0, 1.0, 0.0)

# Left and right kidneys are mirror images across the sagittal plane (RAS x -> -x).
# Probe directions are pooled in a common "left kidney" frame.
_MIRROR_X = np.diag([-1.0, 1.0, 1.0])


@dataclass(frozen=True)
class TrustedCase:
    case_id: str
    root: Path

    @property
    def side(self):
        return self.case_id[-1]

    @property
    def ct_mask(self):
        return self.root / "CT" / "masks" / f"{self.case_id}_maskCT.nii.gz"

    @property
    def us_mask(self):
        return self.root / "US" / "masks" / f"{self.case_id}_maskUS.nii.gz"

    @property
    def ct_image(self):
        return self.root / "CT" / "images" / f"{self.case_id}_imgCT.nii.gz"

    @property
    def us_image(self):
        return self.root / "US" / "images" / f"{self.case_id}_imgUS.nii.gz"

    @property
    def us_fan_mask(self):
        return self.root / "US" / "fan_masks" / f"{self.case_id}_fanUS.nii.gz"

    @property
    def ct_landmarks(self):
        return self.root / "CT" / "landmarks" / f"{self.case_id}_ldkCT.txt"

    @property
    def us_landmarks(self):
        return self.root / "US" / "landmarks" / f"{self.case_id}_ldkUS.txt"

    @property
    def has_landmarks(self):
        return self.ct_landmarks.is_file() and self.us_landmarks.is_file()


def find_cases(root, include=None, exclude=()):
    """Cases that have both a CT and a US mask, sorted by id."""
    root = Path(root)

    def ids(folder):
        return {m.group(1) for p in folder.glob("*.nii*") if (m := CASE_PATTERN.match(p.name))}

    case_ids = ids(root / "CT" / "masks") & ids(root / "US" / "masks")
    if include:
        missing = set(include) - case_ids
        if missing:
            raise ValueError(f"Cases not found in {root}: {sorted(missing)}")
        case_ids = set(include)
    return [TrustedCase(c, root) for c in sorted(case_ids - set(exclude))]


def probe_axis_direction_in_ct(case):
    """Direction of the US probe axis in CT space, from the case's landmark-based rigid fit."""
    ct_to_us = rigid_fit(read_landmarks_txt(case.ct_landmarks), read_landmarks_txt(case.us_landmarks))
    return ct_to_us[:3, :3].T @ np.asarray(US_PROBE_AXIS_RAS)


def to_left_frame(direction, side):
    """Mirror a right-kidney direction into the left-kidney frame (and back: the mirror is its own inverse)."""
    direction = np.asarray(direction, dtype=float)
    return _MIRROR_X @ direction if side == "R" else direction

