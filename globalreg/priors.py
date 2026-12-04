"""Orientation priors used to choose between poses that fit the surfaces equally well.

Organs such as the kidney are close to symmetric under a 180 degree flip, so the
surface distance of the correct and the flipped pose can differ by only 1-3%.
A prior adds information that is not symmetric (acquisition geometry, scanner
orientation). Each prior returns a score in [-1, 1]; higher is more plausible.
"""

import numpy as np

from .transforms import rotation_angle_deg


class AxisDirectionPrior:
    """A known fixed-image axis should point along a known direction in the moving image.

    Example (kidney, CT moving, US fixed): the ultrasound probe axis of the US
    volume points along a consistent anatomical direction in CT, mirrored between
    left and right kidneys.
    """

    def __init__(self, fixed_axis, expected_moving_direction):
        self.fixed_axis = _unit(fixed_axis)
        self.expected_moving_direction = _unit(expected_moving_direction)

    def score(self, transform):
        # The fixed axis expressed in moving coordinates is R^T a.
        return float((transform[:3, :3].T @ self.fixed_axis) @ self.expected_moving_direction)

    def to_dict(self):
        return {"type": "axis_direction", "fixed_axis": self.fixed_axis.tolist(),
                "expected_moving_direction": self.expected_moving_direction.tolist()}


class MinimumRotationPrior:
    """Images are already roughly aligned (same scanner orientation): prefer small rotations."""

    def score(self, transform):
        return float(np.cos(np.radians(rotation_angle_deg(transform))))

    def to_dict(self):
        return {"type": "minimum_rotation"}


def prior_from_dict(settings):
    if not settings:
        return None
    kind = settings["type"]
    if kind == "axis_direction":
        return AxisDirectionPrior(settings["fixed_axis"], settings["expected_moving_direction"])
    if kind == "minimum_rotation":
        return MinimumRotationPrior()
    raise ValueError(f"Unknown prior type: {kind}")


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("Direction vector must be nonzero")
    return vector / norm
