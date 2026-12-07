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


class LearnedDirectionPrior:
    """Where a fixed-image axis points in the moving image, learned from example cases.

    The examples are directions observed in correctly registered cases. They may
    form several clusters (e.g. kidney scanned from the flank and from the back,
    liver scanned subcostally and intercostally), so the score is a kernel density
    on the sphere (von Mises-Fisher kernels), not a single mean direction.

    :param concentration: kernel concentration kappa. Kernel width is about
        1/sqrt(kappa) radians: 4 -> ~30 degrees, 16 -> ~15 degrees.
    """

    def __init__(self, fixed_axis, directions, concentration=4.0):
        self.fixed_axis = _unit(fixed_axis)
        directions = np.atleast_2d(np.asarray(directions, dtype=float))
        if len(directions) == 0:
            raise ValueError("At least one example direction is needed")
        self.directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        self.concentration = float(concentration)

    def density(self, direction):
        """Kernel density in (0, 1]; 1 means on top of every example."""
        return float(np.mean(np.exp(self.concentration * (self.directions @ _unit(direction) - 1.0))))

    def score(self, transform):
        return 2.0 * self.density(transform[:3, :3].T @ self.fixed_axis) - 1.0

    def to_dict(self):
        return {"type": "learned_direction", "fixed_axis": self.fixed_axis.tolist(),
                "directions": self.directions.tolist(), "concentration": self.concentration}


def moving_direction(transform, fixed_axis):
    """Direction of a fixed-image axis expressed in moving-image coordinates (R^T a)."""
    return transform[:3, :3].T @ _unit(fixed_axis)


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
    if kind == "learned_direction":
        return LearnedDirectionPrior(settings["fixed_axis"], settings["directions"],
                                     settings.get("concentration", 4.0))
    if kind == "minimum_rotation":
        return MinimumRotationPrior()
    raise ValueError(f"Unknown prior type: {kind}")


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("Direction vector must be nonzero")
    return vector / norm
