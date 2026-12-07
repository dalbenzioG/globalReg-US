"""Principal axes of a surface and the candidate rotations built from them.

PCA axes are defined only up to sign, and the order of axes with similar
variance is unstable. Instead of trusting one PCA solution, a set of candidate
rotations is generated and each one is refined and scored (see registration.py).
"""

import itertools
from dataclasses import dataclass

import numpy as np

from .transforms import rotation_about_axis


@dataclass
class PrincipalAxes:
    center: np.ndarray
    variances: np.ndarray  # descending
    axes: np.ndarray  # columns are unit axes, right-handed

    @property
    def elongation(self):
        """Variance ratios (2nd/1st, 3rd/2nd); values near 1 mean an ambiguous axis order."""
        return self.variances[1] / self.variances[0], self.variances[2] / max(self.variances[1], 1e-12)


def principal_axes(points):
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    variances, axes = np.linalg.eigh(np.cov((points - center).T))
    order = np.argsort(variances)[::-1]
    variances, axes = variances[order], axes[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    return PrincipalAxes(center, variances, axes)


def long_axis_roll_rotations(moving_axes, fixed_axes, roll_steps=12):
    """Align the longest axes (both directions) and sample the roll around it.

    Suited to elongated organs (kidney, liver): the long axis is stable but its
    sign is not, and the two shorter axes are often too similar to be matched.
    Returns 2 * roll_steps (name, rotation) pairs; includes the 4 PCA sign flips
    when roll_steps is a multiple of 2.
    """
    candidates = []
    for long_axis_sign in (1.0, -1.0):
        # Flip the second axis with the first to keep a proper rotation.
        base = fixed_axes.axes @ np.diag([long_axis_sign, long_axis_sign, 1.0]) @ moving_axes.axes.T
        for step in range(roll_steps):
            angle = 2.0 * np.pi * step / roll_steps
            rotation = rotation_about_axis(fixed_axes.axes[:, 0], angle) @ base
            name = f"long{'+' if long_axis_sign > 0 else '-'}_roll{round(np.degrees(angle)):03d}"
            candidates.append((name, rotation))
    return candidates


def axis_permutation_rotations(moving_axes, fixed_axes):
    """All 24 proper rotations mapping the moving PCA axes onto the fixed axes up to order and sign.

    Suited to compact organs (prostate) where even the longest axis may be ambiguous.
    """
    candidates = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            correspondence = np.eye(3)[:, permutation] @ np.diag(signs)
            rotation = fixed_axes.axes @ correspondence @ moving_axes.axes.T
            if np.linalg.det(rotation) > 0:
                name = "perm" + "".join(map(str, permutation)) + "_" + "".join("+" if s > 0 else "-" for s in signs)
                candidates.append((name, rotation))
    return candidates


def pca_sign_flip_rotations(moving_axes, fixed_axes):
    """The 4 proper rotations that map each moving PCA axis onto the same fixed axis, up to sign.

    This is the candidate set of the simple PCA + ICP method: axis order is trusted, only signs vary.
    """
    candidates = []
    for signs in itertools.product((1.0, -1.0), repeat=2):
        flip = np.diag([signs[0], signs[1], signs[0] * signs[1]])
        name = "flip" + "".join("+" if s > 0 else "-" for s in np.diag(flip))
        candidates.append((name, fixed_axes.axes @ flip @ moving_axes.axes.T))
    return candidates


def candidate_rotations(moving_axes, fixed_axes, strategy="long_axis_roll", roll_steps=12):
    if strategy == "long_axis_roll":
        return long_axis_roll_rotations(moving_axes, fixed_axes, roll_steps)
    if strategy == "axis_permutations":
        return axis_permutation_rotations(moving_axes, fixed_axes)
    if strategy == "pca_sign_flips":
        return pca_sign_flip_rotations(moving_axes, fixed_axes)
    if strategy == "identity":
        return [("identity", np.eye(3))]
    raise ValueError(f"Unknown candidate strategy: {strategy}")
