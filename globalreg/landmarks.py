"""Landmark utilities for evaluation (landmarks are never used to fit the registration)."""

import numpy as np

from .transforms import apply_transform, make_transform


def rigid_fit(source_points, target_points):
    """Least-squares rigid transform source -> target (Kabsch / Arun et al. 1987)."""
    source_points = np.asarray(source_points, dtype=float)
    target_points = np.asarray(target_points, dtype=float)
    source_center, target_center = source_points.mean(axis=0), target_points.mean(axis=0)
    u, _s, vt = np.linalg.svd((source_points - source_center).T @ (target_points - target_center))
    reflection = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, reflection]) @ u.T
    return make_transform(rotation, target_center - rotation @ source_center)


def target_registration_errors(moving_to_fixed, moving_landmarks, fixed_landmarks):
    """Per-landmark distance (mm) after mapping moving landmarks into fixed space."""
    return np.linalg.norm(apply_transform(moving_to_fixed, moving_landmarks) - np.asarray(fixed_landmarks), axis=1)
