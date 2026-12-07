"""Trimmed point-to-plane ICP for local rigid refinement.

Point-to-plane error (Chen and Medioni, 1992) lets surfaces slide along each
other and converges in far fewer iterations than point-to-point ICP
(Rusinkiewicz and Levoy, 2001). Each iteration keeps only the closest
inlier_fraction of correspondences (trimmed ICP, Chetverikov et al., 2002),
which handles partial overlap and segmentation differences.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .transforms import apply_transform, make_transform, rotation_from_vector


@dataclass
class IcpResult:
    transform: np.ndarray
    iterations: int
    trimmed_rms_mm: float
    converged: bool


def trimmed_point_to_plane_icp(moving_points, fixed_points, fixed_normals, initial_transform,
                               fixed_tree=None, field_of_view=None, max_iterations=50,
                               inlier_fraction=0.9, tolerance=1e-4):
    """Refine initial_transform (moving -> fixed) so moving_points lie on the fixed surface.

    :param tolerance: stop when the update (rotation in rad + translation in mm) is below it.
    """
    fixed_tree = fixed_tree if fixed_tree is not None else cKDTree(fixed_points)
    transform = np.array(initial_transform, dtype=float)
    rms = np.inf
    for iteration in range(1, max_iterations + 1):
        moved = apply_transform(transform, moving_points)
        if field_of_view is not None:
            moved = moved[field_of_view.contains(moved)]
            if len(moved) < 6:
                break
        distances, nearest = fixed_tree.query(moved)
        keep = distances <= np.quantile(distances, inlier_fraction)
        source, target, normals = moved[keep], fixed_points[nearest[keep]], fixed_normals[nearest[keep]]

        # Linearized point-to-plane least squares for a small rotation w and translation t:
        # minimize sum(((R(w) s + t - p) . n)^2)  ~  sum(((s x n) . w + n . t - (p - s) . n)^2)
        system = np.hstack([np.cross(source, normals), normals])
        residual = np.sum((target - source) * normals, axis=1)
        rms = float(np.sqrt(np.mean(residual ** 2)))
        update, *_ = np.linalg.lstsq(system, residual, rcond=None)
        transform = make_transform(rotation_from_vector(update[:3]), update[3:]) @ transform
        if np.linalg.norm(update) < tolerance:
            return IcpResult(transform, iteration, rms, True)
    return IcpResult(transform, max_iterations, rms, False)


def symmetric_point_to_point_icp(moving_points, fixed_points, initial_transform, max_iterations=60,
                                 tolerance=1e-4):
    """Rigid ICP with closest points in both directions (moving->fixed and fixed->moving), all points kept.

    Matching in both directions stops the moving surface from settling on only part of the fixed
    one, which reduces the roll of near-symmetric organs about their long axis. Closed-form
    update (Kabsch / Umeyama without scale) at each iteration.
    """
    fixed_tree = cKDTree(fixed_points)
    transform = np.array(initial_transform, dtype=float)
    for iteration in range(1, max_iterations + 1):
        moved = apply_transform(transform, moving_points)
        _, to_fixed = fixed_tree.query(moved)
        _, to_moving = cKDTree(moved).query(fixed_points)
        source = np.vstack([moving_points, moving_points[to_moving]])
        target = np.vstack([fixed_points[to_fixed], fixed_points])
        updated = _kabsch(source, target)
        change = np.linalg.norm(updated[:3, :3] - transform[:3, :3]) + np.linalg.norm(updated[:3, 3] - transform[:3, 3])
        transform = updated
        if change < tolerance:
            return IcpResult(transform, iteration, float("nan"), True)
    return IcpResult(transform, max_iterations, float("nan"), False)


def _kabsch(source, target):
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((target - target_center).T @ (source - source_center))
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ correction @ vt
    return make_transform(rotation, target_center - rotation @ source_center)
