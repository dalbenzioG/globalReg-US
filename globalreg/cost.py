"""Surface distance cost used to compare candidate poses."""

import numpy as np
from scipy.spatial import cKDTree

from .transforms import apply_transform, invert_rigid


class FieldOfView:
    """Region of the fixed image where the organ is visible (e.g. the ultrasound fan).

    Moving surface points mapped outside it are not penalized, so a fixed organ
    that is cut by the field of view is not pulled towards the cut.
    """

    def __init__(self, mask, ijk_to_ras):
        self.mask = np.asarray(mask) > 0
        self.ras_to_ijk = np.linalg.inv(np.asarray(ijk_to_ras, dtype=float))

    def contains(self, points):
        ijk = np.rint(apply_transform(self.ras_to_ijk, points)).astype(int)
        inside_grid = np.all((ijk >= 0) & (ijk < self.mask.shape), axis=1)
        result = np.zeros(len(points), dtype=bool)
        valid = ijk[inside_grid]
        result[inside_grid] = self.mask[valid[:, 0], valid[:, 1], valid[:, 2]]
        return result


def trimmed_mean(values, inlier_fraction):
    if len(values) == 0:
        return np.inf
    count = max(1, int(round(inlier_fraction * len(values))))
    return float(np.mean(np.partition(values, count - 1)[:count]))


class SymmetricSurfaceDistance:
    """Symmetric trimmed mean closest-point distance between two surfaces, in mm.

    Both KD-trees are built once: moving points are mapped into fixed space for
    the moving-to-fixed term, and fixed points are mapped back with the inverse
    transform for the fixed-to-moving term. Evaluating a pose costs two queries.
    Trimming (keeping the closest inlier_fraction of points) makes the cost robust
    to segmentation differences between modalities.
    """

    def __init__(self, moving_points, fixed_points, inlier_fraction=0.9, field_of_view=None):
        self.moving_points = np.asarray(moving_points, dtype=float)
        self.fixed_points = np.asarray(fixed_points, dtype=float)
        self.inlier_fraction = inlier_fraction
        self.field_of_view = field_of_view
        self.moving_tree = cKDTree(self.moving_points)
        self.fixed_tree = cKDTree(self.fixed_points)

    def __call__(self, transform, stride=1):
        moved = apply_transform(transform, self.moving_points[::stride])
        if self.field_of_view is not None:
            moved = moved[self.field_of_view.contains(moved)]
        moving_to_fixed, _ = self.fixed_tree.query(moved)
        fixed_in_moving = apply_transform(invert_rigid(transform), self.fixed_points[::stride])
        fixed_to_moving, _ = self.moving_tree.query(fixed_in_moving)
        return 0.5 * (trimmed_mean(moving_to_fixed, self.inlier_fraction)
                      + trimmed_mean(fixed_to_moving, self.inlier_fraction))
