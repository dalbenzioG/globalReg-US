"""Synthetic tests for the shared registration core; no external data needed.

Run from the repository root:  python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from globalreg import RegistrationParameters, register_masks
from globalreg.icp import symmetric_point_to_point_icp, trimmed_point_to_plane_icp
from globalreg.io import read_slicer_transform, write_markups_json, write_slicer_transform
from globalreg.landmarks import rigid_fit, target_registration_errors
from globalreg.priors import AxisDirectionPrior, LearnedDirectionPrior, MinimumRotationPrior, prior_from_dict
from globalreg.surface import surface_from_mask
from globalreg.transforms import (apply_transform, invert_rigid, is_rigid, make_transform, rotation_about_axis,
                                  rotation_angle_deg)

SPACING_MM = 1.5


def organ_mask(with_bump=True, size=64):
    """Elongated ellipsoid (semi-axes 27, 15, 10.5 mm); the bump on one end breaks its symmetry."""
    i, j, k = (np.indices((size,) * 3) - size / 2) * SPACING_MM
    mask = (i / 27) ** 2 + (j / 15) ** 2 + (k / 10.5) ** 2 <= 1
    if with_bump:
        mask |= (i - 18) ** 2 + (j - 9) ** 2 + k ** 2 <= 8 ** 2
    return mask


def grid(translation=(-48.0, -48.0, -48.0)):
    """Voxel-to-RAS matrix of the 64^3 test grid, centred on the world origin."""
    ijk_to_ras = np.diag([SPACING_MM, SPACING_MM, SPACING_MM, 1.0])
    ijk_to_ras[:3, 3] = translation
    return ijk_to_ras


def moved_mask(mask, moving_to_fixed):
    """Resample mask so that it appears moved by the inverse of moving_to_fixed (nearest neighbour)."""
    from scipy.ndimage import affine_transform

    # Same grid for both: voxel_fixed -> world -> world_moving -> voxel_moving.
    voxel_to_world = grid()
    fixed_voxel_to_moving_voxel = np.linalg.inv(voxel_to_world) @ invert_rigid(moving_to_fixed) @ voxel_to_world
    # We want a moving image whose content, mapped by moving_to_fixed, lands on the fixed content:
    # moving(x) = fixed(T x)  ->  sample fixed at T x.
    moving_voxel_to_fixed_voxel = np.linalg.inv(fixed_voxel_to_moving_voxel)
    return affine_transform(mask.astype(np.float32), moving_voxel_to_fixed_voxel[:3, :3],
                            moving_voxel_to_fixed_voxel[:3, 3], order=1) > 0.5


class TransformTests(unittest.TestCase):
    def test_inverse_and_angle(self):
        rotation = rotation_about_axis([1, 2, 3], np.radians(40))
        transform = make_transform(rotation, [5, -2, 7])
        self.assertTrue(is_rigid(transform))
        np.testing.assert_allclose(invert_rigid(transform) @ transform, np.eye(4), atol=1e-12)
        self.assertAlmostEqual(rotation_angle_deg(transform), 40.0, places=6)

    def test_landmark_rigid_fit_is_exact(self):
        points = np.random.default_rng(1).normal(size=(7, 3)) * 30
        transform = make_transform(rotation_about_axis([0, 1, 1], 2.0), [10, 20, -5])
        fitted = rigid_fit(points, apply_transform(transform, points))
        np.testing.assert_allclose(fitted, transform, atol=1e-9)
        self.assertLess(target_registration_errors(fitted, points, apply_transform(transform, points)).max(), 1e-9)


class SurfaceAndIcpTests(unittest.TestCase):
    def test_normals_point_outward(self):
        surface = surface_from_mask(organ_mask(with_bump=False), grid(), max_points=2000)
        outward = np.sum((surface.points - surface.points.mean(axis=0)) * surface.normals, axis=1)
        self.assertGreater(np.mean(outward > 0), 0.99)

    def test_icp_recovers_small_offset(self):
        surface = surface_from_mask(organ_mask(), grid(), max_points=3000)
        truth = make_transform(rotation_about_axis([0.3, 1, 0.2], np.radians(8)), [3.0, -2.0, 1.5])
        moving_points = apply_transform(invert_rigid(truth), surface.points)
        result = trimmed_point_to_plane_icp(moving_points, surface.points, surface.normals, np.eye(4),
                                            inlier_fraction=1.0)
        errors = target_registration_errors(result.transform, moving_points, surface.points)
        self.assertLess(errors.mean(), 0.1)

    def test_symmetric_icp_recovers_small_offset(self):
        surface = surface_from_mask(organ_mask(), grid(), max_points=3000)
        truth = make_transform(rotation_about_axis([0.3, 1, 0.2], np.radians(5)), [2.0, -1.0, 1.0])
        moving_points = apply_transform(invert_rigid(truth), surface.points)
        result = symmetric_point_to_point_icp(moving_points, surface.points, np.eye(4), max_iterations=100)
        self.assertTrue(is_rigid(result.transform))
        # Point-to-point ICP converges slowly on smooth surfaces; it is only used as a final polish.
        before = target_registration_errors(np.eye(4), moving_points, surface.points).mean()
        after = target_registration_errors(result.transform, moving_points, surface.points).mean()
        self.assertLess(after, 0.5 * before)


class RegistrationTests(unittest.TestCase):
    parameters = RegistrationParameters(surface_points=2000, icp_points=1000)

    def register(self, mask, truth, prior=None):
        moving = moved_mask(mask, truth)
        return register_masks(moving, grid(), mask, grid(), self.parameters, prior)

    def test_large_rotation_of_asymmetric_shape(self):
        truth = make_transform(rotation_about_axis([1, 1, 0], np.radians(150)), [4.0, -3.0, 2.0])
        result = self.register(organ_mask(with_bump=True), truth)
        self.assertLess(rotation_angle_deg(result.transform @ invert_rigid(truth)), 5.0)
        self.assertTrue(is_rigid(result.transform))

    def test_prior_resolves_symmetric_shape(self):
        # A plain ellipsoid is symmetric under 180 degree flips: shape alone cannot choose.
        truth = make_transform(rotation_about_axis([0, 0, 1], np.radians(120)), [2.0, 1.0, -1.0])
        fixed_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)  # not a symmetry axis of the shape
        prior = AxisDirectionPrior(fixed_axis, truth[:3, :3].T @ fixed_axis)
        result = self.register(organ_mask(with_bump=False), truth, prior)
        self.assertGreater(result.tied_poses, 1, "a symmetric shape should be reported as ambiguous")
        self.assertLess(rotation_angle_deg(result.transform @ invert_rigid(truth)), 5.0)

    def test_learned_prior_reselects_without_registering_again(self):
        truth = make_transform(rotation_about_axis([0, 0, 1], np.radians(120)), [2.0, 1.0, -1.0])
        fixed_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        expected = truth[:3, :3].T @ fixed_axis
        unrelated = np.cross(expected, [0.0, 0.0, 1.0])
        # Two clusters of example directions (two probe positions); the true one is among them.
        prior = LearnedDirectionPrior(fixed_axis, [expected, expected + 0.1, unrelated, unrelated - 0.1])
        result = self.register(organ_mask(with_bump=False), truth).with_prior(prior, self.parameters.tie_tolerance)
        self.assertLess(rotation_angle_deg(result.transform @ invert_rigid(truth)), 5.0)
        self.assertIsInstance(prior_from_dict(prior.to_dict()), LearnedDirectionPrior)

    def test_minimum_rotation_prior(self):
        prior = MinimumRotationPrior()
        self.assertAlmostEqual(prior.score(np.eye(4)), 1.0)
        self.assertAlmostEqual(prior.score(make_transform(rotation_about_axis([0, 0, 1], np.pi), [0, 0, 0])), -1.0)


class SlicerFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_transform_file_round_trip_and_convention(self):
        try:
            import SimpleITK as sitk
        except ImportError:
            self.skipTest("SimpleITK not installed")
        moving_to_fixed = make_transform(rotation_about_axis([1, 2, 0], 0.7), [10.0, -20.0, 5.0])
        path = self.root / "t.tfm"
        write_slicer_transform(path, moving_to_fixed)
        np.testing.assert_allclose(read_slicer_transform(path), moving_to_fixed, atol=1e-9)
        # The file holds the resampling transform (fixed -> moving) in LPS, as Slicer expects.
        point_ras = np.array([12.0, -7.0, 30.0])
        fixed_point_ras = apply_transform(moving_to_fixed, point_ras[None])[0]
        stored = sitk.ReadTransform(str(path))
        to_lps = np.array([-1.0, -1.0, 1.0])
        np.testing.assert_allclose(np.array(stored.TransformPoint((fixed_point_ras * to_lps).tolist())) * to_lps,
                                   point_ras, atol=1e-9)

    def test_markups_are_lps(self):
        path = self.root / "p.mrk.json"
        write_markups_json(path, [[1.0, 2.0, 3.0]])
        point = json.loads(path.read_text())["markups"][0]["controlPoints"][0]
        self.assertEqual(point["position"], [-1.0, -2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
