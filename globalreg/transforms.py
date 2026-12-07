"""Small helpers for 4x4 rigid (and affine) transforms (column-vector convention, RAS)."""

import numpy as np

# RAS <-> LPS conversion is its own inverse.
RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def make_transform(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def apply_transform(transform, points):
    """Apply a 4x4 transform to an (N, 3) array of points."""
    points = np.asarray(points, dtype=float)
    return points @ transform[:3, :3].T + transform[:3, 3]


def invert_rigid(transform):
    rotation = transform[:3, :3]
    return make_transform(rotation.T, -rotation.T @ transform[:3, 3])


def invert_transform(transform):
    """Inverse of any invertible 4x4 transform (rigid or affine, e.g. after final scaling)."""
    transform = np.asarray(transform, dtype=float)
    if is_rigid(transform, tolerance=1e-9):
        return invert_rigid(transform)
    return np.linalg.inv(transform)


def rotation_about_axis(axis, angle_rad):
    """Rotation matrix for a rotation of angle_rad around axis (Rodrigues formula)."""
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3)
    x, y, z = axis / norm
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle_rad) * k + (1.0 - np.cos(angle_rad)) * (k @ k)


def rotation_from_vector(rotation_vector):
    rotation_vector = np.asarray(rotation_vector, dtype=float)
    return rotation_about_axis(rotation_vector, np.linalg.norm(rotation_vector))


def rotation_angle_deg(rotation):
    """Magnitude of a rotation matrix, in degrees."""
    cos_angle = np.clip((np.trace(rotation[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def is_rigid(transform, tolerance=1e-6):
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        return False
    rotation = transform[:3, :3]
    return (
        np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=tolerance)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=tolerance)
        and abs(np.linalg.det(rotation) - 1.0) < tolerance
    )


def pose_difference(transform_a, transform_b, reference_point):
    """Rotation angle (deg) and displacement (mm) of reference_point between two poses."""
    relative = transform_a @ invert_rigid(transform_b)
    displacement = np.linalg.norm(
        apply_transform(transform_a, reference_point[None])[0] - apply_transform(transform_b, reference_point[None])[0]
    )
    return rotation_angle_deg(relative), float(displacement)
