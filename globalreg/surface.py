"""Surface point extraction from binary masks."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Surface:
    """Surface sample of an organ: points and outward unit normals, (N, 3) each, in RAS mm."""

    points: np.ndarray
    normals: np.ndarray

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        self.normals = np.asarray(self.normals, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or self.points.shape != self.normals.shape:
            raise ValueError("Surface points and normals must both be (N, 3) arrays")
        if len(self.points) < 10:
            raise ValueError(f"Surface has too few points ({len(self.points)})")

    def __len__(self):
        return len(self.points)

    def subsampled(self, max_points, seed=0):
        """Random subset of at most max_points points (deterministic for a given seed)."""
        if len(self) <= max_points:
            return self
        selection = np.sort(np.random.default_rng(seed).choice(len(self), max_points, replace=False))
        return Surface(self.points[selection], self.normals[selection])


def surface_from_mask(mask, ijk_to_ras, max_points=4000, seed=0, smoothing_mm=0.0):
    """Extract the surface of a binary mask as points with outward normals.

    :param mask: 3D array, nonzero inside the organ (indexed i, j, k).
    :param ijk_to_ras: 4x4 voxel index to RAS world matrix (e.g. a NIfTI affine).
    :param max_points: number of surface points kept (random, uniform over vertices).
    :param smoothing_mm: Gaussian smoothing (standard deviation, mm) of the mask before
      surface extraction; removes voxel staircase artifacts that bias point-to-plane ICP.
    """
    from skimage.measure import marching_cubes

    mask = np.asarray(mask) > 0
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {mask.shape}")
    inside = np.argwhere(mask)
    if len(inside) == 0:
        raise ValueError("Mask is empty")

    # Crop to the bounding box (with a margin so the surface is closed) for speed.
    margin = 2 + int(np.ceil(3 * smoothing_mm / np.min(np.linalg.norm(np.asarray(ijk_to_ras)[:3, :3], axis=0))))
    low = np.maximum(inside.min(axis=0) - margin, 0)
    high = np.minimum(inside.max(axis=0) + margin + 1, mask.shape)
    cropped = np.zeros(high - low + 2, dtype=np.float32)
    cropped[1:-1, 1:-1, 1:-1] = mask[low[0]:high[0], low[1]:high[1], low[2]:high[2]]
    if smoothing_mm > 0:
        from scipy.ndimage import gaussian_filter

        voxel_size = np.linalg.norm(np.asarray(ijk_to_ras, dtype=float)[:3, :3], axis=0)
        cropped = gaussian_filter(cropped, sigma=smoothing_mm / voxel_size)
    vertices, _faces, normals, _values = marching_cubes(cropped, level=0.5)
    vertices += low - 1

    ijk_to_ras = np.asarray(ijk_to_ras, dtype=float)
    points = vertices @ ijk_to_ras[:3, :3].T + ijk_to_ras[:3, 3]
    # Normals are covectors: they transform with the inverse transpose of the linear part.
    normals = normals @ np.linalg.inv(ijk_to_ras[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # Orient normals outward (away from the centroid on average).
    if np.mean(np.sum((points - points.mean(axis=0)) * normals, axis=1)) < 0:
        normals = -normals

    return Surface(points, normals).subsampled(max_points, seed)
