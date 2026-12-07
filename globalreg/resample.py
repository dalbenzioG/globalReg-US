"""Resample a moving image onto a fixed image grid with a registration result."""

import numpy as np

from .transforms import RAS_TO_LPS, invert_transform


def resample_to_reference(moving_path, reference_path, moving_to_fixed_ras, output_path,
                          is_label=False, default_value=0.0):
    """Write the moving image resampled on the reference (fixed) grid.

    reference_path may also be a SimpleITK image (e.g. from reference_grid). moving_to_fixed_ras may be
    None (identity: plain resampling onto another grid). Images keep their own pixel type; labels use
    nearest neighbour interpolation.
    """
    import SimpleITK as sitk

    moving = sitk.ReadImage(str(moving_path))
    reference = reference_path if isinstance(reference_path, sitk.Image) else sitk.ReadImage(str(reference_path))
    # ITK resampling maps output (fixed) points to input (moving) points, in LPS.
    moving_to_fixed_ras = np.eye(4) if moving_to_fixed_ras is None else np.asarray(moving_to_fixed_ras, dtype=float)
    fixed_to_moving_lps = RAS_TO_LPS @ invert_transform(moving_to_fixed_ras) @ RAS_TO_LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(fixed_to_moving_lps[:3, :3].ravel().tolist())
    transform.SetTranslation(fixed_to_moving_lps[:3, 3].tolist())
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    resampled = sitk.Resample(moving, reference, transform, interpolator, float(default_value),
                              moving.GetPixelID())
    sitk.WriteImage(resampled, str(output_path), useCompression=True)


def reference_grid(reference_path, spacing_mm, size):
    """Grid with the reference image's orientation and centre, but a new isotropic spacing and size."""
    import SimpleITK as sitk

    reference = sitk.ReadImage(str(reference_path))
    direction = np.reshape(reference.GetDirection(), (3, 3))
    old_size = np.asarray(reference.GetSize(), dtype=float)
    center = np.asarray(reference.GetOrigin()) + direction @ ((old_size - 1) / 2 * np.asarray(reference.GetSpacing()))
    size = np.broadcast_to(np.asarray(size, dtype=int), (3,))
    spacing = np.full(3, float(spacing_mm))
    grid = sitk.Image([int(n) for n in size], sitk.sitkUInt8)
    grid.SetSpacing(spacing.tolist())
    grid.SetDirection(reference.GetDirection())
    grid.SetOrigin((center - direction @ ((size - 1) / 2 * spacing)).tolist())
    return grid
