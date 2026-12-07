"""Resample a moving image onto a fixed image grid with a registration result."""

import numpy as np

from .transforms import RAS_TO_LPS, invert_transform


def resample_to_reference(moving_path, reference_path, moving_to_fixed_ras, output_path,
                          is_label=False, default_value=0.0):
    """Write the moving image resampled on the reference (fixed) grid.

    Images keep their own pixel type; labels use nearest neighbour interpolation.
    """
    import SimpleITK as sitk

    moving = sitk.ReadImage(str(moving_path))
    reference = sitk.ReadImage(str(reference_path))
    # ITK resampling maps output (fixed) points to input (moving) points, in LPS.
    fixed_to_moving_lps = RAS_TO_LPS @ invert_transform(np.asarray(moving_to_fixed_ras, dtype=float)) @ RAS_TO_LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(fixed_to_moving_lps[:3, :3].ravel().tolist())
    transform.SetTranslation(fixed_to_moving_lps[:3, 3].tolist())
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    resampled = sitk.Resample(moving, reference, transform, interpolator, float(default_value),
                              moving.GetPixelID())
    sitk.WriteImage(resampled, str(output_path), useCompression=True)
