"""Shared global (initial) rigid registration of organ segmentations.

The method is the same for every organ:

1. extract surface points from the moving and fixed masks,
2. build candidate rotations from the principal axes (PCA) of the two surfaces,
3. refine every candidate with trimmed point-to-plane ICP,
4. select among the refined poses with a symmetric surface distance, using an
   organ-specific orientation prior to break ties between near-symmetric poses.

Organ folders (kidney, prostate, ...) only provide parameters, priors and data layout.
All transforms are 4x4 homogeneous matrices in RAS world coordinates, mapping
moving points to fixed points: ``p_fixed = T @ p_moving``.
"""

from .registration import RegistrationParameters, RegistrationResult, register_masks, register_surfaces
from .surface import Surface, surface_from_mask

__all__ = [
    "RegistrationParameters",
    "RegistrationResult",
    "Surface",
    "register_masks",
    "register_surfaces",
    "surface_from_mask",
]

__version__ = "0.1.0"
