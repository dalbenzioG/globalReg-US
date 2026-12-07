"""Shared global (initial) registration of organ segmentations.

The method is the same for every organ:

1. extract surface points from the moving and fixed masks,
2. build candidate rotations from the principal axes (PCA) of the two surfaces,
3. refine every candidate with trimmed point-to-plane ICP,
4. select among the refined poses with a symmetric surface distance, using an
   organ-specific orientation prior to break ties between near-symmetric poses,
5. optionally, a final scaling of the selected pose (isotropic or per axis, A-ICP).

Presets: "simple" (plain PCA + ICP) and "robust" (the steps above with roll candidates,
trimming, prior and final passes). See RegistrationParameters and PRESETS.

Organ folders (kidney, prostate, ...) only provide parameters, priors and data layout.
All transforms are 4x4 homogeneous matrices in RAS world coordinates, mapping
moving points to fixed points: ``p_fixed = T @ p_moving``.
"""

from .registration import PRESETS, RegistrationParameters, RegistrationResult, register_masks, register_surfaces
from .surface import Surface, surface_from_mask

__all__ = [
    "PRESETS",
    "RegistrationParameters",
    "RegistrationResult",
    "Surface",
    "register_masks",
    "register_surfaces",
    "surface_from_mask",
]

__version__ = "0.2.0"
