"""File input/output, kept separate from the registration logic.

Conventions:
- Internally everything is RAS (as in NIfTI affines and 3D Slicer's world space).
- Files written for 3D Slicer use LPS where Slicer expects it (.tfm, .mrk.json).
"""

import json
from pathlib import Path

import numpy as np

from .transforms import RAS_TO_LPS, invert_transform

MARKUPS_SCHEMA = ("https://raw.githubusercontent.com/slicer/slicer/main/Modules/Loadable/Markups/"
                  "Resources/Schema/markups-schema-v1.0.3.json#")


def read_mask(path, threshold=0.5):
    """Read a mask volume; returns (boolean array indexed ijk, 4x4 ijk-to-RAS matrix)."""
    import nibabel as nib

    image = nib.load(str(path))
    return np.asanyarray(image.dataobj) > threshold, image.affine


def read_landmarks_txt(path):
    """Read an (N, 3) whitespace-separated text file of RAS points."""
    return np.atleast_2d(np.loadtxt(path, dtype=float))


def write_landmarks_txt(path, points):
    """Write RAS points in the same plain text format they are read from."""
    np.savetxt(path, np.asarray(points, dtype=float), fmt="%.18e")


def write_markups_json(path, points_ras, labels=None, name="Landmarks"):
    """Write points as a 3D Slicer point list (.mrk.json, stored in LPS as Slicer does)."""
    points_lps = np.asarray(points_ras, dtype=float) * [-1.0, -1.0, 1.0]
    labels = labels or [f"P{i + 1}" for i in range(len(points_lps))]
    control_points = [
        {"id": str(i + 1), "label": label, "position": point.tolist(),
         "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
         "selected": True, "locked": False, "visibility": True, "positionStatus": "defined"}
        for i, (label, point) in enumerate(zip(labels, points_lps))]
    document = {"@schema": MARKUPS_SCHEMA, "markups": [{
        "type": "Fiducial", "name": name, "coordinateSystem": "LPS", "coordinateUnits": "mm",
        "controlPoints": control_points}]}
    Path(path).write_text(json.dumps(document, indent=2), encoding="utf-8")


def write_slicer_transform(path, moving_to_fixed_ras):
    """Write a linear transform that 3D Slicer applies as moving -> fixed.

    In Slicer, put the moving image (or its segmentation/landmarks) under this
    transform and it appears aligned with the fixed image. ITK transform files
    store the resampling direction ("from parent", fixed -> moving) in LPS, so
    the inverse is written, converted to LPS.
    """
    import SimpleITK as sitk

    fixed_to_moving_lps = RAS_TO_LPS @ invert_transform(np.asarray(moving_to_fixed_ras, dtype=float)) @ RAS_TO_LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(fixed_to_moving_lps[:3, :3].ravel().tolist())
    transform.SetTranslation(fixed_to_moving_lps[:3, 3].tolist())
    sitk.WriteTransform(transform, str(path))


def read_slicer_transform(path):
    """Inverse of write_slicer_transform: returns the moving -> fixed RAS matrix."""
    import SimpleITK as sitk

    transform = sitk.ReadTransform(str(path))
    if transform.GetDimension() != 3:
        raise ValueError(f"Expected a 3D transform in {path}")
    affine = sitk.AffineTransform(transform.Downcast() if hasattr(transform, "Downcast") else transform)
    fixed_to_moving_lps = np.eye(4)
    fixed_to_moving_lps[:3, :3] = np.reshape(affine.GetMatrix(), (3, 3))
    center = np.asarray(affine.GetCenter())
    fixed_to_moving_lps[:3, 3] = np.asarray(affine.GetTranslation()) + center - fixed_to_moving_lps[:3, :3] @ center
    return invert_transform(RAS_TO_LPS @ fixed_to_moving_lps @ RAS_TO_LPS)


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
