"""Export registered pairs as a dataset for MONAI deformable registration.

Layout (as read by e.g. github.com/dalbenzioG/multiReg-MONAI and the ProMA-Net code):

    out_dir/
      train/ moving_images/ fixed_images/ moving_labels/ fixed_labels/    {case}.nii.gz
      val/   ...
      test/  ...

Everything is on the fixed image grid: the moving image and labels are resampled with the global
transform, so the deformable network starts from the global alignment. Files are named {case}.nii.gz
in every folder, so pairing by sorted file name matches the cases.

Labels are 4D, channels last (X, Y, Z, C), uint8 0/1:
  channel 0      organ mask
  channels 1..N  one small sphere per landmark, in landmark-file order (channel k = landmark k)
Landmark spheres let the training code compute TRE from label centroids; the exact RAS points are
also written as text in out_dir/landmarks/.
"""

import json
from pathlib import Path

import numpy as np

from .transforms import apply_transform

SUBFOLDERS = ("moving_images", "fixed_images", "moving_labels", "fixed_labels")


def landmark_spheres(points_ras, reference_affine, shape, radius_mm=2.0):
    """(X, Y, Z, N) uint8 array with one sphere of radius_mm per point (RAS) on the reference grid."""
    points_ras = np.atleast_2d(np.asarray(points_ras, dtype=float))
    spheres = np.zeros(tuple(shape) + (len(points_ras),), dtype=np.uint8)
    ras_to_ijk = np.linalg.inv(reference_affine)
    spacing = np.linalg.norm(reference_affine[:3, :3], axis=0)
    half = np.ceil(radius_mm / spacing).astype(int) + 1
    for n, point in enumerate(points_ras):
        center = apply_transform(ras_to_ijk, point[None])[0]
        low = np.maximum(np.floor(center).astype(int) - half, 0)
        high = np.minimum(np.floor(center).astype(int) + half + 1, shape)
        if np.any(high <= low):
            continue  # landmark outside the grid: channel stays empty (centroid undefined, TRE skipped)
        ii, jj, kk = np.meshgrid(*[np.arange(a, b) for a, b in zip(low, high)], indexing="ij")
        voxels = np.stack([ii, jj, kk, np.ones_like(ii)], axis=-1).reshape(-1, 4).astype(float)
        world = voxels @ reference_affine.T
        inside = np.linalg.norm(world[:, :3] - point, axis=1) <= radius_mm
        if not inside.any():  # radius below the voxel size: mark the nearest voxel
            inside[np.argmin(np.linalg.norm(world[:, :3] - point, axis=1))] = True
        index = voxels[inside, :3].astype(int)
        spheres[index[:, 0], index[:, 1], index[:, 2], n] = 1
    return spheres


def stacked_labels(mask_path, points_ras=None, radius_mm=2.0, landmark_channels=None):
    """Organ mask (channel 0) plus landmark spheres (channels 1..N), on the mask's own grid.

    landmark_channels: number of landmark channels to write when points_ras is None (left empty, so
    every case has the same channel count and training code skips them for TRE).
    """
    import nibabel as nib

    mask_image = nib.load(str(mask_path))
    mask = (np.asanyarray(mask_image.dataobj) > 0.5).astype(np.uint8)
    channels = [mask[..., None]]
    if points_ras is not None and len(points_ras):
        channels.append(landmark_spheres(points_ras, mask_image.affine, mask.shape, radius_mm))
    elif landmark_channels:
        channels.append(np.zeros(mask.shape + (int(landmark_channels),), dtype=np.uint8))
    return nib.Nifti1Image(np.concatenate(channels, axis=-1), mask_image.affine), mask_image.affine


def export_pair(out_dir, split, case_id, moving_image_in_fixed, fixed_image, moving_mask_in_fixed, fixed_mask,
                moving_points_in_fixed=None, fixed_points=None, radius_mm=2.0, landmark_channels=None):
    """Write one case. All moving inputs must already be on the fixed grid (resampled with the transform)."""
    import nibabel as nib
    import shutil

    out_dir = Path(out_dir)
    folders = {name: out_dir / split / name for name in SUBFOLDERS}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    name = f"{case_id}.nii.gz"
    shutil.copyfile(moving_image_in_fixed, folders["moving_images"] / name)
    shutil.copyfile(fixed_image, folders["fixed_images"] / name)
    for key, mask, points in (("moving_labels", moving_mask_in_fixed, moving_points_in_fixed),
                              ("fixed_labels", fixed_mask, fixed_points)):
        image, _ = stacked_labels(mask, points, radius_mm, landmark_channels)
        image.set_data_dtype(np.uint8)
        nib.save(image, str(folders[key] / name))
    if moving_points_in_fixed is not None and fixed_points is not None:
        landmarks = out_dir / "landmarks"
        landmarks.mkdir(exist_ok=True)
        np.savetxt(landmarks / f"{case_id}_moving_in_fixed.txt", np.asarray(moving_points_in_fixed), fmt="%.6f")
        np.savetxt(landmarks / f"{case_id}_fixed.txt", np.asarray(fixed_points), fmt="%.6f")


def write_dataset_card(out_dir, info):
    """dataset.json next to the splits: what the folders hold and how they were made."""
    Path(out_dir, "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
