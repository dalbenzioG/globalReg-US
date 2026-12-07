"""Global registration: PCA candidates -> trimmed ICP refinement -> prior-aware selection
-> optional final scaling (isotropic or per-axis, A-ICP).

Two presets (see PRESETS): "simple" is the plain PCA + ICP method (4 PCA sign flips, lowest
surface distance wins, no prior); "robust" adds long-axis roll candidates, trimmed costs, a prior
for near-symmetric organs and final untrimmed and symmetric passes. Both can end with
final_scaling."""

import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .cost import SymmetricSurfaceDistance
from .icp import SCALING_MODES, scaled_symmetric_icp, symmetric_point_to_point_icp, trimmed_point_to_plane_icp
from .pca import candidate_rotations, principal_axes
from .surface import surface_from_mask
from .transforms import invert_rigid, make_transform, pose_difference, rotation_angle_deg

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegistrationParameters:
    """All tunable settings in one place. Organ folders keep their values in a JSON file."""

    surface_points: int = 4000
    """Surface points sampled per mask."""
    surface_smoothing_mm: float = 0.0
    """Gaussian smoothing of the masks before surface extraction (0 = none)."""
    candidate_strategy: str = "long_axis_roll"
    """'long_axis_roll' (elongated organs), 'axis_permutations' (compact organs), 'pca_sign_flips'
    (the 4 proper sign flips of the PCA frame, as in the simple PCA + ICP method) or 'identity'."""
    roll_steps: int = 12
    """Roll samples around the long axis per long-axis direction (long_axis_roll only)."""
    refine_top_k: int = 0
    """Refine only the k best candidates by initial cost; 0 refines all of them."""
    icp_points: int = 2000
    """Moving points used by ICP (subset of surface_points)."""
    icp_max_iterations: int = 50
    icp_inlier_fraction: float = 0.9
    icp_tolerance: float = 1e-4
    cost_inlier_fraction: float = 0.9
    final_inlier_fraction: float = 0.0
    """If > 0, each distinct pose gets a last ICP pass keeping this fraction of points (1.0 = all).
    Trimming makes the pose choice robust to partial overlap, but lets a near-symmetric organ
    rotate a few degrees; the final pass removes that bias. Pose choice still uses the trimmed cost."""
    final_symmetric_iterations: int = 0
    """If > 0, after the final pass, symmetric point-to-point ICP (closest points both ways, all
    points) for at most this many iterations. Reduces the roll of near-symmetric organs."""
    tie_tolerance: float = 0.05
    """Poses whose cost is within this fraction of the best are considered tied; the prior decides."""
    same_pose_degrees: float = 5.0
    same_pose_mm: float = 3.0
    """Refined poses closer than this are merged (several candidates often converge to one pose)."""
    prior_min_angle_degrees: float = 0.0
    """The prior only chooses between tied poses that differ by more than this rotation (e.g. a flip);
    among closer tied poses the lowest cost wins. 0 lets the prior choose among all tied poses."""
    final_scaling: str = "none"
    """Last step on the selected pose: 'none' (rigid output), 'isotropic' (one scale), 'long_axis'
    (scale along the longest axis) or 'anisotropic' (one scale per principal axis, A-ICP, Chen et al.
    2015). The output is then a 9-parameter affine; the rigid pose is kept in result.rigid_transform.
    Compensates for organs that are segmented larger/longer in one modality than in the other."""
    scaling_iterations: int = 60
    scale_min: float = 0.8
    scale_max: float = 1.25
    """Bounds on each scale factor."""
    seed: int = 0

    def __post_init__(self):
        if self.final_scaling not in SCALING_MODES:
            raise ValueError(f"final_scaling must be one of {SCALING_MODES}")
        if not 0.0 < self.scale_min <= 1.0 <= self.scale_max:
            raise ValueError("Need 0 < scale_min <= 1 <= scale_max")
        if self.candidate_strategy not in ("long_axis_roll", "axis_permutations", "pca_sign_flips", "identity"):
            raise ValueError(f"Unknown candidate_strategy: {self.candidate_strategy}")
        if not 0.0 <= self.final_inlier_fraction <= 1.0:
            raise ValueError("final_inlier_fraction must be in [0, 1]")
        for name in ("icp_inlier_fraction", "cost_inlier_fraction"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.tie_tolerance < 0:
            raise ValueError("tie_tolerance must be >= 0")

    @classmethod
    def from_dict(cls, values):
        """Build from a dict; an optional "preset" key ("simple" or "robust") gives the starting values,
        the other keys override them."""
        values = dict(values)
        preset = values.pop("preset", None)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown registration parameters: {sorted(unknown)}")
        return cls(**{**(PRESETS[preset] if preset else {}), **values})

    @classmethod
    def from_preset(cls, name, **overrides):
        if name not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}")
        return cls.from_dict({"preset": name, **overrides})

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return dataclasses.asdict(self)


PRESETS = {
    # Plain PCA + ICP: align the principal axes, try the 4 sign flips, refine each with ICP on all
    # points and keep the lowest surface distance. No prior. Fast and simple; can flip near-symmetric organs.
    "simple": dict(candidate_strategy="pca_sign_flips", surface_smoothing_mm=0.0, icp_inlier_fraction=1.0,
                   cost_inlier_fraction=1.0, final_inlier_fraction=0.0, final_symmetric_iterations=0,
                   tie_tolerance=0.0),
    # Robust method for near-symmetric organs (used for the kidney): 24 long-axis roll candidates,
    # trimmed ICP and cost, prior among tied poses, then final untrimmed and symmetric passes.
    "robust": dict(candidate_strategy="long_axis_roll", roll_steps=12, surface_smoothing_mm=1.0,
                   icp_inlier_fraction=0.9, cost_inlier_fraction=0.9, final_inlier_fraction=1.0,
                   final_symmetric_iterations=60, tie_tolerance=0.05),
}


@dataclass
class PoseCandidate:
    name: str
    initial_transform: np.ndarray
    initial_cost_mm: float
    transform: np.ndarray = None
    cost_mm: float = np.inf
    prior_score: float = None
    icp_iterations: int = 0
    final_transform: np.ndarray = None
    """Transform after the final untrimmed pass (None if disabled). Cost and prior use `transform`."""

    @property
    def output_transform(self):
        return self.transform if self.final_transform is None else self.final_transform

    def to_dict(self):
        return {"name": self.name, "initial_cost_mm": self.initial_cost_mm, "cost_mm": self.cost_mm,
                "prior_score": self.prior_score, "icp_iterations": self.icp_iterations,
                "transform": None if self.transform is None else self.transform.tolist(),
                "final_transform": None if self.final_transform is None else self.final_transform.tolist()}


@dataclass
class RegistrationResult:
    transform: np.ndarray
    """Moving -> fixed, 4x4, RAS. Rigid, or affine if final_scaling is on."""
    selected: PoseCandidate
    candidates: list
    distinct_poses: list
    """Refined poses after merging duplicates, sorted by cost."""
    tied_poses: int
    """Number of distinct poses within tie_tolerance of the best cost (1 = unambiguous)."""
    cost_margin: float
    """Relative cost gap between the best and the second-best distinct pose."""
    seconds: float
    diagnostics: dict = field(default_factory=dict)
    scaling: dict = None
    """Final scaling of the selected pose ({mode, scales, axes, iterations}), None if off."""
    _surfaces: tuple = field(default=None, repr=False)
    _parameters: RegistrationParameters = field(default=None, repr=False)

    @property
    def rigid_transform(self):
        """Selected rigid pose (moving -> fixed), before any final scaling."""
        return self.selected.output_transform

    @property
    def ambiguous(self):
        return self.tied_poses > 1

    def with_prior(self, prior, tie_tolerance, prior_min_angle_degrees=0.0):
        """Re-select among the refined poses with another prior, without registering again.

        Used when the prior is only known after a first pass, e.g. one learned from the
        unambiguous cases of the same dataset.
        """
        poses = [dataclasses.replace(p) for p in self.distinct_poses]
        selected, tied = _select(poses, prior, tie_tolerance, prior_min_angle_degrees)
        diagnostics = dict(self.diagnostics, prior=prior.to_dict() if hasattr(prior, "to_dict") else None)
        transform, scaling = selected.output_transform, None
        if self._parameters is not None and self._surfaces is not None:
            transform, scaling = _final_scaling(selected.output_transform, *self._surfaces, self._parameters)
        return dataclasses.replace(self, transform=transform, selected=selected, distinct_poses=poses,
                                   tied_poses=tied, diagnostics=diagnostics, scaling=scaling)

    def to_dict(self):
        return {
            "transform_moving_to_fixed_ras": self.transform.tolist(),
            "rigid_transform_moving_to_fixed_ras": self.rigid_transform.tolist(),
            "final_scaling": self.scaling,
            "selected_candidate": self.selected.name,
            "cost_mm": self.selected.cost_mm,
            "prior_score": self.selected.prior_score,
            "tied_poses": self.tied_poses,
            "ambiguous": self.ambiguous,
            "cost_margin": self.cost_margin,
            "seconds": self.seconds,
            "distinct_poses": [p.to_dict() for p in self.distinct_poses],
            "diagnostics": self.diagnostics,
        }


def register_masks(moving_mask, moving_ijk_to_ras, fixed_mask, fixed_ijk_to_ras,
                   parameters=None, prior=None, field_of_view=None):
    """Register two binary masks (arrays + voxel-to-RAS matrices). See register_surfaces."""
    parameters = parameters or RegistrationParameters()
    moving = surface_from_mask(moving_mask, moving_ijk_to_ras, parameters.surface_points, parameters.seed,
                               parameters.surface_smoothing_mm)
    fixed = surface_from_mask(fixed_mask, fixed_ijk_to_ras, parameters.surface_points, parameters.seed,
                              parameters.surface_smoothing_mm)
    return register_surfaces(moving, fixed, parameters, prior, field_of_view)


def register_surfaces(moving, fixed, parameters=None, prior=None, field_of_view=None):
    """Find the rigid transform that maps the moving surface onto the fixed surface.

    :param moving, fixed: globalreg.Surface
    :param prior: optional object with score(transform) -> [-1, 1], used to break ties.
    :param field_of_view: optional globalreg.cost.FieldOfView of the fixed image.
    """
    parameters = parameters or RegistrationParameters()
    start_time = time.perf_counter()

    moving_axes = principal_axes(moving.points)
    fixed_axes = principal_axes(fixed.points)
    cost = SymmetricSurfaceDistance(moving.points, fixed.points, parameters.cost_inlier_fraction, field_of_view)

    # 1. Candidate initial poses: PCA rotations about the centroids.
    candidates = []
    for name, rotation in candidate_rotations(moving_axes, fixed_axes, parameters.candidate_strategy,
                                              parameters.roll_steps):
        initial = make_transform(rotation, fixed_axes.center - rotation @ moving_axes.center)
        candidates.append(PoseCandidate(name, initial, cost(initial, stride=4)))
    candidates.sort(key=lambda c: c.initial_cost_mm)
    to_refine = candidates[:parameters.refine_top_k] if parameters.refine_top_k > 0 else candidates

    # 2. Local refinement of each candidate.
    icp_stride = max(1, len(moving) // max(parameters.icp_points, 1))
    fixed_tree = cKDTree(fixed.points)
    for candidate in to_refine:
        icp = trimmed_point_to_plane_icp(
            moving.points[::icp_stride], fixed.points, fixed.normals, candidate.initial_transform,
            fixed_tree=fixed_tree, field_of_view=field_of_view, max_iterations=parameters.icp_max_iterations,
            inlier_fraction=parameters.icp_inlier_fraction, tolerance=parameters.icp_tolerance)
        candidate.transform = icp.transform
        candidate.icp_iterations = icp.iterations
        candidate.cost_mm = cost(icp.transform)

    # 3. Merge candidates that converged to the same pose, keep the lowest cost of each.
    distinct = []
    for candidate in sorted(to_refine, key=lambda c: c.cost_mm):
        if not any(_same_pose(candidate, kept, moving_axes.center, parameters) for kept in distinct):
            distinct.append(candidate)

    # 4. Optional final pass on each distinct pose with (almost) all points.
    if parameters.final_inlier_fraction > 0:
        for pose in distinct:
            pose.final_transform = trimmed_point_to_plane_icp(
                moving.points[::icp_stride], fixed.points, fixed.normals, pose.transform, fixed_tree=fixed_tree,
                field_of_view=field_of_view, max_iterations=parameters.icp_max_iterations,
                inlier_fraction=parameters.final_inlier_fraction, tolerance=parameters.icp_tolerance).transform
    if parameters.final_symmetric_iterations > 0:
        for pose in distinct:
            pose.final_transform = symmetric_point_to_point_icp(
                moving.points, fixed.points, pose.output_transform,
                max_iterations=parameters.final_symmetric_iterations, tolerance=parameters.icp_tolerance).transform

    # 5. Select: among poses tied on cost, the prior decides.
    selected, tied = _select(distinct, prior, parameters.tie_tolerance, parameters.prior_min_angle_degrees)
    best_cost = distinct[0].cost_mm
    margin = (distinct[1].cost_mm - best_cost) / best_cost if len(distinct) > 1 else np.inf

    # 6. Optional final scaling of the selected pose (the prior and the pose choice stay rigid).
    transform, scaling = _final_scaling(selected.output_transform, moving.points, fixed.points, parameters)

    result = RegistrationResult(
        transform=transform, scaling=scaling, _surfaces=(moving.points, fixed.points), _parameters=parameters,
        selected=selected, candidates=candidates, distinct_poses=distinct,
        tied_poses=tied, cost_margin=float(margin), seconds=time.perf_counter() - start_time,
        diagnostics={
            "moving_pca_variances": moving_axes.variances.tolist(),
            "fixed_pca_variances": fixed_axes.variances.tolist(),
            "moving_points": len(moving), "fixed_points": len(fixed),
            "refined_candidates": len(to_refine),
            "prior": prior.to_dict() if prior is not None and hasattr(prior, "to_dict") else None,
            "field_of_view": field_of_view is not None,
        })
    logger.debug("Selected %s (cost %.2f mm, %d tied poses) in %.1f s", selected.name, selected.cost_mm,
                 tied, result.seconds)
    return result


def _final_scaling(rigid_transform, moving_points, fixed_points, parameters):
    if parameters.final_scaling == "none":
        return rigid_transform, None
    scaled = scaled_symmetric_icp(moving_points, fixed_points, rigid_transform, parameters.final_scaling,
                                  parameters.scaling_iterations, (parameters.scale_min, parameters.scale_max),
                                  parameters.icp_tolerance)
    return scaled.transform, {"mode": parameters.final_scaling, "scales": scaled.scales.tolist(),
                              "axes_ras": scaled.axes.T.tolist(), "iterations": scaled.iterations,
                              "volume_ratio": float(np.prod(scaled.scales))}


def _select(distinct, prior, tie_tolerance, prior_min_angle_degrees=0.0):
    """Pose with the best prior score among those within tie_tolerance of the lowest cost.

    distinct must be sorted by cost. Tied poses closer than prior_min_angle_degrees to a
    lower-cost tied pose are variants of it, not alternative orientations: they are not
    offered to the prior.
    """
    best_cost = distinct[0].cost_mm
    tied = [c for c in distinct if c.cost_mm <= best_cost * (1.0 + tie_tolerance)]
    if prior is None:
        return tied[0], len(tied)
    for pose in distinct:
        pose.prior_score = prior.score(pose.transform)
    options = []
    for pose in tied:
        if not any(rotation_angle_deg(pose.transform @ invert_rigid(kept.transform)) < prior_min_angle_degrees
                   for kept in options):
            options.append(pose)
    return max(options, key=lambda c: c.prior_score), len(tied)


def _same_pose(a, b, moving_center, parameters):
    angle, displacement = pose_difference(a.transform, b.transform, moving_center)
    return angle < parameters.same_pose_degrees and displacement < parameters.same_pose_mm
