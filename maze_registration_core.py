"""Headless geometric Barnes maze registration engine (no GUI dependencies).

Models an idealized normalized circular Barnes maze (outer platform radius 1.0,
configurable hole count, hole-ring radius, and individual hole radius) projected
into source video coordinates via a singularity-free, disk-preserving 8-DOF
projective transformation:

    H = A_K(cx, cy, k1, k2, k12) @ B(beta(ux, uy)) @ R(phi)

where A_K is an upper-triangular Cholesky affine factor representing the outer
platform ellipse, B(beta) is a bounded Lorentz boost in the unit disk capturing
perspective foreshortening without ever crossing the projective horizon inside
the maze, and R(phi) captures in-plane rotation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linear_sum_assignment

from maze_geometry import circle_outline, projected_circle
from output_files import atomic_output
from project_config import (
    NUM_HOLES_RANGE,
    fit_score,
    get_toolkit_version,
    hole_count,
    nonnegative_int,
    positive_float,
    probability,
    validate_template_radii,
)
from video_orientation import clockwise_rotation, open_upright_capture


REGISTRATION_SCHEMA = "barnesinsight-maze-registration"
REGISTRATION_VERSION = 1
MAZE_JSON_SUFFIX = "_maze.json"
BETA_MAX = 0.90
# Fits scoring below this (0-100) go to human review unless the project sets its own value.
DEFAULT_MIN_GOODNESS_OF_FIT = 90.0
# Auto Fit keeps searching for a better fit until it reaches this score. Most good
# fits score about 98; the lower threshold above only decides which fits need review.
# Projects can set this and the next two values too.
DEFAULT_AUTO_FIT_TARGET = 95.0
# Marks a quality report made without looking at the video, so its score says nothing.
UNSCORED_NOTE = "Geometry validated without image evidence evaluation."
# Fits whose median hole-centre offset from the detected holes exceeds this many
# hole radii need review whatever their score. On 236 real frames correct fits
# stayed at or below 0.15 and fits with holes visibly beside the real ones were
# at 0.26 or above.
DEFAULT_HOLE_OFFSET_TOLERANCE = 0.20
# Fits where fewer than this share of the template holes match a detected hole need
# review whatever their score. A template with twice the maze's holes matches at most
# half; correct fits matched at least 92.5% on those 236 frames and 62.5% on the
# hardest synthetic test maze (low contrast, hollow holes).
DEFAULT_MIN_MATCHING_HOLES_RATIO = 0.60
# Stage E refits the maze only if this share of the template holes agrees on one fit.
RING_REFIT_MIN_HOLE_FRACTION = 0.60
# Stage E reads each video's own ring radius (hole-centre radius / rim radius) from
# where the rim lies around the holes. Mazes differ: 0.884, 0.870 and 0.871 were
# measured on three setups. The estimate is used only within this distance of the
# configured value, when the rim edge is found on at least RING_RIM_MIN_FRACTION of
# the rays around the maze and its position varies by at most RING_RIM_MAX_SPREAD
# (interquartile range, as a fraction of the rim radius) between rays.
RING_ESTIMATE_MAX_CHANGE = 0.08
RING_RIM_MIN_FRACTION = 0.25
RING_RIM_MAX_SPREAD = 0.012
# The quality ranking reads the rim on a reduced-resolution edge map, so a Stage E refit
# whose holes sit on the detected holes can rank a fraction of a point below the fit it
# refines. It is kept unless it ranks more than this below, or loses acceptance. On 60
# such near-ties (ranks within 0.24) it was closer to the measured holes on 59.
STAGE_E_RANK_MARGIN = 0.5
NUMBERING_DIRECTIONS = ("clockwise", "counterclockwise")

ProgressCallback = Callable[[int, str], None]
CancelCallback = Callable[[], bool]


def _noop_progress(_pct: int, _msg: str) -> None:
    return None


def _check_cancelled(cancelled: CancelCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise InterruptedError("Operation cancelled by user.")


@dataclass
class MazeTemplateConfig:
    """Idealized circular Barnes maze template normalized to outer radius 1.0."""

    num_holes: int = 40
    ring_radius: float = 0.88
    hole_radius: float = 0.045
    phase_radians: float = 0.0
    reference_slot: int = 0
    numbering_direction: str = "clockwise"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        low, high = NUM_HOLES_RANGE
        if isinstance(self.num_holes, bool) or not isinstance(self.num_holes, (int, np.integer)):
            raise ValueError(f"num_holes must be an integer between {low} and {high}")
        self.num_holes = int(self.num_holes)
        if not low <= self.num_holes <= high:
            raise ValueError(f"num_holes must be between {low} and {high}")
        self.ring_radius = float(self.ring_radius)
        self.hole_radius = float(self.hole_radius)
        self.phase_radians = float(self.phase_radians)
        validate_template_radii(self.ring_radius, self.hole_radius)
        if not math.isfinite(self.phase_radians):
            raise ValueError("phase_radians must be finite")
        if isinstance(self.reference_slot, bool) or not isinstance(self.reference_slot, (int, np.integer)):
            raise ValueError("reference_slot must be an integer")
        self.reference_slot = int(self.reference_slot) % self.num_holes
        if self.numbering_direction not in NUMBERING_DIRECTIONS:
            raise ValueError(f"numbering_direction must be one of {NUMBERING_DIRECTIONS}")


@dataclass
class RegistrationOptions:
    """Tunable parameters for automatic hierarchical maze registration."""

    initial_diameter_px: float | None = None
    initial_orientation_deg: float | None = None
    sensitivity: float = 1.0
    boundary_weight: float = 2.0
    hole_weight: float = 2.5
    image_weight: float = 1.6
    regularization_weight: float = 0.25
    optimize_template_radii: bool = False
    estimate_ring_radius: bool = True
    refine_local: bool = False
    local_max_offset_ratio: float = 0.65
    min_goodness_of_fit: float = DEFAULT_MIN_GOODNESS_OF_FIT
    auto_fit_target: float = DEFAULT_AUTO_FIT_TARGET
    hole_offset_tolerance: float = DEFAULT_HOLE_OFFSET_TOLERANCE
    min_matching_holes_ratio: float = DEFAULT_MIN_MATCHING_HOLES_RATIO

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.initial_diameter_px is not None:
            self.initial_diameter_px = positive_float(self.initial_diameter_px, "initial_diameter_px")
        if self.initial_orientation_deg is not None:
            val = float(self.initial_orientation_deg)
            if not math.isfinite(val):
                raise ValueError("initial_orientation_deg must be finite")
            self.initial_orientation_deg = val
        self.sensitivity = float(positive_float(self.sensitivity, "sensitivity"))
        if not 0.25 <= self.sensitivity <= 3.0:
            raise ValueError("sensitivity must lie in [0.25, 3.0]")
        for name in ("boundary_weight", "hole_weight", "image_weight", "regularization_weight"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, val)
        self.local_max_offset_ratio = float(positive_float(self.local_max_offset_ratio, "local_max_offset_ratio"))
        if self.local_max_offset_ratio > 2.0:
            raise ValueError("local_max_offset_ratio must be at most 2.0")
        if isinstance(self.min_goodness_of_fit, bool):
            raise ValueError("min_goodness_of_fit must be a finite number in [0, 100]")
        gof = float(self.min_goodness_of_fit)
        if not math.isfinite(gof) or not 0.0 <= gof <= 100.0:
            raise ValueError("min_goodness_of_fit must lie in [0.0, 100.0]")
        self.min_goodness_of_fit = gof
        self.auto_fit_target = fit_score(self.auto_fit_target, "auto_fit_target")
        self.hole_offset_tolerance = positive_float(self.hole_offset_tolerance, "hole_offset_tolerance")
        self.min_matching_holes_ratio = probability(self.min_matching_holes_ratio, "min_matching_holes_ratio")
        if not isinstance(self.estimate_ring_radius, (bool, np.bool_)):
            raise ValueError("estimate_ring_radius must be True or False")
        self.estimate_ring_radius = bool(self.estimate_ring_radius)


@dataclass
class LocalHoleCorrection:
    """Optional per-slot local refinement (shift/scale or 5-DOF local ellipse) decoupled from global H."""

    slot_index: int
    dx: float = 0.0
    dy: float = 0.0
    radius_scale: float = 1.0
    semi_major: float | None = None
    semi_minor: float | None = None
    major_axis_angle_deg: float | None = None
    source: str = "none"


@dataclass
class RegistrationQualityReport:
    """Measured registration errors separated from heuristic acceptance scoring."""

    geometric_valid: bool
    boundary_median_error_px: float | None
    boundary_rmse_px: float | None
    boundary_edge_coverage: float
    supported_hole_count: int
    supported_hole_fraction: float
    matched_candidate_count: int
    unmatched_candidate_count: int
    hole_center_median_error_px: float | None
    hole_center_normalized_error: float | None
    weak_hole_ids: list[int]
    foreshortening_ratio: float
    estimated_tilt_degrees: float
    heuristic_score: float
    status: str
    accepted: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class MazeRegistrationResult:
    """Complete output of geometric Barnes maze registration."""

    template: MazeTemplateConfig
    homography_norm_to_image: np.ndarray
    homography_image_to_norm: np.ndarray
    image_size: tuple[int, int]
    registration_source: dict[str, Any] = field(default_factory=dict)
    local_corrections: dict[int, LocalHoleCorrection] = field(default_factory=dict)
    quality: RegistrationQualityReport | None = None
    candidates: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=np.float64))
    matched_hole_candidate_pairs: list[tuple[int, int]] = field(default_factory=list)
    initial_ellipse: tuple[float, float, float, float, float] | None = None
    options: RegistrationOptions = field(default_factory=RegistrationOptions)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Template geometry & rotational symmetry numbering
# ---------------------------------------------------------------------------

def hole_id_to_slot(hole_id: int, config: MazeTemplateConfig) -> int:
    """Map an official hole ID (0..N-1) to its underlying physical slot index."""
    sign = 1 if config.numbering_direction == "clockwise" else -1
    return (config.reference_slot + sign * int(hole_id)) % config.num_holes


def slot_to_hole_id(slot_index: int, config: MazeTemplateConfig) -> int:
    """Map a physical slot index (0..N-1) to its official hole ID (0..N-1)."""
    sign = 1 if config.numbering_direction == "clockwise" else -1
    return (sign * (int(slot_index) - config.reference_slot)) % config.num_holes


def slot_normalized_centers(config: MazeTemplateConfig) -> np.ndarray:
    """Return (N, 2) normalized centers ordered by physical slot index 0..N-1."""
    config.validate()
    angles = config.phase_radians + np.arange(config.num_holes, dtype=np.float64) * (2.0 * math.pi / config.num_holes)
    return config.ring_radius * np.column_stack((np.cos(angles), np.sin(angles)))


def normalized_hole_centers(config: MazeTemplateConfig) -> np.ndarray:
    """Return (N, 2) normalized hole centers ordered by official hole ID 0..N-1.

    Uses theta_i = phase_0 + (+/-) * 2 * pi * i / N where i=0 starts at
    reference_slot and proceeds clockwise or counterclockwise in image coords.
    """
    config.validate()
    sign = 1.0 if config.numbering_direction == "clockwise" else -1.0
    base = config.phase_radians + 2.0 * math.pi * config.reference_slot / config.num_holes
    theta = base + sign * np.arange(config.num_holes, dtype=np.float64) * (2.0 * math.pi / config.num_holes)
    return config.ring_radius * np.column_stack((np.cos(theta), np.sin(theta)))


def cardinal_handle_template_points(config: MazeTemplateConfig) -> np.ndarray:
    """Return 4 well-separated normalized template handle locations (A-D)."""
    config.validate()
    angles = config.phase_radians + np.arange(4, dtype=np.float64) * (math.pi / 2.0)
    return config.ring_radius * np.column_stack((np.cos(angles), np.sin(angles)))


def auto_anchor_reference_slot(slot_centers_img: np.ndarray, maze_center_img: np.ndarray) -> int:
    """Pick the slot nearest the rightward +x axis in image coords (match BarnesInsight convention)."""
    centers = np.asarray(slot_centers_img, dtype=np.float64).reshape(-1, 2)
    center = np.asarray(maze_center_img, dtype=np.float64).reshape(2)
    delta = centers - center
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    pos_angles = np.mod(angles, 2.0 * math.pi)
    order = np.lexsort((centers[:, 1], centers[:, 0], pos_angles))
    start = int(np.lexsort((pos_angles[order], np.abs(angles[order])))[0])
    return int(order[start])


# ---------------------------------------------------------------------------
# Singularity-free disk-preserving 8-DOF projective parameterization
# ---------------------------------------------------------------------------

def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.ascontiguousarray(arr[:, :, 0], dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def project_homography_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Fast projective mapping of (N, 2) points by 3x3 matrix (NaN near horizon)."""
    pts = np.asarray(points, dtype=np.float64)
    shape = pts.shape
    flat = pts.reshape(-1, 2)
    if not len(flat):
        return np.empty(shape, dtype=np.float64)
    mat = np.asarray(matrix, dtype=np.float64)
    hx = flat[:, 0] * mat[0, 0] + flat[:, 1] * mat[0, 1] + mat[0, 2]
    hy = flat[:, 0] * mat[1, 0] + flat[:, 1] * mat[1, 1] + mat[1, 2]
    hz = flat[:, 0] * mat[2, 0] + flat[:, 1] * mat[2, 1] + mat[2, 2]
    out = np.full(flat.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(hz) & (np.abs(hz) > 1e-10)
    out[valid, 0] = hx[valid] / hz[valid]
    out[valid, 1] = hy[valid] / hz[valid]
    return out.reshape(shape)


def canonical_ellipse_from_rotated_rect(
    rect: tuple[tuple[float, float], tuple[float, float], float],
) -> tuple[float, float, float, float, float]:
    """Convert OpenCV RotatedRect ((cx, cy), (w, h), angle_deg) to (cx, cy, a, b, major_angle_deg)."""
    (cx, cy), (w, h), cv_angle = rect
    rx = float(w) / 2.0
    ry = float(h) / 2.0
    if rx >= ry:
        a, b = rx, ry
        major_angle = float(cv_angle) % 180.0
    else:
        a, b = ry, rx
        major_angle = (float(cv_angle) + 90.0) % 180.0
    return float(cx), float(cy), float(a), float(b), major_angle


def rotated_rect_from_canonical_ellipse(
    cx: float, cy: float, a: float, b: float, major_angle_deg: float,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Convert canonical (cx, cy, a, b, major_angle_deg) to OpenCV RotatedRect."""
    a_val, b_val = float(max(a, b)), float(min(a, b))
    ang = float(major_angle_deg) % 180.0 if a >= b else (float(major_angle_deg) + 90.0) % 180.0
    return (float(cx), float(cy)), (2.0 * a_val, 2.0 * b_val), ang


def boost_matrix(beta_x: float, beta_y: float) -> np.ndarray:
    """Return unit-disk-preserving 3x3 Lorentz boost B(beta) with ||beta|| < 1."""
    b2 = float(beta_x * beta_x + beta_y * beta_y)
    if b2 >= 0.999:
        scale = math.sqrt(0.999 / b2)
        beta_x *= scale
        beta_y *= scale
        b2 = 0.999
    if b2 < 1e-18:
        return np.eye(3, dtype=np.float64)
    inv_gamma = math.sqrt(max(1.0 - b2, 1e-12))
    gamma = 1.0 / inv_gamma
    cb = (gamma * gamma) / (gamma + 1.0)
    return np.array([
        [1.0 + cb * beta_x * beta_x, cb * beta_x * beta_y, gamma * beta_x],
        [cb * beta_x * beta_y, 1.0 + cb * beta_y * beta_y, gamma * beta_y],
        [gamma * beta_x, gamma * beta_y, gamma],
    ], dtype=np.float64)


def unconstrained_to_beta(ux: float, uy: float) -> tuple[float, float]:
    u = math.hypot(ux, uy)
    if u < 1e-12:
        return BETA_MAX * float(ux), BETA_MAX * float(uy)
    b = BETA_MAX * math.tanh(u)
    return b * (ux / u), b * (uy / u)


def beta_to_unconstrained(beta_x: float, beta_y: float) -> tuple[float, float]:
    b = math.hypot(beta_x, beta_y)
    if b < 1e-12:
        return float(beta_x) / BETA_MAX, float(beta_y) / BETA_MAX
    clamped = min(b, BETA_MAX - 1e-6)
    u = math.atanh(clamped / BETA_MAX)
    return u * (beta_x / b), u * (beta_y / b)


def params_to_homography(params: np.ndarray) -> np.ndarray:
    """Build normalized 3x3 homography H from unconstrained 8-DOF vector.

    params = [cx, cy, k1, k2, k12, ux, uy, phi].
    Guarantees det(H) > 0 and no projective horizon crossing inside u^2 + v^2 <= 1.
    """
    cx, cy, k1, k2, k12, ux, uy, phi = map(float, params)
    k1 = max(-4.0, min(10.0, k1))
    k2 = max(-4.0, min(10.0, k2))
    e1 = math.exp(k1)
    e2 = math.exp(k2)
    aff = np.array([
        [e1, k12, cx],
        [0.0, e2, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    bx, by = unconstrained_to_beta(ux, uy)
    boost = boost_matrix(bx, by)
    c, s = math.cos(phi), math.sin(phi)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h_raw = aff @ boost @ rot
    denom = h_raw[2, 2]
    if abs(denom) < 1e-12:
        raise ValueError("Degenerate homography denominator")
    return h_raw / denom


def homography_to_params(homography: np.ndarray) -> np.ndarray:
    """Invert disk-preserving homography H back to 8-DOF params.

    Validates that the closed unit disk maps strictly in front of the horizon
    and preserves orientation (det > 0 after horizon-sign normalization).
    """
    mat = np.asarray(homography, dtype=np.float64)
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        raise ValueError("Expected a finite 3x3 homography matrix")
    j_mat = np.diag([1.0, 1.0, -1.0])
    e_star = mat @ j_mat @ mat.T
    if e_star[2, 2] >= -1e-12:
        raise ValueError("Homography crosses or touches the projective horizon inside the maze disk")
    sign_h = -1.0 if mat[2, 2] < 0 else 1.0
    h_raw = mat / (math.sqrt(-e_star[2, 2]) * sign_h)
    if np.linalg.det(h_raw) <= 1e-12:
        raise ValueError("Homography is singular or orientation-reversing")

    e_norm = h_raw @ j_mat @ h_raw.T
    cx, cy = -float(e_norm[0, 2]), -float(e_norm[1, 2])
    c_vec = np.array([cx, cy], dtype=np.float64)
    sigma = e_norm[:2, :2] + np.outer(c_vec, c_vec)
    sigma = 0.5 * (sigma + sigma.T)
    if sigma[1, 1] <= 1e-12:
        raise ValueError("Projected maze ellipse has non-positive vertical variance")
    k22 = math.sqrt(float(sigma[1, 1]))
    k12 = float(sigma[0, 1]) / k22
    k11_sq = float(sigma[0, 0]) - k12 * k12
    if k11_sq <= 1e-12:
        raise ValueError("Projected maze ellipse is degenerate (collinear)")
    k11 = math.sqrt(k11_sq)
    k1 = math.log(k11)
    k2 = math.log(k22)
    aff_inv = np.array([
        [1.0 / k11, -k12 / (k11 * k22), (k12 * cy - k22 * cx) / (k11 * k22)],
        [0.0, 1.0 / k22, -cy / k22],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    m_mat = aff_inv @ h_raw
    if abs(m_mat[2, 2]) < 1e-12:
        raise ValueError("Degenerate disk boost component")
    bx = float(m_mat[0, 2] / m_mat[2, 2])
    by = float(m_mat[1, 2] / m_mat[2, 2])
    if math.hypot(bx, by) >= 0.9999:
        raise ValueError("Perspective boost exceeds unit disk boundary")
    ux, uy = beta_to_unconstrained(bx, by)
    rot = boost_matrix(-bx, -by) @ m_mat
    phi = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    return np.array([cx, cy, k1, k2, k12, ux, uy, phi], dtype=np.float64)


def ellipse_to_affine_params(
    cx: float, cy: float, a: float, b: float, major_angle_deg: float,
) -> tuple[tuple[float, float, float, float, float], np.ndarray, np.ndarray]:
    """Convert canonical ellipse to Cholesky params and disk-space minor/major axes."""
    a_val = max(float(a), 1.0)
    b_val = max(float(b), 1.0)
    theta = math.radians(float(major_angle_deg))
    c_t, s_t = math.cos(theta), math.sin(theta)
    r_mat = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float64)
    sigma = r_mat @ np.diag([a_val * a_val, b_val * b_val]) @ r_mat.T
    k22 = math.sqrt(float(sigma[1, 1]))
    k12 = float(sigma[0, 1]) / k22
    k11 = math.sqrt(max(float(sigma[0, 0]) - k12 * k12, 1e-9))
    k_mat = np.array([[k11, k12], [0.0, k22]], dtype=np.float64)
    k_inv = np.linalg.inv(k_mat)

    e_minor_img = np.array([-s_t, c_t], dtype=np.float64)
    e_major_img = np.array([c_t, s_t], dtype=np.float64)
    minor_disk = k_inv @ (b_val * e_minor_img)
    major_disk = k_inv @ (a_val * e_major_img)
    minor_disk /= max(float(np.linalg.norm(minor_disk)), 1e-12)
    major_disk /= max(float(np.linalg.norm(major_disk)), 1e-12)
    return (float(cx), float(cy), math.log(k11), math.log(k22), k12), minor_disk, major_disk


def validate_disk_homography(homography: np.ndarray) -> tuple[bool, str | None]:
    """Verify 3x3 homography is finite, orientation-preserving, and horizon-safe inside unit disk."""
    mat = np.asarray(homography, dtype=np.float64)
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        return False, "Homography must be a finite 3x3 matrix"
    if abs(mat[2, 2]) < 1e-12:
        return False, "Homography center weight H[2,2] is zero"
    mat_n = mat / mat[2, 2]
    if np.linalg.cond(mat_n) > 1e10:
        return False, "Homography is numerically ill-conditioned"
    try:
        homography_to_params(mat_n)
    except ValueError as exc:
        return False, str(exc)
    return True, None


def homography_from_cardinal_handles(
    source_points: np.ndarray, config: MazeTemplateConfig,
) -> np.ndarray:
    """Compute H mapping normalized unit-disk coords to image coordinates from 4 cardinal handles."""
    pts = np.asarray(source_points, dtype=np.float64)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("Four finite 2D handle positions are required")
    edges = np.roll(pts, -1, axis=0) - pts
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    tol = max(1.0, float(np.ptp(pts, axis=0).max()) ** 2) * 1e-7
    if not (np.all(turns > tol) or np.all(turns < -tol)):
        raise ValueError("Keep the 4 handles convex, distinct, and ordered around the ring")
    src = cardinal_handle_template_points(config).astype(np.float32)
    dst = pts.astype(np.float32)
    mat = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    valid, err = validate_disk_homography(mat)
    if not valid:
        raise ValueError(err or "Invalid projective handle configuration")
    return mat / mat[2, 2]


def cardinal_handles_from_homography(
    homography: np.ndarray, config: MazeTemplateConfig,
) -> np.ndarray:
    """Return image positions of the 4 cardinal handles (A-D) for interactive adjustment."""
    return project_homography_points(cardinal_handle_template_points(config), homography)


def rotate_scale_homography(
    homography: np.ndarray,
    *,
    delta_angle_deg: float = 0.0,
    scale_factor: float = 1.0,
    translation_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Apply clean planar scale around projected center, rotation in normalized plane, and shift."""
    mat = np.asarray(homography, dtype=np.float64)
    center = project_homography_points(np.array([[0.0, 0.0]]), mat)[0]
    if not np.isfinite(center).all():
        raise ValueError("Cannot transform singular homography")
    rad = math.radians(float(delta_angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    rot_norm = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dx, dy = float(translation_xy[0]), float(translation_xy[1])
    cx, cy = float(center[0]), float(center[1])
    scale = positive_float(scale_factor, "scale_factor")
    img_aff = np.array([
        [scale, 0.0, (1.0 - scale) * cx + dx],
        [0.0, scale, (1.0 - scale) * cy + dy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    updated = img_aff @ mat @ rot_norm
    valid, err = validate_disk_homography(updated)
    if not valid:
        raise ValueError(err or "Invalid homography transform")
    return updated / updated[2, 2]


# ---------------------------------------------------------------------------
# Projected geometry & overhead canvas helpers
# ---------------------------------------------------------------------------

def _ellipse_info(center_norm: np.ndarray, radius_norm: float, homography: np.ndarray, contour_pts: int = 48) -> dict[str, Any]:
    raw = projected_circle(np.asarray(center_norm, dtype=np.float64), float(radius_norm), homography)
    cx, cy, mean_r, rx, ry, cv_angle = map(float, raw)
    if rx >= ry:
        semi_major, semi_minor = rx, ry
        major_angle = cv_angle % 180.0
    else:
        semi_major, semi_minor = ry, rx
        major_angle = (cv_angle + 90.0) % 180.0
    pts_norm = circle_outline(center_norm, radius_norm, count=contour_pts)
    contour = project_homography_points(pts_norm, homography)
    return {
        "center": [cx, cy],
        "mean_radius": mean_r,
        "semi_major": semi_major,
        "semi_minor": semi_minor,
        "major_axis_angle_deg": major_angle,
        "opencv_angle_deg": cv_angle,
        "contour": contour,
    }


def _apply_local_to_ellipse(ellipse: dict[str, Any], corr: LocalHoleCorrection) -> dict[str, Any]:
    out = dict(ellipse)
    cx_new = float(ellipse["center"][0]) + float(corr.dx)
    cy_new = float(ellipse["center"][1]) + float(corr.dy)
    out["center"] = [cx_new, cy_new]
    if (
        corr.semi_major is not None
        and corr.semi_minor is not None
        and corr.major_axis_angle_deg is not None
        and math.isfinite(corr.semi_major)
        and math.isfinite(corr.semi_minor)
        and math.isfinite(corr.major_axis_angle_deg)
        and corr.semi_major > 0.0
        and corr.semi_minor > 0.0
    ):
        if corr.semi_major >= corr.semi_minor:
            a, b = float(corr.semi_major), float(corr.semi_minor)
            major_angle = float(corr.major_axis_angle_deg) % 180.0
        else:
            a, b = float(corr.semi_minor), float(corr.semi_major)
            major_angle = (float(corr.major_axis_angle_deg) + 90.0) % 180.0
        n_pts = max(16, len(ellipse["contour"]))
        t = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        ang_rad = math.radians(major_angle)
        ct, st = math.cos(ang_rad), math.sin(ang_rad)
        out["mean_radius"] = 0.5 * (a + b)
        out["semi_major"] = a
        out["semi_minor"] = b
        out["major_axis_angle_deg"] = major_angle
        out["opencv_angle_deg"] = major_angle
        out["contour"] = np.column_stack((
            cx_new + a * np.cos(t) * ct - b * np.sin(t) * st,
            cy_new + a * np.cos(t) * st + b * np.sin(t) * ct,
        ))
        return out

    out["mean_radius"] = ellipse["mean_radius"] * corr.radius_scale
    out["semi_major"] = ellipse["semi_major"] * corr.radius_scale
    out["semi_minor"] = ellipse["semi_minor"] * corr.radius_scale
    c_old = np.asarray(ellipse["center"], dtype=np.float64)
    c_new = np.asarray(out["center"], dtype=np.float64)
    out["contour"] = c_new + (np.asarray(ellipse["contour"], dtype=np.float64) - c_old) * corr.radius_scale
    return out


def compute_projected_geometry(
    config: MazeTemplateConfig,
    homography_norm_to_image: np.ndarray,
    local_corrections: dict[int, LocalHoleCorrection] | None = None,
) -> dict[str, Any]:
    """Project outer platform boundary and all holes into image coordinates."""
    config.validate()
    h_mat = np.asarray(homography_norm_to_image, dtype=np.float64)
    outer = _ellipse_info(np.array([0.0, 0.0]), 1.0, h_mat, contour_pts=96)
    center_img = project_homography_points(np.array([[0.0, 0.0]]), h_mat)[0]
    slot_norm = slot_normalized_centers(config)
    local_map = local_corrections or {}

    holes_by_id = []
    global_holes_by_id = []
    for hole_id in range(config.num_holes):
        slot_idx = hole_id_to_slot(hole_id, config)
        u_pt = slot_norm[slot_idx]
        g_info = _ellipse_info(u_pt, config.hole_radius, h_mat, contour_pts=32)
        corr = local_map.get(slot_idx)
        f_info = _apply_local_to_ellipse(g_info, corr) if corr is not None and corr.source != "none" else g_info
        entry_common = {
            "hole_id": int(hole_id),
            "slot_index": int(slot_idx),
            "normalized_center": [float(u_pt[0]), float(u_pt[1])],
        }
        global_holes_by_id.append({**entry_common, **g_info})
        if corr is not None and corr.source != "none":
            local_payload: dict[str, Any] = {
                "dx": float(corr.dx),
                "dy": float(corr.dy),
                "radius_scale": float(corr.radius_scale),
                "source": corr.source,
            }
            if (
                corr.semi_major is not None
                and corr.semi_minor is not None
                and corr.major_axis_angle_deg is not None
            ):
                local_payload["semi_major"] = float(corr.semi_major)
                local_payload["semi_minor"] = float(corr.semi_minor)
                local_payload["major_axis_angle_deg"] = float(corr.major_axis_angle_deg)
        else:
            local_payload = {"dx": 0.0, "dy": 0.0, "radius_scale": 1.0, "source": "none"}
        holes_by_id.append({
            **entry_common,
            **f_info,
            "local_offset": local_payload,
        })

    return {
        "projected_center": [float(center_img[0]), float(center_img[1])],
        "outer_boundary": outer,
        "global_holes": global_holes_by_id,
        "holes": holes_by_id,
    }


def overhead_canvas_transform(
    output_size: tuple[int, int] = (800, 800),
    margin_scale: float = 0.86,
) -> np.ndarray:
    """Return 3x3 similarity transform mapping normalized disk coords to overhead canvas pixels."""
    w, h = int(output_size[0]), int(output_size[1])
    radius_px = 0.5 * margin_scale * min(w - 1, h - 1)
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)
    return np.array([
        [radius_px, 0.0, cx],
        [0.0, radius_px, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def compute_overhead_homography(
    homography_norm_to_image: np.ndarray,
    output_size: tuple[int, int] = (800, 800),
    margin_scale: float = 0.86,
) -> np.ndarray:
    """Return homography mapping original video pixels into the overhead rectified canvas."""
    h_inv = np.linalg.inv(np.asarray(homography_norm_to_image, dtype=np.float64))
    t_over = overhead_canvas_transform(output_size, margin_scale)
    h_over = t_over @ h_inv
    return h_over / (h_over[2, 2] if abs(h_over[2, 2]) > 1e-12 else 1.0)


def warp_to_overhead(
    image: np.ndarray,
    homography_norm_to_image: np.ndarray,
    output_size: tuple[int, int] = (800, 800),
    margin_scale: float = 0.86,
    flags: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Warp an image into the idealized overhead view (note: planar rectification)."""
    h_over = compute_overhead_homography(homography_norm_to_image, output_size, margin_scale)
    w, h = int(output_size[0]), int(output_size[1])
    return cv2.warpPerspective(image, h_over, (w, h), flags=flags)


# ---------------------------------------------------------------------------
# Background temporal-median estimation (no full decode or timestamp table)
# ---------------------------------------------------------------------------

def _pixelwise_median_uint8(frames: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(frames, axis=0)
    n = len(stack)
    mid = n // 2
    if n % 2 == 1:
        return np.ascontiguousarray(np.partition(stack, mid, axis=0)[mid])
    part = np.partition(stack, (mid - 1, mid), axis=0)
    low = part[mid - 1].astype(np.uint16)
    high = part[mid].astype(np.uint16)
    return np.ascontiguousarray(((low + high + 1) // 2).astype(np.uint8))


def _pixelwise_mean_uint8(frames: list[np.ndarray]) -> np.ndarray:
    acc = np.zeros(frames[0].shape, dtype=np.uint64)
    for frame in frames:
        acc += frame
    n = len(frames)
    return np.ascontiguousarray(((acc + (n // 2)) // n).clip(0, 255).astype(np.uint8))


def estimate_background_image(
    video_path: str | Path,
    num_samples: int = 25,
    *,
    method: str = "median",
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Compute a temporal-median or temporal-mean background frame from uniformly sampled frames.

    Uses efficient frame seeking when frame count metadata is available, and falls
    back cleanly to sequential grab()/retrieve() thinning when seeking is
    unreliable or frame count is unknown, never building a full timestamp index
    or holding more than ``num_samples`` frames in memory.
    """
    progress_cb = progress or _noop_progress
    n_samples = nonnegative_int(num_samples, "num_samples")
    if n_samples < 3:
        raise ValueError("num_samples must be at least 3")
    bg_method = str(method).strip().lower()
    if bg_method not in ("median", "mean"):
        raise ValueError("method must be 'median' or 'mean'")
    reducer = _pixelwise_mean_uint8 if bg_method == "mean" else _pixelwise_median_uint8

    cap = open_upright_capture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total_reported = int(reported) if math.isfinite(reported) and reported > 1 else 0
        frames: list[np.ndarray] = []
        indices: list[int] = []

        if total_reported >= 3:
            targets = np.unique(np.linspace(0, total_reported - 1, min(n_samples, total_reported), dtype=int)).tolist()
            next_pos = 0
            for i, target_idx in enumerate(targets):
                _check_cancelled(cancelled)
                if target_idx != next_pos:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    frames.append(frame)
                    indices.append(int(target_idx))
                next_pos = target_idx + 1
                progress_cb(int(85 * (i + 1) / max(1, len(targets))), f"Sampling frame {i + 1}/{len(targets)}…")
            if len(frames) >= max(3, int(0.75 * len(targets))):
                progress_cb(92, f"Computing temporal {bg_method}…")
                bg_img = reducer(frames)
                progress_cb(100, f"Background ({bg_method}) generated from {len(frames)} frames.")
                return bg_img, indices
            # Seeking proved unreliable; fall back to bounded sequential grab/retrieve.
            frames.clear()
            indices.clear()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        stride = 1
        frame_idx = 0
        while cap.grab():
            _check_cancelled(cancelled)
            if frame_idx % stride == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size > 0:
                    frames.append(frame)
                    indices.append(frame_idx)
                    if total_reported > 0:
                        pct = min(85, int(85 * (frame_idx + 1) / total_reported))
                    else:
                        pct = min(85, int(85 * len(frames) / max(1, n_samples)))
                    progress_cb(pct, f"Streaming sample {len(frames)} (frame {frame_idx})…")
                    if len(frames) >= n_samples:
                        # Downsample buffer by 2x to keep RAM strictly bounded by n_samples.
                        frames = frames[::2]
                        indices = indices[::2]
                        stride *= 2
            frame_idx += 1

        if not frames:
            raise ValueError(f"Video contained no decodable frames: {video_path}")
        if len(frames) == 1:
            return frames[0].copy(), indices
        progress_cb(92, f"Computing temporal {bg_method}…")
        bg_img = reducer(frames)
        progress_cb(100, f"Background ({bg_method}) generated from {len(frames)} frames.")
        return bg_img, indices
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Image evidence maps & bilinear sampler
# ---------------------------------------------------------------------------

def _bilinear_sample(grid: np.ndarray, xy: np.ndarray, outside_val: float) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized 2D bilinear interpolation on float32/float64 array (H, W)."""
    h, w = grid.shape[:2]
    pts = np.asarray(xy, dtype=np.float64)
    flat = pts.reshape(-1, 2)
    x = flat[:, 0]
    y = flat[:, 1]
    in_bounds = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (x <= w - 1.0001) & (y >= 0.0) & (y <= h - 1.0001)
    out = np.full(len(flat), float(outside_val), dtype=np.float64)
    if in_bounds.any():
        xv = x[in_bounds]
        yv = y[in_bounds]
        x0 = np.floor(xv).astype(np.intp)
        y0 = np.floor(yv).astype(np.intp)
        dx = xv - x0
        dy = yv - y0
        v00 = grid[y0, x0]
        v10 = grid[y0, x0 + 1]
        v01 = grid[y0 + 1, x0]
        v11 = grid[y0 + 1, x0 + 1]
        out[in_bounds] = (
            (1.0 - dx) * (1.0 - dy) * v00
            + dx * (1.0 - dy) * v10
            + (1.0 - dx) * dy * v01
            + dx * dy * v11
        )
    return out.reshape(pts.shape[:-1]), in_bounds.reshape(pts.shape[:-1])


@dataclass
class RegistrationFields:
    """Cached multi-resolution image evidence fields for fast coarse/fine fitting."""

    gray_full: np.ndarray
    image_size: tuple[int, int]
    work_scale: float
    gray_work: np.ndarray
    edge_map_work: np.ndarray
    dist_edge_coarse: np.ndarray
    dist_edge_fine: np.ndarray
    dist_rim_work: np.ndarray
    hole_potential_work: np.ndarray


def _contrast_normalized_edges(gray_u8: np.ndarray, sensitivity: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute contrast-invariant gradients and multi-scale Canny/normalized edge mask."""
    blur = cv2.GaussianBlur(gray_u8, (5, 5), 1.1)
    gx = cv2.Scharr(blur, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(blur, cv2.CV_32F, 0, 1) / 16.0
    gmag = np.hypot(gx, gy)

    local_mean = cv2.GaussianBlur(gray_u8.astype(np.float32), (0, 0), 14.0)
    norm_g = gmag / (0.35 * local_mean + 10.0)

    # Global Canny + CLAHE Canny + contrast-normalized gradient peaks
    med = float(np.median(blur))
    low1 = max(8.0, 0.45 * med / sensitivity)
    high1 = max(20.0, 1.15 * med / sensitivity)
    canny1 = cv2.Canny(blur, low1, high1)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(blur)
    canny2 = cv2.Canny(clahe, max(12.0, 35.0 / sensitivity), max(35.0, 100.0 / sensitivity))
    canny2 = np.where(gmag >= max(2.0, 3.0 / sensitivity), canny2, 0).astype(np.uint8)

    pos_norm = norm_g[norm_g > 0]
    thr_norm = float(np.percentile(pos_norm, max(70.0, min(92.0, 86.0 - 4.0 * (sensitivity - 1.0))))) if pos_norm.size else 0.5
    peak_mask = ((norm_g >= max(0.08, thr_norm)) & (norm_g >= cv2.dilate(norm_g, np.ones((3, 3), np.float32)) * 0.85)).astype(np.uint8) * 255

    edges = cv2.bitwise_or(canny1, cv2.bitwise_or(canny2, peak_mask))
    return edges, gmag, gx, gy


def _build_registration_fields(
    gray_full: np.ndarray,
    config: MazeTemplateConfig,
    options: RegistrationOptions,
    max_work_dim: int = 800,
) -> RegistrationFields:
    h, w = gray_full.shape[:2]
    scale = min(1.0, float(max_work_dim) / float(max(h, w)))
    ww = max(64, int(round(w * scale)))
    wh = max(64, int(round(h * scale)))
    actual_scale = ww / float(w)
    gray_work = cv2.resize(gray_full, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray_full

    edges, gmag, _, _ = _contrast_normalized_edges(gray_work, options.sensitivity)
    if not np.any(edges):
        dist_edge_fine = np.full((wh, ww), 50.0, dtype=np.float32)
        dist_edge_coarse = dist_edge_fine.copy()
    else:
        inv_edges = (edges == 0).astype(np.uint8) * 255
        dist_edge_fine = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5)
        dist_edge_coarse = cv2.GaussianBlur(dist_edge_fine, (0, 0), 2.5)

    est_diam_work = (options.initial_diameter_px * actual_scale) if options.initial_diameter_px else (0.70 * min(ww, wh))
    est_hole_r_work = max(3.0, 0.5 * est_diam_work * config.hole_radius)

    # Local dark blob + matched annular ring evidence on working resolution for global scoring
    work_f32 = gray_work.astype(np.float32)
    sigma_bg = max(2.5, 2.2 * est_hole_r_work)
    local_bg = cv2.GaussianBlur(work_f32, (0, 0), sigma_bg)
    local_mad = cv2.GaussianBlur(np.abs(work_f32 - local_bg), (0, 0), max(4.0, 3.8 * est_hole_r_work)) + 4.0
    z_dark_raw = np.maximum(0.0, local_bg - work_f32) / local_mad
    z_dark = cv2.GaussianBlur(z_dark_raw, (0, 0), sigmaX=max(1.0, 0.48 * est_hole_r_work))

    local_mean = cv2.GaussianBlur(work_f32, (0, 0), max(5.0, 4.0 * est_hole_r_work))
    norm_g = gmag / (0.35 * local_mean + 10.0)
    z_ring = np.zeros_like(norm_g)
    for r_scale in (0.8, 1.0, 1.25):
        rr = max(2.5, r_scale * est_hole_r_work)
        kr = int(math.ceil(rr * 1.45))
        yy, xx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
        rad = np.hypot(xx, yy)
        ring_w = np.exp(-0.5 * ((rad - rr) / max(1.0, 0.28 * rr)) ** 2)
        ring_w /= max(ring_w.sum(), 1e-6)
        core_w = np.exp(-0.5 * (rad / max(1.0, 0.45 * rr)) ** 2)
        core_w /= max(core_w.sum(), 1e-6)
        resp = cv2.filter2D(norm_g, cv2.CV_32F, ring_w - 0.6 * core_w)
        z_ring = np.maximum(z_ring, resp * 4.5)

    hole_score = np.maximum(z_dark * 0.70, 0.55 * z_dark + 0.55 * z_ring)
    hole_potential_work = (1.0 - np.exp(-0.42 * np.maximum(0.0, hole_score))).astype(np.float32)

    return RegistrationFields(
        gray_full=gray_full,
        image_size=(w, h),
        work_scale=actual_scale,
        gray_work=gray_work,
        edge_map_work=edges,
        dist_edge_coarse=dist_edge_coarse,
        dist_edge_fine=dist_edge_fine,
        dist_rim_work=dist_edge_fine,
        hole_potential_work=hole_potential_work,
    )


# ---------------------------------------------------------------------------
# Stage A: Platform Outer Ellipse Detection
# ---------------------------------------------------------------------------

def _ellipse_points(cx: float, cy: float, a: float, b: float, angle_deg: float, count: int = 180) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    dx_u, dy_u = a * np.cos(t), b * np.sin(t)
    pts = np.column_stack((cx + dx_u * ct - dy_u * st, cy + dx_u * st + dy_u * ct))
    nx_u, ny_u = np.cos(t) / max(a, 1e-6), np.sin(t) / max(b, 1e-6)
    nx = nx_u * ct - ny_u * st
    ny = nx_u * st + ny_u * ct
    nrm = np.hypot(nx, ny)
    normals = np.column_stack((nx / np.maximum(nrm, 1e-9), ny / np.maximum(nrm, 1e-9)))
    return pts, normals


def _score_ellipse_proposal(
    ellipse: tuple[float, float, float, float, float],
    dist_edge: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gmag: np.ndarray,
    gray_f32: np.ndarray,
    image_shape: tuple[int, int],
    *,
    init_diam_scaled: float | None = None,
) -> float:
    """Score ellipse by directional trimmed edge support, quad coverage, and rim contrast."""
    cx, cy, a, b, ang = ellipse
    h, w = image_shape[:2]
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(a) and math.isfinite(b) and math.isfinite(ang)):
        return -1e9
    if a < 18.0 or b < 12.0 or b / max(a, 1e-6) < 0.22:
        return -1e9
    if cx < -0.25 * w or cx > 1.25 * w or cy < -0.25 * h or cy > 1.25 * h:
        return -1e9
    if 2.0 * a > 1.75 * max(w, h):
        return -1e9

    pts, normals = _ellipse_points(cx, cy, a, b, ang, count=144)
    d_vals, valid = _bilinear_sample(dist_edge, pts, outside_val=99.0)
    if valid.sum() < 40:
        return -1e9

    dv = d_vals[valid]
    inlier_thresh = max(2.2, min(5.0, 0.028 * b))
    near = dv <= inlier_thresh

    gxv, _ = _bilinear_sample(gx, pts[valid], 0.0)
    gyv, _ = _bilinear_sample(gy, pts[valid], 0.0)
    gmv, _ = _bilinear_sample(gmag, pts[valid], 0.0)
    nrm_v = normals[valid]
    dot = np.abs(gxv * nrm_v[:, 0] + gyv * nrm_v[:, 1]) / np.maximum(gmv, 1e-6)
    aligned = near & (dot >= 0.65)

    edge_cov = float(near.mean())
    aligned_cov = float(aligned.mean())

    # Require reasonable angular span so tiny local circles cannot dominate a big partially occluded ring.
    valid_angles = np.linspace(0, 2 * math.pi, 144, endpoint=False)[valid]
    aligned_angles = valid_angles[aligned]
    if len(aligned_angles) >= 12:
        sectors = np.unique(np.floor(aligned_angles / (math.pi / 4.0)).astype(int))
        sector_bonus = len(sectors) / 8.0
    else:
        sector_bonus = 0.0

    # Rim radial contrast (interior ring vs exterior ring) — prefers true platform boundary over inner artifacts.
    step = max(3.0, min(14.0, 0.07 * b))
    inner_pts = pts[valid] - step * nrm_v
    outer_pts = pts[valid] + step * nrm_v
    vi, m_i = _bilinear_sample(gray_f32, inner_pts, 0.0)
    vo, m_o = _bilinear_sample(gray_f32, outer_pts, 0.0)
    both = m_i & m_o
    contrast_score = min(1.0, float(np.abs(np.median(vi[both] - vo[both])) / 35.0)) if both.sum() > 20 else 0.0

    # Trimmed distance error over best 65% of valid boundary points
    sorted_d = np.sort(dv)
    k65 = max(12, int(0.65 * len(sorted_d)))
    trimmed_err = float(np.mean(sorted_d[:k65]))

    size_prior = 0.0
    if init_diam_scaled is not None:
        rel_diff = abs(2.0 * a - init_diam_scaled) / max(init_diam_scaled, 1.0)
        size_prior = -0.55 * min(rel_diff, 1.5)
    elif a < 0.14 * min(w, h):
        # Small isolated circles (like single holes!) shouldn't win over whole platform boundary
        size_prior = -0.6

    return (
        2.6 * aligned_cov
        + 1.3 * edge_cov
        + 0.7 * sector_bonus
        + 0.45 * contrast_score
        - 0.25 * (trimmed_err / max(inlier_thresh, 1.0))
        + size_prior
    )


def _ellipse_similar(e1: tuple[float, float, float, float, float], e2: tuple[float, float, float, float, float]) -> bool:
    c_dist = math.hypot(e1[0] - e2[0], e1[1] - e2[1])
    max_a = max(e1[2], e2[2], 1.0)
    if c_dist > 0.08 * max_a:
        return False
    if abs(e1[2] - e2[2]) / max_a > 0.10 or abs(e1[3] - e2[3]) / max(e1[3], e2[3], 1.0) > 0.12:
        return False
    if e1[3] / max_a > 0.93 and e2[3] / max_a > 0.93:
        return True
    da = abs((e1[4] - e2[4] + 90.0) % 180.0 - 90.0)
    return da < 15.0


def _split_smooth_arcs(contour: np.ndarray, step: int = 4, angle_thresh_deg: float = 52.0) -> list[np.ndarray]:
    """Split a closed or open edge contour at sharp corners so occluding bars separate cleanly."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < 15:
        return [pts] if n >= 8 else []
    cos_thr = math.cos(math.radians(angle_thresh_deg))
    corners = []
    for i in range(0, n, 2):
        p_prev = pts[(i - step) % n]
        p_curr = pts[i]
        p_next = pts[(i + step) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = float(np.hypot(v1[0], v1[1]))
        l2 = float(np.hypot(v2[0], v2[1]))
        if l1 > 1.5 and l2 > 1.5:
            if float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)) < cos_thr:
                corners.append(i)
    if len(corners) < 2:
        return [pts]
    arcs = []
    for a_i, b_i in zip(corners, corners[1:] + [corners[0] + n]):
        idxs = np.arange(a_i + 1, b_i) % n
        if len(idxs) >= 10:
            arcs.append(pts[idxs])
    return arcs if arcs else [pts]


def detect_platform_ellipses(
    image: np.ndarray,
    *,
    initial_diameter_px: float | None = None,
    sensitivity: float = 1.0,
    max_proposals: int = 4,
) -> list[tuple[float, float, float, float, float]]:
    """Stage A: Detect top candidate outer-platform ellipses in full-image coordinates."""
    gray = _to_gray_uint8(image)
    h, w = gray.shape[:2]
    scale = min(1.0, 520.0 / float(max(h, w)))
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))
    actual_scale = sw / float(w)
    g_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    blur = cv2.GaussianBlur(g_small, (5, 5), 1.1)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(blur)

    edges, gmag, gx, gy = _contrast_normalized_edges(g_small, sensitivity)
    dist_edge = (
        cv2.distanceTransform((edges == 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
        if np.any(edges)
        else np.full((sh, sw), 99.0, dtype=np.float32)
    )
    g_f32 = blur.astype(np.float32)
    init_diam_s = initial_diameter_px * actual_scale if initial_diameter_px else None

    raw_ellipses: list[tuple[float, float, float, float, float]] = []

    # Source 1: Multi-mode binary segmentation (Otsu bright/dark on raw + CLAHE + adaptive contrast)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    masks: list[np.ndarray] = []
    for src in (blur, clahe):
        for flag in (cv2.THRESH_BINARY | cv2.THRESH_OTSU, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU):
            _, bw = cv2.threshold(src, 0, 255, flag)
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel_close)
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel_open)
            masks.append(bw)
    # Adaptive thresholding for uneven illumination gradients
    block = max(31, (min(sw, sh) // 6) | 1)
    for src in (blur, clahe):
        for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
            abw = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, block, 4)
            masks.append(cv2.morphologyEx(abw, cv2.MORPH_CLOSE, kernel_close))

    min_contour_pts = max(18, int(0.08 * min(sw, sh)))
    for bw in masks:
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:4]
        for cnt in contours:
            if len(cnt) < min_contour_pts or cv2.contourArea(cnt) < 0.02 * sw * sh:
                continue
            for pts_src in (cnt, cv2.convexHull(cnt)):
                if len(pts_src) >= 5:
                    try:
                        raw_ellipses.append(canonical_ellipse_from_rotated_rect(cv2.fitEllipse(pts_src)))
                    except cv2.error:
                        pass
            for arc in _split_smooth_arcs(cnt, step=4, angle_thresh_deg=48.0):
                if len(arc) >= max(14, min_contour_pts // 2):
                    try:
                        raw_ellipses.append(canonical_ellipse_from_rotated_rect(cv2.fitEllipseDirect(arc)))
                    except cv2.error:
                        pass

    # Source 2: Edge contour & split-arc RANSAC ellipse fitting (handles partial boundary occlusion + clutter)
    edge_contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    smooth_arcs: list[np.ndarray] = []
    for cnt in edge_contours:
        if len(cnt) >= max(12, int(0.04 * min(sw, sh))):
            smooth_arcs.extend(_split_smooth_arcs(cnt, step=3, angle_thresh_deg=50.0))
    smooth_arcs = sorted(smooth_arcs, key=len, reverse=True)[:18]
    for arc in smooth_arcs[:12]:
        if len(arc) >= 12:
            try:
                raw_ellipses.append(canonical_ellipse_from_rotated_rect(cv2.fitEllipseDirect(arc.astype(np.float32))))
            except cv2.error:
                pass

    # Pairwise & RANSAC arc combinations to survive occluded breaks in the platform rim
    rng = np.random.default_rng(13)
    if len(smooth_arcs) >= 2:
        top_arcs = smooth_arcs[:10]
        # Exhaustive pairs of top longest arcs + randomized 3-arc & edge-pixel RANSAC
        for i in range(min(6, len(top_arcs))):
            for j in range(i + 1, min(8, len(top_arcs))):
                pts_ij = np.vstack((top_arcs[i], top_arcs[j]))
                if len(pts_ij) >= 8:
                    try:
                        raw_ellipses.append(canonical_ellipse_from_rotated_rect(cv2.fitEllipseDirect(pts_ij.astype(np.float32))))
                    except cv2.error:
                        pass
        long_pool = np.vstack(top_arcs[:8])
        if len(long_pool) >= 20:
            for _ in range(90):
                picks = rng.choice(len(long_pool), size=7, replace=False)
                sample = long_pool[picks].astype(np.float32)
                try:
                    raw_ellipses.append(canonical_ellipse_from_rotated_rect(cv2.fitEllipseDirect(sample)))
                except cv2.error:
                    pass

    # Source 3: Hough circles for near-overhead / outlined circular platforms
    min_r_hough = max(20, int(0.14 * min(sw, sh)))
    max_r_hough = max(min_r_hough + 10, int(0.60 * max(sw, sh)))
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=2.0,
        minDist=max(20, int(0.25 * min(sw, sh))),
        param1=max(35, int(90 / sensitivity)),
        param2=max(20, int(35 / sensitivity)),
        minRadius=min_r_hough,
        maxRadius=max_r_hough,
    )
    if circles is not None:
        for c in circles.reshape(-1, 3)[:4]:
            raw_ellipses.append((float(c[0]), float(c[1]), float(c[2]), float(c[2]), 0.0))

    # Source 4: Fallback geometric priors (initial_diameter_px or centered disk)
    r_fb = 0.5 * init_diam_s if init_diam_s else 0.38 * min(sw, sh)
    raw_ellipses.append((0.5 * (sw - 1), 0.5 * (sh - 1), r_fb, r_fb, 0.0))
    raw_ellipses.append((0.5 * (sw - 1), 0.5 * (sh - 1), 0.30 * min(sw, sh), 0.24 * min(sw, sh), 0.0))

    # Score, refine top candidates with inlier edge points, deduplicate, and scale back to full-res
    scored: list[tuple[float, tuple[float, float, float, float, float]]] = []
    edge_yx = np.argwhere(edges > 0)
    edge_xy_all = np.column_stack((edge_yx[:, 1], edge_yx[:, 0])).astype(np.float32) if len(edge_yx) else np.empty((0, 2), np.float32)

    for ell in raw_ellipses:
        sc = _score_ellipse_proposal(
            ell, dist_edge, gx, gy, gmag, g_f32, (sh, sw), init_diam_scaled=init_diam_s,
        )
        if sc > -1e8:
            scored.append((sc, ell))

    scored.sort(key=lambda item: item[0], reverse=True)
    # 1-pass gradient-normal inlier refit on top 12 raw proposals
    refined: list[tuple[float, tuple[float, float, float, float, float]]] = []
    for sc, ell in scored[:12]:
        refined.append((sc, ell))
        if len(edge_xy_all) >= 24:
            cx, cy, a, b, ang = ell
            th = math.radians(-ang)
            ct, st = math.cos(th), math.sin(th)
            dx = edge_xy_all[:, 0] - cx
            dy = edge_xy_all[:, 1] - cy
            u = dx * ct - dy * st
            v = dx * st + dy * ct
            radial = np.hypot(u / max(a, 1e-6), v / max(b, 1e-6))
            # Approx Euclidean distance to ellipse
            approx_dist = np.abs(radial - 1.0) * math.sqrt(a * b)
            near_mask = approx_dist <= max(3.0, 0.04 * b)
            if near_mask.sum() >= 18:
                near_pts = edge_xy_all[near_mask]
                nx_e = (u[near_mask] / (a * a)) * ct + (v[near_mask] / (b * b)) * st
                ny_e = -(u[near_mask] / (a * a)) * st + (v[near_mask] / (b * b)) * ct
                nn = np.hypot(nx_e, ny_e)
                ix = near_pts[:, 0].astype(int).clip(0, sw - 1)
                iy = near_pts[:, 1].astype(int).clip(0, sh - 1)
                dot = np.abs(gx[iy, ix] * nx_e + gy[iy, ix] * ny_e) / (np.maximum(gmag[iy, ix], 1e-6) * np.maximum(nn, 1e-6))
                inliers = near_pts[dot >= 0.65]
                if len(inliers) >= 16:
                    try:
                        ell_ref = canonical_ellipse_from_rotated_rect(cv2.fitEllipseDirect(inliers.astype(np.float32)))
                        sc_ref = _score_ellipse_proposal(
                            ell_ref, dist_edge, gx, gy, gmag, g_f32, (sh, sw), init_diam_scaled=init_diam_s,
                        )
                        if sc_ref > sc:
                            refined.append((sc_ref, ell_ref))
                    except cv2.error:
                        pass

    refined.sort(key=lambda item: item[0], reverse=True)
    selected_small: list[tuple[float, float, float, float, float]] = []
    for _sc, ell in refined:
        if any(_ellipse_similar(ell, prev) for prev in selected_small):
            continue
        selected_small.append(ell)
        if len(selected_small) >= max_proposals:
            break

    inv_s = 1.0 / actual_scale
    return [
        (ell[0] * inv_s, ell[1] * inv_s, ell[2] * inv_s, ell[3] * inv_s, ell[4])
        for ell in selected_small
    ]


def _propose_ellipses_from_hole_blobs(
    fields: RegistrationFields,
    config: MazeTemplateConfig,
    *,
    max_proposals: int = 3,
) -> list[tuple[float, float, float, float, float]]:
    """Propose outer platform ellipses by RANSAC-fitting ellipses directly to detected hole blobs.

    Bypasses confusing outer borders, double lips, shadows, or table rims by inferring the
    outer platform boundary from the elliptical ring of hole candidates scaled by ``1 / ring_radius``.
    """
    pot = fields.hole_potential_work
    h_w, w_w = pot.shape[:2]
    nms_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    local_max = cv2.dilate(pot, nms_kernel)
    pos_vals = pot[pot > 0.05]
    if pos_vals.size < 20:
        return []
    thr = max(0.30, min(0.55, float(np.percentile(pos_vals, 90.0))))
    peaks = (pot >= thr) & (pot >= local_max - 1e-6)
    peak_yx = np.argwhere(peaks)
    if len(peak_yx) < 8:
        return []

    scores = pot[peak_yx[:, 0], peak_yx[:, 1]].astype(np.float64)
    order = np.argsort(scores)[::-1][: max(50, 3 * config.num_holes)]
    pts = np.column_stack((peak_yx[order, 1], peak_yx[order, 0])).astype(np.float64)
    wts = scores[order]

    rng = np.random.default_rng(29)
    n_pts = len(pts)
    min_inliers = max(6, int(0.35 * config.num_holes))
    raw_scored: list[tuple[float, tuple[float, float, float, float, float]]] = []
    max_dim = float(max(w_w, h_w))

    for _ in range(150):
        idx = rng.choice(n_pts, size=6, replace=False)
        try:
            cx, cy, a, b, ang = canonical_ellipse_from_rotated_rect(
                cv2.fitEllipseDirect(pts[idx].astype(np.float32))
            )
        except cv2.error:
            continue
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(a) and math.isfinite(b) and math.isfinite(ang)):
            continue
        if a < 22.0 or b < 14.0 or b / max(a, 1e-6) < 0.25 or 2.0 * a > 1.55 * max_dim:
            continue
        if cx < -0.15 * w_w or cx > 1.15 * w_w or cy < -0.15 * h_w or cy > 1.15 * h_w:
            continue

        th = math.radians(-ang)
        ct, st = math.cos(th), math.sin(th)
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        u = dx * ct - dy * st
        v = dx * st + dy * ct
        radial = np.hypot(u / a, v / b)
        approx_d = np.abs(radial - 1.0) * math.sqrt(a * b)
        tol = max(3.5, min(14.0, 0.055 * b))
        inliers = approx_d <= tol
        n_in = int(inliers.sum())
        if n_in < min_inliers:
            continue

        in_ang = np.arctan2(v[inliers] / b, u[inliers] / a)
        sectors = np.unique(np.floor((in_ang + math.pi) / (math.pi / 4.0)).astype(int) % 8)
        if len(sectors) < 5:
            continue

        try:
            cx_r, cy_r, a_r, b_r, ang_r = canonical_ellipse_from_rotated_rect(
                cv2.fitEllipseDirect(pts[inliers].astype(np.float32))
            )
        except cv2.error:
            continue
        if b_r / max(a_r, 1e-6) < 0.25:
            continue

        outer_a = a_r / config.ring_radius
        outer_b = b_r / config.ring_radius
        if 2.0 * outer_a > 1.75 * max_dim:
            continue

        # Also check outer boundary edge agreement as a mild bonus so true rings outrank subsets
        b_pts, _ = _ellipse_points(cx_r, cy_r, outer_a, outer_b, ang_r, count=72)
        d_b, ok_b = _bilinear_sample(fields.dist_rim_work, b_pts, 99.0)
        b_cov = float(np.mean(d_b[ok_b] <= max(3.0, 0.04 * outer_b))) if ok_b.sum() >= 20 else 0.0

        sc = (
            float(wts[inliers].sum()) * (len(sectors) / 8.0)
            + 8.0 * b_cov
            - 0.25 * float(np.mean(approx_d[inliers]))
        )
        raw_scored.append((sc, (cx_r, cy_r, outer_a, outer_b, ang_r)))

    raw_scored.sort(key=lambda item: item[0], reverse=True)
    selected_w: list[tuple[float, float, float, float, float]] = []
    for _sc, ell in raw_scored:
        if any(_ellipse_similar(ell, prev) for prev in selected_w):
            continue
        selected_w.append(ell)
        if len(selected_w) >= max_proposals:
            break

    inv_s = 1.0 / fields.work_scale
    return [
        (ell[0] * inv_s, ell[1] * inv_s, ell[2] * inv_s, ell[3] * inv_s, ell[4])
        for ell in selected_w
    ]


# ---------------------------------------------------------------------------
# Stage B: Multi-Cue Perspective-Aware Candidate Hole Detection
# ---------------------------------------------------------------------------

def detect_hole_candidates(
    image: np.ndarray,
    platform_ellipse: tuple[float, float, float, float, float],
    config: MazeTemplateConfig,
    *,
    sensitivity: float = 1.0,
) -> np.ndarray:
    """Stage B: Detect candidate holes in affine-rectified disk space and map back to image.

    Returns (M, 4) float64 array of [x, y, radius_est, confidence_weight].
    """
    gray = _to_gray_uint8(image)
    (cx, cy, k1, k2, k12), _, _ = ellipse_to_affine_params(*platform_ellipse)
    e1, e2 = math.exp(k1), math.exp(k2)
    aff_norm_to_img = np.array([
        [e1, k12, cx],
        [0.0, e2, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    rect_size = 512
    extent = 1.12
    scale_rect = (rect_size - 1) / (2.0 * extent)
    t_norm_to_rect = np.array([
        [scale_rect, 0.0, 0.5 * (rect_size - 1)],
        [0.0, scale_rect, 0.5 * (rect_size - 1)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    t_img_to_rect = t_norm_to_rect @ np.linalg.inv(aff_norm_to_img)
    rect_img = cv2.warpAffine(
        gray,
        t_img_to_rect[:2],
        (rect_size, rect_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    rect_smooth = cv2.GaussianBlur(rect_img, (3, 3), 0.7)
    rect_f32 = rect_smooth.astype(np.float32)

    r0 = max(3.0, config.hole_radius * scale_rect)
    gx_r = cv2.Scharr(rect_f32, cv2.CV_32F, 1, 0) / 16.0
    gy_r = cv2.Scharr(rect_f32, cv2.CV_32F, 0, 1) / 16.0
    gmag_r = np.hypot(gx_r, gy_r)

    local_bg = cv2.GaussianBlur(rect_f32, (0, 0), sigmaX=max(2.0, 2.2 * r0))
    local_scale = cv2.GaussianBlur(np.abs(rect_f32 - local_bg), (0, 0), sigmaX=max(4.0, 4.0 * r0)) + 4.0
    z_dark_raw = np.maximum(0.0, local_bg - rect_f32) / local_scale
    z_dark = cv2.GaussianBlur(z_dark_raw, (0, 0), sigmaX=max(1.0, 0.48 * r0))

    # Matched annular rim-gradient filter across multiple hole scales (covers dark, bright, and rimmed holes)
    local_mean = cv2.GaussianBlur(rect_f32, (0, 0), sigmaX=max(5.0, 3.8 * r0))
    norm_g = gmag_r / (0.35 * local_mean + 8.0)
    z_ring = np.zeros_like(norm_g)
    for sc in (0.72, 1.0, 1.32):
        rr = max(2.2, sc * r0)
        kr = int(math.ceil(rr * 1.45))
        yy, xx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
        rad = np.hypot(xx, yy)
        ring_w = np.exp(-0.5 * ((rad - rr) / max(0.9, 0.27 * rr)) ** 2)
        ring_w /= max(ring_w.sum(), 1e-6)
        core_w = np.exp(-0.5 * (rad / max(0.9, 0.45 * rr)) ** 2)
        core_w /= max(core_w.sum(), 1e-6)
        resp = cv2.filter2D(norm_g, cv2.CV_32F, ring_w - 0.65 * core_w)
        z_ring = np.maximum(z_ring, resp * 4.8)

    score_map = np.maximum(0.70 * z_dark, 0.55 * z_dark + 0.55 * z_ring)

    # Mask valid disk annulus (also tolerating strong oblique inward shift near r >= 0.35)
    grid_y, grid_x = np.mgrid[0:rect_size, 0:rect_size]
    u_rect = (grid_x - 0.5 * (rect_size - 1)) / scale_rect
    v_rect = (grid_y - 0.5 * (rect_size - 1)) / scale_rect
    r_disk = np.hypot(u_rect, v_rect)
    annulus = (r_disk >= 0.32) & (r_disk <= 1.03)
    score_masked = np.where(annulus, score_map, 0.0).astype(np.float32)

    # Non-maximum suppression
    ang_spacing_px = 2.0 * math.pi * config.ring_radius * scale_rect / max(4, config.num_holes)
    nms_radius = max(3, int(round(min(1.6 * r0, 0.52 * ang_spacing_px))))
    nms_ksize = 2 * nms_radius + 1
    nms_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nms_ksize, nms_ksize))
    local_max = cv2.dilate(score_masked, nms_kernel)

    thr = max(0.75, 1.35 / sensitivity)
    peaks = (score_masked >= thr) & (score_masked >= local_max - 1e-6) & (score_masked > 0)
    peak_yx = np.argwhere(peaks)

    raw_cands_rect: list[tuple[float, float, float, float]] = []
    # Reject huge elongated/animal blobs using connected components on z_dark / score
    blob_mask = ((score_masked >= max(0.65, 0.65 * thr))).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(blob_mask)
    max_blob_area = 5.5 * math.pi * (max(3.5, 1.25 * r0) ** 2)

    for py, px in peak_yx:
        lbl = int(labels[py, px])
        area = float(stats[lbl, cv2.CC_STAT_AREA]) if lbl > 0 else math.pi * r0 * r0
        if lbl > 0 and area > max_blob_area:
            bw_w = float(stats[lbl, cv2.CC_STAT_WIDTH])
            bw_h = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            if max(bw_w, bw_h) > 5.0 * r0:
                continue
        sc_val = float(score_masked[py, px])
        r_est = max(2.5, min(2.0 * r0, math.sqrt(max(area, 4.0) / math.pi)))
        w_val = min(1.5, max(0.25, sc_val / 2.2))
        raw_cands_rect.append((float(px), float(py), float(r_est), w_val))

    # Add HoughCircles detections inside rectified view as complementary evidence
    hough = cv2.HoughCircles(
        rect_smooth,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(6.0, float(nms_ksize)),
        param1=max(30, int(80 / sensitivity)),
        param2=max(11, int(20 / sensitivity)),
        minRadius=max(2, int(round(0.45 * r0))),
        maxRadius=max(4, int(round(1.85 * r0))),
    )
    if hough is not None:
        for c in hough.reshape(-1, 3):
            hx, hy, hr = float(c[0]), float(c[1]), float(c[2])
            ix, iy = int(round(hx)), int(round(hy))
            if 0 <= ix < rect_size and 0 <= iy < rect_size and annulus[iy, ix]:
                raw_cands_rect.append((hx, hy, hr, 1.1))

    if not raw_cands_rect:
        return np.empty((0, 4), dtype=np.float64)

    # Sort descending by confidence weight, deduplicate within 0.60 * hole spacing in rectified space
    raw_cands_rect.sort(key=lambda item: item[3], reverse=True)
    dedup_dist = max(4.0, 0.55 * min(2.0 * r0, ang_spacing_px))
    kept_rect: list[tuple[float, float, float, float]] = []
    for item in raw_cands_rect:
        if any(math.hypot(item[0] - k[0], item[1] - k[1]) < dedup_dist for k in kept_rect):
            continue
        kept_rect.append(item)
        if len(kept_rect) >= max(80, 4 * config.num_holes):
            break

    # Map back to full-image coordinates via aff_norm_to_img @ inv(t_norm_to_rect)
    t_rect_to_img = aff_norm_to_img @ np.linalg.inv(t_norm_to_rect)
    rect_pts = np.array([[k[0], k[1]] for k in kept_rect], dtype=np.float64)
    img_pts = project_homography_points(rect_pts, t_rect_to_img)
    r_scale_avg = math.sqrt(math.exp(k1 + k2)) / scale_rect

    h_img, w_img = gray.shape[:2]
    out_rows = []
    for (ix, iy), (_, _, rr, wt) in zip(img_pts, kept_rect):
        if not (math.isfinite(ix) and math.isfinite(iy)):
            continue
        if ix < -10 or ix >= w_img + 10 or iy < -10 or iy >= h_img + 10:
            continue
        out_rows.append([float(ix), float(iy), float(max(2.0, rr * r_scale_avg)), float(wt)])
    return np.asarray(out_rows, dtype=np.float64) if out_rows else np.empty((0, 4), dtype=np.float64)


# ---------------------------------------------------------------------------
# Stage C: Global Geometric Registration & One-to-One Matching
# ---------------------------------------------------------------------------

def _match_candidates_one_to_one(
    projected_xy: np.ndarray,
    local_radii: np.ndarray,
    candidates: np.ndarray,
    *,
    gate_multiplier: float = 2.4,
) -> list[tuple[int, int]]:
    """Hungarian 1-to-1 correspondence between projected slots and detected candidates."""
    n = len(projected_xy)
    m = len(candidates)
    if n == 0 or m == 0:
        return []
    cand_xy = candidates[:, :2]
    diff = projected_xy[:, None, :] - cand_xy[None, :, :]
    dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
    norm_radii = np.maximum(local_radii[:, None], 2.5)
    norm_d = dists / norm_radii

    cost = np.full((n, m + n), 1e6, dtype=np.float64)
    valid = np.isfinite(norm_d) & (norm_d <= gate_multiplier)
    cost[:, :m] = np.where(valid, norm_d, 1e6)
    row_idx = np.arange(n)
    cost[row_idx, m + row_idx] = gate_multiplier + 1e-3

    r_ind, c_ind = linear_sum_assignment(cost)
    matches = []
    for r, c in zip(r_ind, c_ind):
        if c < m and valid[r, c]:
            matches.append((int(r), int(c)))
    return matches


def _candidate_distance_field(
    candidates_work: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    h, w = shape
    if not len(candidates_work):
        return np.full((h, w), 99.0, dtype=np.float32)
    pts = np.round(candidates_work[:, :2]).astype(int)
    mask = np.full((h, w), 255, dtype=np.uint8)
    valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if not valid.any():
        return np.full((h, w), 99.0, dtype=np.float32)
    mask[pts[valid, 1], pts[valid, 0]] = 0
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5)


def _generate_hypotheses_for_ellipse(
    ellipse: tuple[float, float, float, float, float],
    fields: RegistrationFields,
    candidates_full: np.ndarray,
    config: MazeTemplateConfig,
    options: RegistrationOptions,
) -> list[tuple[float, np.ndarray]]:
    """Vectorized Stage C.2 search over perspective boost & rotational phase."""
    s = fields.work_scale
    (cx, cy, k1, k2, k12), minor_disk, major_disk = ellipse_to_affine_params(
        ellipse[0] * s, ellipse[1] * s, ellipse[2] * s, ellipse[3] * s, ellipse[4],
    )
    e1, e2 = math.exp(k1), math.exp(k2)

    ratio_ba = min(1.0, ellipse[3] / max(ellipse[2], 1e-6))
    tilt_proxy = math.sqrt(max(0.0, 1.0 - ratio_ba * ratio_ba))

    # Boost grid along minor axis (both signs +/-) with fine step so tilt never skips a basin
    if ratio_ba > 0.92:
        par_vals = [-0.28, -0.18, -0.09, 0.0, 0.09, 0.18, 0.28]
        perp_vals = [-0.18, 0.0, 0.18]
    else:
        mag = max(0.28, min(0.76, 1.15 * tilt_proxy))
        pos_steps = np.linspace(0.08, mag, 7)
        par_vals = sorted(set([-float(v) for v in pos_steps] + [0.0] + [float(v) for v in pos_steps]))
        perp_vals = [-0.08 * mag, 0.0, 0.08 * mag]

    boost_mats = []
    boost_meta = []
    for bp in par_vals:
        for bo in perp_vals:
            vec = bp * minor_disk + bo * major_disk
            norm_b = float(np.linalg.norm(vec))
            if norm_b > 0.78:
                vec = vec * (0.78 / norm_b)
            ux, uy = beta_to_unconstrained(float(vec[0]), float(vec[1]))
            boost_mats.append(boost_matrix(float(vec[0]), float(vec[1])))
            boost_meta.append((ux, uy, bp))

    n_holes = config.num_holes
    step_phi = 2.0 * math.pi / n_holes
    n_phases = 12 if n_holes <= 60 else 10
    phases = list(np.linspace(0.0, step_phi, n_phases, endpoint=False))
    if options.initial_orientation_deg is not None:
        phases.append(math.radians(options.initial_orientation_deg) % step_phi)

    angles_h = config.phase_radians + np.arange(n_holes, dtype=np.float64) * step_phi
    u_base = config.ring_radius * np.column_stack((np.cos(angles_h), np.sin(angles_h)))
    hole_peri = np.array([
        [config.hole_radius, 0.0],
        [0.0, config.hole_radius],
        [-config.hole_radius, 0.0],
        [0.0, -config.hole_radius],
    ], dtype=np.float64)

    cand_work = candidates_full.copy()
    if len(cand_work):
        cand_work[:, :3] *= s
    dist_cand = _candidate_distance_field(cand_work, fields.gray_work.shape[:2])
    r_avg_w = math.sqrt(e1 * e2)
    r_est_work = max(2.8, r_avg_w * config.hole_radius)
    ang_spacing_w = 2.0 * math.pi * config.ring_radius * min(ellipse[2], ellipse[3]) * s / max(4, n_holes)
    max_cand_d = max(4.0, min(2.2 * r_est_work, 0.55 * ang_spacing_w))
    max_edge_d = max(3.5, min(1.8 * r_est_work, 0.45 * ang_spacing_w))

    h_w, w_w = fields.gray_work.shape[:2]
    all_hyp: list[tuple[float, float, np.ndarray]] = []  # (score, sign_tag, full_params)

    for scale_mult in (0.98, 1.0, 1.02):
        k1_s = k1 + math.log(scale_mult)
        k2_s = k2 + math.log(scale_mult)
        k12_s = k12 * scale_mult
        aff_s = np.array([[math.exp(k1_s), k12_s, cx], [0.0, math.exp(k2_s), cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        u_rot_all = []
        peri_rot_all = []
        for phi in phases:
            cp, sp = math.cos(phi), math.sin(phi)
            rm = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)
            u_r = u_base @ rm.T
            u_rot_all.append(u_r)
            peri_rot_all.append((u_r[:, None, :] + hole_peri[None, :, :]).reshape(-1, 2))
        u_rot_stack = np.stack(u_rot_all, axis=0)
        peri_rot_stack = np.stack(peri_rot_all, axis=0)

        u_h = np.concatenate([u_rot_stack, np.ones((len(phases), n_holes, 1))], axis=2)
        p_h = np.concatenate([peri_rot_stack, np.ones((len(phases), 4 * n_holes, 1))], axis=2)

        for b_mat, (ux, uy, bp) in zip(boost_mats, boost_meta):
            h_work = aff_s @ b_mat
            proj_c = np.einsum("ij,pnj->pni", h_work, u_h)
            in_z = np.abs(proj_c[:, :, 2]) > 1e-9
            cx_p = np.where(in_z, proj_c[:, :, 0] / np.where(in_z, proj_c[:, :, 2], 1.0), -100.0)
            cy_p = np.where(in_z, proj_c[:, :, 1] / np.where(in_z, proj_c[:, :, 2], 1.0), -100.0)
            xi = np.clip(np.round(cx_p), 0, w_w - 1).astype(np.intp)
            yi = np.clip(np.round(cy_p), 0, h_w - 1).astype(np.intp)
            in_frame = (cx_p >= 0.0) & (cx_p < w_w) & (cy_p >= 0.0) & (cy_p < h_w)

            dc = np.where(in_frame, np.minimum(dist_cand[yi, xi], max_cand_d) / max_cand_d, 1.0)
            ph = np.where(in_frame, fields.hole_potential_work[yi, xi], 0.0)

            proj_p = np.einsum("ij,pnj->pni", h_work, p_h)
            pz = np.abs(proj_p[:, :, 2]) > 1e-9
            px_p = np.where(pz, proj_p[:, :, 0] / np.where(pz, proj_p[:, :, 2], 1.0), -100.0)
            py_p = np.where(pz, proj_p[:, :, 1] / np.where(pz, proj_p[:, :, 2], 1.0), -100.0)
            pxi = np.clip(np.round(px_p), 0, w_w - 1).astype(np.intp)
            pyi = np.clip(np.round(py_p), 0, h_w - 1).astype(np.intp)
            pin = (px_p >= 0.0) & (px_p < w_w) & (py_p >= 0.0) & (py_p < h_w)
            de = np.where(pin, np.minimum(fields.dist_edge_fine[pyi, pxi], max_edge_d) / max_edge_d, 1.0)

            cand_hits = np.mean(np.maximum(0.0, 1.0 - dc * dc), axis=1)
            pot_hits = np.mean(ph, axis=1)
            edge_hits = np.mean(np.maximum(0.0, 1.0 - de * de), axis=1)
            total_sc = 2.0 * cand_hits + 1.3 * pot_hits + 1.6 * edge_hits - 0.04 * (ux * ux + uy * uy)

            best_p_idx = int(np.argmax(total_sc))
            phi_best = phases[best_p_idx]
            full_p = np.array([
                cx / s, cy / s,
                k1_s - math.log(s), k2_s - math.log(s), k12_s / s,
                ux, uy, phi_best,
            ], dtype=np.float64)
            all_hyp.append((float(total_sc[best_p_idx]), float(bp), full_p))

    all_hyp.sort(key=lambda item: item[0], reverse=True)
    picked: list[tuple[float, np.ndarray]] = []
    seen_pos, seen_neg, seen_zero = False, False, False
    for sc, bp, pvec in all_hyp:
        if bp > 0.05 and not seen_pos:
            picked.append((sc, pvec))
            seen_pos = True
        elif bp < -0.05 and not seen_neg:
            picked.append((sc, pvec))
            seen_neg = True
        elif abs(bp) <= 0.05 and not seen_zero:
            picked.append((sc, pvec))
            seen_zero = True
        elif len(picked) < 6:
            if all(np.linalg.norm(pvec[:5] - q[:5]) > 4.0 or abs(pvec[5] - q[5]) + abs(pvec[6] - q[6]) > 0.06 for _, q in picked):
                picked.append((sc, pvec))
        if len(picked) >= 6 and seen_pos and seen_neg and seen_zero:
            break
    return picked[:6]


def _refine_hypothesis_least_squares(
    init_params: np.ndarray,
    fields: RegistrationFields,
    candidates_work: np.ndarray,
    config: MazeTemplateConfig,
    options: RegistrationOptions,
    *,
    stage_a_params_work: np.ndarray | None = None,
    optimize_radii: bool = False,
    fine_rounds: int = 2,
) -> tuple[np.ndarray, MazeTemplateConfig, float]:
    """Run coarse-to-fine ICP-like Hungarian + soft_l1 least_squares optimization in work coords."""
    s = fields.work_scale
    params_w = np.array([
        init_params[0] * s, init_params[1] * s,
        init_params[2] + math.log(s), init_params[3] + math.log(s), init_params[4] * s,
        init_params[5], init_params[6], init_params[7],
    ], dtype=np.float64)

    n_holes = config.num_holes
    step_phi = 2.0 * math.pi / n_holes
    angles_h = config.phase_radians + np.arange(n_holes, dtype=np.float64) * step_phi
    cos_h, sin_h = np.cos(angles_h), np.sin(angles_h)

    outer_angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    outer_u = np.column_stack((np.cos(outer_angles), np.sin(outer_angles)))

    peri_angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    peri_cos, peri_sin = np.cos(peri_angles), np.sin(peri_angles)

    h_w, w_w = fields.gray_work.shape[:2]
    r_hole_ref_w = max(2.5, math.sqrt(math.exp(params_w[2] + params_w[3])) * config.hole_radius)
    r_maze_ref_w = max(12.0, math.sqrt(math.exp(params_w[2] + params_w[3])))

    cand_xy_w = candidates_work[:, :2] if len(candidates_work) else np.empty((0, 2), dtype=np.float64)
    cand_wt = np.sqrt(np.maximum(candidates_work[:, 3], 0.1)) if len(candidates_work) else np.empty(0, dtype=np.float64)

    ring_cur = float(config.ring_radius)
    hole_cur = float(config.hole_radius)

    def _run_round(
        p_start: np.ndarray,
        dist_edge_field: np.ndarray,
        dist_rim_field: np.ndarray,
        max_nfev: int,
        gate_mult: float,
        b_tol_scale: float,
        opt_r: bool,
        use_stage_a: bool = True,
    ) -> tuple[np.ndarray, float, float, float]:
        h_cur = params_to_homography(p_start)
        hole_u = ring_cur * np.column_stack((cos_h, sin_h))
        proj_h = project_homography_points(hole_u, h_cur)
        h_inv_diag = max(1.0, math.sqrt(math.exp(p_start[2] + p_start[3])))
        local_r = np.full(n_holes, max(2.5, h_inv_diag * hole_cur), dtype=np.float64)
        for k in range(n_holes):
            u_pt = hole_u[k]
            denom_k = abs(float(h_cur[2, 0] * u_pt[0] + h_cur[2, 1] * u_pt[1] + h_cur[2, 2]))
            local_r[k] = max(2.2, h_inv_diag * hole_cur / max(denom_k, 0.25))

        matches = _match_candidates_one_to_one(proj_h, local_r, candidates_work, gate_multiplier=gate_mult)
        match_slots = np.array([m[0] for m in matches], dtype=np.intp)
        match_cands = np.array([m[1] for m in matches], dtype=np.intp)

        pot_vals, pot_ok = _bilinear_sample(fields.hole_potential_work, proj_h, 0.0)
        use_pot_weight = 0.55 if (pot_ok.any() and float(np.percentile(pot_vals[pot_ok], 70)) > 0.22) else 0.15

        scale_bound = max(16.0, 0.22 * min(w_w, h_w))
        cx0, cy0 = float(p_start[0]), float(p_start[1])
        k1_0, k2_0, k12_0 = float(p_start[2]), float(p_start[3]), float(p_start[4])
        phi0 = float(p_start[7])

        min_r_w = max(16.0, 0.07 * min(w_w, h_w))
        max_r_w = 1.15 * max(w_w, h_w)
        k_floor = math.log(min_r_w)
        k_ceil = math.log(max_r_w)
        lb_k1 = max(min(k1_0, k_floor), k1_0 - 0.45)
        lb_k2 = max(min(k2_0, k_floor), k2_0 - 0.45)
        ub_k1 = min(max(k1_0, k_ceil), k1_0 + 0.45)
        ub_k2 = min(max(k2_0, k_ceil), k2_0 + 0.45)

        x0 = np.r_[p_start, ring_cur, hole_cur] if opt_r else p_start.copy()
        lb = np.array([cx0 - scale_bound, cy0 - scale_bound, lb_k1, lb_k2, k12_0 - 2.0 * math.exp(k1_0), -2.5, -2.5, phi0 - 0.35], dtype=np.float64)
        ub = np.array([cx0 + scale_bound, cy0 + scale_bound, ub_k1, ub_k2, k12_0 + 2.0 * math.exp(k1_0), 2.5, 2.5, phi0 + 0.35], dtype=np.float64)
        # Uniform pixel-displacement parameter scaling keeps Jacobian well-conditioned across px vs log/rad params
        x_scale = np.array([r_maze_ref_w, r_maze_ref_w, 1.0, 1.0, r_maze_ref_w, 1.0, 1.0, 1.0], dtype=np.float64)
        if opt_r:
            lb = np.r_[lb, max(0.35, ring_cur - 0.08), max(0.01, 0.55 * hole_cur)]
            ub = np.r_[ub, min(0.96, ring_cur + 0.08), min(0.20, 1.65 * hole_cur)]
            x_scale = np.r_[x_scale, 0.2, 0.05]

        bw_sqrt = math.sqrt(options.boundary_weight)
        hw_sqrt = math.sqrt(options.hole_weight)
        iw_sqrt = math.sqrt(options.image_weight)
        rw_sqrt = math.sqrt(options.regularization_weight)

        anchored = use_stage_a and (stage_a_params_work is not None)
        anchor_k1 = stage_a_params_work[2] if anchored else k1_0
        anchor_k2 = stage_a_params_work[3] if anchored else k2_0
        anchor_cx = stage_a_params_work[0] if anchored else cx0
        anchor_cy = stage_a_params_work[1] if anchored else cy0
        k_anchor_w = 0.45 if anchored else 0.18
        c_anchor_w = 0.30 if anchored else 0.12

        n_outer = len(outer_u)
        n_peri = len(peri_cos)
        b_norm_px = max(2.2, b_tol_scale * r_maze_ref_w)

        def residuals(vec: np.ndarray) -> np.ndarray:
            pv = vec[:8]
            rr = float(vec[8]) if opt_r else ring_cur
            hr = float(vec[9]) if opt_r else hole_cur
            h_mat = params_to_homography(pv)

            # 1. Outer platform boundary edge distance
            b_xy = project_homography_points(outer_u, h_mat)
            d_b, ok_b = _bilinear_sample(dist_rim_field, b_xy, 0.0)
            res_b = np.where(ok_b, d_b / b_norm_px, 0.0) * (bw_sqrt / math.sqrt(n_outer))

            # 2. One-to-one matched hole candidate residuals
            h_centers_u = rr * np.column_stack((cos_h, sin_h))
            proj_c = project_homography_points(h_centers_u, h_mat)
            if len(match_slots):
                diff_m = proj_c[match_slots] - cand_xy_w[match_cands]
                w_m = cand_wt[match_cands] * (hw_sqrt / math.sqrt(max(1, n_holes)))
                res_m = (diff_m / r_hole_ref_w) * w_m[:, None]
                res_m = res_m.ravel()
            else:
                res_m = np.empty(0, dtype=np.float64)

            # 3. Direct hole-perimeter edge alignment + center hole potential
            px_u = h_centers_u[:, 0:1] + hr * peri_cos[None, :]
            py_u = h_centers_u[:, 1:2] + hr * peri_sin[None, :]
            peri_u = np.column_stack((px_u.ravel(), py_u.ravel()))
            peri_xy = project_homography_points(peri_u, h_mat)
            d_p, ok_p = _bilinear_sample(dist_edge_field, peri_xy, 0.0)
            res_peri = np.where(ok_p, d_p / r_hole_ref_w, 0.0) * (iw_sqrt / math.sqrt(n_holes * n_peri))

            p_pot, ok_pot = _bilinear_sample(fields.hole_potential_work, proj_c, 0.0)
            res_pot = np.where(ok_pot, 1.0 - p_pot, 0.5) * (iw_sqrt * use_pot_weight / math.sqrt(n_holes))

            # 4. Gentle geometric plausibility regularizers (do not fight legitimate oblique tilt)
            reg = np.array([
                0.06 * pv[5],
                0.06 * pv[6],
                k_anchor_w * (pv[2] - anchor_k1),
                k_anchor_w * (pv[3] - anchor_k2),
                c_anchor_w * (pv[0] - anchor_cx) / max(r_maze_ref_w, 1.0),
                c_anchor_w * (pv[1] - anchor_cy) / max(r_maze_ref_w, 1.0),
                0.06 * (pv[2] - pv[3]),
            ], dtype=np.float64) * rw_sqrt

            return np.concatenate([res_b, res_m, res_peri, res_pot, reg])

        sol = least_squares(
            residuals,
            x0,
            bounds=(lb, ub),
            x_scale=x_scale,
            loss="soft_l1",
            f_scale=0.45,
            max_nfev=max_nfev,
            ftol=1e-4,
            xtol=1e-4,
        )
        p_out = sol.x[:8].copy()
        rr_out = float(sol.x[8]) if opt_r else ring_cur
        hr_out = float(sol.x[9]) if opt_r else hole_cur
        return p_out, rr_out, hr_out, float(sol.cost)

    # Coarse ICP/Hungarian pass on blurred edge field
    final_cost = float("inf")
    for _ in range(2):
        params_w, _, _, final_cost = _run_round(
            params_w, fields.dist_edge_coarse, fields.dist_rim_work,
            max_nfev=120, gate_mult=2.5, b_tol_scale=0.025, opt_r=False, use_stage_a=True,
        )
    # Fine pass on crisp edge field; release Stage A anchor on final round(s) so imperfect
    # initial ellipses do not pull the converged model away from true hole/rim evidence.
    for r_i in range(max(0, fine_rounds)):
        opt_r_now = optimize_radii and (r_i == fine_rounds - 1)
        keep_anchor = (fine_rounds <= 1) or (r_i < fine_rounds - 1)
        params_w, ring_cur, hole_cur, final_cost = _run_round(
            params_w, fields.dist_edge_fine, fields.dist_rim_work,
            max_nfev=180, gate_mult=1.8 if r_i > 0 else 2.2, b_tol_scale=0.015,
            opt_r=opt_r_now, use_stage_a=keep_anchor,
        )

    params_full = np.array([
        params_w[0] / s, params_w[1] / s,
        params_w[2] - math.log(s), params_w[3] - math.log(s), params_w[4] / s,
        params_w[5], params_w[6], params_w[7],
    ], dtype=np.float64)
    new_cfg = MazeTemplateConfig(
        num_holes=config.num_holes,
        ring_radius=ring_cur,
        hole_radius=hole_cur,
        phase_radians=config.phase_radians,
        reference_slot=config.reference_slot,
        numbering_direction=config.numbering_direction,
    )
    return params_full, new_cfg, final_cost


# ---------------------------------------------------------------------------
# Stage D: Optional Bounded Local Hole Refinement
# ---------------------------------------------------------------------------

def _ellipse_matrix_and_normals(
    r_geom: float,
    e1: float,
    e2: float,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map unit-circle directions (cos_t, sin_t) to relative ellipse points and outward unit normals.

    Uses the singularity-free symmetric matrix exponential ``M = r_geom * expm([[e1, e2], [e2, -e1]])``
    so the mapping is C-infinity smooth across circles (e1 = e2 = 0) and all angles.
    """
    eps = math.hypot(e1, e2)
    c_e = math.cosh(eps)
    sh_over_e = math.sinh(eps) / eps if eps > 1e-8 else 1.0 + eps * eps / 6.0

    m00 = r_geom * (c_e + sh_over_e * e1)
    m01 = r_geom * (sh_over_e * e2)
    m11 = r_geom * (c_e - sh_over_e * e1)
    rel_pts = np.column_stack((m00 * cos_t + m01 * sin_t, m01 * cos_t + m11 * sin_t))

    # Since M is symmetric positive-definite, outward normal is parallel to M^{-1} u ~ expm(-S) u
    inv_s = -sh_over_e
    nx_raw = (c_e + inv_s * e1) * cos_t + (inv_s * e2) * sin_t
    ny_raw = (inv_s * e2) * cos_t + (c_e - inv_s * e1) * sin_t
    n_len = np.maximum(1e-9, np.hypot(nx_raw, ny_raw))
    normals = np.column_stack((nx_raw / n_len, ny_raw / n_len))
    return rel_pts, normals


def _propose_local_blob_ellipse(
    gray_patch: np.ndarray,
    in_plat_patch: np.ndarray,
    x0: int,
    y0: int,
    cx_glob: float,
    cy_glob: float,
    cx_seed: float,
    cy_seed: float,
    r_glob: float,
    max_shift: float,
    max_aspect: float,
) -> tuple[tuple[float, float, float, float, float] | None, float, bool]:
    """Propose a local ellipse directly from a dark/bright hole blob masked inside the platform.

    Returns ``(ellipse_or_None, polarity, occluded_by_large_blob)`` where ``polarity`` is
    ``+1.0`` for dark holes on a lighter platform, ``-1.0`` for bright holes on a darker
    platform, or ``0.0`` when intensity contrast is ambiguous/hollow.
    """
    ph, pw = gray_patch.shape[:2]
    yy, xx = np.mgrid[y0 : y0 + ph, x0 : x0 + pw]
    r_seed = np.hypot(xx - cx_seed, yy - cy_seed)
    valid = in_plat_patch & (r_seed <= max(1.85 * r_glob, r_glob + max_shift + 4.0))
    if int(valid.sum()) < 24:
        return None, 0.0, False

    vals = gray_patch[valid].astype(np.float64)
    p_hi = float(np.percentile(vals, 88.0))
    p_lo = float(np.percentile(vals, 8.0))
    if p_hi - p_lo < 18.0:
        return None, 0.0, False

    # Compare outer local platform annulus against inner search region to determine hole polarity
    outer_ring = in_plat_patch & (r_seed >= 1.15 * r_glob) & (r_seed <= 2.0 * r_glob)
    inner_disk = in_plat_patch & (r_seed <= max(0.85 * r_glob, max_shift + 0.35 * r_glob))
    if int(outer_ring.sum()) < 10 or int(inner_disk.sum()) < 10:
        return None, 0.0, False
    plat_med = float(np.median(gray_patch[outer_ring]))
    in_vals = gray_patch[inner_disk]
    dark_gap = plat_med - float(np.percentile(in_vals, 15.0))
    bright_gap = float(np.percentile(in_vals, 85.0)) - plat_med
    if dark_gap >= bright_gap and dark_gap >= 16.0:
        polarity = 1.0
        thr = 0.5 * (plat_med + float(np.percentile(in_vals, 10.0)))
        bw = ((gray_patch < thr) & valid).astype(np.uint8) * 255
    elif bright_gap > dark_gap and bright_gap >= 16.0:
        polarity = -1.0
        thr = 0.5 * (plat_med + float(np.percentile(in_vals, 90.0)))
        bw = ((gray_patch > thr) & valid).astype(np.uint8) * 255
    else:
        return None, 0.0, False

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, polarity, False

    min_area = 0.14 * math.pi * (r_glob ** 2)
    max_area = 2.10 * math.pi * (r_glob ** 2)
    min_axis = max(2.0, 0.40 * r_glob)
    max_axis = 1.55 * r_glob

    best_dist = float("inf")
    best_ell: tuple[float, float, float, float, float] | None = None
    occluded = False

    for cnt in contours:
        if len(cnt) < 8:
            continue
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        # Detect large/irregular occluding blobs (e.g. an animal covering the hole)
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        mcx = x0 + m["m10"] / m["m00"]
        mcy = y0 + m["m01"] / m["m00"]
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / max(hull_area, 1e-6)
        if area > max_area:
            # Check if this oversized blob actually overlaps the hole seed (animal over hole)
            if cv2.pointPolygonTest(cnt, (float(cx_seed - x0), float(cy_seed - y0)), True) > -0.35 * r_glob:
                occluded = True
            continue
        if solidity < 0.84:
            if math.hypot(mcx - cx_seed, mcy - cy_seed) <= 1.15 * r_glob and area > 0.75 * math.pi * r_glob * r_glob:
                occluded = True
            continue

        try:
            cx_e, cy_e, a_e, b_e, ang_e = canonical_ellipse_from_rotated_rect(
                cv2.fitEllipseDirect(cnt.astype(np.float32))
            )
        except cv2.error:
            continue
        cx_e += x0
        cy_e += y0
        if not (math.isfinite(cx_e) and math.isfinite(cy_e) and math.isfinite(a_e) and math.isfinite(b_e) and math.isfinite(ang_e)):
            continue
        if b_e < min_axis or a_e > max_axis or a_e / max(b_e, 1e-6) > max_aspect:
            continue
        ell_area = math.pi * a_e * b_e
        fill_ratio = area / max(ell_area, 1e-6)
        if not (0.80 <= fill_ratio <= 1.15):
            continue
        if math.hypot(cx_e - cx_glob, cy_e - cy_glob) > max(2.5, 1.15 * max_shift):
            continue
        d_seed = math.hypot(cx_e - cx_seed, cy_e - cy_seed)
        if d_seed < best_dist:
            best_dist = d_seed
            best_ell = (cx_e, cy_e, a_e, b_e, ang_e)

    return best_ell, polarity, occluded


def _propose_local_edge_ellipse(
    edges_patch: np.ndarray,
    gx_patch: np.ndarray,
    gy_patch: np.ndarray,
    gmag_patch: np.ndarray,
    x0: int,
    y0: int,
    cx_glob: float,
    cy_glob: float,
    cx_init: float,
    cy_init: float,
    a0: float,
    b0: float,
    r_glob: float,
    max_shift: float,
    max_aspect: float,
    *,
    polarity: float = 0.0,
) -> tuple[float, float, float, float, float] | None:
    """Propose an initial local ellipse from platform-masked radial-gradient-aligned rim edges."""
    ey, ex = np.nonzero(edges_patch)
    if len(ex) < 12:
        return None

    px = ex.astype(np.float64) + x0
    py = ey.astype(np.float64) + y0
    rx = px - cx_init
    ry = py - cy_init
    rdist = np.hypot(rx, ry)
    r_min = max(2.0, 0.38 * min(b0, r_glob))
    r_max = 1.55 * max(a0, r_glob)
    in_band = (rdist >= r_min) & (rdist <= r_max)
    if int(in_band.sum()) < 12:
        return None

    px, py, rx, ry, rdist = px[in_band], py[in_band], rx[in_band], ry[in_band], rdist[in_band]
    ix = ex[in_band]
    iy = ey[in_band]
    gxv = gx_patch[iy, ix].astype(np.float64)
    gyv = gy_patch[iy, ix].astype(np.float64)
    gmv = gmag_patch[iy, ix].astype(np.float64)
    signed_cos = (gxv * rx + gyv * ry) / np.maximum(gmv * rdist, 1e-6)
    cos_align = (polarity * signed_cos) if polarity != 0.0 else np.abs(signed_cos)
    keep = (gmv >= 6.0) & (cos_align >= 0.50)
    if int(keep.sum()) < 10:
        return None

    pts = np.column_stack((px[keep], py[keep])).astype(np.float32)
    # Require angular coverage across at least 3 quadrants so an open arc/bar cannot dominate
    angs = np.arctan2(ry[keep], rx[keep])
    quads = np.unique(np.floor((angs + math.pi) / (0.5 * math.pi)).astype(int) % 4)
    if len(quads) < 3:
        return None

    try:
        cx_e, cy_e, a_e, b_e, ang_e = canonical_ellipse_from_rotated_rect(cv2.fitEllipseDirect(pts))
    except cv2.error:
        return None

    if not (math.isfinite(cx_e) and math.isfinite(cy_e) and math.isfinite(a_e) and math.isfinite(b_e) and math.isfinite(ang_e)):
        return None
    if b_e < max(2.0, 0.40 * r_glob) or a_e > 1.55 * r_glob or a_e / max(b_e, 1e-6) > max_aspect:
        return None
    if math.hypot(cx_e - cx_glob, cy_e - cy_glob) > max(2.5, 1.25 * max_shift):
        return None
    return cx_e, cy_e, a_e, b_e, ang_e


def _hole_residual(hole: dict[str, Any], result: MazeRegistrationResult) -> np.ndarray | None:
    """Undo perspective on the entire contour, then express the fit in template hole radii."""
    pts = project_homography_points(hole["contour"], result.homography_image_to_norm)
    pts = (pts - hole["normalized_center"]) / result.template.hole_radius
    if not np.isfinite(pts).all():
        return None
    try:
        x, y, a, b, angle = canonical_ellipse_from_rotated_rect(cv2.fitEllipse(pts.astype(np.float32)))
    except cv2.error:
        return None
    if not np.isfinite([x, y, a, b, angle]).all() or b <= 0:
        return None
    # Double angles avoid the 0/180 degree wrap. Circles have zero anisotropy.
    e = 0.5 * math.log(a / b)
    t = math.radians(2.0 * angle)
    return np.array([x, y, 0.5 * math.log(a * b), e * math.cos(t), e * math.sin(t)])


def _project_hole_residual(
    residual: np.ndarray, hole: dict[str, Any], result: MazeRegistrationResult,
    max_ratio: float,
) -> LocalHoleCorrection | None:
    """Project a neighbour estimate back into the camera, subject to the local fit bounds."""
    x, y, log_r, e1, e2 = residual
    angles = np.arange(48) * (2.0 * math.pi / 48)
    offsets, _ = _ellipse_matrix_and_normals(math.exp(log_r), e1, e2, np.cos(angles), np.sin(angles))
    pts = hole["normalized_center"] + result.template.hole_radius * (offsets + [x, y])
    contour = project_homography_points(pts, result.homography_norm_to_image)
    if not np.isfinite(contour).all():
        return None
    try:
        cx, cy, a, b, angle = canonical_ellipse_from_rotated_rect(cv2.fitEllipse(contour.astype(np.float32)))
    except cv2.error:
        return None
    dx, dy = cx - hole["center"][0], cy - hole["center"][1]
    r = max(3.0, hole["mean_radius"])
    w, h = result.image_size
    if not (2 <= cx < w - 2 and 2 <= cy < h - 2 and math.hypot(dx, dy) <= max_ratio * r
            and max(2.0, 0.42 * r) <= b <= a <= 1.55 * r
            and a / b <= max(2.5, 1.65 * hole["semi_major"] / hole["semi_minor"])):
        return None
    return LocalHoleCorrection(
        slot_index=hole["slot_index"], dx=dx, dy=dy, radius_scale=0.5 * (a + b) / r,
        semi_major=a, semi_minor=b, major_axis_angle_deg=angle, source="inferred_local",
    )


def _replace_radius_outliers(
    result: MazeRegistrationResult, projections: list[dict[str, Any]],
    corrections: dict[int, LocalHoleCorrection], max_ratio: float,
) -> None:
    """Replace anomalous automatic fits using two consistent, measured neighbours."""
    n = result.template.num_holes
    global_holes = {h["slot_index"]: h for h in projections}
    measured = {}
    for slot, corr in corrections.items():
        if corr.source == "auto_local":
            residual = _hole_residual(_apply_local_to_ellipse(global_holes[slot], corr), result)
            if residual is not None:
                measured[slot] = residual
    if len(measured) < max(5, math.ceil(n / 2)):
        return

    # Compare log semi-axes, equivalent radius and aspect ratio in the maze
    # plane. The ratio floors protect ordinary variation in the fitted lip
    # even when most openings on the ring are nearly identical.
    features = {}
    for slot, v in measured.items():
        e = math.hypot(v[3], v[4])
        features[slot] = np.array([v[2] + e, v[2] - e, v[2], 2 * e])
    values = np.stack(list(features.values()))
    median = np.median(values, axis=0)
    spread = 4.5 * 1.4826 * np.median(np.abs(values - median), axis=0)
    radius_limits = np.maximum(np.log([1.5, 1.5, 1.35]), spread[:3])
    major_limit = max(math.log(1.35), spread[0])
    aspect_limit = max(math.log(1.5), spread[3])

    def stretched(delta: np.ndarray) -> bool:
        # A fit spanning a hole and the mouse can grow along the body while
        # shrinking across it, leaving the equivalent radius nearly unchanged.
        return delta[0] > major_limit and delta[3] > aspect_limit

    outliers = {
        i for i, f in features.items()
        if stretched(f - median) or np.any(np.abs(f[:3] - median[:3]) > radius_limits)
    }

    for slot in outliers:
        first, second = (slot - 1) % n, (slot + 1) % n
        # A lingering mouse can also hide the next opening completely. Only
        # for a stretched fit, use the two consecutive holes on the clear side.
        # Never bridge a manual fit, fill a gap or borrow an inferred ellipse.
        one_sided = first not in corrections or second not in corrections
        if first not in corrections:
            first = (slot + 2) % n
        elif second not in corrections:
            second = (slot - 2) % n
        if any(i not in measured or i in outliers for i in (first, second)):
            continue
        if np.any(np.abs(features[first][:3] - features[second][:3]) > math.log(1.15)):
            continue
        # Require the same anomaly against the ring and both donors.
        deltas = features[slot] - np.stack([median, features[first], features[second]])
        radius_outlier = not one_sided and np.any(np.all(np.abs(deltas[:, :3]) > radius_limits, axis=0))
        shape_outlier = all(stretched(d) for d in deltas)
        if not (radius_outlier or shape_outlier):
            continue
        a, b = measured[first], measured[second]
        if np.linalg.norm(a[:2] - b[:2]) > 0.35 or np.linalg.norm(a[3:] - b[3:]) > 0.18:
            continue
        inferred = _project_hole_residual((a + b) / 2, global_holes[slot], result, max_ratio)
        if inferred is not None:
            corrections[slot] = inferred


def refine_holes_locally(
    image: np.ndarray,
    result: MazeRegistrationResult,
    *,
    hole_ids: list[int] | None = None,
    max_offset_ratio: float | None = None,
    fit_ellipse: bool = True,
    target_hints: dict[int, tuple[float, float]] | None = None,
) -> MazeRegistrationResult:
    """Refine individual holes locally without altering the global homography H.

    When ``fit_ellipse=True`` (the default), each supported hole is upgraded from
    its globally projected circular-template contour to a bounded local 5-DOF
    ellipse ``(dx, dy, semi_major, semi_minor, major_axis_angle_deg)`` to
    compensate for radial/tangential lens distortion and local rim deviations.
    Outer platform boundary edges are masked out in normalized disk coordinates
    to avoid fitting the platform rim. Extreme radii and unusually stretched
    openings can be replaced by a projection from two agreeing neighbours.
    Manual fits and targeted refits are independent of this check.
    """
    gray = _to_gray_uint8(image)
    cfg = result.template
    h_mat = result.homography_norm_to_image
    h_inv = result.homography_image_to_norm
    edges, gmag, gx, gy = _contrast_normalized_edges(gray, result.options.sensitivity)
    h_img, w_img = gray.shape[:2]

    max_ratio = result.options.local_max_offset_ratio if max_offset_ratio is None else float(max_offset_ratio)
    target_ids = list(range(cfg.num_holes)) if hole_ids is None else [int(i) for i in hole_ids]
    hints = target_hints or {}
    full_ring = fit_ellipse and set(target_ids) == set(range(cfg.num_holes))
    new_local = dict(result.local_corrections)
    if full_ring:
        # A previous automatic fit may be from a different frame or background.
        new_local = {i: c for i, c in new_local.items() if c.source == "manual_local"}

    # Mask out outer platform boundary edges beyond the midpoint between the hole ring and outer rim
    r_cut = min(
        0.985,
        max(cfg.ring_radius + 1.35 * cfg.hole_radius, 0.5 * (cfg.ring_radius + cfg.hole_radius + 1.0)),
    )

    proj = compute_projected_geometry(cfg, h_mat, None)
    global_holes = {item["hole_id"]: item for item in proj["global_holes"]}
    n_peri = 24 if fit_ellipse else 16
    peri_angles = np.linspace(0.0, 2.0 * math.pi, n_peri, endpoint=False)
    cos_p, sin_p = np.cos(peri_angles), np.sin(peri_angles)

    for hid in target_ids:
        g_item = global_holes.get(hid)
        if g_item is None:
            continue
        slot_idx = int(g_item["slot_index"])
        if full_ring and slot_idx in new_local and hid not in hints:
            continue
        cx, cy = float(g_item["center"][0]), float(g_item["center"][1])
        r_glob = max(3.0, float(g_item["mean_radius"]))
        a_loc = max(3.0, float(g_item["semi_major"]))
        b_loc = max(3.0, float(g_item["semi_minor"]))
        ang_deg0 = float(g_item["major_axis_angle_deg"]) % 180.0
        ang_rad = math.radians(ang_deg0)
        ct, st = math.cos(ang_rad), math.sin(ang_rad)
        contour_rel = np.column_stack((a_loc * cos_p * ct - b_loc * sin_p * st,
                                       a_loc * cos_p * st + b_loc * sin_p * ct))

        if cx < 2 or cx >= w_img - 2 or cy < 2 or cy >= h_img - 2:
            continue

        max_shift = max_ratio * r_glob
        cx_seed, cy_seed = cx, cy
        if hid in hints:
            hx, hy = float(hints[hid][0]), float(hints[hid][1])
            if math.isfinite(hx) and math.isfinite(hy):
                hint_d = math.hypot(hx - cx, hy - cy)
                if hint_d <= 1.35 * r_glob:
                    cx_seed, cy_seed = hx, hy
                    max_shift = max(max_shift, min(1.35 * r_glob, hint_d + 0.50 * r_glob))

        rad_win = int(math.ceil(2.2 * max(a_loc, r_glob) + max_shift + 4.0))
        x0 = max(0, int(math.floor(cx_seed)) - rad_win)
        x1 = min(w_img, int(math.ceil(cx_seed)) + rad_win + 1)
        y0 = max(0, int(math.floor(cy_seed)) - rad_win)
        y1 = min(h_img, int(math.ceil(cy_seed)) + rad_win + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue

        # Mask out outer platform rim pixels inside this hole's local patch
        yy_p, xx_p = np.mgrid[y0:y1, x0:x1]
        pts_norm = project_homography_points(
            np.column_stack((xx_p.ravel(), yy_p.ravel())), h_inv
        ).reshape(xx_p.shape + (2,))
        r_norm_patch = np.hypot(pts_norm[:, :, 0], pts_norm[:, :, 1])
        in_plat_patch = np.isfinite(r_norm_patch) & (r_norm_patch <= r_cut)

        gray_patch = gray[y0:y1, x0:x1]
        edges_patch = np.where(in_plat_patch, edges[y0:y1, x0:x1], 0).astype(np.uint8)
        gmag_patch = np.where(in_plat_patch, gmag[y0:y1, x0:x1], 0.0).astype(np.float32)
        gx_patch = np.where(in_plat_patch, gx[y0:y1, x0:x1], 0.0).astype(np.float32)
        gy_patch = np.where(in_plat_patch, gy[y0:y1, x0:x1], 0.0).astype(np.float32)

        dist_edge_patch = (
            cv2.distanceTransform((edges_patch == 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
            if np.any(edges_patch)
            else np.full(edges_patch.shape, 50.0, dtype=np.float32)
        )

        max_aspect = max(2.5, 1.65 * (a_loc / b_loc))
        blob_prop, polarity, occluded = _propose_local_blob_ellipse(
            gray_patch, in_plat_patch, x0, y0, cx, cy, cx_seed, cy_seed, r_glob, max_shift, max_aspect,
        )
        if occluded and blob_prop is None:
            continue

        # Verify meaningful image evidence exists within the hole's local search neighborhood
        search_mask = in_plat_patch & (np.hypot(xx_p - cx_seed, yy_p - cy_seed) <= r_glob + max_shift + 2.0)
        if blob_prop is None:
            if not np.any(edges_patch[search_mask]):
                continue
            if float(np.percentile(gmag_patch[search_mask], 90.0)) < 8.0:
                continue

        offset_xy = np.array([float(x0), float(y0)], dtype=np.float64)
        peri_edge_d, ok_init = _bilinear_sample(dist_edge_patch, contour_rel + np.array([cx, cy]) - offset_xy, 99.0)
        med_edge_before = float(np.median(peri_edge_d[ok_init])) if ok_init.any() else 99.0

        # 2D coarse grid search inside bounded neighborhood (centered on seed)
        best_cost = float("inf")
        best_dx, best_dy = cx_seed - cx, cy_seed - cy
        dx_lo, dx_hi = max(-max_shift, (cx_seed - cx) - 0.85 * max_shift), min(max_shift, (cx_seed - cx) + 0.85 * max_shift)
        dy_lo, dy_hi = max(-max_shift, (cy_seed - cy) - 0.85 * max_shift), min(max_shift, (cy_seed - cy) + 0.85 * max_shift)
        for dx in np.linspace(dx_lo, dx_hi, 5):
            for dy in np.linspace(dy_lo, dy_hi, 5):
                if math.hypot(dx, dy) > max_shift + 1e-6:
                    continue
                pts = contour_rel + np.array([cx + dx, cy + dy]) - offset_xy
                dv, ok = _bilinear_sample(dist_edge_patch, pts, 99.0)
                if ok.sum() < max(8, n_peri // 2):
                    continue
                c_val = float(np.mean(np.minimum(dv[ok], r_glob) ** 2)) + 0.04 * (dx * dx + dy * dy)
                if c_val < best_cost:
                    best_cost = c_val
                    best_dx, best_dy = float(dx), float(dy)

        if not fit_ellipse:
            def res_fn_3dof(v: np.ndarray) -> np.ndarray:
                dx, dy, rsc = float(v[0]), float(v[1]), float(v[2])
                pts = contour_rel * rsc + np.array([cx + dx, cy + dy]) - offset_xy
                dv, ok = _bilinear_sample(dist_edge_patch, pts, r_glob)
                err = np.where(ok, dv / r_glob, 1.0)
                reg = np.array([0.20 * dx / r_glob, 0.20 * dy / r_glob, 0.30 * (rsc - 1.0)])
                return np.concatenate([err, reg])

            sol = least_squares(
                res_fn_3dof,
                np.array([best_dx, best_dy, 1.0]),
                bounds=([-max_shift, -max_shift, 0.75], [max_shift, max_shift, 1.25]),
                loss="soft_l1",
                f_scale=0.35,
                max_nfev=40,
            )
            dx_f, dy_f, sc_f = map(float, sol.x)
            sh = math.hypot(dx_f, dy_f)
            if sh > max_shift:
                dx_f *= max_shift / sh
                dy_f *= max_shift / sh
            new_local[slot_idx] = LocalHoleCorrection(
                slot_index=slot_idx,
                dx=dx_f,
                dy=dy_f,
                radius_scale=sc_f,
                source="manual_local" if hid in hints else "auto_local",
            )
            continue

        # Bounded 5-DOF local ellipse refinement in singularity-free (dx, dy, s, e1, e2) space
        r0_geom = math.sqrt(a_loc * b_loc)
        eps0 = 0.5 * math.log(a_loc / b_loc)
        e1_0 = eps0 * math.cos(2.0 * ang_rad)
        e2_0 = eps0 * math.sin(2.0 * ang_rad)
        max_delta_eps = 0.48

        lb = np.array([-max_shift, -max_shift, -0.45, e1_0 - max_delta_eps, e2_0 - max_delta_eps], dtype=np.float64)
        ub = np.array([max_shift, max_shift, 0.35, e1_0 + max_delta_eps, e2_0 + max_delta_eps], dtype=np.float64)
        x_scale = np.array([r_glob, r_glob, 0.25, 0.25, 0.25], dtype=np.float64)

        def res_fn_ellipse(v: np.ndarray) -> np.ndarray:
            dx, dy, s_val, e1_val, e2_val = map(float, v)
            r_g = r0_geom * math.exp(s_val)
            rel_pts, normals = _ellipse_matrix_and_normals(r_g, e1_val, e2_val, cos_p, sin_p)
            pts_patch = rel_pts + np.array([cx + dx, cy + dy]) - offset_xy

            dv, ok = _bilinear_sample(dist_edge_patch, pts_patch, r_glob)
            err_d = np.where(ok, dv / r_glob, 1.0)

            # Polarity-aware gradient-normal alignment locks onto true hole rim and rejects opposite-sign edges
            gxv, _ = _bilinear_sample(gx_patch, pts_patch, 0.0)
            gyv, _ = _bilinear_sample(gy_patch, pts_patch, 0.0)
            gmv, _ = _bilinear_sample(gmag_patch, pts_patch, 0.0)
            raw_dot = (gxv * normals[:, 0] + gyv * normals[:, 1]) / np.maximum(gmv, 1e-6)
            dot = np.clip(polarity * raw_dot, -1.0, 1.0) if polarity != 0.0 else np.abs(raw_dot)
            w_g = np.where(
                ok,
                0.28 * np.exp(-0.5 * (dv / (0.45 * r_glob)) ** 2) * (gmv / (gmv + 10.0)),
                0.0,
            )
            err_g = w_g * (1.0 - dot)

            reg = np.array([
                0.08 * dx / r_glob,
                0.08 * dy / r_glob,
                0.14 * s_val,
                0.06 * (e1_val - e1_0),
                0.06 * (e2_val - e2_0),
            ], dtype=np.float64)
            return np.concatenate([err_d, err_g, reg])

        def _pack_start(ell_t: tuple[float, float, float, float, float]) -> np.ndarray:
            cx_e, cy_e, a_e, b_e, ang_e = ell_t
            r_e = math.sqrt(max(1e-6, a_e * b_e))
            s_e = math.log(max(1e-6, r_e / r0_geom))
            eps_e = 0.5 * math.log(max(a_e, 1e-6) / max(b_e, 1e-6))
            ang_e_rad = math.radians(ang_e)
            vec = np.array([
                cx_e - cx,
                cy_e - cy,
                s_e,
                eps_e * math.cos(2.0 * ang_e_rad),
                eps_e * math.sin(2.0 * ang_e_rad),
            ], dtype=np.float64)
            return np.clip(vec, lb + 1e-6, ub - 1e-6)

        starts: list[np.ndarray] = []
        if blob_prop is not None:
            starts.append(_pack_start(blob_prop))
        edge_seed_x = blob_prop[0] if blob_prop is not None else (cx + best_dx)
        edge_seed_y = blob_prop[1] if blob_prop is not None else (cy + best_dy)
        edge_prop = _propose_local_edge_ellipse(
            edges_patch, gx_patch, gy_patch, gmag_patch,
            x0, y0, cx, cy, edge_seed_x, edge_seed_y,
            a_loc, b_loc, r_glob, max_shift, max_aspect,
            polarity=polarity,
        )
        if edge_prop is not None:
            starts.append(_pack_start(edge_prop))
        starts.append(np.clip(np.array([best_dx, best_dy, 0.0, e1_0, e2_0], dtype=np.float64), lb + 1e-6, ub - 1e-6))

        best_sol = None
        for x0_vec in starts:
            sol = least_squares(
                res_fn_ellipse,
                x0_vec,
                bounds=(lb, ub),
                x_scale=x_scale,
                loss="soft_l1",
                f_scale=0.28,
                max_nfev=45,
            )
            if best_sol is None or sol.cost < best_sol.cost:
                best_sol = sol

        assert best_sol is not None
        dx_f, dy_f, s_f, e1_f, e2_f = map(float, best_sol.x)
        sh = math.hypot(dx_f, dy_f)
        if sh > max_shift:
            dx_f *= max_shift / sh
            dy_f *= max_shift / sh
        de_norm = math.hypot(e1_f - e1_0, e2_f - e2_0)
        if de_norm > max_delta_eps:
            e1_f = e1_0 + (e1_f - e1_0) * (max_delta_eps / de_norm)
            e2_f = e2_0 + (e2_f - e2_0) * (max_delta_eps / de_norm)

        r_f = r0_geom * math.exp(s_f)
        eps_f = math.hypot(e1_f, e2_f)
        a_f = r_f * math.exp(eps_f)
        b_f = r_f * math.exp(-eps_f)
        ang_f = (0.5 * math.degrees(math.atan2(e2_f, e1_f))) % 180.0 if eps_f > 1e-6 else ang_deg0

        # Clamp axes to physically plausible bounds around the global hole radius
        min_axis = max(2.0, 0.42 * r_glob)
        max_axis = 1.55 * r_glob
        a_f = min(max_axis, max(min_axis, a_f))
        b_f = min(a_f, max(min_axis, b_f))
        if a_f / max(b_f, 1e-6) > max_aspect:
            r_mid = math.sqrt(a_f * b_f)
            a_f = min(max_axis, r_mid * math.sqrt(max_aspect))
            b_f = max(min_axis, a_f / max_aspect)

        # Verify refined local ellipse sits cleanly on hole rim edges
        ang_f_rad = math.radians(ang_f)
        cf, sf = math.cos(ang_f_rad), math.sin(ang_f_rad)
        fitted_pts_patch = np.column_stack((
            (cx + dx_f) + a_f * cos_p * cf - b_f * sin_p * sf,
            (cy + dy_f) + a_f * cos_p * sf + b_f * sin_p * cf,
        )) - offset_xy
        dv_after, ok_after = _bilinear_sample(dist_edge_patch, fitted_pts_patch, 99.0)
        med_edge_after = float(np.median(dv_after[ok_after])) if ok_after.any() else 99.0
        if med_edge_after > max(2.2, 0.35 * r_glob) and med_edge_after > med_edge_before + 0.50:
            continue

        mean_r_f = 0.5 * (a_f + b_f)
        new_local[slot_idx] = LocalHoleCorrection(
            slot_index=slot_idx,
            dx=dx_f,
            dy=dy_f,
            radius_scale=mean_r_f / r_glob,
            semi_major=a_f,
            semi_minor=b_f,
            major_axis_angle_deg=ang_f,
            source="manual_local" if hid in hints else "auto_local",
        )

    if full_ring:
        _replace_radius_outliers(result, proj["global_holes"], new_local, max_ratio)

    quality, pairs = evaluate_registration_quality(
        gray,
        cfg,
        h_mat,
        candidates=result.candidates,
        local_corrections=new_local,
        initial_ellipse=result.initial_ellipse,
        sensitivity=result.options.sensitivity,
        min_goodness_of_fit=result.options.min_goodness_of_fit,
        hole_offset_tolerance=result.options.hole_offset_tolerance,
        min_matching_holes_ratio=result.options.min_matching_holes_ratio,
    )
    return MazeRegistrationResult(
        template=cfg,
        homography_norm_to_image=h_mat.copy(),
        homography_image_to_norm=result.homography_image_to_norm.copy(),
        image_size=result.image_size,
        registration_source=dict(result.registration_source),
        local_corrections=new_local,
        quality=quality,
        candidates=result.candidates.copy(),
        matched_hole_candidate_pairs=pairs,
        initial_ellipse=result.initial_ellipse,
        options=result.options,
        warnings=list(quality.notes),
    )


# ---------------------------------------------------------------------------
# Quality Control & Registration Diagnostics
# ---------------------------------------------------------------------------

def evaluate_registration_quality(
    image: np.ndarray | None,
    config: MazeTemplateConfig,
    homography_norm_to_image: np.ndarray,
    *,
    candidates: np.ndarray | None = None,
    local_corrections: dict[int, LocalHoleCorrection] | None = None,
    initial_ellipse: tuple[float, float, float, float, float] | None = None,
    fields: RegistrationFields | None = None,
    sensitivity: float = 1.0,
    min_goodness_of_fit: float = DEFAULT_MIN_GOODNESS_OF_FIT,
    hole_offset_tolerance: float = DEFAULT_HOLE_OFFSET_TOLERANCE,
    min_matching_holes_ratio: float = DEFAULT_MIN_MATCHING_HOLES_RATIO,
) -> tuple[RegistrationQualityReport, list[tuple[int, int]]]:
    """Compute measured boundary/hole errors separately from heuristic confidence & acceptance."""
    valid, valid_err = validate_disk_homography(homography_norm_to_image)
    if not valid:
        report = RegistrationQualityReport(
            geometric_valid=False,
            boundary_median_error_px=None,
            boundary_rmse_px=None,
            boundary_edge_coverage=0.0,
            supported_hole_count=0,
            supported_hole_fraction=0.0,
            matched_candidate_count=0,
            unmatched_candidate_count=int(len(candidates)) if candidates is not None else 0,
            hole_center_median_error_px=None,
            hole_center_normalized_error=None,
            weak_hole_ids=list(range(config.num_holes)),
            foreshortening_ratio=0.0,
            estimated_tilt_degrees=0.0,
            heuristic_score=0.0,
            status="invalid",
            accepted=False,
            notes=[valid_err or "Invalid projective transformation"],
        )
        return report, []

    h_mat = np.asarray(homography_norm_to_image, dtype=np.float64)
    try:
        proj = compute_projected_geometry(config, h_mat, local_corrections)
    except ValueError as exc:
        report = RegistrationQualityReport(
            geometric_valid=False,
            boundary_median_error_px=None,
            boundary_rmse_px=None,
            boundary_edge_coverage=0.0,
            supported_hole_count=0,
            supported_hole_fraction=0.0,
            matched_candidate_count=0,
            unmatched_candidate_count=int(len(candidates)) if candidates is not None else 0,
            hole_center_median_error_px=None,
            hole_center_normalized_error=None,
            weak_hole_ids=list(range(config.num_holes)),
            foreshortening_ratio=0.0,
            estimated_tilt_degrees=0.0,
            heuristic_score=0.0,
            status="invalid",
            accepted=False,
            notes=[str(exc)],
        )
        return report, []

    outer = proj["outer_boundary"]
    semi_a = max(float(outer["semi_major"]), 1e-6)
    semi_b = max(float(outer["semi_minor"]), 1e-6)
    foreshortening = min(1.0, semi_b / semi_a)
    tilt_deg = math.degrees(math.acos(foreshortening))

    holes = proj["holes"]
    hole_centers_xy = np.array([item["center"] for item in holes], dtype=np.float64)
    hole_radii = np.array([max(2.0, float(item["mean_radius"])) for item in holes], dtype=np.float64)
    cand_arr = np.asarray(candidates, dtype=np.float64) if candidates is not None else np.empty((0, 4), dtype=np.float64)

    # Inferred ellipses must not count as observations or take a candidate
    # away from a measured hole, including when re-numbering a saved fit.
    inferred = {h["hole_id"] for h in holes if h["local_offset"]["source"] == "inferred_local"}
    eligible = [i for i in range(config.num_holes) if i not in inferred]
    matches = _match_candidates_one_to_one(
        hole_centers_xy[eligible], hole_radii[eligible], cand_arr, gate_multiplier=2.2,
    )
    matches_id = [(eligible[i], cid) for i, cid in matches]
    notes: list[str] = []
    if inferred:
        ids = ", ".join(map(str, sorted(inferred)))
        notes.append(f"Check inferred hole fits ({ids}). Shape or radius outliers were estimated from "
                     "neighbouring holes. These estimates do not count as image support.")
    slot_pairs = [(int(holes[hid]["slot_index"]), int(cid)) for hid, cid in matches_id]
    matched_by_hid = {hid: cid for hid, cid in matches_id}

    if image is None and fields is None:
        matched_count = len(matches_id)
        if matched_count:
            err_px = np.array([
                math.hypot(hole_centers_xy[hid, 0] - cand_arr[cid, 0], hole_centers_xy[hid, 1] - cand_arr[cid, 1])
                for hid, cid in matches_id
            ])
            err_norm = err_px / hole_radii[[hid for hid, _ in matches_id]]
            h_med_px = float(np.median(err_px))
            h_med_norm = float(np.median(err_norm))
        else:
            h_med_px, h_med_norm = None, None
        weak_ids = [hid for hid in range(config.num_holes) if hid not in matched_by_hid]
        report = RegistrationQualityReport(
            geometric_valid=True,
            boundary_median_error_px=None,
            boundary_rmse_px=None,
            boundary_edge_coverage=0.0,
            supported_hole_count=matched_count,
            supported_hole_fraction=matched_count / max(1, config.num_holes),
            matched_candidate_count=matched_count,
            unmatched_candidate_count=max(0, len(cand_arr) - matched_count),
            hole_center_median_error_px=h_med_px,
            hole_center_normalized_error=h_med_norm,
            weak_hole_ids=weak_ids,
            foreshortening_ratio=foreshortening,
            estimated_tilt_degrees=tilt_deg,
            heuristic_score=50.0,
            status="acceptable_needs_review",
            accepted=True,
            notes=[*notes, UNSCORED_NOTE],
        )
        return report, slot_pairs

    if fields is None:
        gray = _to_gray_uint8(image)
        work_scale = min(1.0, 800.0 / float(max(gray.shape[:2])))
        ww = max(64, int(round(gray.shape[1] * work_scale)))
        wh = max(64, int(round(gray.shape[0] * work_scale)))
        actual_s = ww / float(gray.shape[1])
        gray_w = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA) if work_scale < 1.0 else gray
        edges_w, _, _, _ = _contrast_normalized_edges(gray_w, sensitivity)
        dist_edge = (
            cv2.distanceTransform((edges_w == 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
            if np.any(edges_w)
            else np.full((wh, ww), 50.0, dtype=np.float32)
        )
        r_hole_est = max(2.8, float(np.median(hole_radii)) * actual_s)
        work_f32 = gray_w.astype(np.float32)
        local_bg = cv2.GaussianBlur(work_f32, (0, 0), sigmaX=max(2.5, 2.2 * r_hole_est))
        local_mad = cv2.GaussianBlur(np.abs(work_f32 - local_bg), (0, 0), max(4.0, 3.8 * r_hole_est)) + 4.0
        z_dark_raw = np.maximum(0.0, local_bg - work_f32) / local_mad
        z_dark = cv2.GaussianBlur(z_dark_raw, (0, 0), sigmaX=max(1.0, 0.48 * r_hole_est))
        gx_w = cv2.Scharr(work_f32, cv2.CV_32F, 1, 0) / 16.0
        gy_w = cv2.Scharr(work_f32, cv2.CV_32F, 0, 1) / 16.0
        gmag_w = np.hypot(gx_w, gy_w)
        local_mean = cv2.GaussianBlur(work_f32, (0, 0), max(5.0, 4.0 * r_hole_est))
        norm_g = gmag_w / (0.35 * local_mean + 10.0)
        rr = r_hole_est
        kr = int(math.ceil(rr * 1.45))
        yy, xx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
        rad = np.hypot(xx, yy)
        ring_w = np.exp(-0.5 * ((rad - rr) / max(0.9, 0.27 * rr)) ** 2)
        ring_w /= max(ring_w.sum(), 1e-6)
        core_w = np.exp(-0.5 * (rad / max(0.9, 0.45 * rr)) ** 2)
        core_w /= max(core_w.sum(), 1e-6)
        z_ring = np.maximum(0.0, cv2.filter2D(norm_g, cv2.CV_32F, ring_w - 0.6 * core_w) * 4.5)
        hole_pot = (1.0 - np.exp(-0.42 * np.maximum(0.70 * z_dark, 0.55 * z_dark + 0.55 * z_ring))).astype(np.float32)
        full_size = (gray.shape[1], gray.shape[0])
    else:
        actual_s = fields.work_scale
        dist_edge = fields.dist_edge_fine
        hole_pot = fields.hole_potential_work
        full_size = fields.image_size

    # Outer boundary error & coverage in full pixels
    b_pts_w = np.asarray(outer["contour"], dtype=np.float64) * actual_s
    b_err_w, b_ok = _bilinear_sample(dist_edge, b_pts_w, 0.0)
    if b_ok.sum() >= 10:
        b_errs_px = b_err_w[b_ok] / actual_s
        b_med_px = float(np.median(b_errs_px))
        b_rmse_px = float(np.sqrt(np.mean(b_errs_px * b_errs_px)))
        inlier_tol_px = max(3.0, min(8.0, 0.03 * semi_b))
        b_cov = float(np.mean(b_errs_px <= inlier_tol_px))
    else:
        b_med_px, b_rmse_px, b_cov = None, None, 0.0

    # Per-hole evidence check (candidate match within 1.25*r OR strong perimeter edge + center potential)
    supported_flags = []
    weak_ids = []
    matched_err_px = []
    matched_err_norm = []

    for hid, item in enumerate(holes):
        cx, cy = float(item["center"][0]), float(item["center"][1])
        r_loc = max(2.0, float(item["mean_radius"]))
        cid = matched_by_hid.get(hid)
        cand_ok = False
        if cid is not None:
            dist_c = math.hypot(cx - cand_arr[cid, 0], cy - cand_arr[cid, 1])
            matched_err_px.append(dist_c)
            matched_err_norm.append(dist_c / r_loc)
            if dist_c <= 1.25 * r_loc:
                cand_ok = True

        # Direct contour edge support & dark/ring potential at predicted hole
        c_pts_w = np.asarray(item["contour"], dtype=np.float64) * actual_s
        d_c_w, ok_c = _bilinear_sample(dist_edge, c_pts_w, 99.0)
        p_center, ok_pc = _bilinear_sample(hole_pot, np.array([[cx * actual_s, cy * actual_s]]), 0.0)
        peri_cov = float(np.mean((d_c_w[ok_c] / actual_s) <= max(2.2, 0.45 * r_loc))) if ok_c.sum() >= 6 else 0.0
        pot_val = float(p_center[0]) if ok_pc[0] else 0.0
        img_ok = (peri_cov >= 0.45 and pot_val >= 0.22) or (peri_cov >= 0.72 and pot_val >= 0.12)

        in_img = (0 <= cx < full_size[0]) and (0 <= cy < full_size[1])
        supported = hid not in inferred and in_img and (cand_ok or img_ok)
        supported_flags.append(supported)
        if not supported:
            weak_ids.append(hid)

    sup_count = int(sum(supported_flags))
    sup_frac = float(sup_count) / max(1, config.num_holes)
    matched_count = len(matches_id)
    unmatched_count = max(0, len(cand_arr) - matched_count)
    h_med_px = float(np.median(matched_err_px)) if matched_err_px else None
    h_med_norm = float(np.median(matched_err_norm)) if matched_err_norm else None

    raw_hole_radii = np.array([float(item["mean_radius"]) for item in holes], dtype=np.float64)
    min_plausible_b = max(16.0, 0.06 * min(full_size))
    collapsed = (
        min(semi_a, semi_b) < min_plausible_b
        or (len(raw_hole_radii) > 0 and float(np.median(raw_hole_radii)) < 1.5)
    )

    # Strictly separate heuristic score and acceptance guardrails
    if collapsed:
        heuristic_score = 0.0
    else:
        if h_med_norm is not None:
            err_penalty = min(1.0, h_med_norm)
        else:
            err_penalty = 1.0 - sup_frac
        raw_score = 100.0 * (0.55 * sup_frac + 0.30 * b_cov + 0.15 * (1.0 - err_penalty))
        heuristic_score = round(max(0.0, min(100.0, raw_score)), 1)
    min_gof = max(0.0, min(100.0, float(min_goodness_of_fit)))

    if collapsed:
        notes.append("Projected maze collapsed below plausible platform/hole size.")
    if sup_frac < 0.70:
        notes.append(f"Only {sup_count}/{config.num_holes} holes have direct image/candidate support.")
    if b_cov < 0.45:
        notes.append(f"Outer boundary edge coverage is {b_cov * 100:.0f}% (possible occlusion or low contrast).")
    if h_med_norm is not None and h_med_norm > 0.50:
        notes.append(f"Median matched hole offset is {h_med_norm:.2f} hole radii ({h_med_px:.1f} px).")
    if unmatched_count > 0:
        notes.append(f"{unmatched_count} candidate detection(s) did not match the fitted hole pattern.")

    status, accepted, status_notes = _fit_status(
        poor=(
            collapsed
            or sup_frac < 0.35
            or (b_cov < 0.25 and sup_frac < 0.50)
            or (h_med_norm is not None and h_med_norm > 0.95)
            or max(semi_a, semi_b) > 2.2 * max(full_size)
        ),
        heuristic_score=heuristic_score,
        min_goodness_of_fit=min_gof,
        hole_offset_tolerance=hole_offset_tolerance,
        min_matching_holes_ratio=min_matching_holes_ratio,
        hole_offset_norm=h_med_norm,
        hole_offset_px=h_med_px,
        matched_count=matched_count if candidates is not None else None,
        num_holes=config.num_holes,
        supported_fraction=sup_frac,
        boundary_coverage=b_cov,
    )
    notes.extend(status_notes)

    if not notes and status == "good":
        notes.append("Outer boundary and hole pattern match image evidence well.")

    report = RegistrationQualityReport(
        geometric_valid=True,
        boundary_median_error_px=b_med_px,
        boundary_rmse_px=b_rmse_px,
        boundary_edge_coverage=b_cov,
        supported_hole_count=sup_count,
        supported_hole_fraction=sup_frac,
        matched_candidate_count=matched_count,
        unmatched_candidate_count=unmatched_count,
        hole_center_median_error_px=h_med_px,
        hole_center_normalized_error=h_med_norm,
        weak_hole_ids=weak_ids,
        foreshortening_ratio=foreshortening,
        estimated_tilt_degrees=tilt_deg,
        heuristic_score=heuristic_score,
        status=status,
        accepted=accepted,
        notes=notes,
    )
    return report, slot_pairs


# ---------------------------------------------------------------------------
# High-level Registration & State Manipulation Entry Points
# ---------------------------------------------------------------------------

def build_registration_from_homography(
    homography_norm_to_image: np.ndarray,
    config: MazeTemplateConfig,
    *,
    image: np.ndarray | None = None,
    image_size: tuple[int, int] | None = None,
    local_corrections: dict[int, LocalHoleCorrection] | None = None,
    initial_ellipse: tuple[float, float, float, float, float] | None = None,
    candidates: np.ndarray | None = None,
    options: RegistrationOptions | None = None,
    registration_source: dict[str, Any] | None = None,
    fields: RegistrationFields | None = None,
) -> MazeRegistrationResult:
    """Wrap a validated 3x3 homography into a full MazeRegistrationResult with quality metrics."""
    config.validate()
    opts = options or RegistrationOptions()
    opts.validate()
    h_mat = np.asarray(homography_norm_to_image, dtype=np.float64)
    valid, err = validate_disk_homography(h_mat)
    if not valid:
        raise ValueError(err or "Invalid homography")
    h_mat = h_mat / h_mat[2, 2]
    h_inv = np.linalg.inv(h_mat)

    if image is not None:
        size = (int(image.shape[1]), int(image.shape[0]))
    elif image_size is not None:
        size = (int(image_size[0]), int(image_size[1]))
    else:
        raise ValueError("Either image or image_size must be supplied")

    cands = np.asarray(candidates, dtype=np.float64) if candidates is not None else np.empty((0, 4), dtype=np.float64)
    if image is not None and not len(cands):
        # Compute lightweight outer ellipse + Stage B candidates for diagnostic support
        try:
            outer = projected_circle(np.array([0.0, 0.0]), 1.0, h_mat)
            if outer[3] >= outer[4]:
                ell = (float(outer[0]), float(outer[1]), float(outer[3]), float(outer[4]), float(outer[5]) % 180.0)
            else:
                ell = (float(outer[0]), float(outer[1]), float(outer[4]), float(outer[3]), (float(outer[5]) + 90.0) % 180.0)
            cands = detect_hole_candidates(image, ell, config, sensitivity=opts.sensitivity)
            if initial_ellipse is None:
                initial_ellipse = ell
        except Exception:
            pass

    quality, slot_pairs = evaluate_registration_quality(
        image,
        config,
        h_mat,
        candidates=cands,
        local_corrections=local_corrections,
        initial_ellipse=initial_ellipse,
        fields=fields,
        sensitivity=opts.sensitivity,
        min_goodness_of_fit=opts.min_goodness_of_fit,
        hole_offset_tolerance=opts.hole_offset_tolerance,
        min_matching_holes_ratio=opts.min_matching_holes_ratio,
    )
    return MazeRegistrationResult(
        template=config,
        homography_norm_to_image=h_mat,
        homography_image_to_norm=h_inv,
        image_size=size,
        registration_source=dict(registration_source or {}),
        local_corrections=dict(local_corrections or {}),
        quality=quality,
        candidates=cands,
        matched_hole_candidate_pairs=slot_pairs,
        initial_ellipse=initial_ellipse,
        options=opts,
        warnings=list(quality.notes),
    )


def update_result_numbering(
    result: MazeRegistrationResult,
    *,
    reference_slot: int | None = None,
    numbering_direction: str | None = None,
    image: np.ndarray | None = None,
) -> MazeRegistrationResult:
    """Update reference hole or clockwise/counterclockwise direction without refitting H."""
    old_cfg = result.template
    new_ref = old_cfg.reference_slot if reference_slot is None else int(reference_slot) % old_cfg.num_holes
    new_dir = old_cfg.numbering_direction if numbering_direction is None else numbering_direction
    new_cfg = MazeTemplateConfig(
        num_holes=old_cfg.num_holes,
        ring_radius=old_cfg.ring_radius,
        hole_radius=old_cfg.hole_radius,
        phase_radians=old_cfg.phase_radians,
        reference_slot=new_ref,
        numbering_direction=new_dir,
    )
    quality, slot_pairs = evaluate_registration_quality(
        image,
        new_cfg,
        result.homography_norm_to_image,
        candidates=result.candidates,
        local_corrections=result.local_corrections,
        initial_ellipse=result.initial_ellipse,
        sensitivity=result.options.sensitivity,
        min_goodness_of_fit=result.options.min_goodness_of_fit,
        hole_offset_tolerance=result.options.hole_offset_tolerance,
        min_matching_holes_ratio=result.options.min_matching_holes_ratio,
    )
    return MazeRegistrationResult(
        template=new_cfg,
        homography_norm_to_image=result.homography_norm_to_image.copy(),
        homography_image_to_norm=result.homography_image_to_norm.copy(),
        image_size=result.image_size,
        registration_source=dict(result.registration_source),
        local_corrections=dict(result.local_corrections),
        quality=quality,
        candidates=result.candidates.copy(),
        matched_hole_candidate_pairs=slot_pairs,
        initial_ellipse=result.initial_ellipse,
        options=result.options,
        warnings=list(quality.notes),
    )


def _fit_status(
    *,
    poor: bool,
    heuristic_score: float,
    min_goodness_of_fit: float,
    hole_offset_norm: float | None,
    hole_offset_px: float | None,
    matched_count: int | None,
    num_holes: int,
    supported_fraction: float,
    boundary_coverage: float,
    hole_offset_tolerance: float = DEFAULT_HOLE_OFFSET_TOLERANCE,
    min_matching_holes_ratio: float = DEFAULT_MIN_MATCHING_HOLES_RATIO,
) -> tuple[str, bool, list[str]]:
    """Decide a fit's status and acceptance from its measured quality.

    Returns ``(status, accepted, notes)``. Fits that are poor, score below the
    threshold, have holes beside the detected ones, or match too few detected
    holes are not accepted; the notes say why. ``matched_count`` is ``None`` when
    no detected holes were given, which skips the match check.
    """
    if poor:
        return "poor", False, []
    if heuristic_score < min_goodness_of_fit:
        return "below_threshold_needs_review", False, [
            f"Goodness-of-fit score ({heuristic_score:.1f}) is below configured threshold ({min_goodness_of_fit:.1f}); "
            "review or manually refine."
        ]
    if hole_offset_norm is not None and hole_offset_norm > hole_offset_tolerance:
        # The score can stay high when the fitted holes sit beside the real ones
        # (a rim on the wrong edge, or tilt and rotation that half match the ring).
        px = f", {hole_offset_px:.1f} px" if hole_offset_px is not None else ""
        return "below_threshold_needs_review", False, [
            f"Median hole offset ({hole_offset_norm:.2f} hole radii{px}) is above the "
            f"{hole_offset_tolerance:g} limit for automatic acceptance; review or manually refine."
        ]
    if matched_count is not None and matched_count < min_matching_holes_ratio * num_holes:
        # In small or blurred frames, weak edges can count as support for template
        # holes with no hole under them, such as a 40-hole template on a 20-hole maze.
        return "below_threshold_needs_review", False, [
            f"Only {matched_count} of the {num_holes} template holes match a detected hole; check that "
            "num_of_holes matches the maze and that the holes are visible, then review or manually refine."
        ]
    if supported_fraction >= 0.70 and boundary_coverage >= 0.45:
        return "good", True, []
    return "acceptable_needs_review", True, []


def _extract_outer_ellipse(h_mat: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Project unit disk boundary through homography and return canonical outer ellipse."""
    try:
        outer = projected_circle(np.array([0.0, 0.0]), 1.0, h_mat)
    except Exception:
        return None
    if outer[3] >= outer[4]:
        return (float(outer[0]), float(outer[1]), float(outer[3]), float(outer[4]), float(outer[5]) % 180.0)
    return (float(outer[0]), float(outer[1]), float(outer[4]), float(outer[3]), (float(outer[5]) + 90.0) % 180.0)


def _rank_quality_report(rep: RegistrationQualityReport, ref_b: float) -> float:
    """Scalar comparison objective aligned with heuristic_score plus sub-pixel tiebreakers."""
    if not rep.geometric_valid:
        return -1e9
    err_term = rep.hole_center_normalized_error if rep.hole_center_normalized_error is not None else 1.0
    b_term = (
        rep.boundary_median_error_px / max(8.0, 0.03 * max(ref_b, 10.0))
        if rep.boundary_median_error_px is not None
        else 1.0
    )
    return (
        rep.heuristic_score
        + 4.0 * rep.supported_hole_fraction
        + 2.0 * rep.boundary_edge_coverage
        - 2.0 * min(1.5, err_term)
        - 1.0 * min(1.5, b_term)
    )


def _ring_start_homography(
    ellipse: tuple[float, float, float, float, float],
    candidates: np.ndarray,
    config: MazeTemplateConfig,
    reference_phi: float,
) -> np.ndarray | None:
    """Estimate a starting homography from the ring of detected hole candidates.

    The outer rim alone leaves the perspective tilt and the rotation free, and a
    search seeded from the rim can settle where the hole ring only half matches
    (tilt the wrong way, rotation off by about half a hole), or follow a rim
    fitted to the wrong edge, such as the bottom of the platform's visible side.
    This start reads both from the holes instead:

    1. In the rim ellipse's affine frame, find the perspective boost that puts the
       candidates on a centred circle (its radius is fitted too, so a ring radius
       that differs from the template does not bias the tilt).
    2. Number the candidates on that circle in order around the ring, counting
       missing holes across wider gaps. The rotation follows from the numbering;
       of the equivalent numberings, take the one nearest ``reference_phi`` so
       hole numbering stays put.
    3. Fit the homography to those hole positions alone (RANSAC), then relabel
       every candidate by its nearest hole and refit, so a wrong rim does not
       carry over.

    Returns ``None`` when the candidates do not form a consistent ring.
    """
    cands = np.asarray(candidates, dtype=np.float64)
    n_holes = config.num_holes
    min_labelled = max(6, int(math.ceil(0.3 * n_holes)))
    if cands.ndim != 2 or len(cands) < min_labelled:
        return None
    (cx, cy, k1, k2, k12), _, _ = ellipse_to_affine_params(*ellipse)
    aff = np.array([[math.exp(k1), k12, cx], [0.0, math.exp(k2), cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = cands[:, :2]
    q_all = project_homography_points(pts, np.linalg.inv(aff))
    r_all = np.hypot(q_all[:, 0], q_all[:, 1])
    rho0 = float(config.ring_radius)
    q = q_all[(r_all > max(0.3, rho0 - 0.15)) & (r_all < min(0.99, rho0 + 0.12))]
    if len(q) < min_labelled:
        return None

    def ring_residuals(p: np.ndarray) -> np.ndarray:
        u = project_homography_points(q, np.linalg.inv(boost_matrix(p[0], p[1])))
        return np.hypot(u[:, 0], u[:, 1]) - p[2]

    try:
        sol = least_squares(
            ring_residuals, np.array([0.0, 0.0, rho0]), loss="huber", f_scale=0.01,
            bounds=([-0.7, -0.7, 0.3], [0.7, 0.7, 0.99]),
        )
    except ValueError:
        return None
    boost = boost_matrix(float(sol.x[0]), float(sol.x[1]))
    u = project_homography_points(pts, np.linalg.inv(aff @ boost))
    r_u = np.hypot(u[:, 0], u[:, 1])
    on_ring = np.nonzero(np.abs(r_u - float(sol.x[2])) < 0.5 * config.hole_radius + 0.02)[0]
    if len(on_ring) < min_labelled:
        return None
    # The boost read from the ring is only rough (a rim on the wrong edge bends the
    # holes' angles by up to about half a hole spacing), but it keeps their order
    # around the ring, so label the holes by counting along the ring.
    step = 2.0 * math.pi / n_holes
    theta = np.arctan2(u[on_ring, 1], u[on_ring, 0])
    labels = _label_ring_by_order(theta, n_holes)
    if labels is None:
        return None
    resid = theta - (labels * step + config.phase_radians)
    phi0 = float(np.angle(np.mean(np.exp(1j * resid))))
    shift = int(round((float(reference_phi) - phi0) / step))
    labels = (labels - shift) % n_holes

    tmpl = slot_normalized_centers(config)
    half_spacing = rho0 * math.sin(math.pi / n_holes)
    hole_px = math.sqrt(math.exp(k1) * math.exp(k2)) * config.hole_radius
    ransac_px = max(2.0, 0.15 * hole_px)
    src, dst = tmpl[labels], pts[on_ring]
    h_mat = None
    for _ in range(3):
        h_fit, _inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
        if h_fit is None or not np.isfinite(h_fit).all() or abs(h_fit[2, 2]) < 1e-12:
            break
        h_fit = h_fit / h_fit[2, 2]
        if not validate_disk_homography(h_fit)[0]:
            break
        h_mat = h_fit
        # Relabel every candidate by its nearest template hole under the new fit.
        slots, idx = _nearest_slot_matches(pts, h_mat, tmpl, half_spacing)
        if len(slots) < min_labelled:
            break
        src, dst = tmpl[slots], pts[idx]
    return h_mat


def _nearest_slot_matches(
    points: np.ndarray,
    h_mat: np.ndarray,
    tmpl: np.ndarray,
    max_dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair template holes with image points by nearest hole in the maze plane.

    Each point is mapped through the inverse of ``h_mat`` and goes to its nearest
    template hole if within ``max_dist`` (normalized units); a hole claimed by several
    points keeps the nearest. Returns ``(template indices, point indices)``.
    """
    u = project_homography_points(np.asarray(points, dtype=np.float64), np.linalg.inv(h_mat))
    dist = np.linalg.norm(u[:, None, :] - tmpl[None, :, :], axis=2)
    slot = np.argmin(dist, axis=1)
    d_slot = dist[np.arange(len(u)), slot]
    nearest: dict[int, int] = {}
    for i in np.nonzero(d_slot < max_dist)[0]:
        k = int(slot[i])
        if k not in nearest or d_slot[i] < d_slot[nearest[k]]:
            nearest[k] = int(i)
    slots = np.array(list(nearest.keys()), dtype=int)
    idx = np.array(list(nearest.values()), dtype=int)
    return slots, idx


def _projected_hole_radius_px(h_mat: np.ndarray, config: MazeTemplateConfig) -> float:
    """Median image radius (pixels) of the template holes under ``h_mat``."""
    tmpl = slot_normalized_centers(config)
    c = project_homography_points(tmpl, h_mat)
    dx = project_homography_points(tmpl + np.array([config.hole_radius, 0.0]), h_mat)
    dy = project_homography_points(tmpl + np.array([0.0, config.hole_radius]), h_mat)
    r = 0.5 * (np.linalg.norm(dx - c, axis=1) + np.linalg.norm(dy - c, axis=1))
    r = r[np.isfinite(r)]
    return float(np.median(r)) if len(r) else 0.0


def _holes_only_homography(
    points: np.ndarray,
    config: MazeTemplateConfig,
    h_start: np.ndarray,
    hole_px: float,
    min_holes: int,
) -> np.ndarray | None:
    """Fit the maze homography to detected hole centres alone, starting from ``h_start``.

    Each of three rounds numbers the points by their nearest template hole under the
    current fit, fits a homography to them with RANSAC and refits it to the inliers by
    least squares. Returns ``None`` when fewer than ``min_holes`` holes agree or the
    result is not a valid view of the disk.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < min_holes:
        return None
    pts = pts[:, :2]
    tmpl = slot_normalized_centers(config)
    half_spacing = config.ring_radius * math.sin(math.pi / config.num_holes)
    ransac_px = max(2.0, 0.15 * hole_px)
    h_mat = np.asarray(h_start, dtype=np.float64)
    for _ in range(3):
        slots, idx = _nearest_slot_matches(pts, h_mat, tmpl, half_spacing)
        if len(slots) < min_holes:
            return None
        src, dst = tmpl[slots], pts[idx]
        h_fit, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
        if h_fit is None or inliers is None:
            return None
        keep = inliers.ravel().astype(bool)
        if int(keep.sum()) < min_holes:
            return None
        h_fit, _ = cv2.findHomography(src[keep], dst[keep], 0)
        if h_fit is None or not np.isfinite(h_fit).all() or abs(h_fit[2, 2]) < 1e-12:
            return None
        h_fit = h_fit / h_fit[2, 2]
        if not validate_disk_homography(h_fit)[0]:
            return None
        h_mat = h_fit
    return h_mat


def _measure_rim_scale(
    gray: np.ndarray,
    h_holes: np.ndarray,
    h_ref: np.ndarray,
    *,
    n_rays: int = 360,
    half_window: float = 0.015,
    n_samples: int = 121,
) -> tuple[float, float, float] | None:
    """Find the platform rim's radius in the normalized plane of ``h_holes``.

    Along rays through the rim of ``h_ref`` (the fit so far), takes the strongest
    brightness edge within ``half_window`` of it on the full-resolution image, to a
    fraction of a sample. Rays leaving the image, and rays whose edge is much weaker
    than the rest (rim hidden), are skipped. Returns ``(median radius, interquartile
    range, share of rays used)``, or ``None`` when no ray shows an edge.
    """
    h_img, w_img = gray.shape[:2]
    ang = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    ref_img = project_homography_points(np.column_stack((np.cos(ang), np.sin(ang))), h_ref)
    ref_u = project_homography_points(ref_img, np.linalg.inv(h_holes))
    s_ref = np.hypot(ref_u[:, 0], ref_u[:, 1])
    ok_ref = np.isfinite(s_ref) & (s_ref > 0.5) & (s_ref < 1.5)
    s_safe = np.where(ok_ref, s_ref, 1.0)
    dirs = np.where(ok_ref[:, None], ref_u / s_safe[:, None], 0.0)
    offs = np.linspace(-half_window, half_window, n_samples)
    radii = s_safe[:, None] + offs[None, :]
    pts_u = np.stack([dirs[:, 0:1] * radii, dirs[:, 1:2] * radii], axis=-1).reshape(-1, 2)
    pts = project_homography_points(pts_u, h_holes).reshape(n_rays, n_samples, 2)
    inside = ok_ref & (
        np.isfinite(pts).all(axis=-1)
        & (pts[..., 0] >= 2.0) & (pts[..., 0] <= w_img - 3.0)
        & (pts[..., 1] >= 2.0) & (pts[..., 1] <= h_img - 3.0)
    ).all(axis=1)
    if not inside.any():
        return None
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    map_x = np.where(inside[:, None], pts[..., 0], 0.0).astype(np.float32)
    map_y = np.where(inside[:, None], pts[..., 1], 0.0).astype(np.float32)
    prof = cv2.remap(smooth, map_x, map_y, cv2.INTER_LINEAR)
    grad = np.abs(np.gradient(prof, axis=1))
    peak = np.argmax(grad, axis=1)
    rows = np.arange(n_rays)
    strength = grad[rows, peak]
    interior = inside & (peak >= 1) & (peak <= n_samples - 2) & (strength > 0)
    if not interior.any():
        return None
    use = interior & (strength >= 0.35 * float(np.percentile(strength[interior], 75)))
    k = np.nonzero(use)[0]
    g0, g1, g2 = grad[k, peak[k] - 1], grad[k, peak[k]], grad[k, peak[k] + 1]
    denom = g0 - 2.0 * g1 + g2
    frac = np.where(np.abs(denom) > 1e-9, 0.5 * (g0 - g2) / np.where(np.abs(denom) > 1e-9, denom, 1.0), 0.0)
    s_edge = s_ref[k] + offs[peak[k]] + np.clip(frac, -0.5, 0.5) * (offs[1] - offs[0])
    q25, q50, q75 = np.percentile(s_edge, [25, 50, 75])
    return float(q50), float(q75 - q25), float(len(k) / n_rays)


def _hole_ring_refit(
    gray: np.ndarray,
    h_best: np.ndarray,
    config: MazeTemplateConfig,
    candidates: np.ndarray,
    *,
    estimate_ring: bool = True,
) -> tuple[np.ndarray, MazeTemplateConfig] | None:
    """Stage E: refit the maze to the detected holes, then read the ring radius from the rim.

    The earlier stages fit the rim and the holes together with a fixed ring radius
    (hole-centre radius / rim radius). When a maze's real ratio differs from it, or the
    rim is partly hidden and a nearby edge pulls on it, that fit settles between the two
    and leaves the holes a few pixels off. This stage fits the homography to the hole
    centres alone, then finds where the rim lies around them: the rim's radius in that
    fit gives this video's ring radius, and rescaling the fit puts the rim at radius 1.

    The ring radius is left as configured when ``estimate_ring`` is False, when the rim
    is seen on fewer than ``RING_RIM_MIN_FRACTION`` of the rays or varies by more than
    ``RING_RIM_MAX_SPREAD``, or when the estimate is more than ``RING_ESTIMATE_MAX_CHANGE``
    from the configured value. Returns ``(homography, template)``, or ``None`` when too
    few holes (``RING_REFIT_MIN_HOLE_FRACTION``) agree on one homography.
    """
    cands = np.asarray(candidates, dtype=np.float64)
    min_holes = max(6, int(math.ceil(RING_REFIT_MIN_HOLE_FRACTION * config.num_holes)))
    if cands.ndim != 2 or len(cands) < min_holes:
        return None
    hole_px = _projected_hole_radius_px(h_best, config)
    if not math.isfinite(hole_px) or hole_px <= 0:
        return None
    h_holes = _holes_only_homography(cands[:, :2], config, h_best, hole_px, min_holes)
    if h_holes is None:
        return None
    if not estimate_ring:
        return h_holes, config
    rim = _measure_rim_scale(gray, h_holes, h_best)
    if rim is None:
        return h_holes, config
    scale, spread, share = rim
    ring_new = config.ring_radius / scale
    if (
        share < RING_RIM_MIN_FRACTION
        or spread > RING_RIM_MAX_SPREAD
        or abs(ring_new - config.ring_radius) > RING_ESTIMATE_MAX_CHANGE
    ):
        return h_holes, config
    try:
        cfg_new = MazeTemplateConfig(
            num_holes=config.num_holes,
            ring_radius=ring_new,
            hole_radius=config.hole_radius,
            phase_radians=config.phase_radians,
            reference_slot=config.reference_slot,
            numbering_direction=config.numbering_direction,
        )
    except ValueError:
        return h_holes, config
    h_new = h_holes @ np.diag([scale, scale, 1.0])
    if not validate_disk_homography(h_new)[0]:
        return h_holes, config
    return h_new, cfg_new


def _label_ring_by_order(theta: np.ndarray, n_holes: int) -> np.ndarray | None:
    """Give points around a ring consecutive hole numbers, skipping numbers across gaps.

    Each gap between neighbours counts as the nearest whole number of hole spacings
    (0 for a stray point beside a hole, 2 or more across missing holes). The counts
    are then adjusted, largest rounding remainders first, to add up to one full turn.
    Returns labels in ``0..n_holes-1`` with the first point in angle order as 0, or
    ``None`` when the gaps cannot be read as a ring of ``n_holes`` holes.
    """
    step = 2.0 * math.pi / n_holes
    order = np.argsort(theta)
    th = np.asarray(theta, dtype=np.float64)[order]
    gaps = np.diff(np.concatenate([th, th[:1] + 2.0 * math.pi])) / step
    counts = np.rint(gaps).astype(int)
    missing = n_holes - int(counts.sum())
    if abs(missing) > max(2, n_holes // 4) or int(np.sum(counts == 0)) > max(1, len(th) // 4):
        return None
    remainder = gaps - counts
    if missing > 0:
        counts[np.argsort(-remainder)[:missing]] += 1
    elif missing < 0:
        reducible = np.nonzero(counts > 0)[0]
        if len(reducible) < -missing:
            return None
        counts[reducible[np.argsort(remainder[reducible])[:-missing]]] -= 1
    labels = np.empty(len(th), dtype=int)
    labels[order] = np.concatenate([[0], np.cumsum(counts[:-1])]) % n_holes
    return labels


def auto_register_maze(
    image: np.ndarray,
    config: MazeTemplateConfig | None = None,
    options: RegistrationOptions | None = None,
    *,
    initial_homography: np.ndarray | None = None,
    cached_fields: RegistrationFields | None = None,
    registration_source: dict[str, Any] | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
) -> MazeRegistrationResult:
    """Automatically fit normalized maze template onto a camera frame via Stages A-E (E runs before the optional D).

    If the initial fast pass scores below ``options.auto_fit_target`` (default 95), automatically
    escalates through targeted local-minimum escapes, broader outer-boundary and hole-ring
    proposals, and an alternate sensitivity probe — stopping as soon as that score is met.
    The best fit found is then accepted if it scores at least ``options.min_goodness_of_fit``
    (default 90.0) and passes the other checks. A threshold above the target is also the target.
    """
    progress_cb = progress or _noop_progress
    cfg = config or MazeTemplateConfig()
    cfg.validate()
    opts = options or RegistrationOptions()
    opts.validate()
    target_gof = max(opts.auto_fit_target, opts.min_goodness_of_fit)
    checks = {"hole_offset_tolerance": opts.hole_offset_tolerance,
              "min_matching_holes_ratio": opts.min_matching_holes_ratio}

    gray_full = _to_gray_uint8(image)
    h_img, w_img = gray_full.shape[:2]
    _check_cancelled(cancelled)
    progress_cb(6, "Building multi-scale edge and hole evidence maps…")
    fields = cached_fields if cached_fields is not None else _build_registration_fields(gray_full, cfg, opts)

    best_params: np.ndarray | None = None
    best_cfg: MazeTemplateConfig = cfg
    best_score = -1e9
    best_gof = -1.0
    best_rep: RegistrationQualityReport | None = None
    best_cands = np.empty((0, 4), dtype=np.float64)
    best_ell: tuple[float, float, float, float, float] | None = None

    def _consider_solution(
        sol_p: np.ndarray,
        sol_cfg: MazeTemplateConfig,
        fallback_ell: tuple[float, float, float, float, float] | None,
        cands_hint: np.ndarray,
        *,
        refresh_candidates: bool = False,
        margin: float = 0.0,
    ) -> tuple[RegistrationQualityReport, float, tuple[float, float, float, float, float] | None, np.ndarray]:
        nonlocal best_params, best_cfg, best_score, best_gof, best_rep, best_cands, best_ell
        h_sol = params_to_homography(sol_p)
        eff_ell = _extract_outer_ellipse(h_sol) or fallback_ell
        eff_cands = cands_hint
        if refresh_candidates and eff_ell is not None:
            eff_cands = detect_hole_candidates(gray_full, eff_ell, sol_cfg, sensitivity=opts.sensitivity)
        rep, _ = evaluate_registration_quality(
            gray_full,
            sol_cfg,
            h_sol,
            candidates=eff_cands,
            initial_ellipse=eff_ell,
            fields=fields,
            sensitivity=opts.sensitivity,
            min_goodness_of_fit=target_gof,
            **checks,
        )
        ref_b = eff_ell[3] if eff_ell is not None else 50.0
        rk = _rank_quality_report(rep, ref_b)
        adopt = rk > best_score - margin
        if margin > 0.0 and best_rep is not None and best_rep.accepted and not rep.accepted:
            adopt = False
        if adopt:
            best_score = rk
            best_gof = rep.heuristic_score
            best_rep = rep
            best_params = sol_p.copy()
            best_cfg = sol_cfg
            best_cands = eff_cands
            best_ell = eff_ell
        return rep, rk, eff_ell, eff_cands

    def _refine_and_score(
        p_init: np.ndarray,
        cfg_init: MazeTemplateConfig,
        ell_ref: tuple[float, float, float, float, float] | None,
        cands_full: np.ndarray,
        *,
        anchor_ellipse: tuple[float, float, float, float, float] | None = None,
        fine_rounds: int = 3,
        optimize_radii: bool = False,
        work_fields: RegistrationFields | None = None,
        work_opts: RegistrationOptions | None = None,
        refresh_after: bool = True,
    ) -> tuple[np.ndarray, MazeTemplateConfig, RegistrationQualityReport, tuple[float, float, float, float, float] | None, np.ndarray]:
        wf = work_fields if work_fields is not None else fields
        wo = work_opts if work_opts is not None else opts
        cand_w = cands_full.copy()
        if len(cand_w):
            cand_w[:, :3] *= wf.work_scale
        stage_a_p = None
        if anchor_ellipse is not None:
            (cx_a, cy_a, k1_a, k2_a, _), _, _ = ellipse_to_affine_params(
                anchor_ellipse[0] * wf.work_scale,
                anchor_ellipse[1] * wf.work_scale,
                anchor_ellipse[2] * wf.work_scale,
                anchor_ellipse[3] * wf.work_scale,
                anchor_ellipse[4],
            )
            stage_a_p = np.array([cx_a, cy_a, k1_a, k2_a, 0.0], dtype=np.float64)
        sol_p, sol_cfg, _ = _refine_hypothesis_least_squares(
            p_init,
            wf,
            cand_w,
            cfg_init,
            wo,
            stage_a_params_work=stage_a_p,
            optimize_radii=optimize_radii,
            fine_rounds=fine_rounds,
        )
        rep, _rk, eff_ell, eff_cands = _consider_solution(
            sol_p, sol_cfg, ell_ref, cands_full, refresh_candidates=refresh_after,
        )
        return sol_p, sol_cfg, rep, eff_ell, eff_cands

    step_phi = 2.0 * math.pi / cfg.num_holes

    if initial_homography is not None:
        _check_cancelled(cancelled)
        valid, err = validate_disk_homography(initial_homography)
        if not valid:
            raise ValueError(err or "Invalid initial homography")
        progress_cb(22, "Detecting local candidates around current model…")
        ell = _extract_outer_ellipse(initial_homography)
        if ell is None:
            raise ValueError("Initial homography does not project a valid outer ellipse")
        cands = detect_hole_candidates(gray_full, ell, cfg, sensitivity=opts.sensitivity)
        p0 = homography_to_params(initial_homography)
        progress_cb(48, "Refining registration from current initialization…")
        _refine_and_score(
            p0, cfg, ell, cands,
            anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
        )
        if best_gof < target_gof and best_params is not None and best_ell is not None:
            # Refresh candidates at the newly refined ellipse and run a polish + local escape check
            _check_cancelled(cancelled)
            progress_cb(68, f"Fit score {best_gof:.1f} < {target_gof:.1f}; polishing with refreshed candidates…")
            base_p = best_params.copy()
            base_cfg = best_cfg
            base_ell = best_ell
            base_cands = best_cands
            _refine_and_score(
                base_p, base_cfg, base_ell, base_cands,
                anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
            )
            if best_gof < target_gof:
                escapes = [
                    np.array([base_p[0], base_p[1], base_p[2], base_p[3], base_p[4], base_p[5], base_p[6], base_p[7] + 0.5 * step_phi]),
                    np.array([base_p[0], base_p[1], base_p[2], base_p[3], base_p[4], -base_p[5], -base_p[6], base_p[7]]),
                    np.array([base_p[0], base_p[1], base_p[2], base_p[3], base_p[4], 0.0, 0.0, base_p[7]]),
                ]
                for idx_e, ep in enumerate(escapes):
                    _check_cancelled(cancelled)
                    if best_gof >= target_gof:
                        break
                    progress_cb(76 + 5 * idx_e, f"Testing local escape {idx_e + 1}/{len(escapes)}…")
                    _refine_and_score(
                        ep, base_cfg, base_ell, base_cands,
                        anchor_ellipse=None, fine_rounds=2, optimize_radii=opts.optimize_template_radii, refresh_after=True,
                    )
    else:
        _check_cancelled(cancelled)
        progress_cb(15, "Stage A: Estimating platform outer ellipse proposals…")
        proposals = detect_platform_ellipses(
            gray_full,
            initial_diameter_px=opts.initial_diameter_px,
            sensitivity=opts.sensitivity,
            max_proposals=4,
        )
        tried_ellipses: list[tuple[float, float, float, float, float]] = list(proposals)

        # Evaluate top proposals with Stage B candidates and Stage C vectorized hypothesis grid
        candidate_list: list[tuple[tuple[float, float, float, float, float], np.ndarray, list[tuple[float, np.ndarray]]]] = []
        for idx, ell in enumerate(proposals):
            _check_cancelled(cancelled)
            progress_cb(
                18 + int(16 * idx / max(1, len(proposals))),
                f"Stage B: Detecting hole candidates (proposal {idx + 1}/{len(proposals)})…",
            )
            cands = detect_hole_candidates(gray_full, ell, cfg, sensitivity=opts.sensitivity)
            hyps = _generate_hypotheses_for_ellipse(ell, fields, cands, cfg, opts)
            candidate_list.append((ell, cands, hyps))

        # Rank all hypothesis seeds globally and refine top 5 diverse seeds
        seed_pool: list[tuple[float, int, np.ndarray]] = []
        for p_idx, (_ell, _cands, hyps) in enumerate(candidate_list):
            for sc, pvec in hyps:
                seed_pool.append((sc, p_idx, pvec))
        seed_pool.sort(key=lambda item: item[0], reverse=True)

        seeds_to_refine: list[tuple[int, np.ndarray]] = []
        for p_idx in range(min(2, len(candidate_list))):
            if candidate_list[p_idx][2]:
                seeds_to_refine.append((p_idx, candidate_list[p_idx][2][0][1]))
        for _sc, p_idx, pvec in seed_pool:
            if len(seeds_to_refine) >= 5:
                break
            if any(
                prev_idx == p_idx and np.linalg.norm(prev_p[5:7] - pvec[5:7]) < 0.08
                for prev_idx, prev_p in seeds_to_refine
            ):
                continue
            seeds_to_refine.append((p_idx, pvec))

        coarse_results: list[tuple[float, int, np.ndarray, MazeTemplateConfig]] = []
        for s_idx, (p_idx, pvec) in enumerate(seeds_to_refine):
            _check_cancelled(cancelled)
            progress_cb(
                36 + int(18 * (s_idx + 1) / max(1, len(seeds_to_refine))),
                f"Stage C (coarse): Screening hypothesis {s_idx + 1}/{len(seeds_to_refine)}…",
            )
            ell, cands, _ = candidate_list[p_idx]
            sol_p, sol_cfg, rep, _eff_ell, _eff_cands = _refine_and_score(
                pvec, cfg, ell, cands,
                anchor_ellipse=ell, fine_rounds=1, optimize_radii=False, refresh_after=False,
            )
            coarse_results.append((_rank_quality_report(rep, ell[3]), p_idx, sol_p, sol_cfg))

        coarse_results.sort(key=lambda item: item[0], reverse=True)
        for f_idx, (_rk, p_idx, sol_p0, sol_cfg0) in enumerate(coarse_results[:2]):
            _check_cancelled(cancelled)
            progress_cb(
                56 + int(12 * (f_idx + 1) / max(1, min(2, len(coarse_results)))),
                f"Stage C (fine): Joint refinement ({f_idx + 1}/2)…",
            )
            ell, cands, _ = candidate_list[p_idx]
            _refine_and_score(
                sol_p0, sol_cfg0, ell, cands,
                anchor_ellipse=ell, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
            )

        # Stage C (ring): restart from the hole ring itself. Runs on every fit,
        # not only below threshold: a wrong tilt or a rim on the wrong edge can
        # still score above it. The better-ranked solution is kept.
        if best_params is not None and best_ell is not None:
            _check_cancelled(cancelled)
            progress_cb(69, "Stage C (ring): Re-fitting from the ring of detected holes…")
            h_ring = _ring_start_homography(best_ell, best_cands, best_cfg, float(best_params[7]))
            ell_ring = _extract_outer_ellipse(h_ring) if h_ring is not None else None
            if h_ring is not None and ell_ring is not None:
                cands_ring = detect_hole_candidates(gray_full, ell_ring, best_cfg, sensitivity=opts.sensitivity)
                _refine_and_score(
                    homography_to_params(h_ring), best_cfg, ell_ring, cands_ring,
                    anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
                )

        # ------------------------------------------------------------------
        # Adaptive Iterative Escalation (runs ONLY if best_gof < target_gof)
        # ------------------------------------------------------------------
        edge_density = float(np.mean(fields.edge_map_work > 0))
        featureless = (
            edge_density < 0.001
            and (
                best_rep is None
                or (best_rep.supported_hole_fraction < 0.15 and best_rep.matched_candidate_count == 0)
            )
        )
        if not featureless and best_gof < target_gof and best_params is not None:
            # Tier 1: Unanchored polish with refreshed candidates + remaining coarse seeds + local escapes
            _check_cancelled(cancelled)
            progress_cb(70, f"Fit score {best_gof:.1f} < {target_gof:.1f}; running unanchored polish & local escapes…")
            _refine_and_score(
                best_params.copy(), best_cfg, best_ell, best_cands,
                anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
            )

            # Refine remaining coarse hypotheses (unanchored) if still below threshold
            for _rk, p_idx, sol_p0, sol_cfg0 in coarse_results[2:5]:
                if best_gof >= target_gof:
                    break
                _check_cancelled(cancelled)
                ell, cands, _ = candidate_list[p_idx]
                _refine_and_score(
                    sol_p0, sol_cfg0, ell, cands,
                    anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
                )

            if best_gof < target_gof and best_params is not None:
                bp = best_params.copy()
                bcfg = best_cfg
                bell = best_ell
                bcands = best_cands
                escape_seeds = [
                    np.array([bp[0], bp[1], bp[2], bp[3], bp[4], -bp[5], -bp[6], bp[7]], dtype=np.float64),
                    np.array([bp[0], bp[1], bp[2], bp[3], bp[4], 0.0, 0.0, bp[7]], dtype=np.float64),
                    np.array([bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6], bp[7] + 0.5 * step_phi], dtype=np.float64),
                    np.array([bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6], bp[7] - 0.5 * step_phi], dtype=np.float64),
                    np.array([bp[0], bp[1], bp[2] + math.log(1.06), bp[3] + math.log(1.06), bp[4] * 1.06, bp[5], bp[6], bp[7]], dtype=np.float64),
                    np.array([bp[0], bp[1], bp[2] + math.log(0.94), bp[3] + math.log(0.94), bp[4] * 0.94, bp[5], bp[6], bp[7]], dtype=np.float64),
                ]
                # Quickly rank escape seeds before committing fine least-squares rounds to top 3
                scored_escapes: list[tuple[float, np.ndarray]] = []
                for ep in escape_seeds:
                    h_ep = params_to_homography(ep)
                    rep_ep, _ = evaluate_registration_quality(
                        gray_full, bcfg, h_ep, candidates=bcands, initial_ellipse=bell,
                        fields=fields, sensitivity=opts.sensitivity, min_goodness_of_fit=target_gof, **checks,
                    )
                    scored_escapes.append((_rank_quality_report(rep_ep, bell[3] if bell else 50.0), ep))
                scored_escapes.sort(key=lambda item: item[0], reverse=True)
                for _sc, ep in scored_escapes[:3]:
                    if best_gof >= target_gof:
                        break
                    _check_cancelled(cancelled)
                    _refine_and_score(
                        ep, bcfg, bell, bcands,
                        anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
                    )

        if not featureless and best_gof < target_gof:
            # Tier 2: Broader Stage A outer ellipses + direct hole-ring-derived ellipse proposals
            _check_cancelled(cancelled)
            progress_cb(78, f"Fit score {best_gof:.1f} < {target_gof:.1f}; searching broader & hole-ring proposals…")
            extra_stage_a = detect_platform_ellipses(
                gray_full,
                initial_diameter_px=opts.initial_diameter_px,
                sensitivity=opts.sensitivity,
                max_proposals=10,
            )
            hole_ring_props = _propose_ellipses_from_hole_blobs(fields, cfg, max_proposals=3)
            # Prioritize hole-ring-derived ellipses first (they bypass distracting outer borders/rims)
            tier2_ellipses: list[tuple[float, float, float, float, float]] = []
            for ell in hole_ring_props + extra_stage_a:
                if any(_ellipse_similar(ell, prev) for prev in tried_ellipses):
                    continue
                if any(_ellipse_similar(ell, prev) for prev in tier2_ellipses):
                    continue
                tier2_ellipses.append(ell)
                tried_ellipses.append(ell)
                if len(tier2_ellipses) >= 6:
                    break

            tier2_pool: list[tuple[float, tuple[float, float, float, float, float], np.ndarray, np.ndarray]] = []
            for ell in tier2_ellipses:
                _check_cancelled(cancelled)
                cands = detect_hole_candidates(gray_full, ell, cfg, sensitivity=opts.sensitivity)
                hyps = _generate_hypotheses_for_ellipse(ell, fields, cands, cfg, opts)
                for sc, pvec in hyps[:2]:
                    tier2_pool.append((sc, ell, cands, pvec))
            tier2_pool.sort(key=lambda item: item[0], reverse=True)

            # Screen up to 4 diverse Tier 2 seeds with unanchored fine refinement
            t2_chosen: list[tuple[tuple[float, float, float, float, float], np.ndarray, np.ndarray]] = []
            for _sc, ell, cands, pvec in tier2_pool:
                if len(t2_chosen) >= 4:
                    break
                if any(
                    _ellipse_similar(ell, prev_e) and np.linalg.norm(prev_p[5:7] - pvec[5:7]) < 0.12
                    for prev_e, _prev_c, prev_p in t2_chosen
                ):
                    continue
                t2_chosen.append((ell, cands, pvec))

            for ell, cands, pvec in t2_chosen:
                if best_gof >= target_gof:
                    break
                _check_cancelled(cancelled)
                _refine_and_score(
                    pvec, cfg, ell, cands,
                    anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii, refresh_after=True,
                )

        if not featureless and best_gof < target_gof and best_params is not None:
            # Tier 3: Probe one alternate sensitivity (higher if holes missed, lower if noisy clutter)
            sup_frac_now = best_rep.supported_hole_fraction if best_rep is not None else 0.0
            alt_sens = (
                min(2.5, max(1.4, opts.sensitivity * 1.45))
                if sup_frac_now < 0.85
                else max(0.45, min(0.75, opts.sensitivity * 0.70))
            )
            if abs(alt_sens - opts.sensitivity) >= 0.12:
                _check_cancelled(cancelled)
                progress_cb(
                    86,
                    f"Fit score {best_gof:.1f} < {target_gof:.1f}; probing sensitivity {alt_sens:.2f}…",
                )
                alt_opts = replace(opts, sensitivity=alt_sens, min_goodness_of_fit=target_gof)
                alt_fields = _build_registration_fields(gray_full, cfg, alt_opts)
                # Try refining from current best + top alternate hole-ring/Stage A proposal
                if best_ell is not None:
                    alt_cands_cur = detect_hole_candidates(gray_full, best_ell, best_cfg, sensitivity=alt_sens)
                    _refine_and_score(
                        best_params.copy(), best_cfg, best_ell, alt_cands_cur,
                        anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii,
                        work_fields=alt_fields, work_opts=alt_opts, refresh_after=True,
                    )
                if best_gof < target_gof:
                    alt_props = (
                        _propose_ellipses_from_hole_blobs(alt_fields, cfg, max_proposals=2)
                        + detect_platform_ellipses(
                            gray_full,
                            initial_diameter_px=opts.initial_diameter_px,
                            sensitivity=alt_sens,
                            max_proposals=3,
                        )
                    )
                    for ell in alt_props[:2]:
                        if best_gof >= target_gof:
                            break
                        _check_cancelled(cancelled)
                        cands_alt = detect_hole_candidates(gray_full, ell, cfg, sensitivity=alt_sens)
                        hyps_alt = _generate_hypotheses_for_ellipse(ell, alt_fields, cands_alt, cfg, alt_opts)
                        if hyps_alt:
                            _refine_and_score(
                                hyps_alt[0][1], cfg, ell, cands_alt,
                                anchor_ellipse=None, fine_rounds=3, optimize_radii=opts.optimize_template_radii,
                                work_fields=alt_fields, work_opts=alt_opts, refresh_after=True,
                            )

    if best_params is not None and best_rep is not None and best_rep.geometric_valid and best_rep.status != "poor":
        # Stage E: refit to the hole ring and read this video's ring radius from the rim.
        _check_cancelled(cancelled)
        progress_cb(89, "Stage E: Refitting to the hole ring…")
        h_best = params_to_homography(best_params)
        ell_e = _extract_outer_ellipse(h_best) or best_ell
        cands_e = (
            detect_hole_candidates(gray_full, ell_e, best_cfg, sensitivity=opts.sensitivity)
            if ell_e is not None
            else best_cands
        )
        refit = _hole_ring_refit(gray_full, h_best, best_cfg, cands_e, estimate_ring=opts.estimate_ring_radius)
        if refit is not None:
            h_e, cfg_e = refit
            _consider_solution(
                homography_to_params(h_e), cfg_e, ell_e, cands_e,
                refresh_candidates=True, margin=STAGE_E_RANK_MARGIN,
            )

    assert best_params is not None
    h_final = params_to_homography(best_params)

    # Set clean canonical orientation on fresh automatic registration (rightward +x axis = hole 0)
    if initial_homography is None and opts.initial_orientation_deg is None:
        slot_norm = slot_normalized_centers(best_cfg)
        slot_img = project_homography_points(slot_norm, h_final)
        maze_c = project_homography_points(np.array([[0.0, 0.0]]), h_final)[0]
        if np.isfinite(slot_img).all() and np.isfinite(maze_c).all():
            anchor_slot = auto_anchor_reference_slot(slot_img, maze_c)
            best_cfg = MazeTemplateConfig(
                num_holes=best_cfg.num_holes,
                ring_radius=best_cfg.ring_radius,
                hole_radius=best_cfg.hole_radius,
                phase_radians=best_cfg.phase_radians,
                reference_slot=anchor_slot,
                numbering_direction=best_cfg.numbering_direction,
            )

    progress_cb(92, "Evaluating registration quality metrics…")
    result = build_registration_from_homography(
        h_final,
        best_cfg,
        image=gray_full,
        image_size=(w_img, h_img),
        initial_ellipse=best_ell,
        candidates=best_cands,
        options=opts,
        registration_source=registration_source,
        fields=fields,
    )

    if (
        opts.refine_local
        and result.quality is not None
        and result.quality.geometric_valid
        and result.quality.status != "poor"
    ):
        _check_cancelled(cancelled)
        progress_cb(96, "Stage D: Running bounded local hole refinement…")
        result = refine_holes_locally(gray_full, result)

    if result.quality is not None and abs(result.template.ring_radius - cfg.ring_radius) >= 5e-4:
        result.quality.notes.append(
            f"Hole ring radius {result.template.ring_radius:.3f} (of the rim radius) was read from this "
            f"image; configured {cfg.ring_radius:.3f}."
        )

    progress_cb(100, f"Registration finished ({result.quality.status if result.quality else 'done'}).")
    return result


# ---------------------------------------------------------------------------
# Annotated Preview & Diagnostic Image Rendering
# ---------------------------------------------------------------------------

def compute_overhead_projected_geometry(
    result: MazeRegistrationResult,
    output_size: tuple[int, int] = (800, 800),
    margin_scale: float = 0.86,
) -> dict[str, Any]:
    """Return projected maze geometry in overhead rectified coordinates, including local ellipse refinements.

    Warps any locally fitted camera-space hole contours and centers through
    ``H_image_to_overhead = t_over @ H_image_to_norm`` so per-hole lens-distortion
    refinements update both the camera view and the overhead rectified view consistently.
    """
    t_over = overhead_canvas_transform(output_size, margin_scale=margin_scale)
    over_proj = compute_projected_geometry(result.template, t_over, None)
    if not any(c.source != "none" for c in result.local_corrections.values()):
        return over_proj

    h_img_to_over = t_over @ result.homography_image_to_norm
    cam_proj = compute_projected_geometry(
        result.template, result.homography_norm_to_image, result.local_corrections,
    )
    cam_by_id = {int(item["hole_id"]): item for item in cam_proj["holes"]}
    updated_holes: list[dict[str, Any]] = []
    for item in over_proj["holes"]:
        hid = int(item["hole_id"])
        cam_item = cam_by_id.get(hid)
        loc_info = cam_item.get("local_offset") if cam_item is not None else None
        if cam_item is None or not loc_info or loc_info.get("source", "none") == "none":
            updated_holes.append(item)
            continue

        cam_contour = np.asarray(cam_item["contour"], dtype=np.float64)
        over_contour = project_homography_points(cam_contour, h_img_to_over)
        over_center = project_homography_points(np.asarray([cam_item["center"]], dtype=np.float64), h_img_to_over)[0]
        if not (np.isfinite(over_contour).all() and np.isfinite(over_center).all()) or len(over_contour) < 5:
            updated_holes.append(item)
            continue

        try:
            rrect = cv2.fitEllipse(over_contour.astype(np.float32))
            cx_o, cy_o, a_o, b_o, ang_o = canonical_ellipse_from_rotated_rect(rrect)
            mean_r_o = 0.5 * (a_o + b_o)
            new_item = dict(item)
            new_item["center"] = [float(over_center[0]), float(over_center[1])]
            new_item["mean_radius"] = float(mean_r_o)
            new_item["semi_major"] = float(a_o)
            new_item["semi_minor"] = float(b_o)
            new_item["major_axis_angle_deg"] = float(ang_o)
            new_item["opencv_angle_deg"] = float(rrect[2])
            new_item["contour"] = over_contour
            new_item["local_offset"] = dict(loc_info)
            updated_holes.append(new_item)
        except cv2.error:
            updated_holes.append(item)

    over_proj["holes"] = updated_holes
    return over_proj


def render_annotated_image(
    image: np.ndarray,
    result: MazeRegistrationResult,
    *,
    view_mode: str = "camera",
    toggles: dict[str, bool] | None = None,
    opacity: float = 0.85,
    output_size: tuple[int, int] = (800, 800),
) -> np.ndarray:
    """Render annotated overlay in camera, overhead, or diagnostic view using OpenCV."""
    cfg_toggles = {
        "outer_boundary": True,
        "hole_contours": True,
        "hole_centers": True,
        "hole_numbers": True,
        "maze_center": True,
        "axes_grid": False,
        "highlight_weak": True,
    }
    if toggles:
        cfg_toggles.update(toggles)

    proj = compute_projected_geometry(
        result.template, result.homography_norm_to_image, result.local_corrections,
    )
    weak_set = set(result.quality.weak_hole_ids) if result.quality else set()

    if view_mode == "overhead":
        base = warp_to_overhead(image, result.homography_norm_to_image, output_size=output_size)
        t_over = overhead_canvas_transform(output_size)
        over_proj = compute_overhead_projected_geometry(result, output_size=output_size)
        draw_proj = over_proj
        h_draw = t_over
    else:
        base = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        draw_proj = proj
        h_draw = result.homography_norm_to_image

    overlay = base.copy()
    if view_mode == "diagnostic":
        # Darken base slightly and draw Canny/normalized edges, Stage A ellipse, Stage B candidates
        overlay = (overlay.astype(np.float32) * 0.45).astype(np.uint8)
        gray = _to_gray_uint8(image)
        edges, _, _, _ = _contrast_normalized_edges(gray, result.options.sensitivity)
        overlay[edges > 0] = (230, 190, 40)
        if result.initial_ellipse is not None:
            rrect = rotated_rect_from_canonical_ellipse(*result.initial_ellipse)
            cv2.ellipse(overlay, rrect, (0, 140, 255), 2, cv2.LINE_AA)
        matched_cands = {cid for _, cid in result.matched_hole_candidate_pairs}
        for cid, row in enumerate(result.candidates):
            cx, cy, rr = int(round(row[0])), int(round(row[1])), max(2, int(round(row[2])))
            col = (80, 220, 80) if cid in matched_cands else (210, 60, 220)
            cv2.circle(overlay, (cx, cy), rr, col, 2, cv2.LINE_AA)
            cv2.drawMarker(overlay, (cx, cy), col, cv2.MARKER_TILTED_CROSS, 8, 1)

    if cfg_toggles["axes_grid"]:
        for val in np.linspace(-1.0, 1.0, 9):
            line_x = project_homography_points(np.column_stack((np.full(25, val), np.linspace(-1.0, 1.0, 25))), h_draw)
            line_y = project_homography_points(np.column_stack((np.linspace(-1.0, 1.0, 25), np.full(25, val))), h_draw)
            for poly in (line_x, line_y):
                if np.isfinite(poly).all():
                    cv2.polylines(overlay, [np.round(poly).astype(np.int32)], False, (160, 130, 90), 1, cv2.LINE_AA)
        ax_x = project_homography_points(np.array([[-1.0, 0.0], [1.0, 0.0]]), h_draw)
        ax_y = project_homography_points(np.array([[0.0, -1.0], [0.0, 1.0]]), h_draw)
        for ax, col in ((ax_x, (80, 120, 255)), (ax_y, (120, 255, 120))):
            if np.isfinite(ax).all():
                cv2.line(overlay, tuple(np.round(ax[0]).astype(int)), tuple(np.round(ax[1]).astype(int)), col, 2, cv2.LINE_AA)

    if cfg_toggles["outer_boundary"]:
        pts = np.asarray(draw_proj["outer_boundary"]["contour"], dtype=np.float64)
        if np.isfinite(pts).all():
            cv2.polylines(overlay, [np.round(pts).astype(np.int32)], True, (200, 176, 0), 2, cv2.LINE_AA)

    for item in draw_proj["holes"]:
        hid = int(item["hole_id"])
        source = item.get("local_offset", {}).get("source", "none")
        is_weak = cfg_toggles["highlight_weak"] and (
            source == "inferred_local" or (hid in weak_set and view_mode != "overhead")
        )
        has_local = source != "none"
        contour_col = (0, 135, 255) if is_weak else ((255, 140, 40) if has_local else (0, 205, 235))

        if cfg_toggles["hole_contours"]:
            c_pts = np.asarray(item["contour"], dtype=np.float64)
            if np.isfinite(c_pts).all():
                cv2.polylines(overlay, [np.round(c_pts).astype(np.int32)], True, contour_col, 2, cv2.LINE_AA)

        cx, cy = item["center"]
        if math.isfinite(cx) and math.isfinite(cy):
            pt_i = (int(round(cx)), int(round(cy)))
            if cfg_toggles["hole_centers"]:
                cv2.circle(overlay, pt_i, 3, (80, 240, 130) if not is_weak else (0, 160, 255), -1, cv2.LINE_AA)
            if cfg_toggles["hole_numbers"]:
                txt = str(hid)
                tx, ty = pt_i[0] + 4, pt_i[1] - 4
                cv2.putText(overlay, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
                lbl_col = (90, 255, 255) if hid == 0 else (245, 245, 245)
                cv2.putText(overlay, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, lbl_col, 1, cv2.LINE_AA)

    if cfg_toggles["maze_center"]:
        mc = draw_proj["projected_center"]
        if math.isfinite(mc[0]) and math.isfinite(mc[1]):
            cv2.drawMarker(overlay, (int(round(mc[0])), int(round(mc[1]))), (255, 220, 90), cv2.MARKER_CROSS, 14, 2)

    alpha = max(0.0, min(1.0, float(opacity)))
    if view_mode == "diagnostic":
        return overlay
    return cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0.0)


def save_annotated_image(path: str | Path, image: np.ndarray, **render_kwargs: Any) -> Path:
    """Render and atomically export an annotated preview PNG."""
    dest = Path(path)
    rendered = render_annotated_image(image, **render_kwargs)
    ok, encoded = cv2.imencode(dest.suffix or ".png", rendered)
    if not ok:
        raise ValueError(f"Failed to encode image: {dest}")
    with atomic_output(dest) as temp:
        temp.write_bytes(encoded.tobytes())
    return dest


# ---------------------------------------------------------------------------
# JSON Serialization / Deserialization
# ---------------------------------------------------------------------------

def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def registration_to_dict(result: MazeRegistrationResult) -> dict[str, Any]:
    """Serialize a MazeRegistrationResult to a JSON-safe, well-structured dictionary."""
    cfg = result.template
    cfg.validate()
    proj = compute_projected_geometry(cfg, result.homography_norm_to_image, result.local_corrections)
    q = result.quality or evaluate_registration_quality(
        None, cfg, result.homography_norm_to_image,
        candidates=result.candidates, local_corrections=result.local_corrections,
        initial_ellipse=result.initial_ellipse,
        min_goodness_of_fit=result.options.min_goodness_of_fit,
    )[0]
    norm_centers = normalized_hole_centers(cfg)
    t_over = compute_overhead_homography(result.homography_norm_to_image)

    local_list = []
    for item in sorted(result.local_corrections.values(), key=lambda entry: entry.slot_index):
        if item.source == "none":
            continue
        entry: dict[str, Any] = {
            "slot_index": int(item.slot_index),
            "hole_id": int(slot_to_hole_id(item.slot_index, cfg)),
            "dx": float(item.dx),
            "dy": float(item.dy),
            "radius_scale": float(item.radius_scale),
            "source": str(item.source),
        }
        if (
            item.semi_major is not None
            and item.semi_minor is not None
            and item.major_axis_angle_deg is not None
        ):
            entry["semi_major"] = float(item.semi_major)
            entry["semi_minor"] = float(item.semi_minor)
            entry["major_axis_angle_deg"] = float(item.major_axis_angle_deg)
        local_list.append(entry)

    return {
        "schema": REGISTRATION_SCHEMA,
        "version": REGISTRATION_VERSION,
        "toolkit_version": get_toolkit_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_conventions": {
            "image": "pixel centers; origin top-left; x right; y down",
            "normalized": "unit disk; center (0, 0); outer platform radius 1.0",
            "homography": "norm_to_image maps [u, v, 1]^T to image pixels; hole contour ellipses list semi_major, semi_minor, major_axis_angle_deg",
        },
        "video": {
            "path": result.registration_source.get("video_path"),
            "width": int(result.image_size[0]),
            "height": int(result.image_size[1]),
            # Coordinates belong to the frame after applying any rotation metadata.
            "orientation": "upright",
            "frame_count_reported": result.registration_source.get("frame_count"),
            "fps_reported": result.registration_source.get("fps"),
        },
        "registration_source": dict(result.registration_source),
        "template": {
            "outer_radius": 1.0,
            "num_holes": int(cfg.num_holes),
            "ring_radius": float(cfg.ring_radius),
            "hole_radius": float(cfg.hole_radius),
            "phase_radians": float(cfg.phase_radians),
        },
        "numbering": {
            "reference_slot": int(cfg.reference_slot),
            "reference_hole_id": 0,
            "direction": cfg.numbering_direction,
            "formula": "hole_id = (sign * (slot_index - reference_slot)) % num_holes",
        },
        "normalized_hole_centers": norm_centers.tolist(),
        "homography_norm_to_image": np.asarray(result.homography_norm_to_image, dtype=np.float64).tolist(),
        "homography_image_to_norm": np.asarray(result.homography_image_to_norm, dtype=np.float64).tolist(),
        "overhead_preview": {
            "output_size": [800, 800],
            "margin_scale": 0.86,
            "homography_image_to_overhead": t_over.tolist(),
        },
        "projected_center": proj["projected_center"],
        "projected_outer_boundary": {
            "center": proj["outer_boundary"]["center"],
            "mean_radius": proj["outer_boundary"]["mean_radius"],
            "semi_major": proj["outer_boundary"]["semi_major"],
            "semi_minor": proj["outer_boundary"]["semi_minor"],
            "major_axis_angle_deg": proj["outer_boundary"]["major_axis_angle_deg"],
            "opencv_angle_deg": proj["outer_boundary"]["opencv_angle_deg"],
            "contour": np.asarray(proj["outer_boundary"]["contour"], dtype=np.float64).tolist(),
        },
        "global_projected_holes": [
            {
                **{k: v for k, v in h.items() if k != "contour"},
                "contour": np.asarray(h["contour"], dtype=np.float64).tolist(),
            }
            for h in proj["global_holes"]
        ],
        "local_corrections": local_list,
        "projected_holes": [
            {
                **{k: v for k, v in h.items() if k != "contour"},
                "supported": int(h["hole_id"]) not in set(q.weak_hole_ids),
                "contour": np.asarray(h["contour"], dtype=np.float64).tolist(),
            }
            for h in proj["holes"]
        ],
        "quality": {
            "measured_metrics": {
                "geometric_valid": bool(q.geometric_valid),
                "boundary_median_error_px": _finite_or_none(q.boundary_median_error_px),
                "boundary_rmse_px": _finite_or_none(q.boundary_rmse_px),
                "boundary_edge_coverage": float(q.boundary_edge_coverage),
                "supported_hole_count": int(q.supported_hole_count),
                "supported_hole_fraction": float(q.supported_hole_fraction),
                "matched_candidate_count": int(q.matched_candidate_count),
                "unmatched_candidate_count": int(q.unmatched_candidate_count),
                "hole_center_median_error_px": _finite_or_none(q.hole_center_median_error_px),
                "hole_center_normalized_error": _finite_or_none(q.hole_center_normalized_error),
                "weak_hole_ids": [int(i) for i in q.weak_hole_ids],
                "foreshortening_ratio": float(q.foreshortening_ratio),
                "estimated_tilt_degrees": float(q.estimated_tilt_degrees),
            },
            "heuristic_assessment": {
                "heuristic_score": float(q.heuristic_score),
                "min_goodness_of_fit": float(result.options.min_goodness_of_fit),
                "status": str(q.status),
                "accepted": bool(q.accepted),
                "notes": list(q.notes),
            },
        },
        "algorithm_parameters": {
            "initial_diameter_px": result.options.initial_diameter_px,
            "initial_orientation_deg": result.options.initial_orientation_deg,
            "sensitivity": result.options.sensitivity,
            "boundary_weight": result.options.boundary_weight,
            "hole_weight": result.options.hole_weight,
            "image_weight": result.options.image_weight,
            "regularization_weight": result.options.regularization_weight,
            "optimize_template_radii": result.options.optimize_template_radii,
            "estimate_ring_radius": result.options.estimate_ring_radius,
            "refine_local": result.options.refine_local,
            "local_max_offset_ratio": result.options.local_max_offset_ratio,
            "min_goodness_of_fit": result.options.min_goodness_of_fit,
            "auto_fit_target": result.options.auto_fit_target,
            "hole_offset_tolerance": result.options.hole_offset_tolerance,
            "min_matching_holes_ratio": result.options.min_matching_holes_ratio,
        },
        "initial_ellipse": list(result.initial_ellipse) if result.initial_ellipse is not None else None,
        "detected_candidates": np.asarray(result.candidates, dtype=np.float64).tolist(),
        "matched_slot_candidate_pairs": [[int(s), int(c)] for s, c in result.matched_hole_candidate_pairs],
    }


def save_registration_json(
    path: str | Path,
    result: MazeRegistrationResult,
    *,
    video_path: str | Path | None = None,
    fps: float | None = None,
    frame_count: int | None = None,
) -> Path:
    """Atomically write registration JSON using strict UTF-8 no-NaN formatting."""
    dest = Path(path)
    payload = registration_to_dict(result)
    if video_path is not None:
        payload["video"]["path"] = str(video_path)
        payload["registration_source"].setdefault("video_path", str(video_path))
    if fps is not None and math.isfinite(float(fps)):
        payload["video"]["fps_reported"] = float(fps)
    if frame_count is not None:
        payload["video"]["frame_count_reported"] = int(frame_count)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with atomic_output(dest) as temp:
        temp.write_text(text, encoding="utf-8")
    return dest


def _review_options(settings: dict[str, Any]) -> dict[str, float]:
    """The Auto Fit target and acceptance checks that *settings* has; the rest keep their defaults."""
    return {name: settings[name]
            for name in ("auto_fit_target", "hole_offset_tolerance", "min_matching_holes_ratio")
            if settings.get(name) is not None}


def require_upright_registration(path: str | Path, video_path: str | Path) -> None:
    """Refuse a maze file fitted on the stored frame of a video with rotation metadata.

    Files from before 1.0.1 did that, so they do not match the upright frame
    that DeepLabCut tracked. Other videos are unaffected.
    """
    if not clockwise_rotation(video_path):
        return
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data.get("video") or {}).get("orientation") != "upright":
        raise ValueError(
            f"{Path(path).name} was fitted before BarnesInsight 1.0.1 applied the video's rotation "
            "metadata, so it does not match the tracking. Fit this maze again in "
            "workflow.detect_mazes_gui(PROJECT_DIR), or with "
            "workflow.detect_mazes(PROJECT_DIR, on_existing='resume')"
        )


def load_registration_json(path: str | Path) -> MazeRegistrationResult:
    """Load and validate a saved BarnesInsight maze-registration JSON file."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    if data.get("schema") != REGISTRATION_SCHEMA or data.get("version") != REGISTRATION_VERSION:
        raise ValueError("Unsupported or unrecognized maze registration schema/version.")

    tmpl_raw = data["template"]
    num_raw = data["numbering"]
    cfg = MazeTemplateConfig(
        num_holes=int(tmpl_raw["num_holes"]),
        ring_radius=float(tmpl_raw["ring_radius"]),
        hole_radius=float(tmpl_raw["hole_radius"]),
        phase_radians=float(tmpl_raw.get("phase_radians", 0.0)),
        reference_slot=int(num_raw["reference_slot"]),
        numbering_direction=str(num_raw["direction"]),
    )

    h_mat = np.asarray(data["homography_norm_to_image"], dtype=np.float64)
    valid, err = validate_disk_homography(h_mat)
    if not valid:
        raise ValueError(f"Saved homography is invalid: {err}")
    h_mat = h_mat / h_mat[2, 2]
    h_inv = np.linalg.inv(h_mat)

    vid_info = data["video"]
    size = (int(vid_info["width"]), int(vid_info["height"]))
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError("Saved video dimensions must be positive integers.")

    local_map: dict[int, LocalHoleCorrection] = {}
    for entry in data.get("local_corrections", []):
        sidx = int(entry["slot_index"])
        local_map[sidx] = LocalHoleCorrection(
            slot_index=sidx,
            dx=float(entry["dx"]),
            dy=float(entry["dy"]),
            radius_scale=float(entry["radius_scale"]),
            semi_major=float(entry["semi_major"]) if entry.get("semi_major") is not None else None,
            semi_minor=float(entry["semi_minor"]) if entry.get("semi_minor") is not None else None,
            major_axis_angle_deg=(
                float(entry["major_axis_angle_deg"]) if entry.get("major_axis_angle_deg") is not None else None
            ),
            source=str(entry.get("source", "manual")),
        )

    alg = data.get("algorithm_parameters", {})
    q_raw = data["quality"]
    qm = q_raw["measured_metrics"]
    qh = q_raw["heuristic_assessment"]
    min_gof_raw = alg.get("min_goodness_of_fit", qh.get("min_goodness_of_fit"))
    opts = RegistrationOptions(
        initial_diameter_px=alg.get("initial_diameter_px"),
        initial_orientation_deg=alg.get("initial_orientation_deg"),
        sensitivity=float(alg.get("sensitivity", 1.0)),
        boundary_weight=float(alg.get("boundary_weight", 2.0)),
        hole_weight=float(alg.get("hole_weight", 2.5)),
        image_weight=float(alg.get("image_weight", 1.6)),
        regularization_weight=float(alg.get("regularization_weight", 0.25)),
        optimize_template_radii=bool(alg.get("optimize_template_radii", False)),
        estimate_ring_radius=bool(alg.get("estimate_ring_radius", False)),
        refine_local=bool(alg.get("refine_local", False)),
        local_max_offset_ratio=float(alg.get("local_max_offset_ratio", 0.65)),
        min_goodness_of_fit=float(min_gof_raw) if min_gof_raw is not None else DEFAULT_MIN_GOODNESS_OF_FIT,
        **_review_options(alg),
    )

    quality = RegistrationQualityReport(
        geometric_valid=bool(qm["geometric_valid"]),
        boundary_median_error_px=qm.get("boundary_median_error_px"),
        boundary_rmse_px=qm.get("boundary_rmse_px"),
        boundary_edge_coverage=float(qm["boundary_edge_coverage"]),
        supported_hole_count=int(qm["supported_hole_count"]),
        supported_hole_fraction=float(qm["supported_hole_fraction"]),
        matched_candidate_count=int(qm["matched_candidate_count"]),
        unmatched_candidate_count=int(qm["unmatched_candidate_count"]),
        hole_center_median_error_px=qm.get("hole_center_median_error_px"),
        hole_center_normalized_error=qm.get("hole_center_normalized_error"),
        weak_hole_ids=[int(i) for i in qm.get("weak_hole_ids", [])],
        foreshortening_ratio=float(qm["foreshortening_ratio"]),
        estimated_tilt_degrees=float(qm["estimated_tilt_degrees"]),
        heuristic_score=float(qh["heuristic_score"]),
        status=str(qh["status"]),
        accepted=bool(qh["accepted"]),
        notes=list(qh.get("notes", [])),
    )

    init_ell_raw = data.get("initial_ellipse")
    init_ell = tuple(map(float, init_ell_raw)) if init_ell_raw is not None else None
    cands_raw = data.get("detected_candidates", [])
    cands = np.asarray(cands_raw, dtype=np.float64) if cands_raw else np.empty((0, 4), dtype=np.float64)
    pairs = [(int(s), int(c)) for s, c in data.get("matched_slot_candidate_pairs", [])]

    return MazeRegistrationResult(
        template=cfg,
        homography_norm_to_image=h_mat,
        homography_image_to_norm=h_inv,
        image_size=size,
        registration_source=dict(data.get("registration_source", {})),
        local_corrections=local_map,
        quality=quality,
        candidates=cands,
        matched_hole_candidate_pairs=pairs,
        initial_ellipse=init_ell,
        options=opts,
        warnings=list(quality.notes),
    )


# ---------------------------------------------------------------------------
# User review and approval of saved registrations
# ---------------------------------------------------------------------------

APPROVAL_KEYS = (
    "user_approved",
    "approved_utc",
    "approved_by",
    "approved_status",
    "approved_heuristic_score",
)


class MazeRegistrationNotApproved(ValueError):
    """A fit below the automatic acceptance threshold has not been approved by a person."""


def _registration_source(source: MazeRegistrationResult | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(source, MazeRegistrationResult):
        source = source.registration_source
    return source if isinstance(source, dict) else {}


def is_scored(quality: RegistrationQualityReport | None) -> bool:
    """False for geometry that was never compared with the video, whatever its status says."""
    return quality is not None and UNSCORED_NOTE not in quality.notes


def is_user_approved(source: MazeRegistrationResult | dict[str, Any] | None) -> bool:
    """True when a person explicitly approved this geometry for scoring."""
    return _registration_source(source).get("user_approved") is True


def is_user_reviewed(source: MazeRegistrationResult | dict[str, Any] | None) -> bool:
    """True for geometry a person saved, adjusted or approved in the registration GUI.

    Headless re-detection keeps such files unless explicitly told to replace them.
    """
    src = _registration_source(source)
    return bool(
        src.get("user_approved") is True
        or src.get("user_reviewed") is True
        or src.get("manually_adjusted") is True
    )


def without_user_approval(source: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``registration_source`` with any previous approval removed."""
    return {key: value for key, value in dict(source).items() if key not in APPROVAL_KEYS}


def with_user_review(
    source: dict[str, Any],
    *,
    approved: bool,
    quality: RegistrationQualityReport | None = None,
    by: str = "maze_registration GUI",
) -> dict[str, Any]:
    """Return ``registration_source`` marked as reviewed, and approved when ``approved``.

    Approval records the quality status and score the person saw, so a later
    reader can tell an approved below-threshold fit from an automatic pass.
    """
    out = without_user_approval(source)
    out["user_reviewed"] = True
    if approved:
        out["user_approved"] = True
        out["approved_utc"] = datetime.now(timezone.utc).isoformat()
        out["approved_by"] = by
        if quality is not None:
            out["approved_status"] = str(quality.status)
            out["approved_heuristic_score"] = float(quality.heuristic_score)
    return out


def check_registration_approved(result: MazeRegistrationResult, *, label: str = "") -> list[str]:
    """Refuse unapproved geometry below the acceptance threshold; return review notes.

    Fits whose heuristic assessment is not ``accepted`` are scored only after a
    person approves them in the maze registration GUI. Manual adjustment alone
    is not approval: a nudge can make a fit worse.
    """
    q = result.quality
    approved = is_user_approved(result)
    name = f" for {label}" if label else ""
    if q is None or not q.accepted:
        status = "unknown" if q is None else q.status
        if not approved:
            supported = "" if q is None else (
                f", {q.supported_hole_count}/{result.template.num_holes} holes supported, "
                f"score {q.heuristic_score:.1f}"
            )
            raise MazeRegistrationNotApproved(
                f"Maze registration{name} is below the automatic acceptance threshold "
                f"(status {status}{supported}) and has not been approved. Inspect it with "
                "workflow.detect_mazes_gui(project) and either refine it until it is accepted "
                "or approve it when saving; or re-run detection."
            )
        when = _registration_source(result).get("approved_utc") or "an unknown time"
        return [
            f"Maze registration status {status} was below the automatic acceptance threshold "
            f"and was approved by a person ({when})."
        ]
    if q.status != "good" and not approved:
        return [
            f"Maze registration status {q.status} (score {q.heuristic_score:.1f}); "
            "visually confirm the fit in the maze registration GUI."
        ]
    return []


def registration_summary(result: MazeRegistrationResult | None) -> dict[str, Any]:
    """Compact registration provenance for per-video index tables."""
    if result is None:
        return {
            "Maze_registration_status": "n/a",
            "Maze_registration_score": np.nan,
            "Maze_supported_holes": np.nan,
            "Maze_user_approved": False,
            "Maze_manually_adjusted": False,
        }
    q = result.quality
    src = _registration_source(result)
    return {
        "Maze_registration_status": q.status if q is not None else "unknown",
        "Maze_registration_score": round(float(q.heuristic_score), 1) if q is not None else np.nan,
        "Maze_supported_holes": int(q.supported_hole_count) if q is not None else np.nan,
        "Maze_user_approved": is_user_approved(src),
        "Maze_manually_adjusted": bool(src.get("manually_adjusted") is True),
    }


# ---------------------------------------------------------------------------
# Pipeline Integration: Canonical Paths, Project Settings & DataFrame Expansion
# ---------------------------------------------------------------------------

def maze_json_path(video_path: str | Path) -> Path:
    """Return the canonical per-video maze detection JSON path (<video_stem>_maze.json)."""
    video = Path(video_path)
    return video.with_name(video.stem + MAZE_JSON_SUFFIX)


def registration_settings_from_project_config(
    config: dict[str, Any],
) -> tuple[MazeTemplateConfig, RegistrationOptions, bool, int]:
    """Build template config, solver options, and background settings from a project config dict."""
    num_holes = hole_count(config.get("num_of_holes", 40))
    reg = config.get("maze_registration") or {}
    if not isinstance(reg, dict):
        raise ValueError("maze_registration must be a mapping of settings")

    tmpl = MazeTemplateConfig(
        num_holes=num_holes,
        ring_radius=float(reg.get("ring_radius", 0.88)),
        hole_radius=float(reg.get("hole_radius", 0.045)),
        phase_radians=0.0,
        reference_slot=0,
        numbering_direction=str(reg.get("numbering_direction", "clockwise")),
    )
    tmpl.validate()

    init_diam_raw = reg.get("initial_diameter_px")
    init_orient_raw = reg.get("initial_orientation_deg")
    min_gof_raw = reg.get("min_goodness_of_fit")
    opts = RegistrationOptions(
        initial_diameter_px=float(init_diam_raw) if init_diam_raw is not None else None,
        initial_orientation_deg=float(init_orient_raw) if init_orient_raw is not None else None,
        sensitivity=float(reg.get("sensitivity", 1.0)),
        optimize_template_radii=bool(reg.get("optimize_template_radii", False)),
        estimate_ring_radius=bool(reg.get("estimate_ring_radius", True)),
        refine_local=bool(reg.get("refine_local", False)),
        min_goodness_of_fit=DEFAULT_MIN_GOODNESS_OF_FIT if min_gof_raw is None else min_gof_raw,
        **_review_options(reg),
    )
    opts.validate()

    use_background = bool(reg.get("use_background", True))
    bg_samples = nonnegative_int(reg.get("background_samples", 25), "maze_registration.background_samples")
    if bg_samples < 3:
        raise ValueError("maze_registration.background_samples must be at least 3")
    return tmpl, opts, use_background, bg_samples


def registration_to_dataframe(
    result: MazeRegistrationResult,
    frame_count: int | None = None,
    *,
    frames: np.ndarray | list[int] | None = None,
    expected_holes: int | None = None,
    expected_size: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Expand a stationary MazeRegistrationResult into per-frame geometry with true ellipses.

    Produces full float64 precision rows for every hole (Cluster ``0..N-1``) and
    the outer platform boundary (Cluster ``'main_maze'``) across all requested
    frames, including ``Ellipse_radius_1``, ``Ellipse_radius_2``, and
    ``Ellipse_angle`` so oblique-camera videos use accurate elliptical geometry
    throughout DLC filtering, hole interaction scoring, and video annotation.
    """
    cfg = result.template
    cfg.validate()
    if expected_holes is not None and int(cfg.num_holes) != int(expected_holes):
        raise ValueError(
            f"Saved maze JSON has {cfg.num_holes} holes, which does not match "
            f"configured num_of_holes={int(expected_holes)}"
        )
    if expected_size is not None:
        exp_w, exp_h = int(expected_size[0]), int(expected_size[1])
        if (int(result.image_size[0]), int(result.image_size[1])) != (exp_w, exp_h):
            raise ValueError(
                f"Saved maze JSON dimensions {tuple(result.image_size)} do not match "
                f"video dimensions {(exp_w, exp_h)}"
            )
    valid, err = validate_disk_homography(result.homography_norm_to_image)
    if not valid:
        raise ValueError(err or "Saved maze homography is invalid")

    if frames is not None:
        frame_arr = np.asarray(frames, dtype=np.int64).reshape(-1)
        if not len(frame_arr) or np.any(frame_arr < 0):
            raise ValueError("frames must contain nonnegative integers")
    elif frame_count is not None:
        n_frames = nonnegative_int(frame_count, "frame_count")
        if n_frames < 1:
            raise ValueError("frame_count must be at least 1")
        frame_arr = np.arange(n_frames, dtype=np.int64)
    else:
        raise ValueError("Either frame_count or frames must be provided")

    proj = compute_projected_geometry(cfg, result.homography_norm_to_image, result.local_corrections)
    holes = sorted(proj["holes"], key=lambda item: int(item["hole_id"]))
    outer = proj["outer_boundary"]

    cx_tpl: list[float] = []
    cy_tpl: list[float] = []
    r_tpl: list[float] = []
    e1_tpl: list[float] = []
    e2_tpl: list[float] = []
    ang_tpl: list[float] = []
    cluster_tpl: list[int | str] = []

    for item in holes:
        cx_tpl.append(float(item["center"][0]))
        cy_tpl.append(float(item["center"][1]))
        r_tpl.append(float(item["mean_radius"]))
        e1_tpl.append(float(item["semi_major"]))
        e2_tpl.append(float(item["semi_minor"]))
        ang_tpl.append(float(item["major_axis_angle_deg"]))
        cluster_tpl.append(int(item["hole_id"]))

    cx_tpl.append(float(outer["center"][0]))
    cy_tpl.append(float(outer["center"][1]))
    r_tpl.append(float(outer["mean_radius"]))
    e1_tpl.append(float(outer["semi_major"]))
    e2_tpl.append(float(outer["semi_minor"]))
    ang_tpl.append(float(outer["major_axis_angle_deg"]))
    cluster_tpl.append("main_maze")

    numeric_tpl = np.column_stack((cx_tpl, cy_tpl, r_tpl, e1_tpl, e2_tpl, ang_tpl)).astype(np.float64)
    if not np.isfinite(numeric_tpl).all() or np.any(numeric_tpl[:, 2:5] <= 0.0):
        raise ValueError("Projected maze geometry contains non-finite coordinates or non-positive radii")

    n_feat = len(cluster_tpl)
    n_f = len(frame_arr)
    return pd.DataFrame({
        "Frame": np.repeat(frame_arr, n_feat),
        "Center_X": np.tile(numeric_tpl[:, 0], n_f),
        "Center_Y": np.tile(numeric_tpl[:, 1], n_f),
        "Radius": np.tile(numeric_tpl[:, 2], n_f),
        "Cluster": cluster_tpl * n_f,
        "Ellipse_radius_1": np.tile(numeric_tpl[:, 3], n_f),
        "Ellipse_radius_2": np.tile(numeric_tpl[:, 4], n_f),
        "Ellipse_angle": np.tile(numeric_tpl[:, 5], n_f),
    })
