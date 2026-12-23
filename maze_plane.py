"""Metric maze-plane coordinates used for all scoring downstream of registration.

The registration homography maps the normalized maze (outer radius 1) into the
video. Scoring in raw image pixels inherits the camera's foreshortening: on an
oblique view a 15 px hotspot or a 50 px body length covers a different physical
distance at the near and far rims. The maze plane removes that bias.

Maze-plane coordinates are the normalized maze coordinates, rotated to match
the image orientation at the maze center, scaled so the platform radius equals
the geometric-mean radius of the rim as it appears in the video
(``sqrt(semi_major * semi_minor)``), and translated so the maze center keeps its
image position. Every direction and position on the maze then has the same
scale, and for an overhead camera (a similarity homography) maze-plane
coordinates equal image coordinates, so pixel settings keep their meaning.

Hole circles stay circles in the plane. Locally refined holes (lens-distortion
ellipses) are mapped exactly: a homography maps an ellipse to an ellipse.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

import maze_registration_core as reg_core
from maze_geometry import checked_matrix

POSE_COLUMNS = (("Anterior_X", "Anterior_Y"), ("Posterior_X", "Posterior_Y"))
GEOMETRY_COLUMNS = (
    "Center_X", "Center_Y", "Radius", "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle",
)


def _map_points(points, matrix):
    """Map (N, 2) points; NaN where the point is at or beyond the horizon."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack((pts, np.ones(len(pts)))) @ matrix.T
    out = np.full(pts.shape, np.nan)
    ok = np.isfinite(hom).all(axis=1) & (hom[:, 2] > 1e-12)
    out[ok] = hom[ok, :2] / hom[ok, 2, None]
    return out


@dataclass(frozen=True)
class MazePlane:
    """Similarity-normalized rectification of the maze floor.

    ``image_to_plane`` and ``plane_to_image`` are 3x3 homographies normalized
    so the maze center has a positive homogeneous coordinate; points on the far
    side of the camera horizon have a non-positive one and map to NaN.
    ``radius_px`` is the platform radius in maze-plane pixels.
    """

    image_to_plane: np.ndarray
    plane_to_image: np.ndarray
    radius_px: float
    center: tuple[float, float]

    def to_plane(self, points) -> np.ndarray:
        return _map_points(points, self.image_to_plane)

    def to_image(self, points) -> np.ndarray:
        return _map_points(points, self.plane_to_image)

    def describe(self) -> dict:
        """JSON-safe record for analysis provenance."""
        return {
            "description": (
                "Scoring coordinates: the registered maze floor rectified to a uniform scale, "
                "aligned with the image at the maze center. Equal to image pixels for an "
                "overhead camera."
            ),
            "radius_px": float(self.radius_px),
            "center_px": [float(self.center[0]), float(self.center[1])],
            "image_to_plane": np.asarray(self.image_to_plane, dtype=float).tolist(),
        }


def _rotation_at_center(h_norm_to_image: np.ndarray) -> np.ndarray:
    """Orthogonal part of the homography's Jacobian at the normalized origin."""
    h = h_norm_to_image / h_norm_to_image[2, 2]
    jac = h[:2, :2] - np.outer(h[:2, 2], h[2, :2])
    u, _s, vt = np.linalg.svd(jac)
    return u @ vt


def maze_plane_from_registration(result: reg_core.MazeRegistrationResult) -> MazePlane:
    """Build the maze plane for a saved or freshly fitted registration."""
    valid, err = reg_core.validate_disk_homography(result.homography_norm_to_image)
    if not valid:
        raise ValueError(err or "Maze homography is invalid")
    h = checked_matrix(result.homography_norm_to_image)
    h = h / h[2, 2]
    proj = reg_core.compute_projected_geometry(result.template, h)
    outer = proj["outer_boundary"]
    radius = float(np.sqrt(outer["semi_major"] * outer["semi_minor"]))
    center = np.asarray(proj["projected_center"], dtype=np.float64)
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(center).all():
        raise ValueError("Projected maze boundary is invalid")
    rotation = _rotation_at_center(h)
    norm_to_plane = np.eye(3)
    norm_to_plane[:2, :2] = radius * rotation
    norm_to_plane[:2, 2] = center
    image_to_plane = norm_to_plane @ np.linalg.inv(h)
    # The maze center must have a positive homogeneous coordinate on both sides.
    center_h = image_to_plane @ np.array([center[0], center[1], 1.0])
    image_to_plane = image_to_plane / center_h[2]
    plane_to_image = np.linalg.inv(image_to_plane)
    plane_to_image = plane_to_image / (plane_to_image @ np.array([center[0], center[1], 1.0]))[2]
    return MazePlane(
        image_to_plane=checked_matrix(image_to_plane),
        plane_to_image=checked_matrix(plane_to_image),
        radius_px=radius,
        center=(float(center[0]), float(center[1])),
    )


def _ellipse_row(points: np.ndarray) -> tuple[float, float, float, float, float, float]:
    (cx, cy), (w, h), angle = cv2.fitEllipse(points.astype(np.float32))
    cx, cy, a, b, major = reg_core.canonical_ellipse_from_rotated_rect(((cx, cy), (w, h), angle))
    return cx, cy, 0.5 * (a + b), a, b, major


def plane_geometry_template(
    result: reg_core.MazeRegistrationResult, plane: MazePlane
) -> pd.DataFrame:
    """One maze-plane row per hole (Cluster 0..N-1) and the platform ('main_maze')."""
    cfg = result.template
    cfg.validate()
    centers = reg_core.normalized_hole_centers(cfg)
    proj = reg_core.compute_projected_geometry(
        cfg, result.homography_norm_to_image, result.local_corrections
    )
    holes = sorted(proj["holes"], key=lambda item: int(item["hole_id"]))
    base = np.asarray(plane.center, dtype=np.float64)
    rot = _rotation_at_center(result.homography_norm_to_image)
    rows = []
    for item in holes:
        hole_id = int(item["hole_id"])
        local = item.get("local_offset", {}).get("source", "none") != "none"
        if local:
            contour = plane.to_plane(np.asarray(item["contour"], dtype=np.float64))
            if not np.isfinite(contour).all() or len(contour) < 5:
                raise ValueError(f"Locally refined hole {hole_id} crosses the camera horizon")
            cx, cy, mean_r, a, b, angle = _ellipse_row(contour)
        else:
            cx, cy = base + plane.radius_px * (rot @ centers[hole_id])
            mean_r = a = b = plane.radius_px * cfg.hole_radius
            angle = 0.0
        rows.append((cx, cy, mean_r, hole_id, a, b, angle))
    rows.append((base[0], base[1], plane.radius_px, "main_maze", plane.radius_px, plane.radius_px, 0.0))
    table = pd.DataFrame(
        rows,
        columns=["Center_X", "Center_Y", "Radius", "Cluster",
                 "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle"],
    )
    table["Cluster"] = table["Cluster"].astype(object)
    values = table[list(GEOMETRY_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values[:, 2:5] <= 0):
        raise ValueError("Maze-plane geometry contains non-finite coordinates or non-positive radii")
    return table


def expand_template(template: pd.DataFrame, frames) -> pd.DataFrame:
    """Repeat a stationary geometry template on every requested frame."""
    frames = np.asarray(frames, dtype=np.int64).reshape(-1)
    n = len(template)
    out = template.iloc[np.tile(np.arange(n), len(frames))].reset_index(drop=True)
    out.insert(0, "Frame", np.repeat(frames, n))
    return out


def plane_maze_dataframe(result, plane: MazePlane, frames) -> pd.DataFrame:
    """Per-frame maze-plane geometry with the same columns as the image table."""
    table = expand_template(plane_geometry_template(result, plane), frames)
    return table[["Frame", "Center_X", "Center_Y", "Radius", "Cluster",
                  "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle"]]


def rectify_keypoints(dlc: pd.DataFrame, plane: MazePlane) -> pd.DataFrame:
    """Map every DLC ``part``/``part.1`` coordinate pair into the maze plane.

    Likelihood columns are unchanged. Points at or beyond the camera horizon
    become NaN and are rejected by the usual keypoint filters.
    """
    out = dlc.copy()
    parts = [c[:-2] for c in dlc.columns
             if isinstance(c, str) and c.endswith(".2") and c[:-2] in dlc.columns
             and c[:-2] + ".1" in dlc.columns]
    for part in parts:
        xy = dlc[[part, part + ".1"]].to_numpy(dtype=float)
        mapped = plane.to_plane(xy)
        out[part] = mapped[:, 0]
        out[part + ".1"] = mapped[:, 1]
    return out


def pose_to_image(data: pd.DataFrame, plane: MazePlane) -> pd.DataFrame:
    """Replace maze-plane centroid columns with their image positions."""
    out = data.copy()
    for x, y in POSE_COLUMNS:
        if x in out.columns and y in out.columns:
            mapped = plane.to_image(out[[x, y]].to_numpy(dtype=float))
            out[x] = mapped[:, 0]
            out[y] = mapped[:, 1]
    return out


def centroids_for_export(centroids_plane: pd.DataFrame, plane: MazePlane) -> pd.DataFrame:
    """Image centroids (for overlays) followed by the maze-plane values used for scoring."""
    out = pose_to_image(centroids_plane, plane)
    for x, y in POSE_COLUMNS:
        prefix = x[: -len("_X")]
        out[f"{prefix}_plane_X"] = centroids_plane[x].to_numpy(dtype=float)
        out[f"{prefix}_plane_Y"] = centroids_plane[y].to_numpy(dtype=float)
    return out


def table_to_image(data: pd.DataFrame, image_template: pd.DataFrame, plane: MazePlane) -> pd.DataFrame:
    """Swap maze-plane geometry and centroids in a scored table for image positions.

    Scoring measurements (``Body_angle``, ``Anterior_dist``, ``Posterior_dist``)
    are kept as computed in the maze plane.
    """
    out = pose_to_image(data, plane)
    if "Cluster" not in out.columns:
        return out
    lookup = image_template.assign(_key=image_template["Cluster"].astype(str)).set_index("_key")
    keys = out["Cluster"].astype(str)
    missing = set(keys).difference(lookup.index)
    if missing:
        raise ValueError(f"No image geometry for clusters: {sorted(missing)}")
    for column in GEOMETRY_COLUMNS:
        if column in out.columns and column in lookup.columns:
            out[column] = keys.map(lookup[column]).to_numpy(dtype=float)
    return out
