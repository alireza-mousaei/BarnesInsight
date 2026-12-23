"""Projective circle and ellipse geometry helpers (no GUI imports)."""
import cv2
import numpy as np


ELLIPSE_COLUMNS = ['Ellipse_radius_1', 'Ellipse_radius_2', 'Ellipse_angle']


def checked_matrix(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite 3 by 3 perspective matrix')
    if np.linalg.cond(matrix) > 1e13:
        raise ValueError('Perspective matrix is singular or unstable')
    return matrix


def project_points(points, matrix):
    matrix = checked_matrix(matrix)
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    result = np.full_like(points, np.nan)
    finite = np.isfinite(points).all(axis=1)
    homogeneous = np.column_stack((points[finite], np.ones(finite.sum()))) @ matrix.T
    valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 2]) > 1e-10)
    mapped = np.full((finite.sum(), 2), np.nan)
    mapped[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    result[finite] = mapped
    return result


def circle_outline(center, radius, count=96):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.asarray(center) + radius * np.column_stack((np.cos(angles), np.sin(angles)))


def projected_circle(center, radius, matrix):
    """Return the true projected ellipse and its mean circle radius."""
    matrix = checked_matrix(matrix)
    denominator = matrix[2, :2] @ center + matrix[2, 2]
    if abs(denominator) <= radius * np.linalg.norm(matrix[2, :2]) + 1e-9:
        raise ValueError('The maze or a hole crosses the perspective horizon; adjust the handles')
    points = project_points(circle_outline(center, radius), matrix)
    if not np.isfinite(points).all() or np.max(np.abs(points)) > 1e8:
        raise ValueError('The projected maze is too large or unstable')
    (x, y), (major, minor), angle = cv2.fitEllipse(points.astype(np.float32))
    result = np.array([x, y, (major + minor) / 4, major / 2, minor / 2, angle])
    if not np.isfinite(result).all() or min(major, minor) <= 0:
        raise ValueError('The projected ellipse is invalid; adjust the handles')
    return result


def ellipse_contains(points, geometry, *, scale=1.0, padding=0.0, proportional_padding=0.0):
    """Test source-image points against rotated ellipses, without rectifying poses.

    Parameters
    ----------
    scale : float
        Multiplicative scaling of both semi-axes (e.g. ``1 + maze_buffer_zone``).
    padding : float
        Isotropic additive padding in pixels applied equally to both semi-axes.
    proportional_padding : float
        Direction-preserving additive padding (e.g. ``hotspot_radius`` in pixels
        measured along the un-foreshortened semi-major axis): grows the semi-major
        axis by ``proportional_padding`` and scales the semi-minor axis by the
        same ratio ``(major + proportional_padding) / major`` so concentric
        elliptical hotspots preserve aspect ratio and orientation under oblique
        perspective or lens distortion. Reduces to ``radius + proportional_padding``
        for circles.
    """
    if not set(ELLIPSE_COLUMNS).issubset(geometry.columns):
        raise ValueError('Ellipse geometry requires both radii and the angle')
    values = geometry[ELLIPSE_COLUMNS].to_numpy(dtype=float)
    if proportional_padding:
        major = np.maximum(values[:, 0], values[:, 1])
        prop_scale = np.divide(
            major + proportional_padding,
            major,
            out=np.full_like(major, np.nan),
            where=np.isfinite(major) & (major > 0),
        )
        axes = values[:, :2] * (scale * prop_scale[:, None]) + padding
    else:
        axes = values[:, :2] * scale + padding
    delta = np.asarray(points, dtype=float) - geometry[['Center_X', 'Center_Y']].to_numpy(dtype=float)
    angle = np.deg2rad(values[:, 2])
    x = delta[:, 0] * np.cos(angle) + delta[:, 1] * np.sin(angle)
    y = -delta[:, 0] * np.sin(angle) + delta[:, 1] * np.cos(angle)
    valid = np.isfinite(values).all(axis=1) & np.isfinite(delta).all(axis=1) & (axes > 0).all(axis=1)
    distance = np.full(len(values), np.inf)
    distance[valid] = (x[valid] / axes[valid, 0]) ** 2 + (y[valid] / axes[valid, 1]) ** 2
    return valid & ((distance <= 1) | np.isclose(distance, 1, rtol=1e-12, atol=0))
