import warnings

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from dlc_processing import dlc_to_centroids
from project_config import (hole_count, load_default_config, nonnegative_float, nonnegative_int,
                            positive_float, trial_end_frame)
from quality_checks import EscapeHoleMatchWarning, trial_quality_notes
from video_timing import VideoTiming


GEOMETRY_COLUMNS = ['Center_X', 'Center_Y', 'Radius']
ELLIPSE_COLUMNS = ['Ellipse_radius_1', 'Ellipse_radius_2', 'Ellipse_angle']
EXPORT_COLUMN_PRECISION = {
    **dict.fromkeys(GEOMETRY_COLUMNS, 2),
    **dict.fromkeys(ELLIPSE_COLUMNS, 2),
    **dict.fromkeys(
        ['Anterior_X', 'Anterior_Y', 'Posterior_X', 'Posterior_Y',
         'Body_angle', 'Anterior_dist', 'Posterior_dist'],
        2,
    ),
    'Timestamp_seconds': 5,
    'Trial_time_seconds': 5,
}


def format_table_for_export(data: pd.DataFrame) -> pd.DataFrame:
    """Round floating-point geometry, pose, and timestamp columns only for CSV export."""
    precision = {col: digits for col, digits in EXPORT_COLUMN_PRECISION.items() if col in data.columns}
    return data.round(precision) if precision else data.copy()


def _hole_ids(data, num_of_holes=None):
    observed = pd.to_numeric(data['Cluster'], errors='coerce').dropna().unique()
    if any(value < 0 or value != int(value) for value in observed):
        raise ValueError("Hole cluster IDs must be nonnegative integers")
    if num_of_holes is None:
        return sorted(int(value) for value in observed)
    ids = list(range(hole_count(num_of_holes)))
    if not set(observed).issubset(ids):
        raise ValueError("Detected cluster IDs exceed the configured num_of_holes")
    return ids


def match_escape_box_to_cluster(maze_df,
                                escape_box_coords,
                                num_of_holes=None, *, warn_if_far=True):
    """Return the ID of the hole nearest to a selected escape-hole point.

    Parameters
    ----------
    maze_df:
        Maze geometry with ``Cluster`` (hole ID), ``Center_X``, ``Center_Y``
        and optionally ``Radius`` columns, for example one frame of the
        maze table. Rows of the same hole are averaged.
    escape_box_coords:
        The selected ``(x, y)`` point, in the same coordinates as ``maze_df``.
    num_of_holes:
        Expected number of holes. If given, hole IDs outside
        ``0 .. num_of_holes - 1`` raise ``ValueError``.
    warn_if_far:
        Set to False to suppress the distance warning when drawing a QC image.

    Returns
    -------
    int
        ID of the nearest hole. An :class:`EscapeHoleMatchWarning` is issued
        when the point is further from that hole than twice its radius or half
        the smallest spacing between holes, whichever is larger.
    """
    escape_box_coords = np.asarray(escape_box_coords, dtype=float)
    if escape_box_coords.shape != (2,) or not np.isfinite(escape_box_coords).all():
        raise ValueError("Escape-hole coordinates must contain finite x and y values")

    cluster_ids = pd.to_numeric(maze_df['Cluster'], errors='coerce')
    centers = {}
    radii = {}
    for i in _hole_ids(maze_df, num_of_holes):
        search_df = maze_df[cluster_ids == i]
        if search_df.empty:
            continue
        cluster_coords = np.array([search_df["Center_X"].mean(), search_df["Center_Y"].mean()], dtype=float)
        if not np.isfinite(cluster_coords).all():
            continue
        centers[i] = cluster_coords
        radii[i] = float(search_df["Radius"].mean()) if "Radius" in search_df.columns else 0.0

    if not centers:
        raise ValueError("No detected hole is available to match the escape box")

    matched_cluster = -1
    closest_hit = np.inf
    for i, cluster_coords in centers.items():
        distance = float(np.linalg.norm(cluster_coords - escape_box_coords))
        if distance < closest_hit:
            closest_hit = distance
            matched_cluster = i

    matched_radius = radii.get(matched_cluster, 0.0)
    if not np.isfinite(matched_radius) or matched_radius < 0:
        matched_radius = 0.0
    min_hole_spacing = 0.0
    if len(centers) >= 2:
        all_centers = np.vstack(list(centers.values()))
        pairwise = np.linalg.norm(all_centers[:, None, :] - all_centers[None, :, :], axis=2)
        np.fill_diagonal(pairwise, np.inf)
        min_hole_spacing = float(np.min(pairwise))

    max_expected = max(2.0 * matched_radius, 0.5 * min_hole_spacing)
    if warn_if_far and max_expected > 0 and closest_hit > max_expected and not np.isclose(
            closest_hit, max_expected, rtol=1e-12, atol=0):
        warnings.warn(
            f"Selected escape-hole coordinates {tuple(round(float(v), 2) for v in escape_box_coords)} "
            f"are {closest_hit:.2f} px from matched hole {matched_cluster} "
            f"(exceeding threshold {max_expected:.2f} px = max(2 * radius={2 * matched_radius:.2f}, "
            f"0.5 * min_hole_spacing={0.5 * min_hole_spacing:.2f})). "
            "Verify the escape-hole selection and detected holes.",
            EscapeHoleMatchWarning,
            stacklevel=2,
        )
    return matched_cluster


def _sort_frame_clusters(data):
    """Keep numeric hole IDs ascending within frames, with main_maze last."""
    return data.sort_values(
        ['Frame', 'Cluster'], kind='stable',
        key=lambda column: pd.to_numeric(column, errors='coerce') if column.name == 'Cluster' else column,
        na_position='last',
    ).reset_index(drop=True)


def _centered_time_smooth(values: np.ndarray, times: np.ndarray, window_seconds: float) -> np.ndarray:
    """Centered binary smoothing over [t_i - W/2, t_i + W/2] using exact timestamps."""
    if window_seconds <= 0 or len(values) == 0:
        return values.astype(int, copy=True)
    half = window_seconds / 2.0
    tol = 1e-12 * max(1.0, float(abs(times[-1]) + abs(times[0])))
    left = np.searchsorted(times, times - half - tol, side="left")
    right = np.searchsorted(times, times + half + tol, side="right")
    counts = right - left
    prefix = np.empty(len(values) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(values, out=prefix[1:])
    sums = prefix[right] - prefix[left]
    return (2 * sums >= counts).astype(int)


def merge_and_calculate_distances(
    maze_df, centroids_df, start_frame, end_frame,
    hotspot_radius=15, critical_angle=45,
    smoothing_window_seconds=None, *, fps=None, timing=None,
):
    """Join geometry and centroids per frame and flag hole interactions.

    All coordinates must share one metric frame. The workflow passes maze-plane
    coordinates (see ``maze_plane``), where holes are circles and ``hotspot_radius``
    and distances have the same scale everywhere on the maze.
    """
    defaults = load_default_config()
    if smoothing_window_seconds is None:
        smoothing_window_seconds = defaults['smoothing_window_seconds']
    smoothing_window_seconds = nonnegative_float(smoothing_window_seconds, 'smoothing_window_seconds')
    if timing is None:
        fps_val = positive_float(defaults['video_fps'] if fps is None else fps, 'video_fps')
        timing = VideoTiming(fps=fps_val)

    # Join only the trial window without changing the caller's centroid table.
    maze_df = maze_df[(maze_df['Frame'] >= start_frame) & (maze_df['Frame'] <= end_frame)]

    # Merging centroids data into the maze dataframe based on the frame
    merged_df = maze_df.merge(centroids_df, on='Frame', validate='many_to_one').sort_values('Frame', kind='stable')
    center = merged_df[['Center_X', 'Center_Y']].to_numpy(dtype=float)
    anterior = merged_df[['Anterior_X', 'Anterior_Y']].to_numpy(dtype=float)
    posterior = merged_df[['Posterior_X', 'Posterior_Y']].to_numpy(dtype=float)
    to_hole = center - posterior
    body = anterior - posterior
    denominator = np.linalg.norm(to_hole, axis=1) * np.linalg.norm(body, axis=1)
    # Coincident or missing centroids have no defined orientation.
    cosine = np.divide((to_hole * body).sum(axis=1), denominator,
                       out=np.full(len(merged_df), np.nan), where=denominator > 0)

    merged_df['Body_angle'] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    merged_df['Anterior_dist'] = np.linalg.norm(anterior - center, axis=1)
    merged_df['Posterior_dist'] = np.linalg.norm(center - posterior, axis=1)

    merged_df['Is_mouse_interacting'] = 0

    # Boolean masks to find frames where mouse is interacting with holes (full float64 precision).
    distance_mask = merged_df['Anterior_dist'] <= (merged_df['Radius'] + hotspot_radius)
    if any(column.startswith('Ellipse_') for column in merged_df.columns):
        from maze_geometry import ellipse_contains
        # Circles get radius + hotspot_radius. Locally refined (lens-distortion)
        # ellipses grow their semi-major axis by hotspot_radius and keep their shape.
        distance_mask = ellipse_contains(anterior, merged_df, proportional_padding=hotspot_radius)

    angle_mask = merged_df['Body_angle'] < critical_angle
    hole_mask = merged_df['Cluster'] != 'main_maze'
    merged_df.loc[angle_mask & distance_mask & hole_mask, 'Is_mouse_interacting'] = 1

    if not merged_df.empty and smoothing_window_seconds > 0:
        frames_all = merged_df['Frame'].to_numpy(dtype=np.int64)
        times_all = timing.seconds_at_frame(frames_all)
        interacting = merged_df['Is_mouse_interacting'].to_numpy(dtype=np.int64, copy=True)
        for cluster_value, positions in merged_df.groupby('Cluster', sort=False).indices.items():
            if cluster_value == 'main_maze':
                continue
            interacting[positions] = _centered_time_smooth(
                interacting[positions], times_all[positions], smoothing_window_seconds,
            )
        merged_df['Is_mouse_interacting'] = interacting

    return _sort_frame_clusters(merged_df)


def _resolve_hole_overlaps(interactions, trial):
    """Keep one cleaned candidate per frame by angle, then anterior distance.

    Rank full float64 measurements (with 1e-12 tie tolerance), never hole IDs
    or row order. Frames tied on both measures, or with no usable candidate
    geometry, remain unassigned. Single-candidate frames retain gap-fill behavior.
    """
    values = interactions.to_numpy(dtype=int, copy=True)
    overlap_rows = np.flatnonzero(values.sum(axis=1) > 1)
    if not len(overlap_rows):
        return interactions.copy(), np.array([], dtype=int)

    frames = interactions.index[overlap_rows]
    keys = pd.MultiIndex.from_product([frames, interactions.columns])
    measurements = (trial.set_index(['Frame', 'Cluster_num'])
                    .reindex(index=keys, columns=['Body_angle', 'Anterior_dist'])
                    .to_numpy(dtype=float).reshape(len(frames), len(interactions.columns), 2))
    angles, distances = measurements.transpose(2, 0, 1)
    eligible = ((values[overlap_rows] == 1) & np.isfinite(angles) & np.isfinite(distances)
                & (angles >= 0) & (angles <= 180) & (distances >= 0))
    smallest_angle = np.where(eligible, angles, np.inf).min(axis=1, keepdims=True)
    best_angle = eligible & np.isclose(angles, smallest_angle, rtol=1e-12, atol=1e-12)
    shortest_distance = np.where(best_angle, distances, np.inf).min(axis=1, keepdims=True)
    winners = best_angle & np.isclose(distances, shortest_distance, rtol=1e-12, atol=1e-12)
    ambiguous = winners.sum(axis=1) != 1
    winners[ambiguous] = False
    values[overlap_rows] = winners.astype(int)
    resolved = pd.DataFrame(values, index=interactions.index, columns=interactions.columns)
    return resolved, frames[ambiguous].to_numpy(dtype=int)


def _frame_end_times(full_frames: np.ndarray, times: np.ndarray, timing: VideoTiming) -> np.ndarray:
    """End timestamp of each frame's presentation occupancy interval."""
    n = len(full_frames)
    if n == 0:
        return np.array([], dtype=np.float64)
    end_times = np.empty(n, dtype=np.float64)
    if n > 1:
        end_times[:-1] = times[1:]
    last_frame = int(full_frames[-1])
    if timing.timestamps is None or last_frame + 1 < timing.frame_count:
        end_times[-1] = timing.seconds_at_frame(last_frame + 1)
    elif n > 1:
        end_times[-1] = times[-1] + (times[-1] - times[-2])
    elif last_frame > 0:
        end_times[-1] = times[-1] + (timing.seconds_at_frame(last_frame) - timing.seconds_at_frame(last_frame - 1))
    else:
        end_times[-1] = times[-1] + 1.0 / timing.fps
    return end_times


def _fill_short_gaps_seconds(arr: np.ndarray, times: np.ndarray, end_times: np.ndarray,
                             max_gap_seconds: float) -> np.ndarray:
    out = arr.copy()
    if max_gap_seconds <= 0 or len(out) < 3:
        return out
    zeros = (out == 0)
    changes = np.diff(np.r_[False, zeros, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    for start, stop in zip(starts, stops):
        if start > 0 and stop < len(out):
            duration = float(end_times[stop - 1] - times[start])
            if duration <= max_gap_seconds or np.isclose(duration, max_gap_seconds, rtol=1e-12, atol=0):
                out[start:stop] = 1
    return out


def _remove_short_events_seconds(arr: np.ndarray, times: np.ndarray, end_times: np.ndarray,
                                 min_visit_seconds: float) -> np.ndarray:
    out = arr.copy()
    if min_visit_seconds <= 0 or len(out) == 0:
        return out
    ones = (out == 1)
    changes = np.diff(np.r_[False, ones, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    for start, stop in zip(starts, stops):
        duration = float(end_times[stop - 1] - times[start])
        if duration < min_visit_seconds and not np.isclose(duration, min_visit_seconds, rtol=1e-12, atol=0):
            out[start:stop] = 0
    return out


def _rejoin_split_visits(visits: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Rejoin two visits to one hole that an overlap split without another visit in between.

    *candidates* are the cleaned traces before overlaps were resolved, and
    *visits* the final ones. A neighbor can win part of an overlap and then be
    dropped as too short, which leaves frames with no hole in the middle of a
    visit. So can a tie, or lost tracking while two holes are active. The frames
    are given back when the hole met its own criteria on all of them. Any visit
    to another hole in between keeps the two visits apart.
    """
    rejoined = visits.copy()
    unassigned = visits.sum(axis=1).to_numpy() == 0
    for c in visits.columns:
        arr = visits[c].to_numpy(dtype=int, copy=True)
        free = unassigned & (candidates[c].to_numpy() == 1)
        changes = np.diff(np.r_[0, arr, 0])
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        for stop, start in zip(stops[:-1], starts[1:]):
            if free[stop:start].all():
                arr[stop:start] = 1
        rejoined[c] = arr
    return rejoined


def classify_visits(holes, escape_hole):
    """Name the error of each visit, from the visited holes in order.

    A first visit to a hole is a ``Reference_error``, going back to the hole
    that was visited last a ``Repetitive_error``, and any other return a
    ``Working_error``. Errors count only until the escape hole is found: its
    first visit and all later visits are ``None``. The analysis and the manual
    annotator both use these rules.
    """
    kinds, seen, previous = [], set(), None
    for hole in holes:
        if hole == escape_hole or escape_hole in seen:
            kinds.append(None)
        elif hole not in seen:
            kinds.append('Reference_error')
        else:
            kinds.append('Repetitive_error' if hole == previous else 'Working_error')
        seen.add(hole)
        previous = hole
    return kinds


def _smooth_trajectory(coords: np.ndarray, times: np.ndarray, window_seconds: float | None) -> np.ndarray:
    """Optional light time-aware denoising before path-length & speed integration.

    Uses Savitzky-Golay (polyorder <= 2) on uniformly sampled contiguous segments
    and tricube-weighted local polynomial regression (degree <= 2) on variable-rate
    segments, never smoothing across tracking gaps.
    """
    if window_seconds is None or window_seconds <= 0 or len(coords) < 3:
        return coords

    result = coords.astype(np.float64, copy=True)
    dts = np.diff(times)
    median_dt = float(np.median(dts)) if len(dts) else 0.0
    gap_limit = max(0.5, 2.0 * window_seconds, 4.0 * median_dt)
    breaks = np.flatnonzero(dts > gap_limit) + 1
    starts = np.r_[0, breaks]
    stops = np.r_[breaks, len(coords)]

    for seg_start, seg_stop in zip(starts, stops):
        seg_len = int(seg_stop - seg_start)
        if seg_len < 3:
            continue
        seg_t = times[seg_start:seg_stop]
        seg_xy = coords[seg_start:seg_stop]
        seg_dt = np.diff(seg_t)
        mean_dt = float(np.mean(seg_dt))
        uniform = mean_dt > 0 and np.allclose(seg_dt, mean_dt, rtol=1e-4, atol=1e-9)
        if uniform:
            win = int(round(window_seconds / mean_dt))
            if win < 3:
                continue
            if win % 2 == 0:
                win += 1
            if win > seg_len:
                win = seg_len if seg_len % 2 == 1 else seg_len - 1
            if win < 3:
                continue
            result[seg_start:seg_stop] = savgol_filter(
                seg_xy, window_length=win, polyorder=min(2, win - 1), axis=0,
            )
        else:
            half = window_seconds / 2.0
            tol = 1e-12 * max(1.0, float(seg_t[-1] - seg_t[0]))
            left = np.searchsorted(seg_t, seg_t - half - tol, side="left")
            right = np.searchsorted(seg_t, seg_t + half + tol, side="right")
            for idx in range(seg_len):
                lo, hi = int(left[idx]), int(right[idx])
                count = hi - lo
                if count < 3:
                    continue
                dt_local = seg_t[lo:hi] - seg_t[idx]
                u = np.clip(np.abs(dt_local) / max(half, 1e-12), 0.0, 1.0)
                w = (1.0 - u ** 3) ** 3
                if np.count_nonzero(w > 0) < 3:
                    w = np.ones(count, dtype=np.float64)
                degree = 2 if count >= 4 else 1
                design = np.column_stack([dt_local ** p for p in range(degree + 1)])
                sw = np.sqrt(w)[:, None]
                coeffs, *_ = np.linalg.lstsq(design * sw, seg_xy[lo:hi] * sw, rcond=None)
                result[seg_start + idx] = coeffs[0]
    return result


def calculate_indices(
    merged_df: pd.DataFrame,
    escape_box_cluster: int,
    start_frame: int,
    end_frame: int,
    fps: float | None = None,
    num_of_holes: int | None = None,
    min_visit_seconds: float | None = None,
    max_gap_seconds: float | None = None,
    max_trial_duration: float | None = None,
    physical_maze_diameter: float | None = None,
    *,
    timing: VideoTiming | None = None,
    return_event_timeline: bool = False,
    trajectory_smoothing_seconds: float | None = None,
    tracking_check_fraction: float | None = None,
):
    """
    Calculate reference, working, and repetitive errors on a trial as mutually
    exclusive categories (first visits, non-consecutive revisits to previously
    visited holes, and back-to-back visits to the same hole—repetitive errors
    are excluded from working errors),
    after cleaning frame-wise noise using the configured video clock by:
      1) Bridging flanked gaps <= max_gap_seconds
      2) Removing interactions shorter than min_visit_seconds
      3) Resolving overlaps by smaller body angle, then shorter anterior distance
      4) Removing newly shortened events, without refilling gaps
      5) Rejoining two visits to one hole when no hole was assigned in between
         and that hole stayed active there after steps 1-2

    Distance and speed calibration:
      Coordinates must be metric, i.e. the same scale everywhere on the maze.
      The workflow passes maze-plane coordinates (see ``maze_plane``).
      - When ``physical_maze_diameter`` (in cm) is provided, distances are scaled
        by ``physical_maze_diameter / (2 * main_maze Radius)`` and reported in
        ``cm`` / ``cm/s``. A ValueError is raised if no valid ``main_maze`` radius
        is available, rather than silently reporting pixels.
      - When ``physical_maze_diameter`` is ``None``, distances are reported in
        the input coordinate units (``px`` / ``px/s``).

    Interaction time and first-hole measures use the same cleaned, exclusive
    visits as the error counts:
      - ``Time_interacting_with_escape_box`` and
        ``Time_interacting_with_non_escape_holes``: summed duration (seconds)
        of all frames assigned to the escape hole, or to any other hole, over
        the whole analyzed trial. Each frame lasts until the next frame's
        timestamp. NaN when no trial frame has both body centroids.
      - ``First_hole_angle_deviation``: angle (degrees, 0-180) around the maze
        centre between the escape hole and the first visited hole, i.e.
        ``360 / N`` times the number of hole positions separating them along
        the shorter arc. Hole IDs must run consecutively around the maze, as
        maze registration numbers them. NaN when no hole was visited.
      - ``Time_to_find_escape_box`` is NaN when the escape hole was never
        visited.

    Returns:
      - df_out: full-float64 capped trial table with cleaned interaction, searched, and escape flags
      - output: dict with Time_to_find_escape_box, Reference_error, Working_error, Repetitive_error, etc.
      - event_timeline (when return_event_timeline=True): one row per analyzed
        frame with cumulative Reference_error, Working_error, Repetitive_error.
    """
    defaults = load_default_config()
    fps = positive_float(defaults['video_fps'] if fps is None else fps, 'video_fps')
    timing = timing if timing is not None else VideoTiming(fps=fps)
    if physical_maze_diameter is not None:
        physical_maze_diameter = positive_float(physical_maze_diameter, 'physical_maze_diameter')
    start_frame = nonnegative_int(start_frame, 'start_frame')
    end_frame = nonnegative_int(end_frame, 'end_frame')
    if min_visit_seconds is None:
        min_visit_seconds = defaults['min_visit_seconds']
    min_visit_seconds = nonnegative_float(min_visit_seconds, 'min_visit_seconds')
    if max_gap_seconds is None:
        max_gap_seconds = min_visit_seconds
    max_gap_seconds = nonnegative_float(max_gap_seconds, 'max_gap_seconds')
    if trajectory_smoothing_seconds is not None:
        trajectory_smoothing_seconds = nonnegative_float(
            trajectory_smoothing_seconds, 'trajectory_smoothing_seconds',
        )
    end_frame = trial_end_frame(start_frame, end_frame, fps, max_trial_duration, timing=timing)
    if end_frame < start_frame:
        raise ValueError('end_frame must be greater than or equal to start_frame')
    hole_ids = _hole_ids(merged_df, num_of_holes)

    # Export only the analyzed window, with the same cleaned flags used for indices.
    df_out = merged_df.loc[merged_df['Frame'].between(start_frame, end_frame)].copy()
    if df_out.duplicated(['Frame', 'Cluster']).any():
        raise ValueError('Expected at most one interaction row per frame and cluster')
    if not df_out['Is_mouse_interacting'].isin([0, 1]).all():
        raise ValueError('Interaction flags must be binary (0 or 1)')
    df_out['Timestamp_seconds'] = timing.seconds_at_frame(df_out['Frame'].to_numpy())
    df_out['Trial_time_seconds'] = df_out['Timestamp_seconds'] - timing.seconds_at_frame(start_frame)
    cluster_numbers = pd.to_numeric(df_out['Cluster'], errors='coerce')
    df_out['Is_escape_box'] = (cluster_numbers == escape_box_cluster).astype(int)

    # 2) Restrict to our trial window
    trial = df_out.copy()
    trial['Cluster_num'] = pd.to_numeric(trial['Cluster'], errors='coerce')
    trial = trial[trial['Cluster_num'].notna()].copy()
    trial['Cluster_num'] = trial['Cluster_num'].astype(int)

    # 3) Build a full trial-frame x configured/inferred-hole binary matrix.
    full_frames = np.arange(start_frame, end_frame + 1, dtype=np.int64)
    full_times = timing.seconds_at_frame(full_frames)
    end_times = _frame_end_times(full_frames, full_times, timing)
    pivot = (
        trial
          .pivot_table(index='Frame',
                       columns='Cluster_num',
                       values='Is_mouse_interacting',
                       aggfunc='max',
                       fill_value=0)
          .reindex(index=full_frames, columns=hole_ids, fill_value=0)
          .fillna(0)
          .sort_index()
    )
    pivot = pivot.sort_index(axis=1)

    # 4) Clean each cluster's trace using elapsed video time
    smooth = pivot.copy().astype(int)
    for c in pivot.columns:
        arr = pivot[c].to_numpy(dtype=int)
        arr = _fill_short_gaps_seconds(arr, full_times, end_times, max_gap_seconds)
        arr = _remove_short_events_seconds(arr, full_times, end_times, min_visit_seconds)
        smooth[c] = arr

    # Independent smoothing/gap filling can activate several holes on one frame.
    # Resolve those overlaps before extracting visits or locating escape, then
    # remove bouts shortened by arbitration. Do not refill gaps after this step:
    # that could cover a real visit to another hole. Only rejoin a visit across
    # frames that no hole ended up with.
    candidates = smooth
    smooth, ambiguous_frames = _resolve_hole_overlaps(candidates, trial)
    for c in smooth.columns:
        smooth[c] = _remove_short_events_seconds(
            smooth[c].to_numpy(dtype=int), full_times, end_times, min_visit_seconds,
        )
    smooth = _rejoin_split_visits(smooth, candidates)
    unassigned = smooth.loc[ambiguous_frames].sum(axis=1).to_numpy() == 0
    ambiguous_frames = ambiguous_frames[unassigned]

    # 5) Extract "events" = contiguous runs of 1's for each cluster
    events = []  # list of (cluster, start_frame, end_frame)
    for c in smooth.columns:
        arr = smooth[c].to_numpy(dtype=int)
        changes = np.diff(np.r_[0, arr, 0])
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        for start_i, stop_i in zip(starts, stops):
            events.append((c, int(full_frames[start_i]), int(full_frames[stop_i - 1])))

    # sort by real time
    events.sort(key=lambda x: x[1])

    # 6) Find first escape-box event
    escape_idx = None
    for idx, (c, sf, ef) in enumerate(events):
        if c == escape_box_cluster:
            escape_idx = idx
            escape_start = sf
            break

    if escape_idx is None:
        # never found escape
        escape_start = end_frame
        time_to_find = np.nan
        considered = events
    else:
        time_to_find = timing.elapsed(start_frame, escape_start)
        considered = events[:escape_idx]

    quality_notes = trial_quality_notes(
        df_out, full_frames, ambiguous_frames=ambiguous_frames[ambiguous_frames <= escape_start],
        tracking_check_fraction=tracking_check_fraction,
    )

    # 7) Classify the same ordered visits for both the scoreboard and totals.
    # The exclusive trace defines the same visits for scoring and annotations.
    error_columns = ['Reference_error', 'Working_error', 'Repetitive_error']
    increments = np.zeros((len(full_frames), 3), dtype=np.int64)
    kinds = classify_visits([c for c, _sf, _ef in considered], escape_box_cluster)
    for (_c, sf, _ef), kind in zip(considered, kinds):
        increments[sf - start_frame, error_columns.index(kind)] += 1
    cumulative = increments.cumsum(axis=0)
    event_timeline = pd.DataFrame(cumulative, columns=error_columns)
    event_timeline.insert(0, 'Frame', full_frames)
    reference_error, working_error, repetitive_error = map(int, cumulative[-1])

    # Time spent at the escape hole and at all other holes, from the same
    # exclusive visit trace. A frame lasts until the next frame's timestamp,
    # so the sum over a visit equals the visit duration used above.
    frame_durations = end_times - full_times
    tracked_frames = df_out[
        ['Frame', 'Anterior_X', 'Posterior_X', 'Anterior_Y', 'Posterior_Y']
    ].replace([np.inf, -np.inf], np.nan).dropna()['Frame']
    if len(tracked_frames) and escape_box_cluster in smooth.columns:
        assigned = smooth.to_numpy(dtype=bool)
        escape_mask = assigned[:, list(smooth.columns).index(escape_box_cluster)]
        other_mask = assigned.any(axis=1) & ~escape_mask
        escape_time = float(frame_durations[escape_mask].sum())
        other_holes_time = float(frame_durations[other_mask].sum())
    else:
        escape_time = other_holes_time = np.nan

    # Angle around the maze between the escape hole and the first visited hole.
    if events and escape_box_cluster in hole_ids:
        # IDs run 0..N-1, so the largest ID gives N when num_of_holes is not set.
        n_holes = hole_count(num_of_holes) if num_of_holes is not None else max(hole_ids) + 1
        steps = abs(int(events[0][0]) - int(escape_box_cluster)) % n_holes
        first_hole_deviation = 360.0 / n_holes * min(steps, n_holes - steps)
    else:
        first_hole_deviation = np.nan

    keys = pd.MultiIndex.from_arrays([df_out['Frame'], cluster_numbers])
    cleaned_flags = smooth.stack()
    searched_flags = smooth.cummax().stack()
    df_out['Is_mouse_interacting'] = cleaned_flags.reindex(keys, fill_value=0).to_numpy(dtype=int)
    df_out['Searched'] = searched_flags.reindex(keys, fill_value=0).to_numpy(dtype=int)

    # 8) Compute distance and speed at full float64 precision (with optional denoising
    #    and automatic cm calibration from physical_maze_diameter).
    cm_per_px: float | None = None
    if physical_maze_diameter is not None:
        main_rows = merged_df.loc[merged_df['Cluster'] == 'main_maze']
        radii = (
            pd.to_numeric(main_rows['Radius'], errors='coerce').to_numpy(dtype=np.float64)
            if 'Radius' in main_rows.columns else np.empty(0)
        )
        valid_radii = radii[np.isfinite(radii) & (radii > 0.0)]
        if not len(valid_radii):
            raise ValueError(
                "physical_maze_diameter requires a valid main_maze Radius to convert distances to cm"
            )
        cm_per_px = physical_maze_diameter / (2.0 * float(np.median(valid_radii)))

    distance_unit = 'cm' if cm_per_px is not None else 'px'
    usable = df_out[
        ['Frame', 'Anterior_X', 'Posterior_X', 'Anterior_Y', 'Posterior_Y']
    ].replace([np.inf, -np.inf], np.nan).dropna()
    usable = usable.drop_duplicates(subset='Frame').sort_values('Frame')

    def _path_metrics(frames_arr: np.ndarray, path_xy: np.ndarray) -> tuple[float, float]:
        if len(frames_arr) < 2:
            return 0.0, 0.0
        deltas = np.diff(path_xy, axis=0)
        total_dist = float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())
        elapsed = timing.elapsed(int(frames_arr[0]), int(frames_arr[-1]))
        speed = total_dist / elapsed if elapsed > 0 else 0.0
        return float(total_dist), float(speed)

    if len(usable) >= 2:
        usable_frames = usable['Frame'].to_numpy(dtype=np.int64)
        usable_times = timing.seconds_at_frame(usable_frames)
        mid_xy = np.column_stack((
            0.5 * (usable['Anterior_X'].to_numpy(dtype=np.float64) + usable['Posterior_X'].to_numpy(dtype=np.float64)),
            0.5 * (usable['Anterior_Y'].to_numpy(dtype=np.float64) + usable['Posterior_Y'].to_numpy(dtype=np.float64)),
        ))
        metric_xy = mid_xy * cm_per_px if cm_per_px is not None else mid_xy

        metric_xy = _smooth_trajectory(metric_xy, usable_times, trajectory_smoothing_seconds)
        total_distance, average_speed = _path_metrics(usable_frames, metric_xy)
        before_mask = usable_frames <= escape_start
        distance_before_escape, _ = _path_metrics(usable_frames[before_mask], metric_xy[before_mask])
    else:
        total_distance, average_speed, distance_before_escape = 0.0, 0.0, 0.0

    output = {
        'Experiment_start': start_frame,
        'Experiment_end': end_frame,
        'Time_to_find_escape_box': round(time_to_find, 1),
        'Time_to_enter_escape_box': round(timing.elapsed(start_frame, end_frame), 1),
        'Reference_error': reference_error,
        'Working_error': working_error,
        'Repetitive_error': repetitive_error,
        'Time_interacting_with_escape_box': round(escape_time, 1),
        'Time_interacting_with_non_escape_holes': round(other_holes_time, 1),
        'First_hole_angle_deviation': round(first_hole_deviation, 2),
        'Total_distance_traveled': round(total_distance, 2),
        'Total_distance_unit': distance_unit,
        'Distance_traveled_before_escape': round(distance_before_escape, 2),
        'Distance_before_escape_unit': distance_unit,
        'Average_speed': round(average_speed, 2),
        'Average_speed_unit': f"{distance_unit}/s",
        'Notes': quality_notes,
    }

    # Retain full float64 precision in memory; CSV writers apply format_table_for_export().
    df_out = _sort_frame_clusters(df_out)
    if return_event_timeline:
        return df_out, output, event_timeline
    return df_out, output
