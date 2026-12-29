"""Read and filter DLC keypoints before calculating weighted body centroids."""
import csv
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from project_config import (load_default_config, nonnegative_float, positive_float, probability,
                            validate_keypoint_weighting)
from quality_checks import warn_missing_mouse_coordinates
from video_timing import VideoTiming


def resolve_dlc_file(path):
    """Prefer CSV over H5/HDF5 with the same tracking basename, even for explicit H5 paths."""
    path = Path(path)
    if path.suffix.lower() not in {'.csv', '.h5', '.hdf5'}:
        raise ValueError("DLC input must be a CSV, H5 or HDF5 file")
    candidates = [path.with_suffix('.csv'), path.with_suffix('.CSV'),
                  path.with_suffix('.h5'), path.with_suffix('.H5'), path.with_suffix('.hdf5'), path.with_suffix('.HDF5')]
    if path.suffix.lower() == '.csv':
        candidates = [path] + [candidate for candidate in candidates if candidate != path]
    elif path.suffix.lower() in {'.h5', '.hdf5'}:
        candidates = candidates[:2] + [path] + [c for c in candidates[2:] if c != path]
    return next((candidate for candidate in candidates if candidate.is_file()), path)


def read_dlc_hdf(path):
    """Read the standard DLC pandas table without loading DeepLabCut itself."""
    try:
        with pd.HDFStore(path, mode='r') as store:
            keys = store.keys()
            key = '/df_with_missing' if '/df_with_missing' in keys else keys[0] if len(keys) == 1 else None
            if key is None:
                raise ValueError("DLC H5 must contain df_with_missing or a single unambiguous table")
            table = store[key]
    except ImportError as exc:
        raise ImportError("DLC H5 input requires PyTables: python -m pip install tables") from exc
    if not isinstance(table, pd.DataFrame) or not isinstance(table.columns, pd.MultiIndex):
        raise ValueError("Expected a DLC H5 dataframe with hierarchical coordinate columns")
    if not table.columns.is_unique:
        raise ValueError("DLC bodypart/coordinate columns must be unique and named")
    return table


def load_dlc_data(path, bodyparts, *, start_frame, end_frame, total_frames):
    """Standardize CSV/H5 input; a preferred CSV error never falls back to H5."""
    path = resolve_dlc_file(path)
    if path.suffix.lower() == '.csv':
        return load_dlc_csv(path, bodyparts, start_frame=start_frame,
                            end_frame=end_frame, total_frames=total_frames)
    table = read_dlc_hdf(path)
    if table.columns.nlevels != 3:
        raise ValueError("Analysis requires one scorer and one animal with x/y/likelihood columns")
    scorers, parts, axes = (table.columns.get_level_values(i).tolist() for i in range(3))
    if len(set(scorers)) != 1 or any(axis not in {'x', 'y', 'likelihood'} for axis in axes):
        raise ValueError("Analysis requires one scorer and one animal with x/y/likelihood columns")
    return _normalize_dlc(table, scorers, parts, axes, bodyparts,
                          start_frame=start_frame, end_frame=end_frame, total_frames=total_frames)


def read_dlc_csv_table(path, header_count=None):
    """Read three/four-row DLC headers without dropping an all-missing frame zero."""
    with open(path, newline='', encoding='utf-8-sig') as stream:
        headers = list(itertools.islice(csv.reader(stream), 4))
    if header_count is None:
        candidates = [i + 1 for i, row in enumerate(headers) if i in (2, 3)
                      and {'x', 'y'}.issubset(row[1:])
                      and set(row[1:]).issubset({'x', 'y', 'z', 'likelihood'})]
        header_count = candidates[-1] if candidates else None
    if header_count not in (3, 4) or len(headers) < header_count:
        raise ValueError('Expected a DLC CSV with three or four complete header rows')
    headers = headers[:header_count]
    if len({len(row) for row in headers}) != 1 or len(headers[0]) < 4:
        raise ValueError('Expected a DLC CSV with complete coordinate header rows')
    table = pd.read_csv(path, skiprows=header_count, header=None, index_col=0)
    if len(table.columns) != len(headers[-1]) - 1:
        raise ValueError('DLC data width does not match its coordinate headers')
    index_name = None
    if (len(table) and isinstance(table.index[0], str)
            and pd.isna(pd.to_numeric(table.index[0], errors='coerce')) and table.iloc[0].isna().all()):
        index_name = table.index[0]
        table = table.iloc[1:]
    table.columns = pd.MultiIndex.from_arrays([row[1:] for row in headers], names=[row[0] or None for row in headers])
    table.index.name = index_name
    return table


def load_dlc_csv(path, bodyparts, *, start_frame, end_frame, total_frames):
    """Read and validate a single-animal, single-scorer CSV with original frame IDs."""
    table = read_dlc_csv_table(path, header_count=3)
    scorers, parts, axes = (table.columns.get_level_values(i).tolist() for i in range(3))
    if len(set(scorers)) != 1 or any(axis not in {'x', 'y', 'likelihood'} for axis in axes):
        raise ValueError('Analysis requires one scorer and one animal with x/y/likelihood columns')
    return _normalize_dlc(table, scorers, parts, axes, bodyparts,
                          start_frame=start_frame, end_frame=end_frame, total_frames=total_frames)


def _normalize_dlc(table, scorers, parts, axes, bodyparts, *, start_frame, end_frame, total_frames):
    groups = {}
    for position, (part, axis) in enumerate(zip(parts, axes)):
        group = groups.setdefault(part, {})
        if not part or axis in group:
            raise ValueError("DLC bodypart/coordinate columns must be unique and named")
        group[axis] = position
    if any(set(group) != {"x", "y", "likelihood"} for group in groups.values()):
        raise ValueError("Each DLC bodypart must have x, y, and likelihood columns")
    missing = sorted(set(bodyparts).difference(groups))
    if missing:
        raise ValueError("DLC file is missing required bodyparts: " + ", ".join(missing))
    if isinstance(table.index, pd.MultiIndex):
        raise ValueError('DLC frame numbers must be a single integer index')
    frames = pd.to_numeric(table.index, errors="coerce").to_numpy(dtype=float)
    if (not len(frames) or not np.isfinite(frames).all() or np.any(frames < 0)
            or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) <= 0)):
        raise ValueError("DLC frame numbers must be nonnegative, unique, increasing integers")
    if frames[-1] >= total_frames:
        raise ValueError("DLC frame numbers extend beyond the video's decoded frame range")
    selected = frames[(frames >= start_frame) & (frames <= end_frame)]
    if not np.array_equal(selected, np.arange(start_frame, end_frame + 1)):
        raise ValueError("DLC CSV must contain every selected trial frame; check the video/CSV pairing")
    columns = {}
    for part, group in groups.items():
        for axis, suffix in (("x", ""), ("y", ".1"), ("likelihood", ".2")):
            name = part + suffix
            if name in columns:
                raise ValueError("DLC bodypart names collide after coordinate normalization")
            columns[name] = pd.to_numeric(table.iloc[:, group[axis]], errors="raise").to_numpy(dtype=float)
    return pd.DataFrame(columns, index=frames.astype(np.int64))


def linear_confidence_weights(likelihoods):
    """Weight equal to the likelihood; confidence/maze/speed filters still apply."""
    return np.asarray(likelihoods, dtype=float)


def confidence_weight(p):
    """Endpoint-normalized double sigmoid, with zero weight below 0.20."""
    p = np.asarray(p, dtype=float)

    def f(x):
        return 0.30 * expit(9 * (x - 0.35)) + 0.70 * expit(50 * (x - 0.75))

    w = (f(p) - f(0)) / (f(1) - f(0))
    return np.where(p >= 0.20, w, 0.0)


# The functions behind each choice of the keypoint_weighting setting.
KEYPOINT_WEIGHTS = {"double_sigmoid": confidence_weight, "linear": linear_confidence_weights}


_UNSET = object()


def filter_dlc_detections(df, maze_df, *, maze_buffer_zone=None,
                          dlc_confidence_cutoff=None,
                          average_mouse_body_length=None,
                          body_length_per_second_threshold=None,
                          anatomical_coherence_body_lengths=_UNSET,
                          fps=None, timing=None):
    """Return a copy with rejected DLC x/y/likelihood triplets set to NaN.

    The index contains original video frame numbers in increasing order. All
    complete DLC triplets are filtered by confidence and that frame's main-maze
    circle, then by per-frame anatomical coherence against the median of valid
    keypoints (when at least 3 valid keypoints exist on a frame), and finally
    against the last accepted position of the same keypoint. Speed is in
    pixels/second; body length must use the same pixels as the DLC coordinates.
    Missing/invalid maze geometry rejects all detections for that frame.
    """
    defaults = load_default_config()
    buffer_zone = float(defaults["maze_buffer_zone"] if maze_buffer_zone is None else maze_buffer_zone)
    if not np.isfinite(buffer_zone) or buffer_zone <= -1:
        raise ValueError("maze_buffer_zone must be finite and greater than -1")
    radius_multiplier = 1.0 + buffer_zone
    confidence_cutoff = probability(
        defaults["dlc_confidence_cutoff"] if dlc_confidence_cutoff is None else dlc_confidence_cutoff,
        "dlc_confidence_cutoff",
    )
    body_length = positive_float(
        defaults["average_mouse_body_length"] if average_mouse_body_length is None else average_mouse_body_length,
        "average_mouse_body_length",
    )
    speed_threshold = positive_float(
        defaults["body_length_per_second_threshold"] if body_length_per_second_threshold is None
        else body_length_per_second_threshold,
        "body_length_per_second_threshold",
    )
    coherence_setting = (
        defaults.get("anatomical_coherence_body_lengths", 1.5)
        if anatomical_coherence_body_lengths is _UNSET
        else anatomical_coherence_body_lengths
    )
    max_coherence_offset = (
        positive_float(coherence_setting, "anatomical_coherence_body_lengths") * body_length
        if coherence_setting is not None
        else None
    )
    max_speed = positive_float(body_length * speed_threshold, "maximum keypoint speed")
    timing = timing if timing is not None else VideoTiming(
        fps=defaults["video_fps"] if fps is None else fps
    )
    times = timing.seconds_at_frame(df.index.to_numpy())
    if np.any(np.diff(times) <= 0):
        raise ValueError("DLC frame numbers must be unique and increasing")

    maze = maze_df.loc[maze_df["Cluster"] == "main_maze"].set_index("Frame")
    if not maze.index.is_unique:
        raise ValueError("Expected one main_maze circle per frame")
    maze_geometry = maze.reindex(df.index)
    geometry = maze_geometry[["Center_X", "Center_Y", "Radius"]].to_numpy(dtype=float)
    valid_maze = np.isfinite(geometry).all(axis=1) & (geometry[:, 2] > 0)
    filtered = df.copy()
    parts = [column[:-2] for column in df.columns
             if isinstance(column, str) and column.endswith(".2")
             and column[:-2] in df.columns and column[:-2] + ".1" in df.columns]
    if not parts:
        return filtered

    use_ellipse = any(column.startswith('Ellipse_') for column in maze_geometry.columns)
    if use_ellipse:
        from maze_geometry import ellipse_contains

    n_frames = len(df)
    n_parts = len(parts)
    coords = np.empty((n_frames, n_parts, 2), dtype=float)
    valid = np.zeros((n_frames, n_parts), dtype=bool)
    for part_idx, part in enumerate(parts):
        columns = [part, part + ".1", part + ".2"]
        detections = df[columns].to_numpy(dtype=float)
        coords[:, part_idx, :] = detections[:, :2]
        part_valid = (np.isfinite(detections).all(axis=1)
                      & (detections[:, 2] > 0) & (detections[:, 2] <= 1)
                      & (detections[:, 2] >= confidence_cutoff) & valid_maze)
        if use_ellipse:
            part_valid &= ellipse_contains(detections[:, :2], maze_geometry, scale=radius_multiplier)
        else:
            distances = np.linalg.norm(detections[:, :2] - geometry[:, :2], axis=1)
            part_valid &= distances <= radius_multiplier * geometry[:, 2]
        valid[:, part_idx] = part_valid

    # Anatomical coherence filter (runs before speed filtering so single-part
    # teleports cannot seed or poison a keypoint's speed history).
    if max_coherence_offset is not None and n_parts >= 3:
        apply_mask = valid.sum(axis=1) >= 3
        if apply_mask.any():
            masked_coords = np.where(valid[apply_mask, :, None], coords[apply_mask], np.nan)
            medians = np.nanmedian(masked_coords, axis=1)
            offsets = np.linalg.norm(masked_coords - medians[:, None, :], axis=2)
            coherent = (offsets <= max_coherence_offset) | np.isclose(
                offsets, max_coherence_offset, rtol=1e-12, atol=0
            )
            valid[apply_mask] &= coherent

    # Speed filter: a rejected jump never becomes the reference for the following frame.
    # Missing frames increase elapsed time; the first valid point seeds the track.
    times_list = times.tolist()
    tol_scale = (1.0 + 1e-12) ** 2
    for part_idx, part in enumerate(parts):
        part_valid = valid[:, part_idx]
        xs = coords[:, part_idx, 0].tolist()
        ys = coords[:, part_idx, 1].tolist()
        previous = None
        for current in np.flatnonzero(part_valid):
            cur = int(current)
            if previous is not None:
                dx = xs[cur] - xs[previous]
                dy = ys[cur] - ys[previous]
                allowed = max_speed * (times_list[cur] - times_list[previous])
                if dx * dx + dy * dy > allowed * allowed * tol_scale:
                    part_valid[cur] = False
                    continue
            previous = cur
        columns = [part, part + ".1", part + ".2"]
        filtered.loc[~part_valid, columns] = np.nan
    return filtered


def _weighted_centroids(df, bodyparts, weight_function):
    parts = list(dict.fromkeys(bodyparts))
    coordinates = np.stack([df[[part, part + ".1"]].to_numpy(dtype=float)
                            for part in parts], axis=1)
    likelihoods = df[[part + ".2" for part in parts]].to_numpy(dtype=float)
    valid = (np.isfinite(coordinates).all(axis=2) & np.isfinite(likelihoods)
             & (likelihoods > 0) & (likelihoods <= 1))
    # A custom function sees zeros for excluded points, but its output is masked
    # again so even a function assigning weight to zero cannot restore detections.
    weights = np.asarray(weight_function(np.where(valid, likelihoods, 0.0)), dtype=float)
    if weights.shape != likelihoods.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("weight_function must return finite nonnegative weights with the input shape")
    weights = np.where(valid, weights, 0.0)
    weighted_sum = (np.where(valid[..., None], coordinates, 0.0) * weights[..., None]).sum(axis=1)
    weight_sum = weights.sum(axis=1, keepdims=True)
    return np.divide(weighted_sum, weight_sum, out=np.full_like(weighted_sum, np.nan),
                     where=weight_sum > 0)


def interpolate_relative_centroids(centroids, *, timing, max_gap_seconds=None):
    """Recover one missing centroid using a nearby observed body vector.

    Use the nearest frame with both centroids observed, up to *max_gap_seconds*
    (the ``centroid_reconstruction_seconds`` setting; 0 disables) before or after
    the missing value (earlier frame wins ties). Translate its anterior
    minus posterior vector to the currently observed centroid, preserving that
    body's distance and angle. Only original observations serve as anchors or
    as the other centroid; fills cannot propagate the time limit or fill frames
    where both centroids are missing. Frame numbers come from the Frame column.
    """
    if max_gap_seconds is None:
        max_gap_seconds = load_default_config()["centroid_reconstruction_seconds"]
    max_gap_seconds = nonnegative_float(max_gap_seconds, "centroid_reconstruction_seconds")
    times = timing.seconds_at_frame(centroids["Frame"].to_numpy())
    if np.any(np.diff(times) <= 0):
        raise ValueError("Centroid frame numbers must be unique and increasing")
    anterior_columns = ["Anterior_X", "Anterior_Y"]
    posterior_columns = ["Posterior_X", "Posterior_Y"]
    anterior = centroids[anterior_columns].to_numpy(dtype=float)
    posterior = centroids[posterior_columns].to_numpy(dtype=float)
    valid_anterior = np.isfinite(anterior).all(axis=1)
    valid_posterior = np.isfinite(posterior).all(axis=1)
    paired = np.flatnonzero(valid_anterior & valid_posterior)
    result = centroids.copy()
    if not paired.size:
        return result

    insertion = np.searchsorted(times[paired], times)
    before = paired[np.clip(insertion - 1, 0, len(paired) - 1)]
    after = paired[np.clip(insertion, 0, len(paired) - 1)]
    before_distance = np.abs(times - times[before])
    after_distance = np.abs(times - times[after])
    use_before = ((before_distance <= after_distance)
                  | np.isclose(before_distance, after_distance, rtol=1e-12, atol=0))
    nearest = np.where(use_before, before, after)
    elapsed = np.abs(times - times[nearest])
    within_limit = ((elapsed <= max_gap_seconds)
                    | np.isclose(elapsed, max_gap_seconds, rtol=1e-12, atol=0))
    offset = anterior[nearest] - posterior[nearest]

    fill_anterior = ~valid_anterior & valid_posterior & within_limit
    fill_posterior = valid_anterior & ~valid_posterior & within_limit
    result.loc[fill_anterior, anterior_columns] = posterior[fill_anterior] + offset[fill_anterior]
    result.loc[fill_posterior, posterior_columns] = anterior[fill_posterior] - offset[fill_posterior]
    return result


def dlc_to_centroids(df, anterior_bodyparts, posterior_bodyparts, start_frame, end_frame, *,
                     maze_df, maze_buffer_zone=None, average_mouse_body_length=None,
                     body_length_per_second_threshold=None,
                     anatomical_coherence_body_lengths=_UNSET,
                     fps=None, timing=None,
                     dlc_confidence_cutoff=None, keypoint_weighting=None,
                     weight_function=None, centroid_reconstruction_seconds=None,
                     tracking_gap_warning_seconds=_UNSET, tracking_check_fraction=None):
    """Apply maze/coherence/speed filters, then weight each body group's accepted points.

    ``keypoint_weighting`` is ``"double_sigmoid"`` (``confidence_weight``, the
    default, with zero weight below likelihood 0.20) or ``"linear"``
    (``linear_confidence_weights``). A ``weight_function`` replaces both: it
    accepts a (frames, keypoints) array of likelihoods and returns finite
    nonnegative weights of the same shape. Confidence, maze, anatomical
    coherence, and speed filters take precedence. Pre-trial frames provide speed history; only the
    inclusive selected trial is averaged and interpolated. A missing centroid
    follows the observed other centroid with the nearest observed body vector
    within ``centroid_reconstruction_seconds`` on either side. Both-missing frames
    and gaps outside that time limit remain missing. A gap longer than
    ``tracking_gap_warning_seconds`` (``None`` turns this off) in the middle
    ``tracking_check_fraction`` of the trial gives a warning.
    """
    anterior_bodyparts = anterior_bodyparts or ['snout', 'left_ear', 'right_ear', 'thorax']
    posterior_bodyparts = posterior_bodyparts or ['hip', 'left_hindpaw', 'right_hindpaw', 'base_of_tail']
    if timing is None:
        timing = VideoTiming(fps=load_default_config()["video_fps"] if fps is None else fps)
    if weight_function is None:
        if keypoint_weighting is None:
            keypoint_weighting = load_default_config()["keypoint_weighting"]
        weight_function = KEYPOINT_WEIGHTS[validate_keypoint_weighting(keypoint_weighting)]
    filtered = filter_dlc_detections(
        df.loc[df.index <= end_frame], maze_df,
        maze_buffer_zone=maze_buffer_zone,
        dlc_confidence_cutoff=dlc_confidence_cutoff,
        average_mouse_body_length=average_mouse_body_length,
        body_length_per_second_threshold=body_length_per_second_threshold,
        anatomical_coherence_body_lengths=anatomical_coherence_body_lengths,
        fps=fps, timing=timing,
    )
    filtered = filtered.loc[filtered.index >= start_frame]
    anterior = _weighted_centroids(filtered, anterior_bodyparts, weight_function)
    posterior = _weighted_centroids(filtered, posterior_bodyparts, weight_function)
    centroids = pd.DataFrame(
        np.concatenate([anterior, posterior], axis=1), index=filtered.index.copy(),
        columns=["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"],
    )
    centroids.insert(0, "Frame", filtered.index)
    centroids.index.name = None
    result = interpolate_relative_centroids(
        centroids, timing=timing, max_gap_seconds=centroid_reconstruction_seconds)
    if tracking_gap_warning_seconds is _UNSET:
        tracking_gap_warning_seconds = load_default_config()["tracking_gap_warning_seconds"]
    if tracking_gap_warning_seconds is not None:
        warn_missing_mouse_coordinates(
            result, start_frame, end_frame, timing=timing, max_seconds=tracking_gap_warning_seconds,
            tracking_check_fraction=tracking_check_fraction)
    return result
