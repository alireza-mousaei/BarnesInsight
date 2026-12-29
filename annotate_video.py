"""Create annotated H.264 MP4 review copies and geometry stills, retaining decoded frame IDs.

Frames are decoded and encoded through FFmpeg (PyAV) with multithreaded
libx264 or optional NVIDIA NVENC. Each output frame keeps its source presentation
time, so variable-rate recordings play back with their recorded intervals.
"""
from functools import lru_cache, partial
import os
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from video_timing import load_video_timing
from output_files import atomic_output, same_file
from project_config import annotation_colors
from video_encoding import H264Writer, decoded_frames, open_video_frames
from video_orientation import clockwise_rotation

# Defaults for H.264 review copies.
ANNOTATION_CRF = 18
ANNOTATION_PRESET = "veryfast"


ERROR_COLUMNS = ("Reference_error", "Working_error", "Repetitive_error")


def bgr_colors(config=None) -> dict[str, tuple[int, int, int]]:
    """The ``annotation_colors`` setting in the (blue, green, red) order that OpenCV uses."""
    return {name: rgb[::-1] for name, rgb in annotation_colors(config).items()}


DEFAULT_COLORS = bgr_colors()


def _annotation_color(row: pd.Series, colors=DEFAULT_COLORS) -> tuple[int, int, int]:
    """Color geometry from its role and the cleaned per-frame interaction flags."""
    if isinstance(row.get("Cluster"), str) and row["Cluster"] == "main_maze":
        return colors["maze_outline"]

    def marked(column):
        value = row.get(column, 0)
        return bool(pd.notna(value) and value == 1)

    searched = marked("Searched")
    active = marked("Is_mouse_interacting")
    if marked("Is_escape_box"):
        return colors["active_hole" if active else "escape_hole"]
    if active:
        return colors["active_hole"]
    return colors["explored_hole" if searched else "unexplored_hole"]


def _escape_found_frame(data: pd.DataFrame) -> Optional[int]:
    """First accepted escape-hole interaction, using the exported cleaned flags."""
    required = {"Frame", "Is_escape_box", "Is_mouse_interacting"}
    if not required.issubset(data.columns):
        return None
    accepted = (data["Is_escape_box"] == 1) & (data["Is_mouse_interacting"] == 1)
    frames = data.loc[accepted, "Frame"]
    return int(frames.min()) if len(frames) else None


def _prepare_event_timeline(timeline: pd.DataFrame):
    """Validate frame-indexed cumulative counts before opening an output video."""
    columns = ["Frame", *ERROR_COLUMNS]
    missing = set(columns).difference(timeline.columns)
    if missing:
        raise ValueError(f"Event timeline is missing columns: {sorted(missing)}")
    values = timeline[columns].to_numpy(dtype=float)
    if (not len(values) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values != np.floor(values))):
        raise ValueError("Event timeline must contain finite, nonnegative integer frames and counts")
    if np.any(np.diff(values[:, 0]) != 1):
        raise ValueError("Event timeline must have one ordered row per analyzed frame")
    if np.any(np.diff(values[:, 1:], axis=0) < 0):
        raise ValueError("Event timeline counts must be cumulative and nondecreasing")
    return values[:, 0].astype(np.int64), values[:, 1:].astype(np.int64)


def _centroids(data, prefix):
    """Keep the first finite coordinate pair per frame, as in the merged CSV."""
    columns = [f"{prefix}_X", f"{prefix}_Y"]
    if not set(columns).issubset(data.columns):
        return {}
    xy = data[columns].to_numpy(dtype=float)
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
    frames, first = np.unique(data["Frame"].to_numpy()[valid], return_index=True)
    return {f: (int(x), int(y)) for f, (x, y) in zip(frames, xy[valid[first]])}


@lru_cache(maxsize=1024)
def _label_pixels(label):
    """The pixels that a label covers, as x and y offsets from its text origin.

    Labels are solid, so every pixel has one owner in ``_prepare_geometry``.
    OpenCV 5 smooths the edges of all text and draws it on 8-bit images only,
    so a label is drawn on its own 8-bit tile and reduced to solid pixels.
    """
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
    (width, height), baseline = cv2.getTextSize(label, font, scale, thickness)
    margin = height + baseline + thickness  # Letters can reach beyond the measured size.
    tile = np.zeros((height + 2 * margin, width + 2 * margin), np.uint8)
    cv2.putText(tile, label, (margin, margin + height), font, scale, 255, thickness)
    y, x = np.nonzero(tile >= 128)
    return x - margin, y - margin - height


def _draw_label(frame, label, origin, color):
    x, y = _label_pixels(label)
    x, y = x + origin[0], y + origin[1]
    inside = (x >= 0) & (x < frame.shape[1]) & (y >= 0) & (y < frame.shape[0])
    frame[y[inside], x[inside]] = color


def _draw_geometry(frame, frame_data, color_fn, label_fn):
    """Draw hole outlines and labels on a video frame."""
    for _, row in frame_data.iterrows():
        center = (int(row["Center_X"]), int(row["Center_Y"]))
        color = color_fn(row)
        ellipse = [row.get(column, np.nan) for column in ('Ellipse_radius_1', 'Ellipse_radius_2', 'Ellipse_angle')]
        if (np.isfinite(ellipse).all() and min(ellipse[:2]) > 0
                and not np.isclose(ellipse[0], ellipse[1])):
            cv2.ellipse(frame, center, tuple(max(1, round(value)) for value in ellipse[:2]),
                        float(ellipse[2]), 0, 360, color, 2)
        else:
            cv2.circle(frame, center, int(row["Radius"]), color, 2)
        label = label_fn(row)
        if label is not None:
            _draw_label(frame, label, (center[0] + 5, center[1] + 5), color)


def _cluster_label(row):
    value = row.get("Cluster")
    if pd.isna(value):
        return None
    numeric = pd.to_numeric(value, errors="coerce")
    return str(int(numeric)) if pd.notna(numeric) else str(value)


def _prepare_geometry(data, width, height, color_fn, label_fn, repeat_geometry):
    """Rasterize a stationary maze once. Keep per-frame drawing for other CSVs."""
    def per_frame():
        groups = data.groupby("Frame", sort=False).indices

        def draw(frame, index):
            if index in groups:
                _draw_geometry(frame, data.iloc[groups[index]], color_fn, label_fn)

        return draw

    if (data.empty or "Cluster" not in data or not data.Frame.is_monotonic_increasing
            or getattr(color_fn, "func", color_fn) is not _annotation_color or label_fn is not _cluster_label):
        return per_frame()

    frames, sizes = np.unique(data.Frame.to_numpy(), return_counts=True)
    n = int(sizes[0])
    if np.any(sizes != n):
        return per_frame()
    for column in ("Cluster", "Center_X", "Center_Y", "Radius",
                   "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle"):
        if column in data:
            values = data[column].to_numpy().reshape(-1, n)
            if not (values == values[0]).all():
                return per_frame()

    # Store the row owning each painted pixel. The last outline/label wins
    # where they overlap, exactly as when drawing directly onto the video.
    owners = np.zeros((height, width), dtype=np.int32)
    template = data.iloc[:n].reset_index(drop=True)
    _draw_geometry(owners, template, lambda row: int(row.name) + 1, label_fn)
    y, x = np.nonzero(owners)
    rows = owners[y, x] - 1

    changed = np.zeros(len(frames), dtype=bool)
    changed[0] = True
    for column in ("Searched", "Is_mouse_interacting", "Is_escape_box"):
        if column in data:
            flags = data[column].eq(1).to_numpy().reshape(-1, n)
            changed[1:] |= np.any(flags[1:] != flags[:-1], axis=1)
    updates = {int(frames[i]): i * n for i in np.flatnonzero(changed)}
    visible = set(frames)
    pixels = None

    def draw(frame, index):
        nonlocal pixels
        if not repeat_geometry and index not in visible:
            return
        if index in updates:
            start = updates[index]
            colors = [color_fn(row) for _, row in data.iloc[start:start + n].iterrows()]
            pixels = np.asarray(colors, dtype=np.uint8)[rows]
        frame[y, x] = pixels

    return draw


def _draw_live_indices(frame, counts, escape_found=False, colors=DEFAULT_COLORS):
    """Copy only the scoreboard rectangle onto each new frame."""
    height, width = frame.shape[:2]
    left, top, tile = _scoreboard(
        width, height, tuple(counts), escape_found, (*_error_colors(colors), colors["escape_found"]))
    frame[top:top + tile.shape[0], left:left + tile.shape[1]] = tile


def _error_colors(colors):
    """The colors of ERROR_COLUMNS, in that order."""
    return tuple(colors[name.lower()] for name in ERROR_COLUMNS)


@lru_cache(maxsize=1)
def _scoreboard(width, height, counts, escape_found, colors):
    """Measure and draw again only when the displayed values change."""
    labels = ("Reference", "Working", "Repetitive")
    lines = [f"{label}: {int(count)}" for label, count in zip(labels, counts)]
    status = "Escape hole found!"
    # Reserve the fourth line and its width so the scoreboard does not jump
    # when the message becomes visible.
    layout_lines = [*lines, status]
    if escape_found:
        lines.append(status)
    margin = min(width - 1, height - 1, max(2, min(12, min(width, height) // 50)))
    padding = max(1, min(5, margin))
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
    sizes = [cv2.getTextSize(line, font, scale, 1) for line in layout_lines]
    text_width = max(size[0][0] for size in sizes)
    available_width = max(1, width - 2 * (margin + padding))
    scale *= min(1.0, available_width / max(1, text_width))
    # Also fit small review videos without changing the normal 0.45 font scale.
    scale *= min(1.0, max(1, height - 2 * (margin + padding)) / (len(layout_lines) * 19))
    sizes = [cv2.getTextSize(line, font, scale, 1) for line in layout_lines]
    text_width = max(size[0][0] for size in sizes)
    text_height = max(size[0][1] for size in sizes)
    baseline = max(size[1] for size in sizes)
    line_height = text_height + baseline + max(2, round(4 * scale / .45))
    top = max(0, height - margin - 2 * padding - len(layout_lines) * line_height)
    tile = np.zeros((min(height, height - margin + 1) - top,
                     min(width - margin, 2 * padding + text_width + 1), 3), dtype=np.uint8)
    for index, (line, color) in enumerate(zip(lines, colors)):
        origin = (padding, padding + text_height + index * line_height)
        cv2.putText(tile, line, origin, font, scale, color, 1, cv2.LINE_AA)
    return margin, top, tile


def _load_video(video_path: str):
    """Open *video_path* for decoding: ``(container, stream, width, height, fps, frames)``."""
    return open_video_frames(video_path)


def _prepare_output_path(video_path: str, output_path: Optional[str], suffix: str) -> str:
    if output_path is not None:
        return output_path
    base_name = os.path.splitext(video_path)[0]
    return f"{base_name}{suffix}.mp4"


def _annotate_video(
    video_path: str,
    data: pd.DataFrame,
    output_path: Optional[str],
    color_fn: Callable[[pd.Series], tuple[int, int, int]],
    label_fn: Callable[[pd.Series], Optional[str]],
    suffix: str,
    config=None,
    event_timeline: Optional[pd.DataFrame] = None,
    *,
    repeat_geometry=False,
    hardware=False,
    show_live_indices=True,
    whimsical=False,
):
    required_columns = {"Frame", "Center_X", "Center_Y", "Radius"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(
            f"CSV file must include columns {sorted(required_columns)}, missing {sorted(missing)}"
        )

    colors = bgr_colors(config)
    timing = load_video_timing(video_path, config)
    timing.seconds_at_frame(data["Frame"].to_numpy())
    data = data.copy(deep=False)
    data["Frame"] = pd.to_numeric(data["Frame"]).astype(np.int64)
    timeline_frames, timeline_counts = None, None
    if whimsical and event_timeline is None:
        raise ValueError("Whimsical annotations require the saved event timeline")
    if event_timeline is not None:
        timeline_frames, timeline_counts = _prepare_event_timeline(event_timeline)
        timing.seconds_at_frame(timeline_frames)
    escape_frame = _escape_found_frame(data) if event_timeline is not None else None
    geometry = data[["Center_X", "Center_Y", "Radius"]].to_numpy(dtype=float)
    if (not np.isfinite(geometry).all() or np.any(geometry[:, 2] < 0)
            or np.any(np.abs(geometry) > np.iinfo(np.int32).max)):
        raise ValueError("Circle coordinates must fit signed 32-bit integers and radii must be nonnegative")
    container, stream, width, height, fps, total_frames = _load_video(video_path)
    output_file = _prepare_output_path(video_path, output_path, suffix)
    try:
        if timing.frame_count is not None:
            total_frames = timing.frame_count
        if min(width, height, total_frames) <= 0:
            raise ValueError("Video dimensions and frame count must be positive")
        if len(data) and data["Frame"].max() >= total_frames:
            raise ValueError("Annotation geometry extends beyond the video's decoded frame range")
        if timeline_frames is not None and timeline_frames[-1] >= total_frames:
            raise ValueError("Event timeline extends beyond the video's decoded frame range")
        if same_file(output_file, video_path):
            raise ValueError("Annotation output must be different from the input video")
        if not np.isfinite(fps) or fps <= 0:
            fps = float(timing.fps) if timing.fps else 0.0
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS is unavailable; cannot encode the review copy")
        draw_geometry = _prepare_geometry(data, width, height, color_fn, label_fn, repeat_geometry)
        anterior = _centroids(data, "Anterior")
        posterior = _centroids(data, "Posterior")
        effects = None
        if whimsical:
            from annotation_effects import VisitEffects
            effects = VisitEffects(data, event_timeline, escape_frame, anterior, posterior, _error_colors(colors))
        with atomic_output(output_file) as temporary:
            try:
                writer = H264Writer(temporary, width, height, stream.average_rate or fps,
                                    crf=ANNOTATION_CRF, preset=ANNOTATION_PRESET, hardware=hardware)
            except Exception as exc:
                raise ValueError(f"Cannot create annotated video: {output_file} ({exc})") from exc
            try:
                timeline_position = 0
                live_counts = np.zeros(3, dtype=np.int64)
                current_frame = 0
                with tqdm(total=total_frames, unit="frames", desc="Processing") as pbar:
                    for frame, seconds in decoded_frames(container, stream, clockwise_rotation(video_path)):
                        if current_frame >= total_frames or frame.shape[:2] != (height, width):
                            raise ValueError("Decoded video does not match its expected frame count or dimensions")
                        draw_geometry(frame, current_frame)
                        if current_frame in anterior:
                            cv2.circle(frame, anterior[current_frame], 2, colors["anterior_centroid"], -1)
                        if current_frame in posterior:
                            cv2.circle(frame, posterior[current_frame], 2, colors["posterior_centroid"], -1)
                        if effects is not None:
                            now = float(seconds) if seconds is not None else timing.seconds_at_frame(current_frame)
                            effects.draw(frame, current_frame, now)
                        if show_live_indices and timeline_frames is not None:
                            while (timeline_position < len(timeline_frames)
                                   and timeline_frames[timeline_position] <= current_frame):
                                live_counts = timeline_counts[timeline_position]
                                timeline_position += 1
                            _draw_live_indices(
                                frame, live_counts,
                                escape_found=escape_frame is not None and current_frame >= escape_frame,
                                colors=colors,
                            )

                        writer.write(frame, seconds)
                        current_frame += 1
                        pbar.update(1)

                if current_frame != total_frames:
                    raise ValueError(f"Decoded video frame count does not match the expected count: "
                                     f"read {current_frame}, expected {total_frames}")
            except BaseException:
                writer.abort()
                raise
            writer.close()
    finally:
        container.close()
    print(f"Video processing completed: {output_file}")
    return output_file



def annotate_video_with_csv(
    video_path: str, csv_path: str, output_path: Optional[str] = None, *, config=None,
    show_live_indices: bool = False, event_timeline_path: Optional[str] = None,
    hardware: bool = False, whimsical: bool = False,
):
    """
    Annotate a video using a merged CSV containing interaction flags.

    Colors come from the ``annotation_colors`` setting of *config* (the project's
    settings), or the defaults. Holes without interaction flags use the
    unexplored color, allowing intermediate CSV outputs to be annotated with the
    same palette.

    With show_live_indices=True, load <video base>_event_timeline.csv (or the
    explicit event_timeline_path) and draw cumulative errors in the lower left.
    After the first accepted escape interaction, show "Escape hole found!"
    below the counters for the remainder of the video.
    This is opt-in here so intermediate/older CSVs can still be annotated.
    Pass hardware=True to try NVIDIA NVENC with a libx264 fallback.
    With whimsical=True, use the timeline to animate each scored visit and
    celebrate the first accepted escape-hole visit, independently of the scoreboard.
    """

    columns = {"Frame", "Cluster", "Center_X", "Center_Y", "Radius",
               "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle",
               "Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y",
               "Is_escape_box", "Is_mouse_interacting", "Searched"}
    data = pd.read_csv(csv_path, usecols=lambda column: column in columns)
    event_timeline = None
    if show_live_indices or whimsical:
        timeline_path = Path(event_timeline_path) if event_timeline_path is not None else Path(video_path).with_name(
            Path(video_path).stem + "_event_timeline.csv"
        )
        if not timeline_path.exists():
            raise FileNotFoundError(
                f"Event timeline not found: {timeline_path}. Rerun analysis or set "
                "show_live_indices=False and whimsical=False."
            )
        event_timeline = pd.read_csv(timeline_path)

    return _annotate_video(
        video_path,
        data,
        output_path,
        partial(_annotation_color, colors=bgr_colors(config)),
        _cluster_label,
        suffix="_annotated",
        config=config,
        event_timeline=event_timeline,
        hardware=hardware,
        show_live_indices=show_live_indices,
        whimsical=whimsical,
    )


def annotate_video_with_detections(
    video_path: str, detections_path: str, output_path: Optional[str] = None, *, config=None,
    hardware: bool = False,
):
    """
    Annotate a video using maze detections only (no mouse interaction data).

    Accepts a per-video maze registration JSON (``<video>_maze.json``) or a
    per-frame geometry CSV. Useful for reviewing detection quality before
    DeepLabCut pose information is available. Pass hardware=True to try NVENC.
    """
    path = Path(detections_path)
    stationary = path.suffix.lower() == ".json"
    if stationary:
        import maze_registration_core as reg_core
        container, _stream, width, height, _fps, _total = _load_video(video_path)
        container.close()
        reg = reg_core.load_registration_json(path)
        data = reg_core.registration_to_dataframe(
            reg,
            frame_count=1,
            expected_size=(width, height),
        )
    else:
        data = pd.read_csv(path)

    return _annotate_video(
        video_path,
        data,
        output_path,
        partial(_annotation_color, colors=bgr_colors(config)),
        _cluster_label,
        suffix="_detections",
        config=config,
        repeat_geometry=stationary,
        hardware=hardware,
    )


# Example usage:
# annotate_video_with_csv('111020-Day3_SD1_DSCF0011.avi', '111020-Day3_SD1_DSCF0011_merged.csv')
# annotate_video_with_detections('my_video.avi', 'my_video_maze.json')
