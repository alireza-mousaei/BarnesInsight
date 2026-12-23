"""Publication-quality matplotlib trajectory figures for BarnesInsight.

Draws a clean outline of the Barnes maze (outer platform boundary, all holes,
and the highlighted escape hole) and overlays the mouse's path as a continuous
colormap-gradient trace (default: ``viridis``) with explicit Start and End
color indicators (markers, legend entries, and colorbar ticks). When the
error timeline is given, each reference, working and repetitive error is marked
on the path with its own symbol where that visit began.

This module is imported lazily from :mod:`workflow` so core analysis modules
remain free of ``matplotlib`` imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch
import numpy as np
import pandas as pd

import maze_registration_core as reg_core
from output_files import atomic_output


ERROR_COLUMNS = ("Reference_error", "Working_error", "Repetitive_error")

# Symbol, fill and edge for each error kind.
ERROR_MARKERS: dict[str, dict[str, Any]] = {
    "reference": {"marker": "^", "face": "#FFFFFF", "edge": "#111827", "label": "Reference error"},
    "working": {"marker": "X", "face": "#DC2626", "edge": "#FFFFFF", "label": "Working error"},
    "repetitive": {
        "marker": "D", "face": "#F97316", "edge": "#111827",
        "label": "Repetitive error",
    },
}


def error_events_from_timeline(event_timeline: pd.DataFrame) -> list[tuple[int, str]]:
    """Return ``[(frame, kind)]`` for each error, where the counts in ``<video>_event_timeline.csv`` rise.

    ``kind`` is ``"reference"``, ``"working"`` or ``"repetitive"``. The frame
    is where the erroneous visit began.
    """
    missing = {"Frame", *ERROR_COLUMNS} - set(event_timeline.columns)
    if missing:
        raise ValueError(f"Event timeline is missing columns: {sorted(missing)}")
    table = event_timeline.sort_values("Frame", kind="mergesort")
    counts = table[list(ERROR_COLUMNS)].to_numpy(dtype=np.int64)
    rises = np.diff(np.vstack([np.zeros((1, 3), dtype=np.int64), counts]), axis=0)
    frames = table["Frame"].to_numpy(dtype=np.int64)
    events: list[tuple[int, str]] = []
    for frame, (reference, working, repetitive) in zip(frames, rises):
        events += [(int(frame), "reference")] * max(0, int(reference))
        events += [(int(frame), "working")] * max(0, int(working))
        events += [(int(frame), "repetitive")] * max(0, int(repetitive))
    return events


def _extract_trajectory_xy(
    merged_df: pd.DataFrame,
    *,
    point: str = "midpoint",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract unique per-frame ``(frames, xy)`` from a merged analysis DataFrame."""
    point_mode = str(point).strip().lower()
    if point_mode not in ("midpoint", "anterior", "posterior"):
        raise ValueError("point must be 'midpoint', 'anterior', or 'posterior'")

    required = {"Frame", "Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"}
    missing = required - set(merged_df.columns)
    if missing:
        raise ValueError(f"Merged DataFrame is missing required columns: {sorted(missing)}")

    per_frame = (
        merged_df[["Frame", "Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]]
        .drop_duplicates(subset="Frame", keep="first")
        .sort_values("Frame", kind="mergesort")
    )
    frames = per_frame["Frame"].to_numpy(dtype=np.int64)
    ax = per_frame["Anterior_X"].to_numpy(dtype=np.float64)
    ay = per_frame["Anterior_Y"].to_numpy(dtype=np.float64)
    px = per_frame["Posterior_X"].to_numpy(dtype=np.float64)
    py = per_frame["Posterior_Y"].to_numpy(dtype=np.float64)

    if point_mode == "anterior":
        xy = np.column_stack([ax, ay])
    elif point_mode == "posterior":
        xy = np.column_stack([px, py])
    else:
        xy = np.column_stack([0.5 * (ax + px), 0.5 * (ay + py)])
    return frames, xy


def _extract_maze_geometry_from_merged(
    merged_df: pd.DataFrame,
) -> tuple[Optional[dict[str, float]], list[dict[str, Any]], Optional[int]]:
    """Extract representative outer platform, hole geometries, and escape cluster ID."""
    if "Cluster" not in merged_df.columns:
        raise ValueError("Merged DataFrame is missing required 'Cluster' column")

    first_frame = merged_df["Frame"].min()
    snapshot = merged_df.loc[merged_df["Frame"] == first_frame]
    if snapshot.empty:
        return None, [], None

    def _row_geom(row: pd.Series) -> dict[str, Any]:
        cx = float(row["Center_X"])
        cy = float(row["Center_Y"])
        r = float(row["Radius"])
        r1 = float(row["Ellipse_radius_1"]) if "Ellipse_radius_1" in row.index and pd.notna(row["Ellipse_radius_1"]) else r
        r2 = float(row["Ellipse_radius_2"]) if "Ellipse_radius_2" in row.index and pd.notna(row["Ellipse_radius_2"]) else r
        angle = float(row["Ellipse_angle"]) if "Ellipse_angle" in row.index and pd.notna(row["Ellipse_angle"]) else 0.0
        return {
            "cx": cx,
            "cy": cy,
            "r": r,
            "r1": r1,
            "r2": r2,
            "angle_deg": angle,
        }

    main_geom: Optional[dict[str, float]] = None
    holes: list[dict[str, Any]] = []
    escape_cluster: Optional[int] = None

    has_escape = "Is_escape_box" in snapshot.columns
    for _, row in snapshot.iterrows():
        cluster = row["Cluster"]
        if str(cluster) == "main_maze":
            main_geom = _row_geom(row)
            continue
        try:
            cid = int(float(cluster))
        except (TypeError, ValueError):
            continue
        geom = _row_geom(row)
        geom["cluster"] = cid
        is_esc = bool(has_escape and pd.notna(row["Is_escape_box"]) and int(float(row["Is_escape_box"])) == 1)
        geom["is_escape"] = is_esc
        if is_esc:
            escape_cluster = cid
        holes.append(geom)

    holes.sort(key=lambda item: item["cluster"])
    return main_geom, holes, escape_cluster


def _project_points_homography(xy: np.ndarray, h_img_to_norm: np.ndarray) -> np.ndarray:
    """Project (N, 2) image coordinates into normalized maze coordinates via homography."""
    pts = np.asarray(xy, dtype=np.float64)
    out = np.full_like(pts, np.nan, dtype=np.float64)
    valid = np.isfinite(pts).all(axis=1)
    if not np.any(valid):
        return out
    hom = np.column_stack([pts[valid], np.ones(int(np.sum(valid)), dtype=np.float64)])
    proj = hom @ h_img_to_norm.T
    w = proj[:, 2]
    good = np.isfinite(w) & (np.abs(w) > 1e-9)
    res = np.full((int(np.sum(valid)), 2), np.nan, dtype=np.float64)
    res[good, 0] = proj[good, 0] / w[good]
    res[good, 1] = proj[good, 1] / w[good]
    out[valid] = res
    return out


def _trajectory_segments(
    xy: np.ndarray,
    t_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build contiguous ``LineCollection`` segments without bridging NaN gaps."""
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(t_values)
    if int(np.sum(valid)) < 2:
        return np.empty((0, 2, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    pair_ok = valid[:-1] & valid[1:]
    if not np.any(pair_ok):
        return np.empty((0, 2, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    idx = np.flatnonzero(pair_ok)
    segments = np.stack([xy[idx], xy[idx + 1]], axis=1)
    seg_t = 0.5 * (t_values[idx] + t_values[idx + 1])
    return segments, seg_t


def create_trajectory_figure(
    merged_df: pd.DataFrame,
    *,
    maze_result: Optional[reg_core.MazeRegistrationResult] = None,
    physical_maze_diameter: Optional[float] = None,
    rectify: bool = True,
    point: str = "midpoint",
    cmap: str = "viridis",
    start_color: Optional[Any] = None,
    end_color: Optional[Any] = None,
    show_escape_hole: bool = True,
    show_hole_numbers: bool = False,
    title: Optional[str] = None,
    line_width: float = 2.0,
    figsize: Optional[tuple[float, float]] = None,
    fps: Optional[float] = None,
    timing: Any = None,
    event_timeline: Optional[pd.DataFrame] = None,
    show_errors: bool = True,
) -> Figure:
    """Create a matplotlib ``Figure`` with the maze outline and gradient mouse trajectory.

    Parameters
    ----------
    merged_df:
        Per-frame merged analysis DataFrame (``<video>_merged.csv``).
    maze_result:
        Optional :class:`maze_registration_core.MazeRegistrationResult`. When
        provided and ``rectify=True``, the maze outline and mouse path are
        projected onto the top-down rectified maze plane.
    physical_maze_diameter:
        Optional outer maze diameter in centimeters. In rectified mode, scales
        axes to ``cm``; otherwise axes remain in normalized maze radii (or pixels
        in camera space).
    rectify:
        If ``True`` (default) and ``maze_result`` has a valid homography, draw
        an overhead rectified circular maze outline; otherwise draw the fitted
        ellipses in camera pixel coordinates.
    point:
        Body coordinate to plot: ``'midpoint'`` (default), ``'anterior'``, or
        ``'posterior'``.
    cmap:
        Matplotlib colormap name for the trajectory gradient (default ``'viridis'``).
    start_color, end_color:
        Optional explicit colors for the Start and End markers/legend swatches.
        When omitted, automatically match the beginning (``0.0``) and end
        (``1.0``) colors of ``cmap``.
    show_escape_hole:
        Highlight the escape hole in green when ``Is_escape_box`` is present.
    show_hole_numbers:
        Label each hole with its cluster ID.
    title:
        Optional figure title.
    line_width:
        Trajectory stroke width in points (default ``2.0``).
    figsize:
        Figure size ``(width, height)`` in inches. Default ``(7.2, 6.2)``, or
        ``(7.2, 7.0)`` when error markers are shown, to fit the legend below
        the maze.
    fps, timing:
        Optional video frame rate or :class:`video_timing.VideoTiming` used to
        annotate elapsed trial duration on the colorbar.
    event_timeline:
        Optional ``<video>_event_timeline.csv`` table. With ``show_errors``,
        each error is marked on the path at the frame its visit began:
        reference errors as white triangles, working errors as red crosses and
        repetitive errors as orange diamonds.
        When the path has no position on that frame, the nearest tracked frame
        is used.
    show_errors:
        Draw the error markers when ``event_timeline`` is given (default ``True``).
    """
    if line_width <= 0:
        raise ValueError("line_width must be positive")

    frames, xy_cam = _extract_trajectory_xy(merged_df, point=point)
    main_geom, holes_cam, escape_cluster = _extract_maze_geometry_from_merged(merged_df)

    use_rectified = (
        bool(rectify)
        and maze_result is not None
        and isinstance(maze_result.homography_image_to_norm, np.ndarray)
        and maze_result.homography_image_to_norm.shape == (3, 3)
        and bool(np.isfinite(maze_result.homography_image_to_norm).all())
    )

    colormap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    resolved_start_color = colormap(0.0) if start_color is None else start_color
    resolved_end_color = colormap(1.0) if end_color is None else end_color

    errors_in_legend = bool(show_errors and event_timeline is not None)
    if figsize is None:
        figsize = (7.2, 7.0) if errors_in_legend else (7.2, 6.2)
    fig = Figure(figsize=figsize, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")

    # Determine coordinate space, scale, and maze outline geometry.
    if use_rectified:
        assert maze_result is not None
        scale = (
            0.5 * float(physical_maze_diameter)
            if physical_maze_diameter is not None and float(physical_maze_diameter) > 0
            else 1.0
        )
        unit_label = "cm" if physical_maze_diameter is not None and float(physical_maze_diameter) > 0 else "maze radius"
        xy_plot = _project_points_homography(xy_cam, maze_result.homography_image_to_norm) * scale
        # Flip Y so top of image corresponds to +Y in Cartesian plot coordinates.
        xy_plot[:, 1] = -xy_plot[:, 1]

        # Outer platform outline
        ax.add_patch(
            Circle(
                (0.0, 0.0),
                radius=scale,
                facecolor="#F7F8FA",
                edgecolor="#1F2937",
                linewidth=1.8,
                zorder=1,
            )
        )

        # Idealized (or rectified) holes around the perimeter
        tmpl = maze_result.template
        centers_norm = reg_core.normalized_hole_centers(tmpl)
        hole_r = float(tmpl.hole_radius) * scale
        for idx in range(tmpl.num_holes):
            hx = float(centers_norm[idx, 0]) * scale
            hy = -float(centers_norm[idx, 1]) * scale
            is_esc = show_escape_hole and (escape_cluster is not None) and (idx == escape_cluster)
            ax.add_patch(
                Circle(
                    (hx, hy),
                    radius=hole_r,
                    facecolor="#D1FAE5" if is_esc else "white",
                    edgecolor="#059669" if is_esc else "#6B7280",
                    linewidth=1.8 if is_esc else 1.0,
                    zorder=2,
                )
            )
            if show_hole_numbers:
                ax.text(
                    hx,
                    hy,
                    str(idx),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#065F46" if is_esc else "#374151",
                    zorder=5,
                )

        pad = 1.15 * scale
        ax.set_xlim(-pad, pad)
        ax.set_ylim(-pad, pad)
        ax.set_xlabel(f"X ({unit_label})", fontsize=10, color="#1F2937")
        ax.set_ylabel(f"Y ({unit_label})", fontsize=10, color="#1F2937")
    else:
        xy_plot = xy_cam.copy()
        if main_geom is not None:
            ax.add_patch(
                Ellipse(
                    (main_geom["cx"], main_geom["cy"]),
                    width=2.0 * main_geom["r1"],
                    height=2.0 * main_geom["r2"],
                    angle=main_geom["angle_deg"],
                    facecolor="#F7F8FA",
                    edgecolor="#1F2937",
                    linewidth=1.8,
                    zorder=1,
                )
            )
        for h in holes_cam:
            is_esc = show_escape_hole and bool(h.get("is_escape", False))
            ax.add_patch(
                Ellipse(
                    (h["cx"], h["cy"]),
                    width=2.0 * h["r1"],
                    height=2.0 * h["r2"],
                    angle=h["angle_deg"],
                    facecolor="#D1FAE5" if is_esc else "white",
                    edgecolor="#059669" if is_esc else "#6B7280",
                    linewidth=1.8 if is_esc else 1.0,
                    zorder=2,
                )
            )
            if show_hole_numbers:
                ax.text(
                    h["cx"],
                    h["cy"],
                    str(h["cluster"]),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#065F46" if is_esc else "#374151",
                    zorder=5,
                )
        if main_geom is not None:
            span = max(main_geom["r1"], main_geom["r2"]) * 1.15
            ax.set_xlim(main_geom["cx"] - span, main_geom["cx"] + span)
            ax.set_ylim(main_geom["cy"] + span, main_geom["cy"] - span)
        else:
            ax.invert_yaxis()
        ax.set_xlabel("X (px)", fontsize=10, color="#1F2937")
        ax.set_ylabel("Y (px)", fontsize=10, color="#1F2937")

    ax.set_aspect("equal", adjustable="box")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(colors="#4B5563", labelsize=8.5)

    # Compute normalized progression t in [0, 1] and optional elapsed seconds.
    valid_mask = np.isfinite(xy_plot).all(axis=1)
    valid_indices = np.flatnonzero(valid_mask)
    duration_sec: Optional[float] = None
    if len(valid_indices) >= 2:
        first_i, last_i = int(valid_indices[0]), int(valid_indices[-1])
        f0, f1 = int(frames[first_i]), int(frames[last_i])
        if timing is not None:
            try:
                t_sec = np.asarray(timing.seconds_at_frame(frames), dtype=np.float64)
                t0, t1 = float(t_sec[first_i]), float(t_sec[last_i])
                duration_sec = max(0.0, t1 - t0)
                t_norm = (t_sec - t0) / duration_sec if duration_sec > 0 else np.linspace(0.0, 1.0, len(frames))
            except Exception:
                t_norm = np.linspace(0.0, 1.0, len(frames))
        else:
            span_f = max(1, f1 - f0)
            t_norm = (frames.astype(np.float64) - float(f0)) / float(span_f)
            if fps is not None and fps > 0:
                duration_sec = float(f1 - f0) / float(fps)
    else:
        t_norm = np.zeros(len(frames), dtype=np.float64)

    t_norm = np.clip(t_norm, 0.0, 1.0)
    segments, seg_t = _trajectory_segments(xy_plot, t_norm)
    norm = Normalize(vmin=0.0, vmax=1.0)

    if len(segments) > 0:
        lc = LineCollection(
            segments,
            cmap=colormap,
            norm=norm,
            linewidth=float(line_width),
            capstyle="round",
            joinstyle="round",
            zorder=3,
        )
        lc.set_array(seg_t)
        ax.add_collection(lc)
        mappable = lc
    else:
        # Still attach a ScalarMappable so the colorbar renders cleanly even for 0–1 valid points.
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=colormap)
        sm.set_array([])
        mappable = sm

    # Mark each error on the path where its visit began.
    error_kinds_shown: list[str] = []
    if show_errors and event_timeline is not None and len(valid_indices) >= 1:
        valid_frames = frames[valid_indices]
        positions: dict[str, list[np.ndarray]] = {kind: [] for kind in ERROR_MARKERS}
        for frame, kind in error_events_from_timeline(event_timeline):
            nearest = int(valid_indices[int(np.argmin(np.abs(valid_frames - frame)))])
            positions[kind].append(xy_plot[nearest])
        for kind, style in ERROR_MARKERS.items():
            if positions[kind]:
                pts = np.asarray(positions[kind])
                ax.scatter(
                    pts[:, 0], pts[:, 1],
                    s=58 if kind != "working" else 66,
                    marker=style["marker"],
                    c=[style["face"]],
                    edgecolors=style["edge"],
                    linewidths=1.0,
                    zorder=5,
                )
        error_kinds_shown = list(ERROR_MARKERS)

    # Plot explicit Start and End markers on the trajectory.
    if len(valid_indices) >= 1:
        start_pt = xy_plot[int(valid_indices[0])]
        end_pt = xy_plot[int(valid_indices[-1])]
        ax.scatter(
            [start_pt[0]],
            [start_pt[1]],
            s=78,
            c=[resolved_start_color],
            edgecolors="white",
            linewidths=1.4,
            marker="o",
            zorder=6,
        )
        ax.scatter(
            [end_pt[0]],
            [end_pt[1]],
            s=84,
            c=[resolved_end_color],
            edgecolors="#111827",
            linewidths=1.2,
            marker="s",
            zorder=7,
        )

    # Colorbar explicitly labeling Start (0.0) and End (1.0) colors.
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.044, pad=0.04, shrink=0.82)
    cbar.set_ticks([0.0, 0.5, 1.0])
    if duration_sec is not None and duration_sec > 0:
        cbar.set_ticklabels(["Start\n(0.0 s)", f"{0.5 * duration_sec:.1f} s", f"End\n({duration_sec:.1f} s)"])
        cbar.set_label("Trial Progression", fontsize=9.5, color="#1F2937", labelpad=8)
    else:
        cbar.set_ticklabels(["Start", "Mid", "End"])
        cbar.set_label("Trial Progression", fontsize=9.5, color="#1F2937", labelpad=8)
    cbar.ax.tick_params(labelsize=8.5, colors="#374151")
    cbar.outline.set_edgecolor("#D1D5DB")

    # Legend specifying Start color, End color, and Escape hole.
    legend_handles: list[Any] = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=resolved_start_color,
            markeredgecolor="#374151",
            markeredgewidth=0.9,
            markersize=7.5,
            label="Start",
        ),
        Line2D(
            [0], [0],
            marker="s",
            color="none",
            markerfacecolor=resolved_end_color,
            markeredgecolor="#111827",
            markeredgewidth=0.9,
            markersize=7.5,
            label="End",
        ),
    ]
    if show_escape_hole and escape_cluster is not None:
        legend_handles.append(
            Patch(
                facecolor="#D1FAE5",
                edgecolor="#059669",
                linewidth=1.5,
                label=f"Escape hole ({escape_cluster})",
            )
        )
    for kind in error_kinds_shown:
        style = ERROR_MARKERS[kind]
        legend_handles.append(
            Line2D(
                [0], [0],
                marker=style["marker"],
                color="none",
                markerfacecolor=style["face"],
                markeredgecolor=style["edge"] if style["edge"] != "#FFFFFF" else "#7F1D1D",
                markeredgewidth=0.9,
                markersize=7.5,
                label=style["label"],
            )
        )
    legend_place = (
        # Six entries would cover holes; put them below the maze in two
        # columns: path markers on the left, error markers on the right.
        dict(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
        if error_kinds_shown
        else dict(loc="upper left")
    )
    ax.legend(
        handles=legend_handles,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        framealpha=0.94,
        fontsize=8.5,
        **legend_place,
    )

    if title:
        ax.set_title(title, fontsize=11.5, fontweight="semibold", color="#111827", pad=10)

    fig.tight_layout()
    return fig


def save_trajectory_figure(
    merged_source: str | Path | pd.DataFrame,
    output_path: str | Path,
    *,
    maze_json_path: Optional[str | Path] = None,
    maze_result: Optional[reg_core.MazeRegistrationResult] = None,
    event_timeline: Optional[str | Path | pd.DataFrame] = None,
    dpi: int = 300,
    **kwargs: Any,
) -> Path:
    """Render and export a Barnes maze trajectory figure as a 300 DPI PNG.

    Parameters
    ----------
    merged_source:
        Path to a ``<video>_merged.csv`` file or an in-memory ``DataFrame``.
    output_path:
        Destination PNG file path.
    maze_json_path:
        Optional path to ``<video>_maze.json`` used for overhead rectification.
    maze_result:
        Optional pre-loaded :class:`maze_registration_core.MazeRegistrationResult`.
    event_timeline:
        Optional ``<video>_event_timeline.csv`` path or table; marks each
        reference, working and repetitive error on the path.
    dpi:
        Output resolution in dots per inch (default ``300``).
    **kwargs:
        Forwarded to :func:`create_trajectory_figure` (e.g., ``cmap``,
        ``start_color``, ``end_color``, ``rectify``, ``point``,
        ``physical_maze_diameter``, ``show_hole_numbers``, ``title``).
    """
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or float(dpi) <= 0:
        raise ValueError("dpi must be a positive number")

    if isinstance(merged_source, pd.DataFrame):
        merged_df = merged_source
    else:
        merged_df = pd.read_csv(Path(merged_source))

    resolved_maze = maze_result
    if resolved_maze is None and maze_json_path is not None:
        mpath = Path(maze_json_path)
        if mpath.is_file():
            resolved_maze = reg_core.load_registration_json(mpath)

    timeline_df = event_timeline
    if timeline_df is not None and not isinstance(timeline_df, pd.DataFrame):
        timeline_df = pd.read_csv(Path(timeline_df))

    fig = create_trajectory_figure(
        merged_df, maze_result=resolved_maze, event_timeline=timeline_df, **kwargs
    )
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(dest) as tmp:
        fig.savefig(
            tmp,
            dpi=dpi,
            format="png",
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
    return dest
