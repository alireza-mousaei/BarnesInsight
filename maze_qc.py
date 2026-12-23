"""Quality-control images of saved maze fits.

``workflow.detect_mazes`` and the review window save one image per video in
``run_reports/maze_qc/`` right after each fit: the fitted maze drawn on the
same image it was fitted on (the background of the recorded sampled frames, or
the single recorded frame), with a header that states the fit's status, score
and review, the image it was fitted on, and the escape hole once selected.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

import maze_registration_core as reg_core
from output_files import atomic_output

ESCAPE_COLOR = (60, 220, 60)       # BGR: escape-hole outline
CLICK_COLOR = (255, 0, 255)        # BGR: the clicked escape-hole position
HEADER_TEXT = (245, 245, 245)
HEADER_WARNING = (80, 170, 255)
HEADER_PROBLEM = (90, 90, 255)


def _read_frame(cap: cv2.VideoCapture, index: int, next_pos: int) -> Optional[np.ndarray]:
    if index != next_pos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    return frame if ok and frame is not None and frame.size > 0 else None


def registration_source_image(
    video_path: str | Path, registration_source: dict[str, Any] | None
) -> tuple[np.ndarray, str]:
    """Rebuild the image a maze fit was made on, and describe it.

    For a background fit, the recorded ``sampled_frames`` are decoded and
    combined with the recorded ``background_method`` (median by default), as
    when the fit was made. Without a frame list the default 25-frame median is
    estimated again. For a single-frame fit, the recorded ``frame_index`` is
    decoded. Returns ``(BGR image, description)``.
    """
    source = dict(registration_source or {})
    mode = str(source.get("source_mode") or "background")
    if mode == "frame":
        index = int(source.get("frame_index") or 0)
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            frame = _read_frame(cap, index, 0)
        finally:
            cap.release()
        if frame is None:
            raise ValueError(f"Could not decode frame {index} of {video_path}")
        return frame, f"frame {index}"

    method = str(source.get("background_method") or "median").strip().lower()
    if method not in ("median", "mean"):
        method = "median"
    sampled = [int(i) for i in source.get("sampled_frames") or []]
    if len(sampled) >= 3:
        cap = cv2.VideoCapture(str(video_path))
        frames: list[np.ndarray] = []
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            next_pos = 0
            for index in sampled:
                frame = _read_frame(cap, index, next_pos)
                if frame is not None:
                    frames.append(frame)
                next_pos = index + 1
        finally:
            cap.release()
        if len(frames) == len(sampled):
            reducer = (
                reg_core._pixelwise_mean_uint8 if method == "mean" else reg_core._pixelwise_median_uint8
            )
            return reducer(frames), describe_registration_source(source)
    # Seeking failed (or no frame list): estimate again the way the fit did.
    image, indices = reg_core.estimate_background_image(
        video_path, num_samples=max(3, len(sampled) or 25), method=method
    )
    if sampled and list(indices) == sampled:
        return image, describe_registration_source(source)
    note = "re-estimated" if sampled else "default; frames not recorded"
    return image, f"{method} of {len(indices)} frames ({note})"


def describe_registration_source(registration_source: dict[str, Any] | None) -> str:
    """Describe the image a fit was made on, from its recorded source."""
    source = dict(registration_source or {})
    if str(source.get("source_mode") or "background") == "frame":
        return f"frame {int(source.get('frame_index') or 0)}"
    method = str(source.get("background_method") or "median").strip().lower()
    sampled = [int(i) for i in source.get("sampled_frames") or []]
    if sampled:
        return f"{method} of {len(sampled)} frames ({sampled[0]}-{sampled[-1]})"
    return f"{method} background"


def _put_text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float,
              color: tuple[int, int, int]) -> None:
    thickness = max(1, int(round(scale * 1.6)))
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def render_maze_qc(
    image: np.ndarray,
    result: reg_core.MazeRegistrationResult,
    header: Sequence[tuple[str, tuple[int, int, int]]],
    *,
    escape_hole: Optional[int] = None,
    escape_click: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Draw the fit on *image* and add a header band of ``(text, BGR colour)`` lines."""
    canvas = reg_core.render_annotated_image(image, result, view_mode="camera", opacity=1.0)
    height, width = canvas.shape[:2]
    line_width = max(2, int(round(width / 500)))
    if escape_hole is not None:
        projected = reg_core.compute_projected_geometry(
            result.template, result.homography_norm_to_image, result.local_corrections,
        )
        for item in projected["holes"]:
            if int(item["hole_id"]) == int(escape_hole):
                contour = np.asarray(item["contour"], dtype=np.float64)
                if np.isfinite(contour).all():
                    cv2.polylines(canvas, [np.round(contour).astype(np.int32)], True,
                                  ESCAPE_COLOR, line_width + 1, cv2.LINE_AA)
    if escape_click is not None:
        x, y = (float(v) for v in escape_click)
        if math.isfinite(x) and math.isfinite(y):
            cv2.drawMarker(canvas, (int(round(x)), int(round(y))), CLICK_COLOR,
                           cv2.MARKER_TILTED_CROSS, max(14, width // 80), line_width, cv2.LINE_AA)

    scale = max(0.5, min(1.2, width / 1800))
    line_height = int(round(34 * scale)) + 4
    lines = [
        (part, color)
        for text, color in header
        for part in _wrap_text(text, scale, max(100, width - 20))
    ]
    band = np.full((line_height * len(lines) + 12, width, 3), 32, dtype=np.uint8)
    for row, (text, color) in enumerate(lines):
        _put_text(band, text, (10, 8 + line_height * (row + 1) - 10), scale, color)
    return np.vstack([band, canvas])


def _wrap_text(text: str, scale: float, max_width: int) -> list[str]:
    """Split *text* at spaces into lines no wider than *max_width* pixels."""
    thickness = max(1, int(round(scale * 1.6))) + 2

    def width(candidate: str) -> int:
        return cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]

    lines: list[str] = []
    current = ""
    for word in str(text).split():
        candidate = f"{current} {word}".strip()
        if current and width(candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current or not lines:
        lines.append(current)
    return lines


def save_maze_qc_image(
    path: str | Path,
    video_path: str | Path,
    result: reg_core.MazeRegistrationResult,
    *,
    image: Optional[np.ndarray] = None,
    escape_hole: Optional[int] = None,
    escape_click: Optional[Sequence[float]] = None,
    problem: Optional[str] = None,
) -> Path:
    """Save the QC image of *result* for *video_path* as a PNG and return its path.

    *image* is the image the fit was made on; without it, it is rebuilt from
    the video with :func:`registration_source_image`. The header lists the
    video, the fit's status, score, supported holes and review, the image it
    was fitted on, and the escape hole (green outline; the click is a magenta
    cross) or that none is selected yet. *problem*, if given, is added in red.
    """
    source = dict(result.registration_source or {})
    if image is None:
        image, description = registration_source_image(video_path, source)
    else:
        description = describe_registration_source(source)
    quality = result.quality
    summary = reg_core.registration_summary(result)
    review = []
    if summary["Maze_user_approved"]:
        review.append("approved by a person")
    if summary["Maze_manually_adjusted"]:
        review.append("adjusted by hand")
    status = quality.status if quality is not None else "unknown"
    status_line = (
        f"Fit: {status} | score {summary['Maze_registration_score']} | "
        f"holes supported {summary['Maze_supported_holes']}/{result.template.num_holes}"
        + (f" | {', '.join(review)}" if review else "")
    )
    accepted = bool(quality is not None and quality.accepted)
    header = [
        (Path(video_path).name, HEADER_TEXT),
        (status_line, HEADER_TEXT if accepted else HEADER_WARNING),
        (f"Fitted on: {description} | ring radius {result.template.ring_radius:.4f}", HEADER_TEXT),
    ]
    click = ""
    if escape_click is not None:
        click = f" (click at {float(escape_click[0]):.0f}, {float(escape_click[1]):.0f})"
    if escape_hole is not None:
        header.append((f"Escape hole: {int(escape_hole)}{click}, green outline", HEADER_TEXT))
    elif escape_click is not None:
        header.append((f"Escape hole: not matched{click}", HEADER_WARNING))
    else:
        header.append(("Escape hole: not selected yet", HEADER_TEXT))
    if problem:
        header.append((str(problem)[:400], HEADER_PROBLEM))
    rendered = render_maze_qc(image, result, header, escape_hole=escape_hole, escape_click=escape_click)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", rendered)
    if not ok:
        raise ValueError(f"Failed to encode image: {dest}")
    with atomic_output(dest) as temp:
        temp.write_bytes(encoded.tobytes())
    return dest
