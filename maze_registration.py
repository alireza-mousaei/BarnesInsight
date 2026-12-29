"""Standalone interactive GUI for geometric Barnes maze registration.

Reuses video preview, zoom/pan canvas controls, draggable handles, video warping,
and DeepLabCut CSV coordinate transformation utilities from
:mod:`barnes_perspective`, paired with the headless geometric solver in
:mod:`maze_registration_core`.

Workflow:
    1. Open a project folder or batch of videos (only the active frame is decoded;
       no full-video decode).
    2. Step through the batch with ``◀ 1 of X ▶`` (or edit the counter to jump
       directly to a video); existing ``<video>_maze.json`` detections load
       automatically for inspection and refinement.
    3. Optionally estimate a temporal-median background image across sampled frames.
    4. Press **Auto Fit Maze** to estimate the 3x3 perspective homography linking a
       normalized circular maze template to the camera frame.
    5. Optionally adjust handles (``A-D`` and ``+``), rotate/scale, select a
       reference Hole 0, or refine individual holes locally, then re-run
       **Re-fit From Handles** if needed.
    6. Click **Save to Detections** (``Ctrl+S``) to write ``<video>_maze.json``
       for the main BarnesInsight pipeline (in the project folder, with a QC
       image in ``run_reports/maze_qc/``, when a project is open; otherwise
       beside the video). **Save all detections** (``Ctrl+Shift+S``) writes all
       unsaved entries in the session. Both actions run in the background.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QEventLoop, QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QKeySequence, QPainterPath, QPen, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import barnes_perspective as bp
import maze_registration_core as core
from output_files import same_file
from project_config import HOLE_RADIUS_RANGE, MAX_RING_PLUS_HOLE, NUM_HOLES_RANGE, RING_RADIUS_RANGE, VIDEO_EXTENSIONS
from video_orientation import open_upright_capture


VIDEO_FILTER = "Video files (*.mp4 *.avi *.mov *.mkv *.m4v);;All files (*)"
JSON_FILTER = "Registration JSON (*.json);;All files (*)"
PNG_FILTER = "PNG images (*.png);;JPEG images (*.jpg *.jpeg);;All files (*)"
CSV_FILTER = "CSV files (*.csv);;All files (*)"
DLC_FILTER = "DLC coordinates (*.csv *.h5 *.hdf5);;All files (*)"


class TaskWorker(QThread):
    """Run a cancellable heavy operation off the UI thread."""

    progress = pyqtSignal(int, str)
    result_ready = pyqtSignal(object)
    failure = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(
        self,
        fn: Callable[[Callable[[int, str], None], Callable[[], bool]], Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        def report_progress(pct: int, text: str) -> None:
            self.progress.emit(int(pct), str(text))

        try:
            outcome = self._fn(report_progress, self.is_cancelled)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:  # pragma: no cover - surfaced to GUI dialog
            self.failure.emit(str(exc))
        else:
            if self.is_cancelled():
                self.cancelled.emit()
            else:
                self.result_ready.emit(outcome)


@dataclass
class _DetectionSave:
    """Snapshot of a reviewed video. The writer never reads live window state."""

    index: int
    revision: int
    video: Path
    destination: Path
    result: core.MazeRegistrationResult
    fps: float
    frame_count: int
    image: np.ndarray | None


class _DetectionWriter(QThread):
    """Write JSON and project QC images serially while review continues."""

    progress = pyqtSignal(str)
    saved = pyqtSignal(object)

    def __init__(self, jobs: list[_DetectionSave], project: Path | None, parent: QWidget) -> None:
        super().__init__(parent)
        self.jobs = jobs
        self.project = project
        self.errors: list[str] = []
        self.saved_count = 0

    def run(self) -> None:
        destinations = Counter(job.destination for job in self.jobs)
        for number, job in enumerate(self.jobs, 1):
            self.progress.emit(f"Saving {number} of {len(self.jobs)}…")
            try:
                if destinations[job.destination] > 1:
                    raise ValueError(f"Multiple videos would write {job.destination}. Use unique video names.")
                if same_file(job.destination, job.video):
                    raise ValueError("Refusing to overwrite the source video.")
                core.save_registration_json(
                    job.destination, job.result, video_path=job.video,
                    fps=job.fps, frame_count=job.frame_count,
                )
            except Exception as exc:
                self.errors.append(f"{job.video.name} — JSON save failed. {exc}")
                continue
            self.saved_count += 1
            self.saved.emit(job)
            if self.project is not None:
                try:
                    import workflow

                    if workflow.save_maze_qc(self.project, job.video, job.result, image=job.image) is None:
                        self.errors.append(f"{job.video.name} — JSON saved, QC image unavailable.")
                except Exception as exc:
                    self.errors.append(f"{job.video.name} — JSON saved, QC image failed. {exc}")


def _add_polyline_to_path(path: QPainterPath, points: np.ndarray, *, closed: bool = False) -> None:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
        return
    path.moveTo(float(arr[0, 0]), float(arr[0, 1]))
    for idx in range(1, len(arr)):
        path.lineTo(float(arr[idx, 0]), float(arr[idx, 1]))
    if closed:
        path.closeSubpath()


def _wrapping_row(left: QHBoxLayout, right: QHBoxLayout) -> QFormLayout:
    """Keep each group together when the controls need a second line."""
    first = QWidget()
    left.setContentsMargins(0, 0, 0, 0)
    first.setLayout(left)
    row = QFormLayout()
    row.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    row.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    row.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    row.setHorizontalSpacing(6)
    row.setVerticalSpacing(4)
    row.addRow(first, right)
    return row


class _RegistrationSidebar(QScrollArea):
    """Stack the two control columns if they cannot fit side by side."""

    def __init__(self, parent: QWidget, sidebar: QWidget) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidget(sidebar)
        self.columns_width = sidebar.minimumSizeHint().width()

    def resizeEvent(self, event) -> None:
        if self.viewport().width() < self.columns_width:
            direction = QBoxLayout.Direction.TopToBottom
        else:
            direction = QBoxLayout.Direction.LeftToRight
        self.widget().layout().setDirection(direction)
        super().resizeEvent(event)


class _VideoNumberEdit(QLineEdit):
    """Select the current number for replacement and commit even on a blank-area click."""

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and not self.isModified():
            self.selectAll()

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        QApplication.instance().installEventFilter(self)

    def focusOutEvent(self, event) -> None:
        QApplication.instance().removeEventFilter(self)
        super().focusOutEvent(event)

    def eventFilter(self, obj, event) -> bool:
        # Labels and blank areas don't normally take keyboard focus.
        if event.type() == QEvent.Type.MouseButtonPress and obj is not self and isinstance(obj, QWidget):
            self.clearFocus()
        return super().eventFilter(obj, event)


class RegistrationCanvas(bp.ImageView):
    """Zoom/pan image canvas displaying projected maze geometry and interactive handles."""

    hole_clicked = pyqtSignal(int, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._overlay_opacity: float = 0.85
        self._hole_pick_mode: str | None = None
        self._hole_centers: list[tuple[int, float, float, float]] = []
        self._extra_items: list[Any] = []
        self.can_translate = True
        self.hide_handles()

    def hide_handles(self) -> None:
        for handle in self.handles:
            handle.setVisible(False)
        if self.move_handle is not None:
            self.move_handle.setVisible(False)
        if self.outline is not None:
            self.outline.setVisible(False)

    def clear_guides(self) -> None:
        scene = self.scene()
        for item in self._extra_items:
            if item.scene() is scene:
                scene.removeItem(item)
        self._extra_items.clear()
        self._hole_centers.clear()
        super().clear_guides()

    def _wide_handle_limits(self) -> QRectF:
        w, h = self.canvas_size
        span = 100.0 * max(1, w, h)
        return QRectF(-span, -span, 2.0 * span + w, 2.0 * span + h)

    def set_points(
        self,
        points: np.ndarray | list[tuple[float, float]],
        editable: bool = True,
        source: bool = False,
    ) -> None:
        pts = list(points)
        if len(pts) != len(self.handles):
            self.can_translate = False
            self.hide_handles()
            return
        super().set_points(pts, editable=editable, source=source)
        wide_rect = self._wide_handle_limits()
        for handle in self.handles:
            handle.limits = wide_rect
        if self.move_handle is not None:
            self.move_handle.limits = wide_rect

    def update_center(self) -> None:
        super().update_center()
        if self.move_handle is not None:
            self.move_handle.limits = self._wide_handle_limits()

    def set_overlay_opacity(self, alpha: float) -> None:
        self._overlay_opacity = max(0.0, min(1.0, float(alpha)))
        if self.guides is not None:
            self.guides.setOpacity(self._overlay_opacity)
        for item in self._extra_items:
            item.setOpacity(self._overlay_opacity)

    def set_hole_pick_mode(self, mode: str | None) -> None:
        self._hole_pick_mode = mode
        self.pick_mode = mode is not None
        self.setCursor(Qt.CursorShape.CrossCursor if self.pick_mode else Qt.CursorShape.ArrowCursor)
        show_h = self.can_translate and not self.pick_mode
        for handle in self.handles:
            handle.setVisible(show_h)
        if self.outline is not None:
            self.outline.setVisible(show_h and len(self.handles) == 4)
        if self.move_handle is not None:
            self.move_handle.setVisible(show_h)

    def _add_path_item(self, path: QPainterPath, pen: QPen, *, z_value: float = 2.0) -> None:
        if path.isEmpty():
            return
        item = self.scene().addPath(path, pen)
        item.setZValue(z_value)
        item.setOpacity(self._overlay_opacity)
        self._extra_items.append(item)

    def draw_projected_overlay(
        self,
        proj: dict[str, Any],
        *,
        toggles: dict[str, bool],
        weak_hole_ids: set[int] | None = None,
        opacity: float = 0.85,
        homography: np.ndarray | None = None,
        show_control_quad: bool = False,
        disable_local_badges: bool = False,
    ) -> None:
        """Render the projected boundary, hole contours, centers, numbers, and grid."""
        self.clear_guides()
        self._overlay_opacity = max(0.0, min(1.0, float(opacity)))
        weak_set = weak_hole_ids or set()

        if self.outline is not None:
            self.outline.setVisible(show_control_quad and not self.pick_mode and len(self.handles) == 4)
            self.outline.setOpacity(0.55)

        if toggles.get("axes_grid", False) and homography is not None:
            grid_path = QPainterPath()
            for val in np.linspace(-1.0, 1.0, 9):
                line_x = core.project_homography_points(
                    np.column_stack((np.full(25, val), np.linspace(-1.0, 1.0, 25))), homography
                )
                line_y = core.project_homography_points(
                    np.column_stack((np.linspace(-1.0, 1.0, 25), np.full(25, val))), homography
                )
                _add_polyline_to_path(grid_path, line_x, closed=False)
                _add_polyline_to_path(grid_path, line_y, closed=False)
            self._add_path_item(grid_path, bp.cosmetic_pen("#6d8fb8", width=1.0), z_value=1.5)

            x_axis = core.project_homography_points(np.array([[-1.0, 0.0], [1.0, 0.0]]), homography)
            y_axis = core.project_homography_points(np.array([[0.0, -1.0], [0.0, 1.0]]), homography)
            x_path = QPainterPath()
            y_path = QPainterPath()
            _add_polyline_to_path(x_path, x_axis, closed=False)
            _add_polyline_to_path(y_path, y_axis, closed=False)
            self._add_path_item(x_path, bp.cosmetic_pen("#ff6b6b", width=1.8), z_value=1.8)
            self._add_path_item(y_path, bp.cosmetic_pen("#7ef29a", width=1.8), z_value=1.8)

        if toggles.get("outer_boundary", True):
            outer_path = QPainterPath()
            _add_polyline_to_path(
                outer_path,
                np.asarray(proj["outer_boundary"]["contour"], dtype=np.float64),
                closed=True,
            )
            self._add_path_item(outer_path, bp.cosmetic_pen("#34e0c2", width=2.0), z_value=2.0)

        normal_holes = QPainterPath()
        weak_holes = QPainterPath()
        local_holes = QPainterPath()
        normal_centers = QPainterPath()
        weak_centers = QPainterPath()

        show_contours = toggles.get("hole_contours", True)
        show_centers = toggles.get("hole_centers", True)
        show_numbers = toggles.get("hole_numbers", True)
        highlight_weak = toggles.get("highlight_weak", True)

        label_font = QFont("Sans Serif", 8)
        label_font.setBold(True)
        scene = self.scene()

        for item in proj["holes"]:
            hid = int(item["hole_id"])
            cx, cy = float(item["center"][0]), float(item["center"][1])
            mean_r = max(3.0, float(item.get("mean_radius", 8.0)))
            if math.isfinite(cx) and math.isfinite(cy):
                self._hole_centers.append((hid, cx, cy, mean_r))

            inferred = item.get("local_offset", {}).get("source") == "inferred_local"
            is_weak = highlight_weak and (hid in weak_set or inferred)
            has_local = (
                not disable_local_badges
                and item.get("local_offset") is not None
                and item["local_offset"].get("source", "none") != "none"
            )

            if show_contours:
                target_path = weak_holes if is_weak else (local_holes if has_local else normal_holes)
                _add_polyline_to_path(
                    target_path, np.asarray(item["contour"], dtype=np.float64), closed=True,
                )

            if math.isfinite(cx) and math.isfinite(cy):
                if show_centers:
                    cr = max(2.2, min(4.2, 0.25 * mean_r))
                    c_path = weak_centers if is_weak else normal_centers
                    c_path.addEllipse(QPointF(cx, cy), cr, cr)

                if show_numbers:
                    tx = cx + max(4.0, 0.45 * mean_r)
                    ty = cy - max(4.0, 0.45 * mean_r) - 6.0
                    shadow = scene.addSimpleText(str(hid), label_font)
                    shadow.setPos(tx + 1.0, ty + 1.0)
                    shadow.setBrush(QColor("#0a0d12"))
                    shadow.setZValue(3.0)
                    shadow.setOpacity(self._overlay_opacity)
                    self._extra_items.append(shadow)

                    lbl = scene.addSimpleText(str(hid), label_font)
                    lbl.setPos(tx, ty)
                    if hid == 0:
                        lbl.setBrush(QColor("#ffe65c"))
                    elif is_weak:
                        lbl.setBrush(QColor("#ff9b7a"))
                    else:
                        lbl.setBrush(QColor("#f4f7fb"))
                    lbl.setZValue(3.1)
                    lbl.setOpacity(self._overlay_opacity)
                    self._extra_items.append(lbl)

        self._add_path_item(normal_holes, bp.cosmetic_pen("#3fd4f7", width=1.8), z_value=2.1)
        self._add_path_item(local_holes, bp.cosmetic_pen("#ffa43b", width=2.2), z_value=2.2)
        self._add_path_item(weak_holes, bp.cosmetic_pen("#ff5b36", width=2.2), z_value=2.3)
        self._add_path_item(normal_centers, bp.cosmetic_pen("#7ef59a", width=1.6), z_value=2.4)
        self._add_path_item(weak_centers, bp.cosmetic_pen("#ff8c42", width=1.8), z_value=2.5)

        if toggles.get("maze_center", True):
            mc = proj["projected_center"]
            mcx, mcy = float(mc[0]), float(mc[1])
            if math.isfinite(mcx) and math.isfinite(mcy):
                center_path = QPainterPath()
                center_path.moveTo(mcx - 9.0, mcy)
                center_path.lineTo(mcx + 9.0, mcy)
                center_path.moveTo(mcx, mcy - 9.0)
                center_path.lineTo(mcx, mcy + 9.0)
                self._add_path_item(center_path, bp.cosmetic_pen("#ffde59", width=2.0), z_value=2.6)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._hole_pick_mode is not None and event.button() == Qt.MouseButton.LeftButton:
            pt = self.mapToScene(event.position().toPoint())
            best_hid: int | None = None
            best_dist = float("inf")
            for hid, cx, cy, mr in self._hole_centers:
                dist = math.hypot(pt.x() - cx, pt.y() - cy)
                limit = max(18.0, 2.8 * mr)
                if dist <= limit and dist < best_dist:
                    best_dist = dist
                    best_hid = hid
            if best_hid is not None:
                self.hole_clicked.emit(best_hid, float(pt.x()), float(pt.y()))
            event.accept()
            return
        super().mousePressEvent(event)


class HelpDialog(QDialog):
    """Interactive reference guide for the automatic maze registration GUI."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Automatic Maze Registration Help")
        self.resize(620, 540)
        layout = QVBoxLayout(self)

        browser = QTextEdit(self)
        browser.setReadOnly(True)
        browser.setMarkdown(
            """
# Automatic Geometric Maze Registration

This tool fits the known maze layout (platform rim and a ring of holes) to a video with a
perspective homography, optionally fits an ellipse to each hole for lenses with strong
distortion, and saves `<video>_maze.json` for `workflow.run_project()`.

## Recommended Batch Workflow
1. **Open Project / Open Videos**: Load a project folder or select videos. Switch between
   videos with **`◀ 1 of X ▶`** or `PgUp` / `PgDown`. Click the current number, type a
   video number and press Enter or click away to jump.
2. **Background Image**: Click **Generate Background** to fit the median of **Samples**
   frames. A stationary mouse may still be visible. The analysis uses this method by default.
3. **Click `Auto Fit Maze`**: Fits the rim and all holes from scratch. Set **Holes** to your
   maze's hole count first. If the fit scores below `auto_fit_target` in the project settings
   (default `95`), the solver tries further search strategies. The best fit found needs review
   if it scores below **Min fit score** (default `90`).
4. **Adjust Global Alignment (if needed)**:
   - Drag **`A–D`** handles to adjust perspective corners, drag **`+`** to move the whole maze,
     or use the **Rotate / Scale / Nudge** buttons.
   - Click **`Re-fit From Handles`** to re-run global optimization starting from your adjusted
     handle positions (instead of starting over from scratch).
5. **Refine Individual Hole Ellipses (for lens distortion)**:
   - **`Fit All Hole Ellipses`** fits each opening independently. **Auto-fit hole ellipses
     after Auto Fit** runs this step automatically. The fitter uses two agreeing nearby
     holes to estimate the outline of an opening with an unusual shape or radius.
     Check inferred holes listed in **Fit Quality** on a frame where the mouse has moved away.
   - Click **`Click Hole to Refit`**, then click directly on any individual hole on the camera
     view to snap its local ellipse to where you clicked. Click the button again (or press `Esc`)
     to exit pick mode.
6. **Assign Hole 0**: Choose clockwise/counterclockwise and click **`Click Hole to Set Hole 0`**.
7. **Save to Detections** (`Ctrl+S`) saves the current video. **Save all detections**
   (`Ctrl+Shift+S`) in the bottom right saves every **Unsaved** video in the open
   session. You can continue reviewing during the save. Later edits stay unsaved.
   Each fit goes to `<video>_maze.json` in the project folder with a QC image in
   `run_reports/maze_qc/`. With no project open, the JSON goes beside the video.
   If the fit score is low or another automatic check failed, you are asked to
   **Approve for Analysis** or **Save Without Approval**. The score is not error-free: approve
   the fit if the outline and every hole match the video. The analysis uses approved fits as
   they are and refuses the others.
   The status at the top right turns blue once you have approved the fit. Any edit clears it.
   Cancel skips the named video. Automatic detection keeps saved files unless told to replace them.
   Closing the window, or opening other videos, with unsaved edits asks whether to save or
   discard them.

## Shortcuts
- `F1`: This help
- `Ctrl+O`: Open videos
- `Ctrl+S`: Save to Detections (`<video>_maze.json`)
- `Ctrl+Shift+S` saves all unsaved detections in the session.
- `PgUp` / `PgDown`: Previous / Next video in batch
- `Space`: Play / Pause
- `Left` / `Right`: Step frame backward / forward
- `F`: Fit views to window
- `Esc`: Exit hole-pick mode
- `Mouse wheel`: Zoom at cursor
"""
        )
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class MazeRegistrationWindow(QMainWindow):
    """Standalone interactive GUI window for single-video and batch Barnes maze registration."""

    closed = pyqtSignal()

    def __init__(
        self,
        video_path: str | Path | None = None,
        registration_path: str | Path | None = None,
        *,
        video_paths: Sequence[str | Path] | None = None,
        project_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("BarnesInsight — Automatic Geometric Maze Registration")
        self.resize(1560, 900)

        self.project_path: Path | None = None
        self.project_config: dict[str, Any] | None = dict(config) if config is not None else None
        self.video_batch: list[Path] = []
        self.batch_index: int = -1
        self._batch_states: dict[int, dict[str, Any]] = {}
        self.saved_detection_paths: list[str] = []
        self._dirty: bool = False

        self.video_path: Path | None = None
        self.cap: cv2.VideoCapture | None = None
        self.total_frames: int = 0
        self.video_fps: float = 30.0
        self.video_size: tuple[int, int] = (0, 0)
        self.current_frame_index: int = 0
        self.current_frame: np.ndarray | None = None

        self.background_image: np.ndarray | None = None
        self.background_sampled_frames: list[int] = []

        self.auto_result: core.MazeRegistrationResult | None = None
        self.result: core.MazeRegistrationResult | None = None
        self._active_worker: TaskWorker | None = None
        self._after_save: Callable[[], Any] | None = None  # Runs once every edit is saved.
        self._save_worker: _DetectionWriter | None = None
        self._cached_fields_key: tuple[Any, ...] | None = None
        self._cached_fields: Any | None = None
        self._updating_controls = False
        self._fit_on_show = False
        # The project's Auto Fit target and acceptance checks, which have no control in the window.
        self._review_options: dict[str, float] = {}

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        self.seek_timer = QTimer(self)
        self.seek_timer.setSingleShot(True)
        self.seek_timer.setInterval(40)
        self.seek_timer.timeout.connect(self._flush_pending_seek)
        self._pending_seek_frame: int | None = None

        self.quality_timer = QTimer(self)
        self.quality_timer.setSingleShot(True)
        self.quality_timer.setInterval(150)
        self.quality_timer.timeout.connect(self._recompute_live_quality)

        self._build_ui()
        self._setup_shortcuts()

        if self.project_config is not None:
            self._apply_project_config_defaults(self.project_config)

        if video_paths is not None:
            self.open_batch(video_paths, project_path=project_path, config=config)
        elif project_path is not None:
            self.open_project(project_path)
        elif video_path is not None:
            p = Path(video_path)
            if p.is_dir():
                self.open_project(p)
            else:
                self.open_batch([p], config=config)

        if registration_path is not None:
            self.load_registration(registration_path)

        initial_button = self.btn_auto_fit if self.btn_auto_fit.isEnabled() else self.btn_open
        initial_button.setFocus()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 4)
        root.setSpacing(5)

        # Top toolbar: File/Batch navigation + primary actions
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)

        self.btn_open = QPushButton("Open Videos…")
        self.btn_open.clicked.connect(self.choose_and_open_videos)
        top_bar.addWidget(self.btn_open)

        self.btn_open_project = QPushButton("Open Project…")
        self.btn_open_project.clicked.connect(self.choose_and_open_project)
        top_bar.addWidget(self.btn_open_project)

        # Batch navigation: < 1 of X >
        batch_frame = QFrame(self)
        batch_frame.setFrameShape(QFrame.Shape.StyledPanel)
        batch_layout = QHBoxLayout(batch_frame)
        batch_layout.setContentsMargins(4, 2, 4, 2)
        batch_layout.setSpacing(4)

        self.btn_prev_video = QPushButton("◀")
        self.btn_prev_video.setFixedWidth(28)
        self.btn_prev_video.setToolTip("Previous video in batch (Page Up)")
        self.btn_prev_video.clicked.connect(self.prev_video)
        batch_layout.addWidget(self.btn_prev_video)

        self.video_number = _VideoNumberEdit("0")
        self.video_number.setAccessibleName("Video number")
        self.video_number.setToolTip("Type a video number, then press Enter or click away to jump.")
        self.video_number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_number.setStyleSheet("font-weight: bold;")
        self.video_number.setMaxLength(9)
        self.video_number.setFixedWidth(48)
        self.video_number.returnPressed.connect(self.video_number.clearFocus)
        self.video_number.editingFinished.connect(self._commit_video_number)
        batch_layout.addWidget(self.video_number)
        self.lbl_batch_total = QLabel("of 0")
        self.lbl_batch_total.setStyleSheet("font-weight: bold;")
        batch_layout.addWidget(self.lbl_batch_total)

        self.btn_next_video = QPushButton("▶")
        self.btn_next_video.setFixedWidth(28)
        self.btn_next_video.setToolTip("Next video in batch (Page Down)")
        self.btn_next_video.clicked.connect(self.next_video)
        batch_layout.addWidget(self.btn_next_video)

        self.lbl_detection_state = QLabel("No video")
        self.lbl_detection_state.setStyleSheet(
            "padding: 2px 7px; border-radius: 8px; background-color: #3a404a; "
            "color: #d8e1eb; font-size: 11px; font-weight: bold;"
        )
        batch_layout.addWidget(self.lbl_detection_state)
        top_bar.addWidget(batch_frame)

        top_bar.addWidget(QLabel("View:"))
        self.combo_view_mode = QComboBox()
        self.combo_view_mode.addItem("Split: Camera + Overhead", "split")
        self.combo_view_mode.addItem("Camera View", "camera")
        self.combo_view_mode.addItem("Overhead Corrected View", "overhead")
        self.combo_view_mode.addItem("Diagnostic View", "diagnostic")
        self.combo_view_mode.currentIndexChanged.connect(self._on_view_mode_changed)
        top_bar.addWidget(self.combo_view_mode)

        self.btn_fit_views = QPushButton("Fit Views")
        self.btn_fit_views.clicked.connect(self.fit_views)
        top_bar.addWidget(self.btn_fit_views)

        actions = QHBoxLayout()
        actions.setSpacing(6)

        self.btn_auto_fit = QPushButton("Auto Fit Maze")
        self.btn_auto_fit.setToolTip(
            "Automatically detect the outer maze boundary and all holes from scratch."
        )
        self.btn_auto_fit.clicked.connect(self.run_auto_fit)
        actions.addWidget(self.btn_auto_fit)

        self.btn_refine_current = QPushButton("Re-fit From Handles")
        self.btn_refine_current.setToolTip(
            "Re-run global maze optimization starting from your current A–D / + handle positions "
            "(useful after manually dragging the handles closer to the maze)."
        )
        self.btn_refine_current.clicked.connect(self.run_refine_from_current)
        actions.addWidget(self.btn_refine_current)

        self.btn_save_detections = QPushButton("Save to Detections")
        self.btn_save_detections.setToolTip(
            "Save the current video's maze and project QC image in the background (Ctrl+S)"
        )
        primary_button_style = (
            "QPushButton { background-color: #1967a6; color: white; font-weight: bold; "
            "padding: 5px 12px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #217cc4; }"
            "QPushButton:disabled { background-color: #555; color: #bbb; }"
        )
        self.btn_auto_fit.setStyleSheet(primary_button_style)
        self.btn_save_detections.setStyleSheet(primary_button_style)
        self.btn_save_detections.clicked.connect(lambda: self.save_to_detections(background=True))
        actions.addWidget(self.btn_save_detections)

        actions.addStretch(1)

        self.lbl_status_badge = QLabel("Unfitted")
        self.lbl_status_badge.setStyleSheet(
            "padding: 4px 10px; border-radius: 10px; background-color: #3a404a; "
            "color: #e6ebf2; font-weight: bold;"
        )
        actions.addWidget(self.lbl_status_badge)

        self.btn_help = QPushButton("Help")
        self.btn_help.setToolTip("Open registration help guide (F1)")
        self.btn_help.clicked.connect(self.show_help)
        actions.addWidget(self.btn_help)
        root.addLayout(_wrapping_row(top_bar, actions))

        # Main workspace: views and registration controls
        main_split = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(main_split, stretch=1)

        # Left visual container
        left_panel = QWidget(self)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(5)

        self.view_splitter = QSplitter(Qt.Orientation.Horizontal, left_panel)
        left_layout.addWidget(self.view_splitter, stretch=1)

        cam_wrap = QWidget(self.view_splitter)
        cam_layout = QVBoxLayout(cam_wrap)
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(2)
        self.lbl_camera_header = QLabel("Camera Frame / Projected Maze Overlay")
        self.lbl_camera_header.setWordWrap(True)
        self.lbl_camera_header.setStyleSheet("font-weight: bold; color: #d8e1eb;")
        cam_layout.addWidget(self.lbl_camera_header)
        self.camera_view = RegistrationCanvas(cam_wrap)
        self.camera_view.moved.connect(self._on_handle_moved)
        self.camera_view.translated.connect(self._on_handle_translated)
        self.camera_view.hole_clicked.connect(self._on_canvas_hole_clicked)
        cam_layout.addWidget(self.camera_view, stretch=1)
        self.view_splitter.addWidget(cam_wrap)

        over_wrap = QWidget(self.view_splitter)
        over_layout = QVBoxLayout(over_wrap)
        over_layout.setContentsMargins(0, 0, 0, 0)
        over_layout.setSpacing(2)
        self.lbl_overhead_header = QLabel("Overhead Rectified View (Maze Plane Only)")
        self.lbl_overhead_header.setWordWrap(True)
        self.lbl_overhead_header.setStyleSheet("font-weight: bold; color: #d8e1eb;")
        over_layout.addWidget(self.lbl_overhead_header)
        self.overhead_view = RegistrationCanvas(over_wrap)
        self.overhead_view.can_translate = False
        over_layout.addWidget(self.overhead_view, stretch=1)
        self.lbl_parallax = QLabel(
            "Parallax notice: Homography rectifies only the maze surface; elevated objects "
            "(such as the animal's body or walls) exhibit perspective parallax."
        )
        self.lbl_parallax.setWordWrap(True)
        self.lbl_parallax.setStyleSheet("color: #aeb8c4; font-size: 11px;")
        over_layout.addWidget(self.lbl_parallax)
        self.view_splitter.addWidget(over_wrap)
        self.over_container = over_wrap
        self.cam_container = cam_wrap

        # Bottom video transport + background estimation bar
        nav_frame = QFrame(left_panel)
        nav_frame.setFrameShape(QFrame.Shape.StyledPanel)
        nav_layout = QVBoxLayout(nav_frame)
        nav_layout.setContentsMargins(6, 4, 6, 4)
        nav_layout.setSpacing(4)

        row_seek = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.toggle_play)
        row_seek.addWidget(self.btn_play)

        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(30)
        self.btn_prev.clicked.connect(lambda: self.step_frame(-1))
        row_seek.addWidget(self.btn_prev)

        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(30)
        self.btn_next.clicked.connect(lambda: self.step_frame(1))
        row_seek.addWidget(self.btn_next)

        self.slider_frame = QSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setMinimum(0)
        self.slider_frame.setMaximum(0)
        self.slider_frame.valueChanged.connect(self._on_slider_changed)
        row_seek.addWidget(self.slider_frame, stretch=1)

        self.spin_frame = QSpinBox()
        self.spin_frame.setMinimum(0)
        self.spin_frame.setMaximum(0)
        self.spin_frame.valueChanged.connect(self._on_frame_spin_changed)
        row_seek.addWidget(self.spin_frame)

        self.lbl_frame_info = QLabel("No video loaded")
        row_seek.addWidget(self.lbl_frame_info)
        nav_layout.addLayout(row_seek)

        row_bg = QHBoxLayout()
        row_bg.addWidget(QLabel("Source:"))
        self.combo_source = QComboBox()
        self.combo_source.addItem("Current Video Frame", "frame")
        self.combo_source.addItem("Estimated Background (Median)", "background")
        self.combo_source.currentIndexChanged.connect(self._on_source_changed)
        row_bg.addWidget(self.combo_source)

        bg_options = QHBoxLayout()
        bg_options.setSpacing(4)
        bg_options.addWidget(QLabel("Samples:"))
        self.spin_bg_samples = QSpinBox()
        self.spin_bg_samples.setRange(3, 200)
        self.spin_bg_samples.setValue(25)
        bg_options.addWidget(self.spin_bg_samples)

        self.btn_generate_bg = QPushButton("Generate Background")
        self.btn_generate_bg.clicked.connect(self.run_generate_background)
        bg_options.addWidget(self.btn_generate_bg)

        self.lbl_bg_status = QLabel("Background: not generated")
        self.lbl_bg_status.setWordWrap(True)
        self.lbl_bg_status.setStyleSheet("color: #aeb8c4;")
        bg_options.addWidget(self.lbl_bg_status, stretch=1)
        nav_layout.addLayout(_wrapping_row(row_bg, bg_options))

        left_layout.addWidget(nav_frame)
        main_split.addWidget(left_panel)

        # Right panel: two columns when space permits.
        sidebar = QWidget()
        side_cols = QHBoxLayout(sidebar)
        side_cols.setContentsMargins(4, 2, 4, 4)
        side_cols.setSpacing(6)

        col_left = QVBoxLayout()
        col_left.setContentsMargins(0, 0, 0, 0)
        col_left.setSpacing(6)

        col_right = QVBoxLayout()
        col_right.setContentsMargins(0, 0, 0, 0)
        col_right.setSpacing(6)

        pick_btn_style = (
            "QPushButton:checked { background-color: #d97706; color: #ffffff; font-weight: bold; }"
        )
        collapse_btn_style = (
            "QPushButton { text-align: left; font-weight: bold; padding: 3px 6px; "
            "border: 1px solid #444c56; border-radius: 4px; background-color: #262c36; color: #d8e1eb; }"
            "QPushButton:hover { background-color: #303845; }"
        )

        # --- Column 1, Group 1: Maze Geometry ---
        grp_model = QGroupBox("Maze Geometry")
        model_outer = QVBoxLayout(grp_model)
        model_outer.setContentsMargins(8, 6, 8, 6)
        model_outer.setSpacing(4)

        form_model = QFormLayout()
        form_model.setContentsMargins(0, 0, 0, 0)
        form_model.setVerticalSpacing(4)
        form_model.setHorizontalSpacing(6)

        self.spin_num_holes = QSpinBox()
        self.spin_num_holes.setRange(*NUM_HOLES_RANGE)
        self.spin_num_holes.setValue(40)
        self.spin_num_holes.setToolTip("Total number of perimeter holes on the maze.")
        self.spin_num_holes.valueChanged.connect(self._on_template_controls_changed)
        form_model.addRow("Holes (N):", self.spin_num_holes)

        self.spin_ring_radius = QDoubleSpinBox()
        self.spin_ring_radius.setRange(*RING_RADIUS_RANGE)
        self.spin_ring_radius.setSingleStep(0.01)
        self.spin_ring_radius.setDecimals(3)
        self.spin_ring_radius.setValue(0.880)
        self.spin_ring_radius.setToolTip(
            "Distance from maze center to hole centers, relative to outer platform radius (1.0)."
        )
        self.spin_ring_radius.valueChanged.connect(self._on_template_controls_changed)
        form_model.addRow("Ring radius:", self.spin_ring_radius)

        self.spin_hole_radius = QDoubleSpinBox()
        self.spin_hole_radius.setRange(*HOLE_RADIUS_RANGE)
        self.spin_hole_radius.setSingleStep(0.005)
        self.spin_hole_radius.setDecimals(3)
        self.spin_hole_radius.setValue(0.045)
        self.spin_hole_radius.setToolTip(
            "Individual hole radius relative to outer platform radius (1.0)."
        )
        self.spin_hole_radius.valueChanged.connect(self._on_template_controls_changed)
        form_model.addRow("Hole radius:", self.spin_hole_radius)

        self.spin_min_gof = QDoubleSpinBox()
        self.spin_min_gof.setRange(0.0, 100.0)
        self.spin_min_gof.setSingleStep(1.0)
        self.spin_min_gof.setDecimals(1)
        self.spin_min_gof.setValue(core.DEFAULT_MIN_GOODNESS_OF_FIT)
        self.spin_min_gof.setSuffix("%")
        self.spin_min_gof.setToolTip(
            "Fits scoring below this (0–100%) are flagged for review. Auto Fit tries to reach the "
            "project's auto_fit_target (95% by default), or this value if it is higher."
        )
        form_model.addRow("Min fit score:", self.spin_min_gof)
        model_outer.addLayout(form_model)

        # Collapsible advanced Auto Fit hints (hidden by default to reduce clutter)
        self.btn_toggle_advanced = QPushButton("▸ Advanced Auto Fit Settings")
        self.btn_toggle_advanced.setCheckable(True)
        self.btn_toggle_advanced.setChecked(False)
        self.btn_toggle_advanced.setStyleSheet(collapse_btn_style)
        model_outer.addWidget(self.btn_toggle_advanced)

        self.advanced_panel = QWidget()
        form_adv = QFormLayout(self.advanced_panel)
        form_adv.setContentsMargins(4, 2, 0, 0)
        form_adv.setVerticalSpacing(4)
        form_adv.setHorizontalSpacing(6)

        self.spin_sensitivity = QDoubleSpinBox()
        self.spin_sensitivity.setRange(0.25, 3.00)
        self.spin_sensitivity.setSingleStep(0.05)
        self.spin_sensitivity.setDecimals(2)
        self.spin_sensitivity.setValue(1.00)
        self.spin_sensitivity.setToolTip("Edge and hole detection sensitivity (0.25–3.00; higher = more permissive).")
        form_adv.addRow("Sensitivity:", self.spin_sensitivity)

        self.spin_init_diam = QSpinBox()
        self.spin_init_diam.setRange(0, 10000)
        self.spin_init_diam.setValue(0)
        self.spin_init_diam.setSpecialValueText("Auto")
        self.spin_init_diam.setSuffix(" px")
        self.spin_init_diam.setToolTip("Optional approximate outer maze diameter in pixels (0 = Auto).")
        form_adv.addRow("Init diameter:", self.spin_init_diam)

        orient_row = QHBoxLayout()
        orient_row.setSpacing(4)
        self.chk_init_orient = QCheckBox("Use")
        self.chk_init_orient.setChecked(False)
        self.spin_init_orient = QDoubleSpinBox()
        self.spin_init_orient.setRange(-180.0, 180.0)
        self.spin_init_orient.setSingleStep(5.0)
        self.spin_init_orient.setDecimals(1)
        self.spin_init_orient.setSuffix("°")
        self.spin_init_orient.setEnabled(False)
        self.chk_init_orient.toggled.connect(self.spin_init_orient.setEnabled)
        orient_row.addWidget(self.chk_init_orient)
        orient_row.addWidget(self.spin_init_orient, stretch=1)
        form_adv.addRow("Init orient:", orient_row)

        self.chk_opt_radii = QCheckBox("Optimize ring & hole radii globally")
        self.chk_opt_radii.setToolTip("Allow Auto Fit to also adjust ring_radius and hole_radius.")
        form_adv.addRow(self.chk_opt_radii)

        self.chk_est_ring = QCheckBox("Read ring radius from each video")
        self.chk_est_ring.setChecked(True)
        self.chk_est_ring.setToolTip(
            "After the fit, refit the maze to the detected holes and set ring_radius from where the rim\n"
            "lies around them (within 0.08 of the value above). Untick to keep ring_radius fixed."
        )
        form_adv.addRow(self.chk_est_ring)

        self.btn_toggle_advanced.toggled.connect(
            lambda checked: (
                self.advanced_panel.setVisible(checked),
                self.btn_toggle_advanced.setText(
                    "▾ Advanced Auto Fit Settings" if checked else "▸ Advanced Auto Fit Settings"
                ),
            )
        )
        model_outer.addWidget(self.advanced_panel)
        col_left.addWidget(grp_model)

        # --- Column 1, Group 2: Hole Numbering ---
        grp_sym = QGroupBox("Hole Numbering")
        form_sym = QFormLayout(grp_sym)
        form_sym.setContentsMargins(8, 6, 8, 6)
        form_sym.setVerticalSpacing(4)
        form_sym.setHorizontalSpacing(6)

        self.combo_direction = QComboBox()
        self.combo_direction.addItem("clockwise", "clockwise")
        self.combo_direction.addItem("counterclockwise", "counterclockwise")
        self.combo_direction.currentIndexChanged.connect(self._on_numbering_controls_changed)
        form_sym.addRow("Direction:", self.combo_direction)

        self.spin_ref_slot = QSpinBox()
        self.spin_ref_slot.setRange(0, 39)
        self.spin_ref_slot.setValue(0)
        self.spin_ref_slot.valueChanged.connect(self._on_numbering_controls_changed)
        form_sym.addRow("Hole 0 slot:", self.spin_ref_slot)

        self.btn_pick_ref_hole = QPushButton("Click Hole to Set Hole 0")
        self.btn_pick_ref_hole.setToolTip(
            "Activate pick mode, then click any hole in the camera view to designate it as Hole 0."
        )
        self.btn_pick_ref_hole.setStyleSheet(pick_btn_style)
        self.btn_pick_ref_hole.setCheckable(True)
        self.btn_pick_ref_hole.toggled.connect(self._on_pick_ref_toggled)
        form_sym.addRow(self.btn_pick_ref_hole)
        col_left.addWidget(grp_sym)

        # --- Column 1, Group 3: Overlay Display ---
        grp_overlay = QGroupBox("Overlay Display")
        ov_layout = QVBoxLayout(grp_overlay)
        ov_layout.setContentsMargins(8, 6, 8, 6)
        ov_layout.setSpacing(4)
        ov_grid = QGridLayout()
        ov_grid.setHorizontalSpacing(6)
        ov_grid.setVerticalSpacing(3)
        self.overlay_checks: dict[str, QCheckBox] = {}
        toggle_specs = [
            ("outer_boundary", "Outer rim", True, 0, 0),
            ("hole_contours", "Hole rims", True, 0, 1),
            ("hole_centers", "Centers", True, 1, 0),
            ("hole_numbers", "Numbers", True, 1, 1),
            ("maze_center", "Maze center", True, 2, 0),
            ("axes_grid", "Axes & grid", False, 2, 1),
            ("highlight_weak", "Weak holes", True, 3, 0),
        ]
        for key, text, checked, r, c in toggle_specs:
            cb = QCheckBox(text)
            cb.setChecked(checked)
            cb.toggled.connect(self._refresh_views)
            self.overlay_checks[key] = cb
            ov_grid.addWidget(cb, r, c)
        ov_layout.addLayout(ov_grid)

        op_row = QHBoxLayout()
        op_row.setSpacing(4)
        op_row.addWidget(QLabel("Opacity:"))
        self.slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(85)
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)
        op_row.addWidget(self.slider_opacity, stretch=1)
        self.lbl_opacity = QLabel("85%")
        self.lbl_opacity.setFixedWidth(34)
        op_row.addWidget(self.lbl_opacity)
        ov_layout.addLayout(op_row)
        col_left.addWidget(grp_overlay)

        # --- Column 1, Group 4: Collapsible Secondary Exports & JSON ---
        self.btn_toggle_exports = QPushButton("▸ More Exports & JSON")
        self.btn_toggle_exports.setCheckable(True)
        self.btn_toggle_exports.setChecked(False)
        self.btn_toggle_exports.setStyleSheet(collapse_btn_style)
        col_left.addWidget(self.btn_toggle_exports)

        grp_out = QGroupBox()
        out_layout = QVBoxLayout(grp_out)
        out_layout.setContentsMargins(8, 6, 8, 6)
        out_layout.setSpacing(4)

        out_row1 = QHBoxLayout()
        out_row1.setSpacing(4)
        self.btn_load_json = QPushButton("Load JSON…")
        self.btn_load_json.clicked.connect(self.choose_and_load_registration)
        out_row1.addWidget(self.btn_load_json)

        self.btn_save_json = QPushButton("Save JSON As…")
        self.btn_save_json.clicked.connect(self.choose_and_save_registration)
        out_row1.addWidget(self.btn_save_json)
        out_layout.addLayout(out_row1)

        out_row2 = QHBoxLayout()
        out_row2.setSpacing(4)
        self.btn_save_png = QPushButton("Annotated PNG…")
        self.btn_save_png.clicked.connect(self.choose_and_save_annotated)
        out_row2.addWidget(self.btn_save_png)

        self.btn_save_overhead_png = QPushButton("Overhead PNG…")
        self.btn_save_overhead_png.clicked.connect(self.choose_and_save_overhead_png)
        out_row2.addWidget(self.btn_save_overhead_png)
        out_layout.addLayout(out_row2)

        out_row3 = QHBoxLayout()
        out_row3.setSpacing(4)
        self.btn_export_video = QPushButton("Overhead Video…")
        self.btn_export_video.clicked.connect(self.choose_and_export_video)
        out_row3.addWidget(self.btn_export_video)

        self.btn_transform_dlc = QPushButton("Transform DLC…")
        self.btn_transform_dlc.clicked.connect(self.choose_and_transform_dlc)
        out_row3.addWidget(self.btn_transform_dlc)
        out_layout.addLayout(out_row3)

        interp_row = QHBoxLayout()
        interp_row.setSpacing(4)
        interp_row.addWidget(QLabel("Warp interp:"))
        self.combo_interp = QComboBox()
        for label, mode in bp.INTERPOLATION_MODES:
            self.combo_interp.addItem(label, mode)
        self.combo_interp.setCurrentIndex(1)  # Cubic default matching barnes_perspective
        interp_row.addWidget(self.combo_interp, stretch=1)
        out_layout.addLayout(interp_row)
        self.exports_panel = grp_out
        self.btn_toggle_exports.toggled.connect(
            lambda checked: (
                self.exports_panel.setVisible(checked),
                self.btn_toggle_exports.setText(
                    "▾ More Exports & JSON" if checked else "▸ More Exports & JSON"
                ),
            )
        )
        col_left.addWidget(grp_out)
        col_left.addStretch(1)

        # --- Column 2, Group 1: Global Alignment (Handles) ---
        grp_manual = QGroupBox("Global Alignment (Handles)")
        man_layout = QVBoxLayout(grp_manual)
        man_layout.setContentsMargins(8, 6, 8, 6)
        man_layout.setSpacing(4)

        self.chk_show_handles = QCheckBox("Show draggable A–D and + handles")
        self.chk_show_handles.setToolTip(
            "Drag A–D to adjust perspective corners, or + to move the whole maze. "
            "Then click 'Re-fit From Handles' in the top bar to snap the fit."
        )
        self.chk_show_handles.setChecked(True)
        self.chk_show_handles.toggled.connect(self._refresh_views)
        man_layout.addWidget(self.chk_show_handles)

        rot_row = QHBoxLayout()
        rot_row.setSpacing(3)
        rot_row.addWidget(QLabel("Rotate:"))
        for delta in (-5.0, -0.5, 0.5, 5.0):
            btn = QPushButton(f"{delta:+g}°")
            btn.setMinimumWidth(44)
            btn.clicked.connect(lambda _c=False, d=delta: self.adjust_geometry(delta_angle_deg=d))
            rot_row.addWidget(btn)
        man_layout.addLayout(rot_row)

        scale_row = QHBoxLayout()
        scale_row.setSpacing(3)
        scale_row.addWidget(QLabel("Scale:"))
        for lbl_txt, sc in (("-5%", 0.95), ("-1%", 0.99), ("+1%", 1.01), ("+5%", 1.05)):
            btn = QPushButton(lbl_txt)
            btn.setMinimumWidth(44)
            btn.clicked.connect(lambda _c=False, s=sc: self.adjust_geometry(scale_factor=s))
            scale_row.addWidget(btn)
        man_layout.addLayout(scale_row)

        nudge_row = QHBoxLayout()
        nudge_row.setSpacing(3)
        nudge_row.addWidget(QLabel("Nudge:"))
        for lbl_txt, dx, dy in (("←", -2.0, 0.0), ("↑", 0.0, -2.0), ("↓", 0.0, 2.0), ("→", 2.0, 0.0)):
            btn = QPushButton(lbl_txt)
            btn.setFixedWidth(34)
            btn.clicked.connect(lambda _c=False, vx=dx, vy=dy: self.adjust_geometry(translation_xy=(vx, vy)))
            nudge_row.addWidget(btn)
        nudge_row.addStretch(1)
        man_layout.addLayout(nudge_row)

        reset_row = QHBoxLayout()
        reset_row.setSpacing(4)
        self.btn_reset_auto = QPushButton("Restore Auto Fit")
        self.btn_reset_auto.setToolTip("Revert manual handle edits back to the last Auto Fit result.")
        self.btn_reset_auto.clicked.connect(self.reset_to_auto_fit)
        reset_row.addWidget(self.btn_reset_auto)

        self.btn_reset_template = QPushButton("Reset Circle")
        self.btn_reset_template.setToolTip("Reset the overlay to a centered unfitted circle.")
        self.btn_reset_template.clicked.connect(self.reset_to_unfitted_template)
        reset_row.addWidget(self.btn_reset_template)
        man_layout.addLayout(reset_row)
        col_right.addWidget(grp_manual)

        # --- Column 2, Group 2: Per-Hole Ellipse Refinement ---
        grp_local = QGroupBox("Per-Hole Ellipse Refinement")
        loc_layout = QVBoxLayout(grp_local)
        loc_layout.setContentsMargins(8, 6, 8, 6)
        loc_layout.setSpacing(4)

        self.chk_auto_local = QCheckBox("Auto-fit hole ellipses after Auto Fit")
        self.chk_auto_local.setToolTip(
            "Automatically fit a local 5-DOF ellipse to each hole after Auto Fit Maze "
            "(compensates for wide-angle / barrel lens distortion)."
        )
        loc_layout.addWidget(self.chk_auto_local)

        local_btns = QHBoxLayout()
        local_btns.setSpacing(4)
        self.btn_refine_local_all = QPushButton("Fit All Hole Ellipses")
        self.btn_refine_local_all.setToolTip(
            "Fit each opening independently. Estimate shape or radius outliers from "
            "two agreeing neighbours. Keep manual refits."
        )
        self.btn_refine_local_all.clicked.connect(lambda: self.run_local_refinement(hole_ids=None))
        local_btns.addWidget(self.btn_refine_local_all)

        self.btn_pick_local_hole = QPushButton("Click Hole to Refit")
        self.btn_pick_local_hole.setToolTip(
            "Activate pick mode, then click directly on any hole in the camera view to refit "
            "its local 5-DOF ellipse centered near where you clicked (press Esc to exit)."
        )
        self.btn_pick_local_hole.setStyleSheet(pick_btn_style)
        self.btn_pick_local_hole.setCheckable(True)
        self.btn_pick_local_hole.toggled.connect(self._on_pick_local_toggled)
        local_btns.addWidget(self.btn_pick_local_hole)
        loc_layout.addLayout(local_btns)

        self.btn_clear_local = QPushButton("Clear Hole Ellipses")
        self.btn_clear_local.setToolTip("Discard all per-hole local ellipse fits and return to the global model.")
        self.btn_clear_local.clicked.connect(self.clear_local_corrections)
        loc_layout.addWidget(self.btn_clear_local)
        col_right.addWidget(grp_local)

        # --- Column 2, Group 3: Fit Quality ---
        grp_qc = QGroupBox("Fit Quality")
        qc_layout = QVBoxLayout(grp_qc)
        qc_layout.setContentsMargins(8, 6, 8, 6)
        self.lbl_qc_summary = QLabel("Click Auto Fit Maze or adjust handles to inspect fit quality.")
        self.lbl_qc_summary.setWordWrap(True)
        self.lbl_qc_summary.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_qc_summary.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        qc_layout.addWidget(self.lbl_qc_summary)
        col_right.addWidget(grp_qc, stretch=1)

        side_cols.addLayout(col_left, stretch=1)
        side_cols.addLayout(col_right, stretch=1)

        # Reserve space for both columns before collapsing optional sections.
        self.sidebar_scroll = _RegistrationSidebar(main_split, sidebar)
        gutter = self.sidebar_scroll.verticalScrollBar().sizeHint().width()
        panel_width = self.sidebar_scroll.columns_width + gutter
        self.advanced_panel.hide()
        self.exports_panel.hide()
        main_split.addWidget(self.sidebar_scroll)
        main_split.setStretchFactor(0, 1)
        main_split.setStretchFactor(1, 0)
        main_split.setSizes([self.width() - panel_width, panel_width])

        self.setStatusBar(QStatusBar(self))
        self.lbl_session_saves = QLabel()
        self.statusBar().addPermanentWidget(self.lbl_session_saves)
        self.btn_save_all_detections = QPushButton("Save all detections")
        self.btn_save_all_detections.setToolTip("Save only Unsaved videos in the current session (Ctrl+Shift+S)")
        self.btn_save_all_detections.clicked.connect(self.save_all_detections)
        self.statusBar().addPermanentWidget(self.btn_save_all_detections)
        self._update_batch_ui()
        self._update_button_states()

    def _exit_pick_modes(self) -> None:
        self.btn_pick_ref_hole.setChecked(False)
        self.btn_pick_local_hole.setChecked(False)
        self.camera_view.set_hole_pick_mode(None)
        self._sync_camera_handles()

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.btn_open.click)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.btn_save_detections.click)
        QShortcut(QKeySequence("Ctrl+Shift+S"), self, activated=self.btn_save_all_detections.click)
        QShortcut(QKeySequence(Qt.Key.Key_PageUp), self, activated=self.prev_video)
        QShortcut(QKeySequence(Qt.Key.Key_PageDown), self, activated=self.next_video)
        QShortcut(QKeySequence("Space"), self, activated=self.toggle_play)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self.step_frame(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self.step_frame(1))
        QShortcut(QKeySequence("F"), self, activated=self.fit_views)
        QShortcut(QKeySequence("F1"), self, activated=self.show_help)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._exit_pick_modes)

    # ------------------------------------------------------------------
    # State Helpers & Batch Navigation
    # ------------------------------------------------------------------

    def _apply_project_config_defaults(self, config: dict[str, Any]) -> None:
        """Apply num_of_holes and maze_registration defaults from project_config.yaml."""
        try:
            tmpl, opts, _use_bg, bg_samples = core.registration_settings_from_project_config(config)
        except Exception:
            return
        self._updating_controls = True
        try:
            self.spin_num_holes.setValue(tmpl.num_holes)
            self.spin_ring_radius.setValue(tmpl.ring_radius)
            self.spin_hole_radius.setValue(tmpl.hole_radius)
            self.spin_ref_slot.setMaximum(max(0, tmpl.num_holes - 1))
            self.spin_ref_slot.setValue(0)
            idx_dir = self.combo_direction.findData(tmpl.numbering_direction)
            if idx_dir >= 0:
                self.combo_direction.setCurrentIndex(idx_dir)
            self.spin_sensitivity.setValue(opts.sensitivity)
            self.spin_min_gof.setValue(opts.min_goodness_of_fit)
            self._review_options = {
                name: getattr(opts, name)
                for name in ("auto_fit_target", "hole_offset_tolerance", "min_matching_holes_ratio")
            }
            self.chk_opt_radii.setChecked(opts.optimize_template_radii)
            self.chk_est_ring.setChecked(opts.estimate_ring_radius)
            self.chk_auto_local.setChecked(opts.refine_local)
            self.spin_bg_samples.setValue(max(3, min(200, bg_samples)))
            if opts.initial_diameter_px is not None:
                self.spin_init_diam.setValue(int(round(opts.initial_diameter_px)))
            else:
                self.spin_init_diam.setValue(0)
            if opts.initial_orientation_deg is not None:
                self.chk_init_orient.setChecked(True)
                self.spin_init_orient.setValue(opts.initial_orientation_deg)
            else:
                self.chk_init_orient.setChecked(False)
        finally:
            self._updating_controls = False

    def _mark_dirty(self) -> None:
        self._dirty = True
        if self.result is not None and core.is_user_approved(self.result):
            # An edit after approval needs a fresh review before scoring.
            self.result.registration_source = core.without_user_approval(
                self.result.registration_source
            )
        self._save_current_batch_state(changed=True)
        self._update_batch_ui()
        self._update_button_states()

    def _save_current_batch_state(self, *, changed: bool = False) -> None:
        if 0 <= self.batch_index < len(self.video_batch) and self.result is not None:
            revision = self._batch_states.get(self.batch_index, {}).get("revision", 0)
            self._batch_states[self.batch_index] = {
                "result": self.result,
                "auto_result": self.auto_result,
                "dirty": self._dirty,
                "revision": revision + int(changed),
                "fps": self.video_fps,
                "frame_count": self.total_frames,
            }

    def _commit_video_number(self) -> None:
        text = self.video_number.text().strip()
        number = int(text) if text.isdecimal() else 0
        if (self.video_number.isEnabled() and 1 <= number <= len(self.video_batch)
                and number != self.batch_index + 1):
            self.go_to_video(number - 1)
        self.video_number.setText(str(self.batch_index + 1))

    def _update_batch_ui(self) -> None:
        total = len(self.video_batch)
        if total == 0 or self.batch_index < 0:
            self.lbl_detection_state.setText("No video")
            self.lbl_detection_state.setStyleSheet(
                "padding: 2px 7px; border-radius: 8px; background-color: #3a404a; "
                "color: #d8e1eb; font-size: 11px; font-weight: bold;"
            )
            return

        has_disk_json = self.video_path is not None and self._canonical_json(self.video_path).is_file()
        is_unfitted = (
            self.result is None
            or (self.result.registration_source.get("method") == "unfitted_template"
                and not self.result.registration_source.get("user_reviewed"))
        )
        if self._dirty:
            txt, bg, fg = "Unsaved", "#b37400", "#ffffff"
        elif has_disk_json and not is_unfitted:
            txt, bg, fg = "Saved", "#1b7a4b", "#ffffff"
        elif is_unfitted:
            txt, bg, fg = "Unfitted", "#3a404a", "#d8e1eb"
        else:
            txt, bg, fg = "Unsaved", "#b37400", "#ffffff"
        self.lbl_detection_state.setText(txt)
        self.lbl_detection_state.setStyleSheet(
            f"padding: 2px 7px; border-radius: 8px; background-color: {bg}; "
            f"color: {fg}; font-size: 11px; font-weight: bold;"
        )

    def _canonical_json(self, video: str | Path, *, adopt: bool = False) -> Path:
        """The video's maze file: in the project folder when a project is open, else beside the video."""
        if self.project_path is not None:
            import workflow

            return workflow.project_maze_json(self.project_path, video, adopt=adopt)
        return core.maze_json_path(video)

    def _fitted_image_for(self, result: core.MazeRegistrationResult) -> np.ndarray | None:
        """The in-memory image *result* was fitted on, if it is still loaded."""
        source = result.registration_source or {}
        if source.get("source_mode") == "frame":
            if self.current_frame is not None and source.get("frame_index") == self.current_frame_index:
                return self.current_frame
            return None
        if (
            self.background_image is not None
            and str(source.get("background_method") or "median").lower() == "median"  # the window's method
            and list(source.get("sampled_frames") or []) == list(self.background_sampled_frames)
        ):
            return self.background_image
        return None

    def _save_qc_image(self) -> None:
        """Update the fit's QC image in the project's run_reports/maze_qc/ folder."""
        if self.project_path is None or self.video_path is None or self.result is None:
            return
        import workflow

        written = workflow.save_maze_qc(
            self.project_path, self.video_path, self.result, image=self._fitted_image_for(self.result),
        )
        if written is not None:
            self.statusBar().showMessage(f"QC image saved: {written.name}", 4000)

    def _active_image(self) -> np.ndarray | None:
        if self.combo_source.currentData() == "background" and self.background_image is not None:
            return self.background_image
        return self.current_frame

    def _overlay_toggles(self) -> dict[str, bool]:
        return {key: cb.isChecked() for key, cb in self.overlay_checks.items()}

    def _current_template_config(self) -> core.MazeTemplateConfig:
        num_holes = int(self.spin_num_holes.value())
        ring_r = float(self.spin_ring_radius.value())
        hole_r = min(float(self.spin_hole_radius.value()), max(HOLE_RADIUS_RANGE[0], MAX_RING_PLUS_HOLE - ring_r))
        phase = self.result.template.phase_radians if self.result is not None else 0.0
        ref_slot = int(self.spin_ref_slot.value()) % num_holes
        direction = str(self.combo_direction.currentData() or "clockwise")
        return core.MazeTemplateConfig(
            num_holes=num_holes,
            ring_radius=ring_r,
            hole_radius=hole_r,
            phase_radians=phase,
            reference_slot=ref_slot,
            numbering_direction=direction,
        )

    def _current_options(self) -> core.RegistrationOptions:
        diam = int(self.spin_init_diam.value())
        orient = float(self.spin_init_orient.value()) if self.chk_init_orient.isChecked() else None
        return core.RegistrationOptions(
            initial_diameter_px=float(diam) if diam > 0 else None,
            initial_orientation_deg=orient,
            sensitivity=float(self.spin_sensitivity.value()),
            optimize_template_radii=self.chk_opt_radii.isChecked(),
            estimate_ring_radius=self.chk_est_ring.isChecked(),
            refine_local=self.chk_auto_local.isChecked(),
            min_goodness_of_fit=float(self.spin_min_gof.value()),
            **self._review_options,
        )

    def _sync_controls_from_result(self, result: core.MazeRegistrationResult) -> None:
        self._updating_controls = True
        try:
            cfg = result.template
            self.spin_num_holes.setValue(cfg.num_holes)
            self.spin_ring_radius.setValue(cfg.ring_radius)
            self.spin_hole_radius.setValue(cfg.hole_radius)
            self.spin_ref_slot.setMaximum(max(0, cfg.num_holes - 1))
            self.spin_ref_slot.setValue(cfg.reference_slot)
            idx_dir = self.combo_direction.findData(cfg.numbering_direction)
            if idx_dir >= 0:
                self.combo_direction.setCurrentIndex(idx_dir)
            self.spin_sensitivity.setValue(result.options.sensitivity)
            self.spin_min_gof.setValue(result.options.min_goodness_of_fit)
            self.chk_opt_radii.setChecked(result.options.optimize_template_radii)
            self.chk_est_ring.setChecked(result.options.estimate_ring_radius)
            self.chk_auto_local.setChecked(result.options.refine_local)
            if result.options.initial_diameter_px is not None:
                self.spin_init_diam.setValue(int(round(result.options.initial_diameter_px)))
            else:
                self.spin_init_diam.setValue(0)
            if result.options.initial_orientation_deg is not None:
                self.chk_init_orient.setChecked(True)
                self.spin_init_orient.setValue(result.options.initial_orientation_deg)
            else:
                self.chk_init_orient.setChecked(False)
        finally:
            self._updating_controls = False

    def _update_button_states(self) -> None:
        has_img = self._active_image() is not None
        has_vid = self.video_path is not None and self.cap is not None
        has_res = self.result is not None
        busy = self._active_worker is not None
        saving = self._save_worker is not None
        batch_len = len(self.video_batch)

        self.btn_open.setEnabled(not busy and not saving)
        self.btn_open_project.setEnabled(not busy and not saving)
        self.video_number.setEnabled(not busy and batch_len > 1 and self.batch_index >= 0)
        self.btn_prev_video.setEnabled(not busy and batch_len > 1 and self.batch_index > 0)
        self.btn_next_video.setEnabled(not busy and batch_len > 1 and 0 <= self.batch_index < batch_len - 1)

        self.btn_auto_fit.setEnabled(has_img and not busy)
        self.btn_refine_current.setEnabled(has_img and has_res and not busy)
        self.btn_save_detections.setEnabled(has_vid and has_res and not busy and not saving)
        pending = sum(state["dirty"] for state in self._batch_states.values())
        if not saving:
            self.lbl_session_saves.setText(f"{pending} unsaved" if batch_len else "")
        self.btn_save_all_detections.setEnabled(not busy and not saving and pending > 0)
        self.btn_reset_auto.setEnabled(self.auto_result is not None and not busy)
        self.btn_reset_template.setEnabled(has_img and not busy)
        self.btn_generate_bg.setEnabled(has_vid and not busy)
        self.btn_refine_local_all.setEnabled(has_img and has_res and not busy)
        self.btn_pick_local_hole.setEnabled(has_img and has_res and not busy)
        self.btn_clear_local.setEnabled(has_res and bool(self.result and self.result.local_corrections))
        self.btn_pick_ref_hole.setEnabled(has_res)
        self.btn_save_json.setEnabled(has_res and not saving)
        self.btn_load_json.setEnabled(not saving)
        self.btn_save_png.setEnabled(has_img and has_res)
        self.btn_save_overhead_png.setEnabled(has_img and has_res)
        self.btn_export_video.setEnabled(has_vid and has_res and not busy)
        self.btn_transform_dlc.setEnabled(has_res and not busy)

        nav_on = has_vid and self.total_frames > 1
        self.btn_play.setEnabled(nav_on)
        self.btn_prev.setEnabled(nav_on)
        self.btn_next.setEnabled(nav_on)
        self.slider_frame.setEnabled(nav_on)
        self.spin_frame.setEnabled(nav_on)

    # ------------------------------------------------------------------
    # Video & Batch Loading / Navigation (Lazy Decoding Only)
    # ------------------------------------------------------------------

    def choose_and_open_videos(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Open Barnes Maze Video(s)", "", VIDEO_FILTER)
        if paths:
            self.open_batch(paths)

    def choose_and_open_video(self) -> None:
        """Alias for choose_and_open_videos."""
        self.choose_and_open_videos()

    def choose_and_open_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open BarnesInsight Project Folder", "")
        if folder:
            self.open_project(folder)

    def open_project(self, project_dir: str | Path) -> None:
        """Load configured videos and defaults from a BarnesInsight project directory."""
        import workflow

        proj = Path(project_dir).expanduser().resolve()
        if not proj.is_dir():
            QMessageBox.warning(self, "Project Not Found", f"Project directory does not exist:\n{proj}")
            return

        config: dict[str, Any] | None = None
        if (proj / workflow.CONFIG_FILE).is_file():
            try:
                config = workflow.load_project_config(proj)
            except Exception as exc:
                QMessageBox.warning(self, "Config Load Warning", f"Could not load project_config.yaml:\n{exc}")

        videos: list[Path] = []
        vcfg_path = proj / workflow.VIDEO_CONFIG_FILE
        if vcfg_path.is_file():
            try:
                vdf = workflow.load_video_config(proj, write_back=False)
                for raw in vdf["video"]:
                    vp = Path(str(raw))
                    if not vp.is_absolute():
                        vp = (proj / vp).resolve()
                    videos.append(vp)
            except Exception as exc:
                QMessageBox.warning(self, "Video Config Warning", f"Could not read video_config.csv:\n{exc}")

        if not videos:
            videos = sorted(
                p.resolve()
                for p in proj.iterdir()
                if p.is_file()
                and p.suffix.lower() in VIDEO_EXTENSIONS
                and not p.stem.endswith(("_annotated", "_detections"))
            )

        if not videos:
            QMessageBox.information(self, "No Videos Found", f"No videos were found in:\n{proj}")
            return

        self.open_batch(videos, project_path=proj, config=config)

    def open_batch(
        self,
        video_paths: Sequence[str | Path],
        *,
        project_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Load a batch of videos for < 1 of X > navigation and per-video JSON saving."""
        if self._save_worker is not None:
            self.statusBar().showMessage("Wait for detections to finish saving before opening another session.")
            return
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.information(self, "Busy", "Wait for or cancel the current operation first.")
            return

        resolved: list[Path] = []
        seen: set[str] = set()
        for item in video_paths:
            vp = Path(item).expanduser().resolve()
            key = str(vp)
            if key not in seen:
                seen.add(key)
                resolved.append(vp)
        if not resolved:
            return
        if not self._settle_unsaved_edits(
            "opening other videos",
            lambda: self.open_batch(resolved, project_path=project_path, config=config),
        ):
            return

        self.project_path = Path(project_path).resolve() if project_path is not None else None
        if config is not None:
            self.project_config = dict(config)
            self._apply_project_config_defaults(self.project_config)
        elif self.project_path is None:
            # Automatically pick up project_config.yaml beside the first video if present
            parent_cfg = resolved[0].parent / "project_config.yaml"
            if parent_cfg.is_file():
                try:
                    import workflow
                    self.project_config = workflow.load_project_config(resolved[0].parent)
                    self._apply_project_config_defaults(self.project_config)
                except Exception:
                    pass

        self.video_batch = resolved
        self.batch_index = -1
        self._batch_states.clear()
        self._dirty = False
        self.go_to_video(0)

    def prev_video(self) -> bool:
        """Navigate to the previous video in the loaded batch."""
        if self.batch_index <= 0:
            return False
        return self.go_to_video(self.batch_index - 1)

    def next_video(self) -> bool:
        """Navigate to the next video in the loaded batch."""
        if self.batch_index < 0 or self.batch_index + 1 >= len(self.video_batch):
            return False
        return self.go_to_video(self.batch_index + 1)

    def go_to_video(self, index: int) -> bool:
        """Switch the active workspace to video ``index`` in ``self.video_batch``."""
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.information(self, "Busy", "Wait for or cancel the current operation before switching videos.")
            return False
        if not (0 <= index < len(self.video_batch)):
            return False
        if index == self.batch_index and self.cap is not None:
            return True

        self._flush_pending_quality()
        self._save_current_batch_state()
        target = self.video_batch[index]
        if not self._open_video_file(target):
            return False

        self.batch_index = index
        self.video_number.setText(str(index + 1))
        self.lbl_batch_total.setText(f"of {len(self.video_batch)}")
        saved_state = self._batch_states.get(index)
        canonical_json = self._canonical_json(target, adopt=True)

        if saved_state is not None:
            self.result = saved_state["result"]
            self.auto_result = saved_state["auto_result"]
            self._dirty = bool(saved_state["dirty"])
            if self.result is not None:
                self._sync_controls_from_result(self.result)
            self._refresh_views()
        elif canonical_json.is_file():
            try:
                self.load_registration(canonical_json, warn_mismatch=True)
                self._dirty = False
            except Exception as exc:
                self._init_unfitted_for_current_video()
                self.statusBar().showMessage(
                    f"Could not load existing {canonical_json.name} ({exc}); showing unfitted template."
                )
        else:
            self._init_unfitted_for_current_video()

        self.fit_views()
        self._update_batch_ui()
        self._update_button_states()
        return True

    def _init_unfitted_for_current_video(self) -> None:
        self.auto_result = None
        if self.project_config is not None:
            self._apply_project_config_defaults(self.project_config)
        self.reset_to_unfitted_template(refresh_metrics=False, mark_dirty=False)
        self._dirty = False

    def open_video(self, path: str | Path) -> None:
        """Open a single video lazily (resets batch to ``[path]``)."""
        self.open_batch([path])

    def _open_video_file(self, src: Path) -> bool:
        """Open a video lazily (reads metadata and only frame 0; no full video decode)."""
        if not src.exists():
            QMessageBox.warning(self, "Video Not Found", f"Video does not exist:\n{src}")
            return False

        cap = open_upright_capture(src)
        if not cap.isOpened():
            QMessageBox.critical(self, "Open Video Failed", f"Could not open video:\n{src}")
            return False

        self.play_timer.stop()
        self.btn_play.setText("Play")
        if self.cap is not None:
            self.cap.release()

        self.cap = cap
        self.video_path = src
        raw_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.video_fps = fps if math.isfinite(fps) and fps > 0.0 else 30.0

        ok, first = cap.read()
        if not ok or first is None:
            self.cap.release()
            self.cap = None
            self.video_path = None
            QMessageBox.critical(self, "Read Frame Failed", f"Could not decode first frame from:\n{src}")
            return False

        h_img, w_img = first.shape[:2]
        self.video_size = (w_img, h_img)
        self.total_frames = max(1, raw_count)
        self.current_frame_index = 0
        self.current_frame = first
        self.background_image = None
        self.background_sampled_frames = []
        self._cached_fields_key = None
        self._cached_fields = None

        self._updating_controls = True
        try:
            self.slider_frame.setRange(0, max(0, self.total_frames - 1))
            self.slider_frame.setValue(0)
            self.spin_frame.setRange(0, max(0, self.total_frames - 1))
            self.spin_frame.setValue(0)
            self.combo_source.setCurrentIndex(0)
            self.lbl_bg_status.setText("Background: not generated")
        finally:
            self._updating_controls = False

        self.setWindowTitle(f"BarnesInsight Maze Registration — {src.name}")
        self._update_frame_info_label()
        self.statusBar().showMessage(f"Loaded {src.name} ({w_img}x{h_img}, ~{self.total_frames} frames)")
        return True

    def _decode_frame_at(self, target_index: int) -> bool:
        if self.cap is None:
            return False
        target = max(0, min(self.total_frames - 1, int(target_index)))
        if target == self.current_frame_index and self.current_frame is not None:
            return True

        cur_pos = int(round(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0))
        frame = None
        if cur_pos <= target <= cur_pos + 3:
            ok = True
            for _ in range(target - cur_pos):
                ok = self.cap.grab()
                if not ok:
                    break
            if ok:
                ok_ret, ret = self.cap.read()
                if ok_ret and ret is not None:
                    frame = ret

        if frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
            ok, ret = self.cap.read()
            if ok and ret is not None:
                frame = ret

        if frame is None:
            return False

        self.current_frame_index = target
        self.current_frame = frame
        self._cached_fields_key = None
        self._cached_fields = None
        return True

    def _update_frame_info_label(self) -> None:
        if self.video_path is None:
            self.lbl_frame_info.setText("No video loaded")
            return
        sec = self.current_frame_index / max(1e-6, self.video_fps)
        self.lbl_frame_info.setText(
            f"Frame {self.current_frame_index} / {max(0, self.total_frames - 1)} ({sec:.2f}s)"
        )

    def seek_frame(self, frame_index: int) -> bool:
        """Seek to and display a specific video frame index."""
        if not self._decode_frame_at(frame_index):
            return False
        self._updating_controls = True
        try:
            self.slider_frame.setValue(self.current_frame_index)
            self.spin_frame.setValue(self.current_frame_index)
        finally:
            self._updating_controls = False
        self._update_frame_info_label()
        if self.combo_source.currentData() == "frame":
            self._refresh_views()
        return True

    def step_frame(self, delta: int) -> None:
        if self.cap is None:
            return
        self.seek_frame(self.current_frame_index + delta)

    def _on_slider_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        try:
            self.spin_frame.setValue(value)
        finally:
            self._updating_controls = False
        self._pending_seek_frame = int(value)
        if not self.slider_frame.isSliderDown():
            self._flush_pending_seek()
        else:
            self.seek_timer.start()

    def _flush_pending_seek(self) -> None:
        if self._pending_seek_frame is not None:
            target = self._pending_seek_frame
            self._pending_seek_frame = None
            self.seek_frame(target)

    def _on_frame_spin_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        self.seek_frame(int(value))

    def toggle_play(self) -> None:
        if self.cap is None or self.total_frames <= 1:
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play.setText("Play")
        else:
            interval = max(15, int(round(1000.0 / min(60.0, self.video_fps))))
            self.play_timer.start(interval)
            self.btn_play.setText("Pause")

    def _on_play_tick(self) -> None:
        if self.cap is None:
            self.play_timer.stop()
            return
        nxt = self.current_frame_index + 1
        if nxt >= self.total_frames:
            nxt = 0
        if not self.seek_frame(nxt):
            self.play_timer.stop()
            self.btn_play.setText("Play")

    def _on_source_changed(self) -> None:
        if self._updating_controls:
            return
        if self.combo_source.currentData() == "background" and self.background_image is None:
            QMessageBox.information(
                self,
                "Background Not Generated",
                "Click 'Generate Background' first to estimate a temporal-median background image.",
            )
            self._updating_controls = True
            self.combo_source.setCurrentIndex(0)
            self._updating_controls = False
            return
        self._cached_fields_key = None
        self._cached_fields = None
        self._refresh_views()

    # ------------------------------------------------------------------
    # Background Estimation & Auto Fitting Workers (Off UI Thread)
    # ------------------------------------------------------------------

    def _run_cancellable_task(
        self,
        title: str,
        fn: Callable[[Callable[[int, str], None], Callable[[], bool]], Any],
        on_success: Callable[[Any], None],
        *,
        allow_modal_progress: bool = True,
    ) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.information(self, "Busy", "Another background task is already running.")
            return

        worker = TaskWorker(fn, self)
        self._active_worker = worker
        self._update_button_states()

        progress_dlg: QProgressDialog | None = None
        if allow_modal_progress:
            progress_dlg = QProgressDialog(title, "Cancel", 0, 100, self)
            progress_dlg.setWindowTitle(title)
            progress_dlg.setWindowModality(Qt.WindowModality.WindowModal)
            progress_dlg.setMinimumDuration(120)
            progress_dlg.setAutoClose(False)
            progress_dlg.setAutoReset(False)
            progress_dlg.canceled.connect(worker.cancel)
            worker.progress.connect(
                lambda pct, msg: (
                    progress_dlg.setValue(max(0, min(100, pct))),
                    progress_dlg.setLabelText(msg),
                )
            )
        else:
            worker.progress.connect(lambda pct, msg: self.statusBar().showMessage(f"{msg} ({pct}%)"))

        def cleanup() -> None:
            if progress_dlg is not None:
                progress_dlg.close()
                progress_dlg.deleteLater()
            if self._active_worker is worker:
                self._active_worker = None
            worker.deleteLater()
            self._update_button_states()

        def handle_done(res: Any) -> None:
            cleanup()
            on_success(res)

        def handle_cancel() -> None:
            cleanup()
            self.statusBar().showMessage(f"{title} cancelled.")

        def handle_fail(err: str) -> None:
            cleanup()
            QMessageBox.critical(self, f"{title} Failed", err)
            self.statusBar().showMessage(f"{title} failed: {err}")

        worker.result_ready.connect(handle_done)
        worker.cancelled.connect(handle_cancel)
        worker.failure.connect(handle_fail)
        worker.start()

    def run_generate_background(self, *, show_progress: bool = True) -> None:
        """Compute temporal-median background image using distributed frame sampling."""
        if self.video_path is None:
            return
        num_samples = int(self.spin_bg_samples.value())
        video = self.video_path

        def task(progress_cb, cancel_cb):
            return core.estimate_background_image(
                video, num_samples=num_samples, progress=progress_cb, cancelled=cancel_cb,
            )

        def done(outcome: tuple[np.ndarray, list[int]]) -> None:
            bg, indices = outcome
            self.background_image = bg
            self.background_sampled_frames = list(indices)
            self.lbl_bg_status.setText(f"Background: median of {len(indices)} frames")
            self._updating_controls = True
            idx = self.combo_source.findData("background")
            if idx >= 0:
                self.combo_source.setCurrentIndex(idx)
            self._updating_controls = False
            self._cached_fields_key = None
            self._cached_fields = None
            self._refresh_views()
            self.statusBar().showMessage(f"Generated temporal-median background from {len(indices)} frames.")

        self._run_cancellable_task("Estimating Background", task, done, allow_modal_progress=show_progress)

    def _source_metadata(self) -> dict[str, Any]:
        mode = str(self.combo_source.currentData() or "frame")
        return {
            "video_path": str(self.video_path) if self.video_path else None,
            "frame_count": int(self.total_frames) if self.video_path else None,
            "fps": float(self.video_fps) if self.video_path else None,
            "source_mode": mode,
            "frame_index": int(self.current_frame_index) if mode == "frame" else None,
            "sampled_frames": list(self.background_sampled_frames) if mode == "background" else [],
            "timestamp_sec": (
                round(self.current_frame_index / max(1e-6, self.video_fps), 3) if mode == "frame" else None
            ),
        }

    def run_auto_fit(self, *, show_progress: bool = True) -> None:
        """Run automatic hierarchical geometric maze registration (Stages A-E)."""
        self._start_registration_worker(initial_homography=None, show_progress=show_progress)

    def run_refine_from_current(self, *, show_progress: bool = True) -> None:
        """Re-run automatic nonlinear refinement starting from the current homography."""
        if self.result is None:
            return
        self._start_registration_worker(
            initial_homography=self.result.homography_norm_to_image.copy(),
            show_progress=show_progress,
        )

    def _start_registration_worker(
        self,
        *,
        initial_homography: np.ndarray | None,
        show_progress: bool,
    ) -> None:
        img = self._active_image()
        if img is None:
            QMessageBox.information(self, "No Image", "Open a video first.")
            return

        cfg = self._current_template_config()
        opts = self._current_options()
        src_meta = self._source_metadata()
        source_tag = (
            str(self.video_path) if self.video_path else None,
            self.combo_source.currentData(),
            int(self.current_frame_index)
            if self.combo_source.currentData() == "frame"
            else tuple(self.background_sampled_frames),
            round(opts.sensitivity, 3),
            opts.initial_diameter_px,
            int(cfg.num_holes),
            round(cfg.hole_radius, 4),
        )
        cached_fields = self._cached_fields if self._cached_fields_key == source_tag else None
        img_copy = img.copy()

        def task(progress_cb, cancel_cb):
            gray = core._to_gray_uint8(img_copy)
            fields = cached_fields if cached_fields is not None else core._build_registration_fields(gray, cfg, opts)
            res = core.auto_register_maze(
                img_copy,
                config=cfg,
                options=opts,
                initial_homography=initial_homography,
                cached_fields=fields,
                registration_source=src_meta,
                progress=progress_cb,
                cancelled=cancel_cb,
            )
            return res, fields

        def done(payload: tuple[core.MazeRegistrationResult, Any]) -> None:
            res, fields = payload
            self._cached_fields_key = source_tag
            self._cached_fields = fields
            if initial_homography is None or self.auto_result is None:
                self.auto_result = res
            self.result = res
            self._sync_controls_from_result(res)
            self._mark_dirty()
            self._refresh_views()
            self.statusBar().showMessage(
                f"Auto registration complete: {res.quality.status if res.quality else 'done'} "
                f"(supported {res.quality.supported_hole_count}/{res.template.num_holes})"
            )

        title = "Re-fitting From Handles" if initial_homography is not None else "Auto Fitting Maze"
        self._run_cancellable_task(title, task, done, allow_modal_progress=show_progress)

    def run_local_refinement(
        self,
        *,
        hole_ids: list[int] | None = None,
        target_hints: dict[int, tuple[float, float]] | None = None,
        show_progress: bool = False,
    ) -> None:
        """Apply bounded Stage D local 5-DOF ellipse refinement to all holes or selected hole IDs."""
        img = self._active_image()
        if img is None or self.result is None:
            return
        res_snapshot = self.result
        img_copy = img.copy()

        if hole_ids is not None:
            before_map = {
                core.hole_id_to_slot(hid, res_snapshot.template): res_snapshot.local_corrections.get(
                    core.hole_id_to_slot(hid, res_snapshot.template)
                )
                for hid in hole_ids
            }
            refined = core.refine_holes_locally(
                img_copy, res_snapshot, hole_ids=hole_ids, target_hints=target_hints,
            )
            self.result = refined
            self._mark_dirty()
            self._refresh_views()
            if len(hole_ids) == 1:
                hid = int(hole_ids[0])
                slot = core.hole_id_to_slot(hid, refined.template)
                after = refined.local_corrections.get(slot)
                if after is not None and after is not before_map[slot]:
                    a_txt = f"{after.semi_major:.1f}" if after.semi_major is not None else "n/a"
                    b_txt = f"{after.semi_minor:.1f}" if after.semi_minor is not None else "n/a"
                    self.statusBar().showMessage(
                        f"Refitted Hole {hid} ellipse (a={a_txt}, b={b_txt} px, shift {after.dx:+.1f}, {after.dy:+.1f} px)."
                    )
                else:
                    self.statusBar().showMessage(
                        f"Could not find a clear hole rim near Hole {hid} (possible occlusion or low contrast)."
                    )
            else:
                updated = sum(
                    1
                    for slot, prev in before_map.items()
                    if refined.local_corrections.get(slot) != prev
                )
                self.statusBar().showMessage(
                    f"Fitted local ellipses on {updated}/{len(hole_ids)} selected hole(s)."
                )
            return

        def task(progress_cb, cancel_cb):
            progress_cb(30, "Fitting local 5-DOF ellipses to individual holes…")
            if cancel_cb():
                raise InterruptedError()
            out = core.refine_holes_locally(img_copy, res_snapshot, hole_ids=None)
            progress_cb(100, "Local ellipse refinement complete.")
            return out

        def done(out: core.MazeRegistrationResult) -> None:
            self.result = out
            self._mark_dirty()
            self._refresh_views()
            inferred = sum(c.source == "inferred_local" for c in out.local_corrections.values())
            self.statusBar().showMessage(
                f"Local ellipses on {len(out.local_corrections)}/{out.template.num_holes} holes "
                f"({inferred} inferred)."
            )

        self._run_cancellable_task("Local Ellipse Refinement", task, done, allow_modal_progress=show_progress)

    # ------------------------------------------------------------------
    # Manual Geometry & Template Editing
    # ------------------------------------------------------------------

    def reset_to_auto_fit(self) -> None:
        if self.auto_result is None:
            return
        self.result = self.auto_result
        self._sync_controls_from_result(self.auto_result)
        self._mark_dirty()
        self._refresh_views()
        self.statusBar().showMessage("Restored automatic registration result.")

    def reset_to_unfitted_template(
        self,
        *,
        refresh_metrics: bool = True,
        mark_dirty: bool = True,
    ) -> None:
        img = self._active_image()
        if img is None:
            return
        h_img, w_img = img.shape[:2]
        cfg = self._current_template_config()
        opts = self._current_options()
        r_px = 0.5 * min(w_img, h_img)
        log_r = math.log(max(20.0, r_px))
        h_init = core.params_to_homography(
            np.array([0.5 * w_img, 0.5 * h_img, log_r, log_r, 0.0, 0.0, 0.0, 0.0])
        )
        res = core.build_registration_from_homography(
            h_init,
            cfg,
            image=img if refresh_metrics else None,
            image_size=(w_img, h_img),
            options=opts,
            registration_source={**self._source_metadata(), "method": "unfitted_template"},
        )
        self.result = res
        self._sync_controls_from_result(res)
        if mark_dirty:
            self._mark_dirty()
        self._refresh_views()
        self.statusBar().showMessage("Reset to centered unfitted circular template.")

    def clear_local_corrections(self) -> None:
        if self.result is None:
            return
        img = self._active_image()
        self.result = core.build_registration_from_homography(
            self.result.homography_norm_to_image,
            self.result.template,
            image=img,
            image_size=self.result.image_size,
            local_corrections={},
            initial_ellipse=self.result.initial_ellipse,
            candidates=self.result.candidates,
            options=self._current_options(),
            registration_source=self.result.registration_source,
        )
        self._mark_dirty()
        self._refresh_views()
        self.statusBar().showMessage("Cleared all local hole ellipses.")

    def adjust_geometry(
        self,
        *,
        delta_angle_deg: float = 0.0,
        scale_factor: float = 1.0,
        translation_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if self.result is None:
            return
        try:
            h_new = core.rotate_scale_homography(
                self.result.homography_norm_to_image,
                delta_angle_deg=delta_angle_deg,
                scale_factor=scale_factor,
                translation_xy=translation_xy,
            )
        except ValueError as exc:
            self.statusBar().showMessage(f"Transform rejected: {exc}")
            return

        self.result = core.build_registration_from_homography(
            h_new,
            self.result.template,
            image=self._active_image(),
            image_size=self.result.image_size,
            local_corrections=self.result.local_corrections,
            initial_ellipse=self.result.initial_ellipse,
            candidates=self.result.candidates,
            options=self._current_options(),
            registration_source={**self.result.registration_source, "manually_adjusted": True},
        )
        self._mark_dirty()
        self._refresh_views()

    def _on_template_controls_changed(self) -> None:
        if self._updating_controls or self.result is None:
            return
        old_n = self.result.template.num_holes
        new_cfg = self._current_template_config()
        self._updating_controls = True
        self.spin_ref_slot.setMaximum(max(0, new_cfg.num_holes - 1))
        self.spin_ref_slot.setValue(new_cfg.reference_slot)
        self._updating_controls = False

        local_corrs = self.result.local_corrections if new_cfg.num_holes == old_n else {}
        self.result = core.build_registration_from_homography(
            self.result.homography_norm_to_image,
            new_cfg,
            image=self._active_image(),
            image_size=self.result.image_size,
            local_corrections=local_corrs,
            initial_ellipse=self.result.initial_ellipse,
            candidates=self.result.candidates if new_cfg.num_holes == old_n else None,
            options=self._current_options(),
            registration_source=self.result.registration_source,
        )
        self._mark_dirty()
        self._refresh_views()

    def _on_numbering_controls_changed(self) -> None:
        if self._updating_controls or self.result is None:
            return
        self.result = core.update_result_numbering(
            self.result,
            reference_slot=int(self.spin_ref_slot.value()),
            numbering_direction=str(self.combo_direction.currentData() or "clockwise"),
            image=self._active_image(),
        )
        self._mark_dirty()
        self._refresh_views()

    def _on_pick_ref_toggled(self, checked: bool) -> None:
        if checked:
            self.btn_pick_local_hole.setChecked(False)
            self.camera_view.set_hole_pick_mode("reference")
            self.statusBar().showMessage("Click a hole in the camera view to designate it as Hole 0 (Esc to cancel).")
        elif not self.btn_pick_local_hole.isChecked():
            self.camera_view.set_hole_pick_mode(None)
            self._sync_camera_handles()

    def _on_pick_local_toggled(self, checked: bool) -> None:
        if checked:
            self.btn_pick_ref_hole.setChecked(False)
            self.camera_view.set_hole_pick_mode("local_refine")
            self.statusBar().showMessage("Click directly on any hole in the camera view to refit its ellipse (Esc to finish).")
        elif not self.btn_pick_ref_hole.isChecked():
            self.camera_view.set_hole_pick_mode(None)
            self._sync_camera_handles()

    def _on_canvas_hole_clicked(self, hole_id: int, click_x: float, click_y: float) -> None:
        if self.result is None:
            return
        if self.btn_pick_ref_hole.isChecked():
            new_ref = core.hole_id_to_slot(hole_id, self.result.template)
            self._updating_controls = True
            self.spin_ref_slot.setValue(new_ref)
            self._updating_controls = False
            self.result = core.update_result_numbering(
                self.result,
                reference_slot=new_ref,
                numbering_direction=self.result.template.numbering_direction,
                image=self._active_image(),
            )
            self.btn_pick_ref_hole.setChecked(False)
            self._mark_dirty()
            self._refresh_views()
            self.statusBar().showMessage(f"Set Hole 0 to slot {new_ref} (was Hole {hole_id}).")
        elif self.btn_pick_local_hole.isChecked():
            self.run_local_refinement(
                hole_ids=[hole_id],
                target_hints={hole_id: (float(click_x), float(click_y))},
            )

    def _apply_handles_from_canvas(self) -> None:
        if self.result is None or len(self.camera_view.handles) != 4:
            return
        pts = np.array([[h.pos().x(), h.pos().y()] for h in self.camera_view.handles], dtype=np.float64)
        try:
            h_new = core.homography_from_cardinal_handles(pts, self.result.template)
        except ValueError as exc:
            # Defer handle reset out of Qt itemChange stack to avoid destroying the active Handle mid-drag
            QTimer.singleShot(0, self._sync_camera_handles)
            self.statusBar().showMessage(f"Invalid perspective handle layout: {exc}")
            return

        # Fast interactive overlay update without expensive edge/candidate recomputation while dragging
        self.result = core.build_registration_from_homography(
            h_new,
            self.result.template,
            image=None,
            image_size=self.result.image_size,
            local_corrections=self.result.local_corrections,
            initial_ellipse=self.result.initial_ellipse,
            candidates=self.result.candidates,
            options=self._current_options(),
            registration_source={**self.result.registration_source, "manually_adjusted": True},
        )
        self._mark_dirty()
        self._refresh_overlays_only()
        self.quality_timer.start()

    def _on_handle_moved(self, _index: int, _x: float, _y: float) -> None:
        self._apply_handles_from_canvas()

    def _on_handle_translated(self, dx: float, dy: float) -> None:
        if self.result is None or len(self.camera_view.handles) != 4:
            return
        for handle in self.camera_view.handles:
            handle.moving = False
            handle.setPos(handle.pos().x() + dx, handle.pos().y() + dy)
            handle.moving = True
        self.camera_view.update_outline()
        self._apply_handles_from_canvas()

    def _flush_pending_quality(self) -> None:
        # Finish a handle drag before leaving this video or reviewing its score.
        if self.quality_timer.isActive():
            self.quality_timer.stop()
            self._recompute_live_quality()

    def _score_before_saving(self) -> None:
        """Bring the score up to date, and score a maze never compared with the video."""
        self._flush_pending_quality()
        if self.result is not None and not core.is_scored(self.result.quality) and self._active_image() is not None:
            self._recompute_live_quality()

    def _recompute_live_quality(self) -> None:
        if self.result is None:
            return
        img = self._active_image()
        self.result = core.build_registration_from_homography(
            self.result.homography_norm_to_image,
            self.result.template,
            image=img,
            image_size=self.result.image_size,
            local_corrections=self.result.local_corrections,
            initial_ellipse=self.result.initial_ellipse,
            candidates=self.result.candidates,
            options=self._current_options(),
            registration_source=self.result.registration_source,
        )
        self._refresh_overlays_only()
        self._update_quality_panel()
        self._save_current_batch_state()

    # ------------------------------------------------------------------
    # Rendering & View Synchronization
    # ------------------------------------------------------------------

    def _on_view_mode_changed(self) -> None:
        mode = str(self.combo_view_mode.currentData() or "split")
        self.cam_container.setVisible(mode in ("split", "camera", "diagnostic"))
        self.over_container.setVisible(mode in ("split", "overhead"))
        self._refresh_views()
        self.fit_views()

    def _on_opacity_changed(self, value: int) -> None:
        self.lbl_opacity.setText(f"{value}%")
        alpha = value / 100.0
        self.camera_view.set_overlay_opacity(alpha)
        self.overhead_view.set_overlay_opacity(alpha)
        if str(self.combo_view_mode.currentData()) == "diagnostic":
            self._refresh_views()

    def _sync_camera_handles(self) -> None:
        if self.result is None:
            self.camera_view.set_points([], editable=False, source=False)
            return
        pts = core.cardinal_handles_from_homography(
            self.result.homography_norm_to_image, self.result.template
        )
        editable = self.chk_show_handles.isChecked()
        show_now = editable and not self.camera_view.pick_mode
        self.camera_view.set_points(pts, editable=editable, source=editable)
        for h in self.camera_view.handles:
            h.setVisible(show_now)
        if self.camera_view.outline is not None:
            self.camera_view.outline.setVisible(show_now and len(self.camera_view.handles) == 4)
        if self.camera_view.move_handle is not None:
            self.camera_view.move_handle.setVisible(show_now)

    def _refresh_overlays_only(self) -> None:
        if self.result is None:
            self.camera_view.clear_guides()
            self.overhead_view.clear_guides()
            return
        mode = str(self.combo_view_mode.currentData() or "split")
        toggles = self._overlay_toggles()
        alpha = self.slider_opacity.value() / 100.0
        weak_ids = set(self.result.quality.weak_hole_ids) if self.result.quality else set()
        img = self._active_image()
        proj = core.compute_projected_geometry(
            self.result.template,
            self.result.homography_norm_to_image,
            self.result.local_corrections,
        )

        if mode == "diagnostic" and img is not None:
            diag_img = core.render_annotated_image(
                img, self.result, view_mode="diagnostic", toggles=toggles, opacity=alpha,
            )
            self.camera_view.set_image(diag_img)
            self.camera_view.clear_guides()
            # Keep hole centers populated so Click Hole to Refit / Set Hole 0 work in Diagnostic view too
            for item in proj["holes"]:
                cx, cy = float(item["center"][0]), float(item["center"][1])
                if math.isfinite(cx) and math.isfinite(cy):
                    self.camera_view._hole_centers.append(
                        (int(item["hole_id"]), cx, cy, max(3.0, float(item.get("mean_radius", 8.0))))
                    )
            if self.camera_view.outline is not None:
                self.camera_view.outline.setVisible(
                    self.chk_show_handles.isChecked() and not self.camera_view.pick_mode
                )
        else:
            self.camera_view.draw_projected_overlay(
                proj,
                toggles=toggles,
                weak_hole_ids=weak_ids,
                opacity=alpha,
                homography=self.result.homography_norm_to_image,
                show_control_quad=self.chk_show_handles.isChecked(),
            )

        if not self.over_container.isHidden() and img is not None:
            over_size = (800, 800)
            t_over = core.overhead_canvas_transform(over_size)
            over_img = core.warp_to_overhead(
                img, self.result.homography_norm_to_image, output_size=over_size, flags=cv2.INTER_LINEAR,
            )
            self.overhead_view.set_image(over_img, size=over_size)
            over_proj = core.compute_overhead_projected_geometry(self.result, output_size=over_size)
            self.overhead_view.draw_projected_overlay(
                over_proj,
                toggles=toggles,
                weak_hole_ids=set(),
                opacity=alpha,
                homography=t_over,
                show_control_quad=False,
                disable_local_badges=False,
            )

    def _refresh_views(self) -> None:
        img = self._active_image()
        mode = str(self.combo_view_mode.currentData() or "split")
        if img is not None and mode != "diagnostic":
            self.camera_view.set_image(img)
        if mode == "diagnostic":
            self.lbl_camera_header.setText("Diagnostic View (Edges + Stage A Ellipse + Stage B Candidates + Model)")
        elif self.combo_source.currentData() == "background":
            self.lbl_camera_header.setText("Estimated Background Image / Projected Maze Overlay")
        else:
            self.lbl_camera_header.setText(f"Camera Frame #{self.current_frame_index} / Projected Maze Overlay")

        self._sync_camera_handles()
        self._refresh_overlays_only()
        self._update_quality_panel()
        self._update_batch_ui()
        self._update_button_states()

    def _update_quality_panel(self) -> None:
        if self.result is None or not core.is_scored(self.result.quality):
            self.lbl_status_badge.setText("Unfitted")
            self.lbl_status_badge.setStyleSheet(
                "padding: 4px 10px; border-radius: 10px; background-color: #3a404a; color: #e6ebf2; font-weight: bold;"
            )
            self.lbl_qc_summary.setText("No registration model evaluated yet.")
            return

        q = self.result.quality
        badge_map = {
            "good": ("Good Fit", "#1b7a4b", "#ffffff"),
            "acceptable_needs_review": ("Needs Review", "#b37400", "#ffffff"),
            "below_threshold_needs_review": (_review_label(self.result), "#b37400", "#ffffff"),
            "poor": ("Poor Fit", "#a62b2b", "#ffffff"),
        }
        badge_text, bg_col, fg_col = badge_map.get(q.status, (q.status, "#3a404a", "#ffffff"))
        tags = []
        if self.result.registration_source.get("manually_adjusted"):
            tags.append("Manual")
        if core.is_user_approved(self.result):
            tags.append("Approved")
            bg_col, fg_col = "#1967a6", "#ffffff"  # Blue: a person reviewed and approved this fit.
        if tags:
            badge_text = f"{badge_text} ({', '.join(tags)})"
        self.lbl_status_badge.setText(badge_text)
        self.lbl_status_badge.setStyleSheet(
            f"padding: 4px 10px; border-radius: 10px; background-color: {bg_col}; color: {fg_col}; font-weight: bold;"
        )

        def fmt_opt(val: float | None, suffix: str = "", prec: int = 2) -> str:
            return "n/a" if val is None else f"{val:.{prec}f}{suffix}"

        weak_preview = ", ".join(map(str, q.weak_hole_ids[:10]))
        if len(q.weak_hole_ids) > 10:
            weak_preview += f", … (+{len(q.weak_hole_ids) - 10})"
        if not weak_preview:
            weak_preview = "None"

        notes_html = "".join(f"<li>{n}</li>" for n in q.notes[:4]) if q.notes else "<li>No warnings.</li>"
        verdict = "Accepted" if q.accepted else (
            _review_label(self.result) if q.status == "below_threshold_needs_review" else "Rejected"
        )
        html = (
            f"<b>Measured Metrics</b><br>"
            f"• Valid: <b>{'Yes' if q.geometric_valid else 'NO'}</b> | "
            f"Tilt: <b>{q.estimated_tilt_degrees:.1f}°</b> (b/a {q.foreshortening_ratio:.2f})<br>"
            f"• Rim error: med <b>{fmt_opt(q.boundary_median_error_px, ' px')}</b>, "
            f"RMSE <b>{fmt_opt(q.boundary_rmse_px, ' px')}</b> ({100.0 * q.boundary_edge_coverage:.0f}% cov)<br>"
            f"• Holes supported: <b>{q.supported_hole_count}/{self.result.template.num_holes}</b> "
            f"({100.0 * q.supported_hole_fraction:.0f}%)<br>"
            f"• Candidates: <b>{q.matched_candidate_count}</b> matched, "
            f"<b>{q.unmatched_candidate_count}</b> unmatched<br>"
            f"• Hole offset: <b>{fmt_opt(q.hole_center_median_error_px, ' px')}</b> "
            f"(<b>{fmt_opt(q.hole_center_normalized_error, '×r')}</b>)<br>"
            f"• Weak ({len(q.weak_hole_ids)}): {weak_preview}<br>"
            f"<b>Heuristic Score (Triage)</b>: <b>{q.heuristic_score:.1f}/100</b> "
            f"(min {self.result.options.min_goodness_of_fit:.1f}, {verdict})"
            f"<ul style='margin-top:4px; margin-bottom:0px; padding-left:16px;'>{notes_html}</ul>"
        )
        self.lbl_qc_summary.setText(html)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._fit_on_show:
            self._fit_on_show = False
            # Let the split panes and the launcher's screen-size adjustment settle.
            QTimer.singleShot(0, self.fit_views)

    def fit_views(self) -> None:
        if not self.isVisible():
            # Videos can load in __init__, before the viewports have real sizes.
            self._fit_on_show = True
            return
        self.camera_view.fit_canvas()
        if not self.over_container.isHidden():
            self.overhead_view.fit_canvas()

    def show_help(self) -> None:
        HelpDialog(self).exec()

    # ------------------------------------------------------------------
    # Saving, Loading, Video Warping & DLC Export
    # ------------------------------------------------------------------

    def _default_output_stem(self) -> str:
        if self.video_path is not None:
            return str(self.video_path.with_suffix(""))
        return str(Path.cwd() / "maze_registration")

    def _confirm_safe_destination(self, dest: Path, *, allow_overwrite: bool = False) -> bool:
        if self.video_path is not None and same_file(dest, self.video_path):
            QMessageBox.critical(
                self, "Unsafe Output Path", "Refusing to overwrite the source video file."
            )
            return False
        if dest.exists() and not allow_overwrite:
            reply = QMessageBox.question(
                self,
                "Confirm Overwrite",
                f"Output file already exists:\n{dest}\n\nOverwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            return reply == QMessageBox.StandardButton.Yes
        return True

    def _approval_decision(
        self, result: core.MazeRegistrationResult | None = None, video: Path | None = None,
    ) -> bool | None:
        """Ask whether a fit that failed the automatic checks may be used for scoring.

        Returns True to approve, False to save without approval, None to cancel.
        Fits that pass the automatic checks are approved by saving them.
        """
        result = self.result if result is None else result
        q = result.quality if result is not None else None
        scored = core.is_scored(q)
        if scored and q.accepted:
            return True
        if not scored:
            reason = "This maze was not compared with the video, so it has no fit score."
        elif q.heuristic_score < result.options.min_goodness_of_fit:
            reason = (
                f"Low fit score: {q.heuristic_score:.1f} out of 100. "
                f"The threshold is {result.options.min_goodness_of_fit:g}."
            )
        else:
            reason = f"Fit score {q.heuristic_score:.1f} out of 100, but a check failed: {_review_label(result)}."
        source = result.registration_source if result is not None else {}
        if source.get("method") == "unfitted_template" and not source.get("manually_adjusted"):
            reason += "\n\nThis is still the starting circle. The maze has not been fitted."
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Approve Maze Fit?")
        if video is not None:
            box.setInformativeText(str(video))
        box.setText(
            f"{reason}\n\n"
            "The score is not error-free. If the outline and every hole match the video, approve "
            "the fit and the analysis will use it as it is. If you save without approval, the "
            "analysis refuses it."
        )
        approve = box.addButton("Approve for Analysis", QMessageBox.ButtonRole.AcceptRole)
        unapproved = box.addButton("Save Without Approval", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is approve:
            return True
        if clicked is unapproved:
            return False
        return None

    def save_to_detections(self, *, background: bool = False) -> Path | None:
        """Save the active video. GUI actions queue the write, direct callers can wait for the path."""
        if self.video_path is None or self.result is None or self._save_worker is not None:
            return None
        if background:
            self._start_detection_save(all_unsaved=False)
            return None
        return self.save_registration(self._canonical_json(self.video_path), overwrite=True)

    def save_all_detections(self) -> None:
        """Queue just the unsaved registrations in this session, without changing videos."""
        self._start_detection_save(all_unsaved=True)

    def _start_detection_save(self, *, all_unsaved: bool) -> None:
        if self._save_worker is not None or self._active_worker is not None:
            return
        self._score_before_saving()
        self._save_current_batch_state()
        jobs = []
        skipped = 0
        indices = [self.batch_index]
        if all_unsaved:
            indices = [i for i, state in sorted(self._batch_states.items()) if state["dirty"]]
        for index in indices:
            state = self._batch_states[index]
            video = self.video_batch[index]
            result = deepcopy(state["result"])
            approved = self._approval_decision(result, video)
            if approved is None:
                skipped += 1
                continue
            result.registration_source = core.with_user_review(
                result.registration_source, approved=approved, quality=result.quality,
            )
            # For other videos the worker can reconstruct the original frame
            # or background using that video's recorded registration source.
            image = None
            if self.project_path is not None and index == self.batch_index:
                image = self._fitted_image_for(result)
            jobs.append(_DetectionSave(
                index, state["revision"], video, self._canonical_json(video), result,
                state["fps"], state["frame_count"], None if image is None else image.copy(),
            ))
        if not jobs:
            self.statusBar().showMessage("Save cancelled." if skipped else "No unsaved detections.")
            return

        writer = _DetectionWriter(jobs, self.project_path, self)
        self._save_worker = writer
        self._update_button_states()
        self.lbl_session_saves.setText("Saving…")
        writer.progress.connect(self.lbl_session_saves.setText)
        writer.saved.connect(self._detection_saved)

        def finished() -> None:
            self._save_worker = None
            writer.deleteLater()
            self._update_button_states()
            if len(jobs) == 1 and writer.saved_count == 1:
                message = f"Saved {jobs[0].destination.name}."
            else:
                message = f"Saved {writer.saved_count} of {len(jobs)} detections."
            if skipped:
                message += f" Skipped {skipped}."
            self.statusBar().showMessage(message)
            if writer.errors:
                QMessageBox.warning(self, "Detection save warnings", message + "\n\n" + "\n".join(writer.errors))
            after_save, self._after_save = self._after_save, None
            if after_save is not None and not self._unsaved_videos():
                after_save()

        writer.finished.connect(finished)
        writer.start()

    def _unsaved_videos(self) -> list[str]:
        """Names of the videos, or the loaded maze file, with edits that are not saved."""
        self._flush_pending_quality()
        self._save_current_batch_state()
        if self.video_batch:
            return [self.video_batch[i].name for i, state in sorted(self._batch_states.items()) if state["dirty"]]
        return ["the loaded maze file"] if self._dirty and self.result is not None else []

    def _settle_unsaved_edits(self, action: str, then: Callable[[], Any]) -> bool:
        """Offer to save or discard unsaved edits before *action*; True to go ahead now.

        Saving runs in the background, so choosing it returns False and calls
        *then* once every edit is saved. If a save fails or is skipped, the
        window stays as it is.
        """
        unsaved = self._unsaved_videos()
        if not unsaved:
            return True
        names = "\n".join(unsaved[:10]) + (f"\n…and {len(unsaved) - 10} more" if len(unsaved) > 10 else "")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved Edits")
        box.setText(f"Save your maze edits before {action}?")
        box.setInformativeText(f"Edits are not saved for:\n{names}")
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is discard:
            return True
        if box.clickedButton() is save:
            if not self.video_batch:
                self.choose_and_save_registration()
                return not self._dirty
            self._after_save = then
            self._start_detection_save(all_unsaved=True)
            if self._save_worker is None:  # Every video was skipped.
                self._after_save = None
        return False

    def _detection_saved(self, job: _DetectionSave) -> None:
        """Apply review metadata only to the version that was actually written."""
        path = str(job.destination.resolve())
        if path not in self.saved_detection_paths:
            self.saved_detection_paths.append(path)
        state = self._batch_states[job.index]
        if state["revision"] != job.revision:
            return
        state["result"].registration_source = job.result.registration_source
        state["dirty"] = False
        if self.batch_index == job.index:
            self._dirty = False
            self._update_batch_ui()
            self._update_quality_panel()

    def save_registration(self, path: str | Path, *, overwrite: bool = False) -> Path | None:
        """Save fitted registration geometry to JSON with overwrite safety checks."""
        if self.result is None:
            raise RuntimeError("No registration result available to save.")
        if self._save_worker is not None:
            return None
        self._score_before_saving()
        dest = Path(path)
        if not self._confirm_safe_destination(dest, allow_overwrite=overwrite):
            return None
        approved = self._approval_decision()
        if approved is None:
            return None
        result = deepcopy(self.result)
        result.registration_source = core.with_user_review(
            result.registration_source, approved=approved, quality=result.quality
        )
        written = core.save_registration_json(
            dest,
            result,
            video_path=self.video_path,
            fps=self.video_fps if self.video_path else None,
            frame_count=self.total_frames if self.video_path else None,
        )
        self.result.registration_source = result.registration_source
        canonical = self.video_path is not None and same_file(written, self._canonical_json(self.video_path))
        if canonical:
            resolved = str(written.resolve())
            if resolved not in self.saved_detection_paths:
                self.saved_detection_paths.append(resolved)
            self._dirty = False
            self._save_current_batch_state()
            self._update_batch_ui()
            self._update_button_states()
        elif self.video_path is None:
            self._dirty = False
        self._update_quality_panel()
        state = "approved" if approved else "not approved for analysis"
        self.statusBar().showMessage(f"Saved registration JSON ({state}): {written.name}")
        if canonical:
            self._save_qc_image()
        return written

    def load_registration(
        self,
        path: str | Path,
        *,
        warn_mismatch: bool = True,
    ) -> core.MazeRegistrationResult:
        """Load a saved registration JSON file and apply it to the workspace."""
        if self.video_path is not None:
            core.require_upright_registration(path, self.video_path)
        loaded = core.load_registration_json(path)
        if warn_mismatch and self.video_size != (0, 0) and loaded.image_size != self.video_size:
            QMessageBox.warning(
                self,
                "Resolution Mismatch",
                f"Saved JSON image size {loaded.image_size} differs from loaded video {self.video_size}.",
            )
        img = self._active_image()
        if img is not None:
            loaded = core.build_registration_from_homography(
                loaded.homography_norm_to_image,
                loaded.template,
                image=img,
                image_size=(img.shape[1], img.shape[0]),
                local_corrections=loaded.local_corrections,
                initial_ellipse=loaded.initial_ellipse,
                candidates=loaded.candidates if len(loaded.candidates) else None,
                options=loaded.options,
                registration_source=loaded.registration_source,
            )
        self.auto_result = loaded
        self.result = loaded
        self._dirty = self.video_path is not None and not same_file(path, self._canonical_json(self.video_path))
        self._save_current_batch_state(changed=True)
        self._sync_controls_from_result(loaded)
        self._refresh_views()
        self.statusBar().showMessage(f"Loaded registration JSON: {Path(path).name}")
        return loaded

    def choose_and_save_registration(self) -> None:
        if self.result is None:
            return
        suggested = (
            str(self._canonical_json(self.video_path))
            if self.video_path is not None
            else f"{self._default_output_stem()}_maze.json"
        )
        path, _ = QFileDialog.getSaveFileName(self, "Save Maze Registration JSON", suggested, JSON_FILTER)
        if path:
            self.save_registration(path, overwrite=True)

    def choose_and_load_registration(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Maze Registration JSON", "", JSON_FILTER)
        if path:
            try:
                self.load_registration(path)
            except Exception as exc:
                QMessageBox.critical(self, "Load Failed", f"Could not load JSON:\n{exc}")

    def save_annotated_preview(
        self,
        path: str | Path,
        *,
        view_mode: str = "camera",
        overwrite: bool = False,
    ) -> Path | None:
        """Export an annotated preview PNG (camera, diagnostic, or overhead)."""
        img = self._active_image()
        if img is None or self.result is None:
            raise RuntimeError("Need both an active frame and a registration result.")
        dest = Path(path)
        if not self._confirm_safe_destination(dest, allow_overwrite=overwrite):
            return None
        written = core.save_annotated_image(
            dest,
            img,
            result=self.result,
            view_mode=view_mode,
            toggles=self._overlay_toggles(),
            opacity=self.slider_opacity.value() / 100.0,
        )
        self.statusBar().showMessage(f"Saved preview image: {written.name}")
        return written

    def choose_and_save_annotated(self) -> None:
        if self.result is None or self._active_image() is None:
            return
        mode = "diagnostic" if self.combo_view_mode.currentData() == "diagnostic" else "camera"
        suggested = f"{self._default_output_stem()}_registered_{mode}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save Annotated Preview PNG", suggested, PNG_FILTER)
        if path:
            self.save_annotated_preview(path, view_mode=mode, overwrite=True)

    def choose_and_save_overhead_png(self) -> None:
        if self.result is None or self._active_image() is None:
            return
        suggested = f"{self._default_output_stem()}_registered_overhead.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save Overhead Preview PNG", suggested, PNG_FILTER)
        if path:
            self.save_annotated_preview(path, view_mode="overhead", overwrite=True)

    def choose_and_export_video(self) -> None:
        if self.video_path is None or self.result is None:
            return
        suggested = str(self.video_path.with_name(f"{self.video_path.stem}_overhead.mp4"))
        dest_str, _ = QFileDialog.getSaveFileName(self, "Export Overhead Video", suggested, VIDEO_FILTER)
        if not dest_str:
            return
        dest = Path(dest_str)
        if same_file(dest, self.video_path):
            QMessageBox.critical(self, "Unsafe Output", "Refusing to overwrite the source video file.")
            return

        out_size = (800, 800)
        expected_src_size = self.video_size
        h_over = core.compute_overhead_homography(self.result.homography_norm_to_image, output_size=out_size)
        interp = int(self.combo_interp.currentData())
        source_video = self.video_path

        def task(progress_cb, cancel_cb):
            return bp.export_video(
                source_video,
                dest,
                h_over,
                out_size,
                expected_src_size,
                interpolation=interp,
                progress=progress_cb,
                cancelled=cancel_cb,
            )

        def done(summary_msg: str) -> None:
            QMessageBox.information(self, "Video Exported", summary_msg)
            self.statusBar().showMessage(f"Exported overhead video: {dest.name}")

        self._run_cancellable_task("Exporting Overhead Video", task, done, allow_modal_progress=True)

    def choose_and_transform_dlc(self) -> None:
        if self.result is None:
            return
        src_str, _ = QFileDialog.getOpenFileName(self, "Select DeepLabCut File", "", DLC_FILTER)
        if not src_str:
            return
        src = Path(src_str)
        suggested = (
            bp.default_dlc_output_path(self.video_path, src)
            if self.video_path is not None
            else src.with_name(f"{src.stem}_overhead.csv")
        )
        dest_str, _ = QFileDialog.getSaveFileName(self, "Save Transformed DLC CSV", str(suggested), CSV_FILTER)
        if not dest_str:
            return
        dest = Path(dest_str)
        if same_file(dest, src) or (self.video_path is not None and same_file(dest, self.video_path)):
            QMessageBox.critical(self, "Unsafe Output", "Refusing to overwrite the input pose file or source video.")
            return

        h_over = core.compute_overhead_homography(self.result.homography_norm_to_image, output_size=(800, 800))

        def task(progress_cb, cancel_cb):
            return bp.transform_dlc_csv(src, dest, h_over, progress=progress_cb, cancelled=cancel_cb)

        def done(summary_msg: str) -> None:
            QMessageBox.information(
                self,
                "DLC CSV Transformed",
                f"{summary_msg}\n\n"
                "Note: planar homography rectifies the maze floor; animal body keypoints above the surface "
                "may retain slight elevation parallax.",
            )
            self.statusBar().showMessage(f"Transformed DLC CSV: {dest.name}")

        self._run_cancellable_task("Transforming DLC CSV", task, done, allow_modal_progress=True)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._save_worker is not None:
            event.ignore()
            self.statusBar().showMessage("Detections are still saving. Close the window when saving finishes.")
            return
        self.play_timer.stop()
        self.btn_play.setText("Play")
        if self._active_worker is not None and self._active_worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Task In Progress",
                "A background operation is still running. Cancel it and close?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._active_worker.cancel()
            self._active_worker.wait(4000)
            QApplication.processEvents()  # Let the cancelled task clean up.
        if not self._settle_unsaved_edits("closing", self.close):
            event.ignore()
            return
        self.seek_timer.stop()
        self.quality_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.closed.emit()
        event.accept()


def _review_label(result: core.MazeRegistrationResult) -> str:
    """Which automatic check a fit failed, in two words.

    A fit can pass the score threshold and still need review when its holes sit
    beside the detected ones or too few of them match a detected hole.
    """
    q = result.quality
    if q.status == "poor":
        return "Poor Fit"
    if q.heuristic_score < result.options.min_goodness_of_fit:
        return "Below Threshold"
    offset = q.hole_center_normalized_error
    if offset is not None and offset > result.options.hole_offset_tolerance:
        return "Holes Offset"
    return "Holes Unmatched"


def launch_batch_registration(
    target: str | Path | Sequence[str | Path] | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> list[str]:
    """Open the batch registration GUI and return canonical ``_maze.json`` paths saved before closing."""
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)

    if target is None:
        window = MazeRegistrationWindow(config=config)
    elif isinstance(target, (str, Path)):
        p = Path(target)
        if p.is_dir():
            window = MazeRegistrationWindow(project_path=p, config=config)
        else:
            window = MazeRegistrationWindow(video_path=p, config=config)
    else:
        window = MazeRegistrationWindow(video_paths=list(target), config=config)

    window.show()
    screen = QGuiApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        window.resize(min(window.width(), avail.width() - 40), min(window.height(), avail.height() - 40))

    if owns_app:
        app.exec()
    else:
        loop = QEventLoop()
        window.closed.connect(loop.quit)
        loop.exec()
    return list(window.saved_detection_paths)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the BarnesInsight Automatic Geometric Maze Registration GUI."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Optional project directory or one or more Barnes maze video files.",
    )
    parser.add_argument(
        "--registration",
        dest="registration",
        default=None,
        help="Optional saved maze-registration JSON file to load at startup.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for launching the standalone maze registration GUI."""
    args = parse_args(argv)
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])

    targets = [Path(t) for t in args.targets]
    if not targets:
        window = MazeRegistrationWindow(registration_path=args.registration)
    elif len(targets) == 1 and targets[0].is_dir():
        window = MazeRegistrationWindow(project_path=targets[0], registration_path=args.registration)
    elif len(targets) == 1:
        window = MazeRegistrationWindow(video_path=targets[0], registration_path=args.registration)
    else:
        window = MazeRegistrationWindow(video_paths=targets, registration_path=args.registration)

    window.show()
    screen = QGuiApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        window.resize(min(window.width(), avail.width() - 40), min(window.height(), avail.height() - 40))

    return app.exec() if owns_app else 0


if __name__ == "__main__":
    raise SystemExit(main())
