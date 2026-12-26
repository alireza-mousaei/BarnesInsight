#!/usr/bin/env python3
"""Interactive, planar perspective correction for Barnes maze recordings.

Install:
    python -m pip install PyQt6 opencv-python numpy pandas pyyaml av
Run:
    python barnes_perspective.py [video.mp4] [--calibration correction.json]

PyQt6, OpenCV and NumPy are required. pandas and PyYAML are needed for DLC CSV export;
PyAV (av) is needed only for video export. The editor also works with headless OpenCV;
install only one OpenCV distribution in a given environment.

Two editing modes:
  * Hole landmarks: map four identified holes to a regular, circular hole layout.
  * Free perspective: drag corresponding source and destination control points.

Saved JSON contains H (original pixels -> corrected pixels), its inverse, both
sets of landmarks and the output dimensions. All coordinates use pixel centers,
with x to the right and y down. Corrections apply to the maze plane; elevated
bodyparts retain height-related parallax. A fixed camera is assumed.

Video export retains decoded frame order and relative presentation timestamps,
including variable frame intervals. It exports the first video stream, no audio.
DLC export supports standard three- and four-row CSV headers, including multiple
scorers/animals. It preserves rows, index and likelihoods, transforming x/y only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import uuid

try:
    import cv2
    import numpy as np
    from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QTransform
    from PyQt6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
        QFormLayout, QGraphicsEllipseItem, QGraphicsItem, QGraphicsItemGroup,
        QGraphicsLineItem, QGraphicsScene,
        QGraphicsSimpleTextItem, QGraphicsView, QGroupBox, QHBoxLayout, QLabel,
        QMainWindow, QMessageBox, QProgressDialog, QPushButton, QScrollArea,
        QSlider, QSpinBox, QSplitter, QTableWidget, QVBoxLayout, QWidget,
    )
    from video_encoding import configure_h264_stream
    from video_orientation import clockwise_rotation, open_upright_capture, upright, upright_size
except ImportError as exc:
    raise SystemExit(
        f"Missing dependency: {exc}\n"
        "Install: python -m pip install PyQt6 opencv-python numpy pandas pyyaml av"
    ) from exc


SCHEMA = "barnes-maze-perspective"
COLORS = ["#ffce54", "#45d8e8", "#ff7ca8", "#a9ed78"]
INTERPOLATION_MODES = [
    ("Linear (fast)", cv2.INTER_LINEAR),
    ("Cubic (sharper)", cv2.INTER_CUBIC),
    ("Lanczos4 (sharpest, slower)", cv2.INTER_LANCZOS4),
]

def circle_points(count, size, radius_fraction=0.38, rotation=0.0, reverse=False):
    """Ideal hole centers, numbered clockwise from the top by default."""
    width, height = size
    angles = -np.pi / 2 + np.deg2rad(rotation) + (
        -1 if reverse else 1
    ) * np.arange(count) * (2 * np.pi / count)
    radius = radius_fraction * min(width - 1, height - 1)
    return np.column_stack((
        (width - 1) / 2 + radius * np.cos(angles),
        (height - 1) / 2 + radius * np.sin(angles),
    ))


def rectangle_points(size):
    width, height = size
    return np.array([[0, 0], [width - 1, 0],
                     [width - 1, height - 1], [0, height - 1]], dtype=float)


def homography_from_points(source, destination):
    """Reject duplicate, crossed, collinear and numerically singular controls."""
    arrays = []
    for name, points in [("Original", source), ("Corrected", destination)]:
        points = np.asarray(points, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError(f"{name}: four finite x/y control points are required.")
        edges = np.roll(points, -1, axis=0) - points
        turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
        tolerance = max(1.0, float(np.ptp(points, axis=0).max()) ** 2) * 1e-7
        if not (np.all(turns > tolerance) or np.all(turns < -tolerance)):
            raise ValueError(
                f"{name}: keep the four points distinct and in order around "
                "a convex quadrilateral; avoid crossed or nearly collinear points."
            )
        arrays.append(points.astype(np.float32))
    matrix = cv2.getPerspectiveTransform(*arrays).astype(float)
    singular = np.linalg.svd(matrix, compute_uv=False)
    if not np.isfinite(matrix).all() or singular[-1] < singular[0] * 1e-13:
        raise ValueError("The correction is singular. Spread the control points farther apart.")
    # The selected quadrilateral must not cross the projective horizon.
    denominators = np.column_stack((arrays[0], np.ones(4))) @ matrix[2]
    if not (np.all(denominators > 1e-10) or np.all(denominators < -1e-10)):
        raise ValueError("The selected region crosses the perspective horizon. Reposition the points.")
    scale = matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else np.linalg.norm(matrix)
    return matrix / scale


def transform_points(points, matrix):
    """Map (..., 2) coordinates; invalid/horizon points become a pair of NaNs."""
    values = np.asarray(points, dtype=float)
    if values.shape[-1:] != (2,):
        raise ValueError("Coordinates must have a final dimension of two.")
    flat = values.reshape(-1, 2)
    result = np.full(flat.shape, np.nan, dtype=float)
    finite = np.isfinite(flat).all(axis=1)
    homogeneous = np.column_stack((flat[finite], np.ones(int(finite.sum())))) @ np.asarray(matrix).T
    valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 2]) > 1e-10)
    mapped = np.full((int(finite.sum()), 2), np.nan)
    mapped[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    result[finite] = mapped
    return result.reshape(values.shape)


def temporary_sibling(path):
    path = Path(path)
    return path.with_name(f".{path.stem}.{uuid.uuid4().hex}.partial{path.suffix}")


def write_json(path, data):
    from project_config import get_toolkit_version

    data = dict(data, toolkit_version=get_toolkit_version())
    temp = temporary_sibling(path)
    try:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def default_dlc_output_path(video, source):
    """Name the corrected CSV using the video stem and the shared default suffix."""
    from project_config import load_default_config

    suffix = load_default_config().get('DLC_suffix')
    if not isinstance(suffix, str) or any(char in suffix for char in ('/', '\\', '\x00')):
        raise ValueError('DLC_suffix in default_project_config.yaml must be a filename suffix without directory separators.')
    return Path(source).with_name(Path(video).stem + '_corrected' + suffix + '.csv')


def transform_dlc_csv(source, destination, matrix, progress=lambda *args: None,
                      cancelled=lambda: False):
    """Preserve DLC headers/index/likelihoods; do not filter or clip coordinates."""
    import pandas as pd

    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Choose a different output filename to preserve the original DLC file.")
    progress(5, "Reading DLC coordinates…")
    from dlc_processing import resolve_dlc_file, read_dlc_hdf, read_dlc_csv_table
    source = resolve_dlc_file(source)
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Choose a different output filename to preserve the original DLC file.")
    if source.suffix.lower() in {'.h5', '.hdf5'}:
        table = read_dlc_hdf(source)
        if table.columns.nlevels not in (3, 4):
            raise ValueError('Expected three or four DLC coordinate levels')
    else:
        table = read_dlc_csv_table(source)
    if not table.columns.is_unique:
        raise ValueError("The DLC file contains duplicate coordinate columns.")
    groups = {}
    for column in table.columns:
        groups.setdefault(column[:-1], {})[str(column[-1]).lower()] = column
    pairs = [group for group in groups.values() if "x" in group and "y" in group]
    if not pairs:
        raise ValueError("No matching x/y bodypart columns were found.")
    for number, group in enumerate(pairs):
        if cancelled():
            raise InterruptedError("Export cancelled.")
        coordinates = np.column_stack([
            pd.to_numeric(table[group[axis]], errors="coerce").to_numpy(dtype=float)
            for axis in ("x", "y")
        ])
        mapped = transform_points(coordinates, matrix)
        table[group["x"]] = mapped[:, 0]
        table[group["y"]] = mapped[:, 1]
        progress(10 + int(75 * (number + 1) / len(pairs)), "Transforming DLC coordinates…")
    temp = temporary_sibling(destination)
    try:
        table.to_csv(temp)
        if cancelled():
            raise InterruptedError("Export cancelled.")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return f"Saved {destination}\n{len(table):,} rows; {len(pairs)} coordinate groups. Likelihoods retained."


def build_remap_tables(matrix, size):
    """Precompute inverse-warped pixel maps once for fast per-frame cv2.remap."""
    width, height = size
    inv_h = np.linalg.inv(matrix)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32),
                         np.arange(height, dtype=np.float32))
    denom = inv_h[2, 0] * xs + inv_h[2, 1] * ys + inv_h[2, 2]
    map_x = ((inv_h[0, 0] * xs + inv_h[0, 1] * ys + inv_h[0, 2]) / denom).astype(np.float32)
    map_y = ((inv_h[1, 0] * xs + inv_h[1, 1] * ys + inv_h[1, 2]) / denom).astype(np.float32)
    # Fixed-point maps are significantly faster for cv2.remap
    return cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

# The encoder is shared with annotated review videos (NVENC first, then libx264).
_configure_video_stream = configure_h264_stream


def export_video(source, destination, matrix, size, expected_size,
                 crf=14, interpolation=cv2.INTER_CUBIC, preset="fast",
                 progress=lambda *args: None, cancelled=lambda: False):
    """Export first video stream through PyAV, retaining relative frame timing."""
    import av

    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Choose a different filename to preserve the original video.")
    width, height = map(int, size)
    if width % 2 or height % 2:
        raise ValueError("H.264 export requires an even output width and height.")
    temp = temporary_sibling(destination)
    count = 0
    map1, map2 = build_remap_tables(matrix, (width, height))
    try:
        with av.open(str(source)) as incoming:
            if not incoming.streams.video:
                raise ValueError("No video stream was found.")
            stream = incoming.streams.video[0]
            stream.thread_type = "AUTO"  # Multi-threaded decoding
            rotation = clockwise_rotation(source)
            time_base = Fraction(stream.time_base or Fraction(1, 90000))
            rate = stream.average_rate or Fraction(30, 1)
            duration_lookup = {}
            with av.open(str(temp), mode="w", format="mp4") as outgoing:
                encoded_stream, encoder_label = _configure_video_stream(
                    outgoing, width, height, rate, time_base, crf, preset
                )

                def mux(packets):
                    for packet in packets:
                        if packet.pts is not None and packet.time_base:
                            packet_time = packet.pts * packet.time_base
                            duration = duration_lookup.pop(packet_time, None)
                            if duration is not None:
                                packet.duration = max(1, round(duration / packet.time_base))
                        outgoing.mux(packet)

                first_time = None
                pending = None
                previous_pts = None

                def encode_pending(item, duration):
                    nonlocal count
                    frame, pts = item
                    duration_lookup[pts * time_base] = duration
                    frame.duration = max(1, round(duration / time_base))
                    mux(encoded_stream.encode(frame))
                    count += 1
                    if count % 10 == 0 or count == 1:
                        percent = min(99, int(100 * count / stream.frames)) if stream.frames else 0
                        progress(percent, f"Exporting frame {count:,}…")

                for decoded in incoming.decode(stream):
                    if cancelled():
                        raise InterruptedError("Export cancelled.")
                    if upright_size(decoded.width, decoded.height, rotation) != tuple(expected_size):
                        raise ValueError("Decoded dimensions differ from the calibrated video.")
                    if decoded.pts is None or decoded.time_base is None:
                        raise ValueError("A frame has no presentation timestamp; timing-preserving export is unavailable.")
                    actual_time = decoded.pts * decoded.time_base
                    if first_time is None:
                        first_time = actual_time
                    pts = round((actual_time - first_time) / time_base)
                    if previous_pts is not None and pts <= previous_pts:
                        raise ValueError("Source frame timestamps are not strictly increasing.")
                    if pending is not None:
                        encode_pending(pending, (pts - previous_pts) * time_base)
                    image = upright(decoded.to_ndarray(format="bgr24"), rotation)
                    image = cv2.remap(image, map1, map2, interpolation=interpolation)
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts, frame.time_base = pts, time_base
                    pending = (frame, pts)
                    previous_pts = pts
                    last_duration = (decoded.duration or 0) * decoded.time_base
                if pending is None:
                    raise ValueError("The video contained no decodable frames.")
                if not last_duration or last_duration <= 0:
                    end_time = ((stream.start_time or 0) + stream.duration) * time_base if stream.duration else None
                    last_duration = end_time - actual_time if end_time else Fraction(1, 1) / rate
                    if last_duration <= 0:
                        last_duration = Fraction(1, 1) / rate
                encode_pending(pending, last_duration)
                mux(encoded_stream.encode(None))
        if cancelled():
            raise InterruptedError("Export cancelled.")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return f"Saved {destination}\n{count:,} frames; CRF/CQ {crf} via {encoder_label}; relative timestamps retained."


def cosmetic_pen(color, width=1):
    pen = QPen(QColor(color), width)
    pen.setCosmetic(True)
    return pen


class Handle(QGraphicsEllipseItem):
    def __init__(self, number, color, callback):
        super().__init__(-8, -8, 16, 16)
        self.number, self.callback, self.moving = number, callback, False
        self.limits = QRectF(0, 0, 1, 1)
        self.setBrush(QColor(color))
        self.setPen(cosmetic_pen("#172130", 2))
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
            | QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
        )
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setZValue(20)
        self.label = QGraphicsSimpleTextItem(chr(65 + number), self)
        self.label.setBrush(QColor(color))
        self.label.setPos(11, -18)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            return QPointF(
                max(self.limits.left(), min(self.limits.right(), value.x())),
                max(self.limits.top(), min(self.limits.bottom(), value.y())),
            )
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.moving:
            self.callback(self.number, self.pos())
        return super().itemChange(change, value)


class MoveHandle(Handle):
    """A zoom-independent central target for translating the entire selection."""
    def __init__(self, callback):
        super().__init__(0, '#ffffff', callback)
        self.setRect(-10, -10, 20, 20)
        self.setBrush(QColor('#172130'))
        self.label.setText('+')
        font = self.label.font()
        font.setPointSize(14)
        font.setBold(True)
        self.label.setFont(font)
        bounds = self.label.boundingRect()
        self.label.setPos(-bounds.width() / 2, -bounds.height() / 2)
        self.label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(25)
        self.setToolTip('Drag to move the whole selection')


class ImageView(QGraphicsView):
    moved = pyqtSignal(int, float, float)
    translated = pyqtSignal(float, float)
    picked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.scene().setBackgroundBrush(QColor("#111722"))
        self.image = self.scene().addPixmap(QPixmap())
        self.image.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.outline = self.scene().addPolygon(QPolygonF(), cosmetic_pen("#c7d4df"))
        self.outline.setZValue(5)
        self.guides = QGraphicsItemGroup()
        self.scene().addItem(self.guides)
        self.guides.setZValue(3)
        self.handles = [Handle(i, color, self._moved) for i, color in enumerate(COLORS)]
        for handle in self.handles:
            self.scene().addItem(handle)
        self.move_handle = MoveHandle(self._center_moved)
        self.scene().addItem(self.move_handle)
        self.move_handle.hide()
        self.can_translate = False
        self.canvas_size = (1, 1)
        self.pick_mode = False
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setMinimumSize(220, 260)

    def _moved(self, number, position):
        self.update_outline()
        self.moved.emit(number, position.x(), position.y())

    def _center_moved(self, number, position):
        center = np.array([[handle.pos().x(), handle.pos().y()] for handle in self.handles]).mean(axis=0)
        self.translated.emit(position.x() - center[0], position.y() - center[1])

    def set_image(self, array, size=None):
        rgb = np.ascontiguousarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.image.setPixmap(QPixmap.fromImage(image))
        size = size or (rgb.shape[1], rgb.shape[0])
        self.image.setTransform(QTransform.fromScale(size[0] / rgb.shape[1], size[1] / rgb.shape[0]))
        self.canvas_size = size

    def set_points(self, points, editable=True, source=False):
        self.can_translate = source and editable
        width, height = self.canvas_size
        limits = QRectF(0, 0, width - 1, height - 1) if source else QRectF(
            -2 * width, -2 * height, 5 * width, 5 * height
        )
        for handle, point in zip(self.handles, points):
            handle.moving = False
            handle.limits = limits
            handle.setPos(*map(float, point))
            handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, editable)
            handle.setCursor(Qt.CursorShape.SizeAllCursor if editable else Qt.CursorShape.ArrowCursor)
            handle.moving = True
        self.update_outline()

    def update_outline(self):
        self.outline.setPolygon(QPolygonF([handle.pos() for handle in self.handles]))
        self.update_center()

    def update_center(self):
        points = np.array([[handle.pos().x(), handle.pos().y()] for handle in self.handles])
        center = points.mean(axis=0)
        lower = center - points.min(axis=0)
        upper = center + np.asarray(self.canvas_size) - 1 - points.max(axis=0)
        self.move_handle.moving = False
        self.move_handle.limits = QRectF(float(lower[0]), float(lower[1]),
                                       float(max(0, upper[0] - lower[0])), float(max(0, upper[1] - lower[1])))
        self.move_handle.setPos(*map(float, center))
        self.move_handle.moving = True
        self.move_handle.setVisible(self.can_translate and not self.pick_mode)

    def clear_guides(self):
        for item in self.guides.childItems():
            self.scene().removeItem(item)

    def add_polyline(self, points, color, close=False, *, width=1):
        points = np.asarray(points)
        if not np.isfinite(points).all():
            return
        for a, b in zip(points, np.roll(points, -1, axis=0) if close else points[1:]):
            line = QGraphicsLineItem(float(a[0]), float(a[1]), float(b[0]), float(b[1]), self.guides)
            line.setPen(cosmetic_pen(color, width))

    def fit_canvas(self):
        width, height = self.canvas_size
        rect = QRectF(-0.1 * width, -0.1 * height, 1.2 * width, 1.2 * height)
        self.setSceneRect(QRectF(-2 * width, -2 * height, 5 * width, 5 * height))
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        if 0.015 < self.transform().m11() * factor < 100:
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event):
        if self.pick_mode and event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.pos())
            if QRectF(0, 0, *self.canvas_size).contains(point):
                self.picked.emit(point.x(), point.y())
            event.accept()
        else:
            super().mousePressEvent(event)


class ExportWorker(QThread):
    progress = pyqtSignal(int, str)
    success = pyqtSignal(str)
    failure = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, function, arguments, parent):
        super().__init__(parent)
        self.function, self.arguments = function, arguments

    def run(self):
        try:
            message = self.function(*self.arguments, progress=self.progress.emit,
                                    cancelled=self.isInterruptionRequested)
            self.success.emit(message)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failure.emit(str(exc))


class PerspectiveEditor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Barnes Maze Perspective")
        self.resize(1480, 920)
        self.cap, self.path, self.frame, self.matrix = None, None, None, None
        self.frame_index, self.frame_count, self.fps = -1, 0, 30.0
        self.source_size = (1, 1)
        self.source_points = np.zeros((4, 2), dtype=float)
        self.free_destination = rectangle_points((1024, 1024))
        self.syncing = False
        self.pick_index = None
        self.worker = None
        self.job_active = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(35)
        self.preview_timer.timeout.connect(self.update_preview)
        self.seek_timer = QTimer(self)
        self.seek_timer.setSingleShot(True)
        self.seek_timer.setInterval(90)
        self.seek_timer.timeout.connect(lambda: self.read_frame(self.frame_spin.value()))
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.next_frame)
        self.make_ui()
        self.set_enabled(False)
        self.statusBar().showMessage("Open a video to begin. Mouse wheel: zoom. Drag background: pan.")

    @property
    def output_size(self):
        return self.output_width.value(), self.output_height.value()

    @property
    def hole_mode(self):
        return self.mode.currentIndex() == 0

    def make_action(self, text, callback, shortcut=None):
        action = QAction(text, self)
        action.triggered.connect(callback)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        return action

    def make_ui(self):
        toolbar = self.addToolBar("Files")
        toolbar.setMovable(False)
        self.open_action = self.make_action("Open video…", self.open_dialog, "Ctrl+O")
        self.load_action = self.make_action("Load correction…", self.load_dialog, "Ctrl+L")
        self.save_action = self.make_action("Save correction…", self.save_dialog, "Ctrl+S")
        self.frame_action = self.make_action("Save corrected frame…", self.save_frame)
        self.video_action = self.make_action("Export video…", self.export_video_dialog)
        self.dlc_action = self.make_action("Transform DLC CSV…", self.export_dlc_dialog)
        for action in [self.open_action, self.load_action, self.save_action,
                       self.frame_action, self.video_action, self.dlc_action]:
            toolbar.addAction(action)
        toolbar.addSeparator()
        toolbar.addAction(self.make_action("Help", self.show_help, "F1"))

        central = QWidget()
        layout = QVBoxLayout(central)
        header = QLabel("Drag the colored points to adjust the correction. Use known holes for a circular maze.")
        header.setWordWrap(True)
        layout.addWidget(header)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.original, self.preview = ImageView(), ImageView()
        self.original.moved.connect(self.move_source)
        self.original.translated.connect(self.translate_selection)
        self.original.picked.connect(self.place_point)
        self.preview.moved.connect(self.move_destination)
        for title, view in [("ORIGINAL · mark your landmarks", self.original),
                            ("CORRECTED · live preview", self.preview)]:
            panel = QWidget()
            column = QVBoxLayout(panel)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(QLabel(title))
            column.addWidget(view, 1)
            splitter.addWidget(panel)
        sidebar = QScrollArea()
        sidebar.setWidgetResizable(True)
        sidebar.setMinimumWidth(295)
        sidebar.setMaximumWidth(360)
        controls = QWidget()
        side = QVBoxLayout(controls)
        self.mode = QComboBox()
        self.mode.addItems(["Hole landmarks (circular layout)", "Free perspective (four point pairs)"])
        self.mode.currentIndexChanged.connect(self.change_mode)
        side.addWidget(self.mode)
        self.instructions = QLabel()
        self.instructions.setWordWrap(True)
        side.addWidget(self.instructions)

        row = QHBoxLayout()
        self.place_button = QPushButton("Click A → B → C → D")
        self.place_button.setCheckable(True)
        self.place_button.toggled.connect(self.begin_placement)
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset_points)
        row.addWidget(self.place_button)
        row.addWidget(reset)
        side.addLayout(row)
        self.table = QTableWidget(4, 4)
        self.table.setHorizontalHeaderLabels(["Point", "X", "Y", "Hole #"])
        self.table.verticalHeader().hide()
        self.table.setFixedHeight(158)
        self.table.setColumnWidth(0, 40)
        self.table.setColumnWidth(1, 72)
        self.table.setColumnWidth(2, 72)
        self.table.setColumnWidth(3, 65)
        self.xy_spins, self.hole_spins = [], []
        for i, color in enumerate(COLORS):
            label = QLabel(chr(65 + i))
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet(f"color: {color}; font-weight: bold; background: #253042;")
            self.table.setCellWidget(i, 0, label)
            pair = []
            for axis in range(2):
                spin = QDoubleSpinBox()
                spin.setDecimals(1)
                spin.setRange(0, 99999)
                spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                spin.valueChanged.connect(lambda value, index=i, coordinate=axis: self.edit_coordinate(index, coordinate, value))
                self.table.setCellWidget(i, axis + 1, spin)
                pair.append(spin)
            self.xy_spins.append(pair)
            hole = QSpinBox()
            hole.setRange(1, 40)
            hole.setValue(1 + i * 10)
            hole.valueChanged.connect(self.schedule_preview)
            self.table.setCellWidget(i, 3, hole)
            self.hole_spins.append(hole)
        side.addWidget(self.table)

        self.hole_group = QGroupBox("Circular layout")
        hole_form = QFormLayout(self.hole_group)
        self.hole_count = QSpinBox()
        self.hole_count.setRange(4, 200)
        self.hole_count.setValue(40)
        self.hole_count.valueChanged.connect(self.change_count)
        hole_form.addRow("Number of holes", self.hole_count)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(5, 48)
        self.radius.setValue(38)
        self.radius.setSuffix(" %")
        self.radius.setToolTip("Hole-ring radius as a percentage of the shorter output dimension.")
        self.radius.valueChanged.connect(self.schedule_preview)
        hole_form.addRow("Hole-ring radius", self.radius)
        self.rotation = QDoubleSpinBox()
        self.rotation.setRange(-180, 180)
        self.rotation.setSuffix(" °")
        self.rotation.valueChanged.connect(self.schedule_preview)
        hole_form.addRow("Output rotation", self.rotation)
        self.reverse = QCheckBox("Number holes counterclockwise")
        self.reverse.toggled.connect(self.schedule_preview)
        hole_form.addRow(self.reverse)
        side.addWidget(self.hole_group)

        output_group = QGroupBox("Output canvas")
        output_form = QFormLayout(output_group)
        self.output_width, self.output_height = QSpinBox(), QSpinBox()
        for widget in (self.output_width, self.output_height):
            widget.setRange(64, 8192)
            widget.setSingleStep(2)
            widget.setValue(1024)
            widget.valueChanged.connect(self.change_output_size)
        output_form.addRow("Width (pixels)", self.output_width)
        output_form.addRow("Height (pixels)", self.output_height)
        self.grid = QCheckBox("Show alignment grid")
        self.grid.toggled.connect(self.schedule_preview)
        output_form.addRow(self.grid)
        self.circle_guide = QCheckBox("Show hole ring and predicted holes")
        self.circle_guide.setChecked(True)
        self.circle_guide.toggled.connect(self.schedule_preview)
        output_form.addRow(self.circle_guide)
        side.addWidget(output_group)
        export_group = QGroupBox("Export settings")
        export_form = QFormLayout(export_group)

        self.crf_spin = QSpinBox()
        self.crf_spin.setRange(0, 51)
        self.crf_spin.setValue(14)
        self.crf_spin.setToolTip("Lower = higher quality & larger file (0 = lossless, 14 = visually lossless, 18 = default).")
        export_form.addRow("H.264 CRF", self.crf_spin)

        self.interp_combo = QComboBox()
        for label, flag in INTERPOLATION_MODES:
            self.interp_combo.addItem(label, flag)
        self.interp_combo.setCurrentIndex(1)  # Default to Cubic (sharper)
        export_form.addRow("Warp sharpness", self.interp_combo)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["ultrafast", "superfast", "veryfast", "fast", "medium", "slow"])
        self.preset_combo.setCurrentText("fast")
        self.preset_combo.setToolTip("Faster presets encode much quicker with slightly larger files at the same CRF.")
        export_form.addRow("Encoder speed", self.preset_combo)

        side.addWidget(export_group)
        fit = QPushButton("Fit both views")
        fit.clicked.connect(self.fit_views)
        side.addWidget(fit)
        self.validity = QLabel("Open a video.")
        self.validity.setWordWrap(True)
        side.addWidget(self.validity)
        side.addStretch()
        note = QLabel("Guides are preview-only. Exported pixels contain no handles or grid.\n\nSave the correction to reuse existing DLC coordinates.")
        note.setWordWrap(True)
        side.addWidget(note)
        sidebar.setWidget(controls)
        splitter.addWidget(sidebar)
        splitter.setSizes([570, 570, 320])
        layout.addWidget(splitter, 1)

        transport = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        self.previous_button = QPushButton("◀")
        self.previous_button.clicked.connect(lambda: self.read_frame(max(0, self.frame_index - 1)))
        self.next_button = QPushButton("▶")
        self.next_button.clicked.connect(self.next_frame)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.valueChanged.connect(self.slider_changed)
        self.frame_spin = QSpinBox()
        self.frame_spin.setPrefix("Frame ")
        self.frame_spin.valueChanged.connect(self.spin_changed)
        self.video_info = QLabel()
        for widget in [self.play_button, self.previous_button, self.next_button,
                       self.frame_slider, self.frame_spin, self.video_info]:
            transport.addWidget(widget, 1 if widget is self.frame_slider else 0)
        layout.addLayout(transport)
        self.setCentralWidget(central)
        self.update_instructions()

    def set_enabled(self, enabled):
        for widget in [self.mode, self.table, self.hole_group, self.place_button,
                       self.play_button, self.previous_button, self.next_button,
                       self.frame_slider, self.frame_spin]:
            widget.setEnabled(enabled)
        self.load_action.setEnabled(enabled)
        self.original.move_handle.setEnabled(enabled)
        self.set_export_enabled(enabled and self.matrix is not None)

    def set_export_enabled(self, enabled):
        for action in [self.save_action, self.frame_action, self.video_action, self.dlc_action]:
            action.setEnabled(enabled)

    def update_instructions(self):
        self.instructions.setText(
            "Place A–D on four widely separated hole centers, in order around the maze. "
            "Enter each hole's number below. For 40 holes, 1, 11, 21, 31 are quarter turns apart. "
            "Numbering can start at any hole. Check all predicted holes."
            if self.hole_mode else
            "Drag A–D on the original to choose four reference positions. Drag the matching "
            "points on the corrected view to change their destinations. Keep points in order "
            "around the quadrilateral."
        )
        self.hole_group.setVisible(self.hole_mode)
        self.table.setColumnHidden(3, not self.hole_mode)
        self.circle_guide.setEnabled(self.hole_mode)

    def open_dialog(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.m4v *.mts);;All files (*)")
        if filename:
            try:
                self.open_video(filename)
            except Exception as exc:
                self.error(str(exc))

    def open_video(self, filename):
        cap = open_upright_capture(filename)
        ret, frame = cap.read()
        if not cap.isOpened() or not ret:
            cap.release()
            raise ValueError("OpenCV could not decode this video.")
        reuse_correction = self.frame is not None
        previous_size = np.asarray(self.source_size, dtype=float)
        previous_points = self.source_points.copy()
        self.pause()
        self.preview_timer.stop()
        self.seek_timer.stop()
        self.place_button.setChecked(False)
        if self.cap:
            self.cap.release()
        self.cap, self.path = cap, Path(filename).resolve()
        self.frame = frame
        self.source_size = (frame.shape[1], frame.shape[0])
        self.frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.frame_index = 0
        for widget in (self.frame_slider, self.frame_spin):
            widget.blockSignals(True)
            widget.setRange(0, self.frame_count - 1)
            widget.setValue(0)
            widget.blockSignals(False)
        self.original.set_image(frame)
        self.video_info.setText(f"/ {self.frame_count - 1:,} · {self.fps:.3f} fps (reported)")
        self.setWindowTitle(f"Barnes Maze Perspective — {self.path.name}")
        for pair in self.xy_spins:
            for axis, spin in enumerate(pair):
                spin.blockSignals(True)
                spin.setMaximum(self.source_size[axis] - 1)
                spin.blockSignals(False)
        if reuse_correction:
            scale = (np.asarray(self.source_size) - 1) / np.maximum(previous_size - 1, 1)
            self.source_points = previous_points * scale
            self.sync_table()
            self.update_preview()
        else:
            self.reset_points()
        self.set_enabled(True)
        self.fit_views()

    def change_mode(self, *_):
        self.update_instructions()
        if not self.syncing and self.frame is not None:
            self.reset_points()

    def reset_points(self, *_):
        if self.frame is None:
            return
        self.place_button.setChecked(False)
        if self.hole_mode:
            self.source_points = circle_points(4, self.source_size, 0.35)
        else:
            self.source_points = rectangle_points(self.source_size)
        self.free_destination = rectangle_points(self.output_size)
        self.sync_table()
        self.update_preview()

    def change_count(self, count):
        if self.syncing:
            return
        for number, spin in enumerate(self.hole_spins):
            spin.blockSignals(True)
            spin.setMaximum(count)
            spin.setValue(1 + number * count // 4)
            spin.blockSignals(False)
        self.schedule_preview()

    def change_output_size(self, *_):
        if self.syncing:
            return
        old_width, old_height = self.preview.canvas_size
        new_width, new_height = self.output_size
        if old_width > 1 and old_height > 1:
            self.free_destination *= [(new_width - 1) / (old_width - 1), (new_height - 1) / (old_height - 1)]
        self.update_preview()
        self.preview.fit_canvas()

    def begin_placement(self, active):
        self.pick_index = 0 if active else None
        self.original.pick_mode = active
        self.original.update_center()
        if active:
            self.statusBar().showMessage("Click point A in the ORIGINAL view. Press Esc to cancel placement.")
        else:
            self.statusBar().showMessage("Drag the control points to refine the correction, and check the rest of the maze.")

    def place_point(self, x, y):
        if self.pick_index is None:
            return
        self.source_points[self.pick_index] = [x, y]
        self.pick_index += 1
        if self.pick_index == 4:
            self.place_button.setChecked(False)
        else:
            self.statusBar().showMessage(f"Click point {chr(65 + self.pick_index)} in the ORIGINAL view.")
        self.sync_table()
        self.schedule_preview()

    def translate_selection(self, dx, dy):
        """Translate the source landmarks rigidly, clamping the common offset."""
        if self.frame is None or self.job_active or self.pick_index is not None:
            self.original.update_center()
            return
        delta = np.array([dx, dy], dtype=float)
        if not np.isfinite(delta).all():
            return
        lower = -self.source_points.min(axis=0)
        upper = np.asarray(self.source_size) - 1 - self.source_points.max(axis=0)
        delta = np.clip(delta, lower, upper)
        if not np.any(delta):
            return
        self.source_points = self.source_points + delta
        self.sync_table()
        self.original.set_points(self.source_points, source=True)
        self.schedule_preview()

    def move_source(self, index, x, y):
        self.source_points[index] = [x, y]
        self.sync_table()
        self.schedule_preview()

    def move_destination(self, index, x, y):
        if not self.hole_mode:
            self.free_destination[index] = [x, y]
            self.schedule_preview()

    def edit_coordinate(self, index, axis, value):
        if not self.syncing:
            self.source_points[index, axis] = value
            self.schedule_preview()

    def sync_table(self):
        self.syncing = True
        try:
            for point, pair in zip(self.source_points, self.xy_spins):
                for value, spin in zip(point, pair):
                    spin.setValue(float(value))
        finally:
            self.syncing = False

    def destination_points(self):
        if not self.hole_mode:
            return self.free_destination.copy()
        numbers = [widget.value() - 1 for widget in self.hole_spins]
        return circle_points(
            self.hole_count.value(), self.output_size, self.radius.value() / 100,
            self.rotation.value(), self.reverse.isChecked(),
        )[numbers]

    def schedule_preview(self, *_):
        if not self.syncing:
            self.preview_timer.start()

    def update_preview(self):
        if self.frame is None:
            return
        self.preview_timer.stop()
        destination = self.destination_points()
        self.original.set_points(self.source_points, source=True)
        self.preview.canvas_size = self.output_size
        self.preview.set_points(destination, editable=not self.hole_mode)
        self.original.clear_guides()
        self.preview.clear_guides()
        try:
            matrix = homography_from_points(self.source_points, destination)
        except ValueError as exc:
            self.matrix = None
            self.validity.setText(f"Adjust the points:\n{exc}")
            self.validity.setStyleSheet("color: #bd4e32;")
            self.preview.image.setPixmap(QPixmap())
            self.set_export_enabled(False)
            return
        self.matrix = matrix
        self.validity.setText("Correction ready. Check alignment around the entire maze.")
        self.validity.setStyleSheet("color: #27846b;")
        self.set_export_enabled(True)
        width, height = self.output_size
        scale = min(1.0, 1200 / max(width, height))
        preview_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        # Scale by actual rounded dimensions to keep overlay coordinates aligned.
        scaled_h = np.diag([preview_size[0] / width, preview_size[1] / height, 1.0]) @ matrix
        warped = cv2.warpPerspective(self.frame, scaled_h, preview_size, flags=cv2.INTER_LINEAR)
        self.preview.set_image(warped, self.output_size)
        self.draw_guides()

    def draw_guides(self):
        width, height = self.output_size
        if self.grid.isChecked():
            for value in np.linspace(0, 1, 11):
                self.preview.add_polyline([[value * (width - 1), 0], [value * (width - 1), height - 1]], "#667f99")
                self.preview.add_polyline([[0, value * (height - 1)], [width - 1, value * (height - 1)]], "#667f99")
        if not self.hole_mode or not self.circle_guide.isChecked():
            return
        ring = circle_points(240, self.output_size, self.radius.value() / 100)
        holes = circle_points(self.hole_count.value(), self.output_size,
                              self.radius.value() / 100, self.rotation.value(), self.reverse.isChecked())
        inverse = np.linalg.inv(self.matrix)
        for view, centers, outline in [
            (self.preview, holes, ring),
            (self.original, transform_points(holes, inverse), transform_points(ring, inverse)),
        ]:
            view.add_polyline(outline, "#56c9bc", close=True, width=2)
            for number, point in enumerate(centers):
                if not np.isfinite(point).all():
                    continue
                dot = QGraphicsEllipseItem(-3, -3, 6, 6, view.guides)
                dot.setPos(float(point[0]), float(point[1]))
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                dot.setPen(cosmetic_pen("#56e3cf", 2))
                if number % max(1, self.hole_count.value() // 8) == 0:
                    label = QGraphicsSimpleTextItem(str(number + 1), dot)
                    label.setPos(5, 2)
                    label.setBrush(QColor("#89ffe1"))

    def fit_views(self):
        self.original.fit_canvas()
        self.preview.fit_canvas()

    def slider_changed(self, value):
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(value)
        self.frame_spin.blockSignals(False)
        self.pause()
        self.seek_timer.start()

    def spin_changed(self, value):
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(value)
        self.frame_slider.blockSignals(False)
        self.pause()
        self.seek_timer.start()

    def read_frame(self, index):
        if self.cap is None:
            return
        self.seek_timer.stop()
        index = max(0, min(self.frame_count - 1, int(index)))
        if index == self.frame_index:
            return
        if index != self.frame_index + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self.cap.read()
        if not ret:
            self.pause()
            self.statusBar().showMessage(f"Could not decode frame {index:,}.")
            return
        self.frame_index, self.frame = index, frame
        for widget in (self.frame_slider, self.frame_spin):
            widget.blockSignals(True)
            widget.setValue(index)
            widget.blockSignals(False)
        self.original.set_image(frame)
        self.update_preview()

    def next_frame(self):
        if self.frame_index >= self.frame_count - 1:
            self.pause()
        else:
            self.read_frame(self.frame_index + 1)

    def toggle_play(self):
        if self.play_timer.isActive():
            self.pause()
        elif self.cap is not None:
            self.seek_timer.stop()
            if self.frame_index == self.frame_count - 1:
                self.read_frame(0)
            self.play_timer.start(max(1, round(1000 / self.fps)))
            self.play_button.setText("Pause")

    def pause(self):
        self.play_timer.stop()
        if hasattr(self, "play_button"):
            self.play_button.setText("Play")

    def calibration(self):
        from project_config import get_toolkit_version

        self.update_preview()
        if self.matrix is None:
            raise ValueError("The current control points do not define a valid correction.")
        return {
            "schema": SCHEMA, "version": 1, "toolkit_version": get_toolkit_version(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "video": {"path": str(self.path), "width": self.source_size[0],
                      "height": self.source_size[1], "frame_count_reported": self.frame_count,
                      "fps_reported": self.fps},
            "reference_frame": self.frame_index,
            "mode": "holes" if self.hole_mode else "free",
            "source_points": self.source_points.tolist(),
            "destination_points": self.destination_points().tolist(),
            "output_size": list(self.output_size),
            "H": self.matrix.tolist(), "H_inverse": np.linalg.inv(self.matrix).tolist(),
            "hole_count": self.hole_count.value(),
            "hole_numbers": [spin.value() for spin in self.hole_spins],
            "radius_fraction": self.radius.value() / 100,
            "rotation_degrees": self.rotation.value(),
            "reverse_hole_order": self.reverse.isChecked(),
            "coordinate_convention": "pixel centers; origin top-left; x right; y down",
            "mapping": "original_video_pixels_to_corrected_pixels",
            "units": "pixels",
            "assumptions": "fixed camera; planar maze; upright video orientation",
        }

    def save_dialog(self):
        try:
            data = self.calibration()
            filename, _ = QFileDialog.getSaveFileName(self, "Save correction", str(self.path.with_suffix(".perspective.json")), "JSON (*.json)")
            if filename:
                write_json(filename, data)
                self.statusBar().showMessage(f"Saved correction: {filename}")
        except Exception as exc:
            self.error(str(exc))

    def load_dialog(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Load correction for this camera setup", "", "JSON (*.json)")
        if filename:
            try:
                self.load_calibration(filename)
            except Exception as exc:
                self.error(str(exc))

    def load_calibration(self, filename):
        if self.frame is None:
            raise ValueError("Open a video before loading a correction.")
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or data.get("version") != 1:
            raise ValueError("This file is not a supported Barnes Maze Perspective correction.")
        if (data["video"]["width"], data["video"]["height"]) != self.source_size:
            raise ValueError("The correction's source dimensions do not match this video.")
        if clockwise_rotation(self.path) and "upright" not in data.get("assumptions", ""):
            raise ValueError("This correction was made before BarnesInsight 1.0.1 applied the video's "
                             "rotation metadata. Make it again on the upright video.")
        size = tuple(data["output_size"])
        count, numbers = data["hole_count"], data["hole_numbers"]
        if len(size) != 2 or any(not isinstance(value, int) or not 64 <= value <= 8192 for value in size):
            raise ValueError("Invalid output canvas dimensions.")
        if not isinstance(count, int) or not 4 <= count <= 200 or len(numbers) != 4:
            raise ValueError("Invalid hole layout.")
        if any(not isinstance(value, int) or not 1 <= value <= count for value in numbers):
            raise ValueError("Invalid hole numbers.")
        if not 0.05 <= data["radius_fraction"] <= 0.48 or not -180 <= data["rotation_degrees"] <= 180:
            raise ValueError("Invalid ring radius or output rotation.")
        source = np.asarray(data["source_points"], dtype=float)
        destination = np.asarray(data["destination_points"], dtype=float)
        matrix = homography_from_points(source, destination)
        if (source < 0).any() or (source > np.asarray(self.source_size) - 1).any():
            raise ValueError("A source landmark lies outside the video.")
        if data["mode"] not in ("holes", "free"):
            raise ValueError("Unknown editing mode.")
        if data["mode"] == "holes":
            expected = circle_points(count, size, data["radius_fraction"],
                                     data["rotation_degrees"], data["reverse_hole_order"])[np.asarray(numbers) - 1]
            if not np.allclose(destination, expected, atol=0.01):
                raise ValueError("Saved hole positions disagree with the circular layout.")
        saved_h = np.asarray(data["H"], dtype=float)
        if saved_h.shape != (3, 3) or not np.allclose(transform_points(source, saved_h), destination, atol=0.05):
            raise ValueError("The saved matrix disagrees with its landmarks.")
        self.pause()
        self.place_button.setChecked(False)
        self.syncing = True
        try:
            self.mode.setCurrentIndex(0 if data["mode"] == "holes" else 1)
            self.output_width.setValue(size[0])
            self.output_height.setValue(size[1])
            self.hole_count.setValue(count)
            for spin, value in zip(self.hole_spins, numbers):
                spin.setMaximum(count)
                spin.setValue(value)
            self.radius.setValue(data["radius_fraction"] * 100)
            self.rotation.setValue(data["rotation_degrees"])
            self.reverse.setChecked(data["reverse_hole_order"])
            self.source_points = source
            self.free_destination = destination
        finally:
            self.syncing = False
        self.matrix = matrix
        self.sync_table()
        self.read_frame(min(int(data.get("reference_frame", 0)), self.frame_count - 1))
        self.update_preview()
        self.fit_views()
        self.statusBar().showMessage("Correction loaded. Recheck alignment if the camera or maze moved.")

    def save_frame(self):
        try:
            data = self.calibration()
            filename, _ = QFileDialog.getSaveFileName(self, "Save corrected frame (no guides)", str(self.path.with_name(self.path.stem + "_corrected.png")), "PNG (*.png)")
            if filename:
                image = cv2.warpPerspective(
                    self.frame, np.array(data["H"]), tuple(data["output_size"]),
                    flags=self.interp_combo.currentData(),
                )
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise ValueError("PNG encoding failed.")
                temp = temporary_sibling(filename)
                try:
                    temp.write_bytes(encoded.tobytes())
                    os.replace(temp, filename)
                finally:
                    temp.unlink(missing_ok=True)
                self.statusBar().showMessage(f"Saved corrected frame: {filename}")
        except Exception as exc:
            self.error(str(exc))

    def export_video_dialog(self):
        if importlib.util.find_spec("av") is None:
            self.error("Video export requires PyAV. Install it with: python -m pip install av")
            return
        try:
            data = self.calibration()
            filename, _ = QFileDialog.getSaveFileName(self, "Export corrected video — no audio", str(self.path.with_name(self.path.stem + "_corrected.mp4")), "MP4 (*.mp4)")
            if filename:
                self.start_job(
                    export_video,
                    (
                        str(self.path),
                        filename,
                        np.array(data["H"]),
                        tuple(data["output_size"]),
                        self.source_size,
                        self.crf_spin.value(),
                        self.interp_combo.currentData(),
                        self.preset_combo.currentText(),
                    ),
                )
        except Exception as exc:
            self.error(str(exc))

    def export_dlc_dialog(self):
        if importlib.util.find_spec("pandas") is None:
            self.error("DLC export requires pandas. Install it with: python -m pip install pandas")
            return
        try:
            data = self.calibration()
            source, _ = QFileDialog.getOpenFileName(self, "Select original DLC CSV/H5 (same video dimensions)", str(self.path.parent), "DLC coordinates (*.csv *.h5 *.hdf5)")
            if not source:
                return
            output = default_dlc_output_path(self.path, source)
            destination, _ = QFileDialog.getSaveFileName(self, "Save transformed DLC CSV", str(output), "CSV (*.csv)")
            if destination:
                self.start_job(transform_dlc_csv, (source, destination, np.array(data["H"])))
        except Exception as exc:
            self.error(str(exc))

    def start_job(self, function, arguments):
        if self.job_active:
            self.error("An export is still finishing. Wait for it before starting another.")
            return
        self.pause()
        self.job_active = True
        self.worker = ExportWorker(function, arguments, self)
        self.progress_dialog = QProgressDialog("Starting export…", "Cancel", 0, 100, self)
        self.progress_dialog.setWindowTitle("Export")
        self.progress_dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.setAutoReset(False)
        self.progress_dialog.canceled.connect(self.worker.requestInterruption)
        self.worker.progress.connect(self.job_progress)
        self.worker.success.connect(self.job_success)
        self.worker.failure.connect(self.job_failure)
        self.worker.cancelled.connect(self.job_cancelled)
        self.worker.finished.connect(self.job_finished)
        self.worker.finished.connect(self.worker.deleteLater)
        self.progress_dialog.show()
        self.worker.start()

    def job_finished(self):
        self.job_active = False
        self.worker = None

    def job_progress(self, value, message):
        self.progress_dialog.setLabelText(message)
        self.progress_dialog.setValue(value)

    def job_success(self, message):
        self.progress_dialog.close()
        self.statusBar().showMessage(message.splitlines()[0])
        QMessageBox.information(self, "Export complete", message)

    def job_failure(self, message):
        self.progress_dialog.close()
        self.error(message)

    def job_cancelled(self):
        self.progress_dialog.close()
        self.statusBar().showMessage("Export cancelled; no output was replaced.")

    def error(self, message):
        QMessageBox.critical(self, "Barnes Maze Perspective", message)

    def show_help(self):
        QMessageBox.information(self, "How to use", (
            "HOLE LANDMARKS\n"
            "Choose four well-separated holes. Click A → B → C → D, then click their centers "
            "in the original view. Enter their numbers. For an evenly spaced 40-hole maze, "
            "1, 11, 21, 31 are quarter turns apart. The starting hole is arbitrary. "
            "Use the same counting direction as the circular layout. Verify the predicted "
            "positions of the remaining holes. Outer-ellipse extrema are not reliable quarter-turn landmarks.\n\n"
            "FREE PERSPECTIVE\n"
            "Drag source points on the left and matching destination points on the right. "
            "This also works for layouts that are not a single equally spaced ring.\n\n"
            "MOVE WHOLE SELECTION\n"
            "Drag the central + marker in the original view to move all four points together, "
            "without changing their spacing or shape. The whole selection stops at image edges.\n\n"
            "OPEN ANOTHER VIDEO\n"
            "The current correction is retained. Source landmarks scale proportionally if "
            "the new video has different dimensions. Use Reset to start over.\n\n"
            "NAVIGATION\n"
            "Wheel to zoom; drag the background to pan; Fit both views to reset zoom. "
            "Arrow keys step frames; Space plays/pauses. Preview playback uses the reported "
            "average frame rate. Export retains source frame timestamps.\n\n"
            "OUTPUTS\n"
            "Save correction: JSON with the forward/inverse transforms and landmarks.\n"
            "Save corrected frame: full-resolution PNG without guides.\n"
            "Export video: H.264 MP4, all decoded frames and relative timestamps, no audio.\n"
            "Transform DLC CSV: change existing x/y coordinates; keep rows and likelihoods. "
            "The suggested name is video base name + _corrected + DLC_suffix from "
            "default_project_config.yaml + .csv. "
            "Use the transformed points with corrected maze geometry, and calculate centroids "
            "and angles after transforming individual bodyparts. Do not transform them twice.\n\n"
            "A correction applies to the flat maze surface, does not restore hidden detail, "
            "and does not remove parallax from elevated bodyparts. Output distances remain "
            "in pixels until you supply a physical maze dimension."
        ))

    def keyPressEvent(self, event):
        if isinstance(self.focusWidget(), (QSpinBox, QDoubleSpinBox)):
            return super().keyPressEvent(event)
        if event.key() == Qt.Key.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key.Key_Right:
            self.pause()
            self.next_frame()
        elif event.key() == Qt.Key.Key_Left:
            self.pause()
            self.read_frame(self.frame_index - 1)
        elif event.key() == Qt.Key.Key_Escape:
            self.place_button.setChecked(False)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        # QThreads must finish before their owner is destroyed.
        try:
            running = self.worker is not None and self.worker.isRunning()
        except RuntimeError:
            running = False  # A finished worker may already have been deleted.
        if running:
            self.worker.requestInterruption()
            self.statusBar().showMessage("Cancelling export. Close the window again when it finishes.")
            event.ignore()
            return
        self.pause()
        if self.cap is not None:
            self.cap.release()
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="Optional video to open immediately")
    parser.add_argument("--calibration", help="Load an existing correction after opening the video")
    arguments = parser.parse_args(argv)
    if arguments.calibration and not arguments.video:
        parser.error("--calibration requires a video path")
    application = QApplication(sys.argv[:1])
    application.setApplicationName("Barnes Maze Perspective")
    application.setStyle("Fusion")
    window = PerspectiveEditor()
    window.show()
    if arguments.video:
        try:
            window.open_video(arguments.video)
            if arguments.calibration:
                window.load_calibration(arguments.calibration)
        except Exception as exc:
            window.error(str(exc))
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
