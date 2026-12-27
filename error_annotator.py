"""Mark a mouse's hole visits by hand, with the fitted maze drawn on the video.

``workflow.annotate_errors`` opens this window for each video of a project and
saves the counts as hand scores.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import maze_registration_core as reg_core
import workflow
from barnes_maze import classify_visits
from project_config import LabelingAborted
from pyqt_player import VideoPlayer

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtMultimedia import QMediaPlayer, QVideoSink
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

# The same symbols and colors as in the trajectory figures and review videos.
KINDS = {
    "Reference_error": ("▲", "Reference error", "#faf9ef"),
    "Working_error": ("✕", "Working error", "#ff5b6f"),
    "Repetitive_error": ("◆", "Repetitive error", "#ffa02d"),
    "Escape_hole": ("●", "Escape hole found", "#59ecca"),
    "Not_counted": ("–", "Not counted (after the escape hole)", "#b9c0c9"),
    "Outside_trial": ("–", "Not counted (outside the trial)", "#b9c0c9"),
}
UNVISITED, VISITED, ESCAPE = QColor("#e2ca00"), QColor("#8f959c"), QColor("#2fb344")
SPEEDS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
# A click belongs to the nearest hole, up to this many hole radii from its center.
CLICK_REACH = 2.5


@dataclass
class Visit:
    frame: int
    hole: int
    serial: int  # Order of marking, for undo.


class MazeCanvas(QWidget):
    """Shows the video with the holes drawn on it, and reports clicks on holes.

    Playing and stepped frames are both drawn here, always upright, so the maze
    stays in place over either.
    """

    holeClicked = pyqtSignal(int)
    missed = pyqtSignal()
    doubleClicked = pyqtSignal()

    def __init__(self, maze: reg_core.MazeRegistrationResult, escape_hole: int):
        super().__init__()
        geometry = reg_core.compute_projected_geometry(
            maze.template, maze.homography_norm_to_image, maze.local_corrections)
        holes = sorted(geometry["holes"], key=lambda hole: hole["hole_id"])
        self.centers = np.array([hole["center"] for hole in holes], dtype=float)
        contours = [np.asarray(hole["contour"], dtype=float) for hole in holes]
        self.radii = np.array([np.linalg.norm(contour - center, axis=1).max()
                               for contour, center in zip(contours, self.centers)])
        self._outlines = [QPolygonF([QPointF(x, y) for x, y in contour]) for contour in contours]
        self._maze_size = maze.image_size
        self.escape_hole = escape_hole
        self.visited: set[int] = set()
        self.show_maze = True
        self.hint = lambda hole: ("", "#ffffff")  # Text and color shown beside the hole under the pointer.
        self._hover = None
        self._flash = None
        self._sink = QVideoSink(self)
        self._sink.videoFrameChanged.connect(self._new_frame)
        self._playing_image = self._still_image = None
        self._frame_waiting = False
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._end_flash)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 360)

    def videoSink(self):
        return self._sink

    def _new_frame(self, frame):
        # The end of a video delivers an empty frame: keep showing the last picture.
        if frame.isValid():
            self._frame_waiting = True
            self.update()

    def show_still(self, image):
        self._still_image = image
        self.update()

    def show_playback(self):
        self._still_image = None
        self.update()

    def clear(self):
        self._still_image = self._playing_image = None
        self._frame_waiting = False
        self.update()

    def flash(self, hole, color):
        """Tint a hole for a moment, to confirm a click."""
        color = QColor(color)
        color.setAlpha(150)  # The mouse stays visible.
        self._flash = (hole, color)
        self._flash_timer.start(500)
        self.update()

    def _end_flash(self):
        self._flash = None
        self.update()

    def _image(self):
        if self._still_image is not None:
            return self._still_image
        if self._frame_waiting:  # Converted only when drawn, so frames that come too fast are skipped.
            image = self._sink.videoFrame().toImage()
            if not image.isNull():
                self._playing_image = image
            self._frame_waiting = False
        return self._playing_image

    def picture_rect(self) -> QRectF:
        """Where the picture is drawn: as large as fits, with its proportions kept."""
        width, height = self._maze_size
        scale = min(self.width() / width, self.height() / height)
        return QRectF((self.width() - width * scale) / 2, (self.height() - height * scale) / 2,
                      width * scale, height * scale)

    def to_widget(self, point) -> QPointF:
        rect, (width, height) = self.picture_rect(), self._maze_size
        return QPointF(rect.x() + point[0] * rect.width() / width, rect.y() + point[1] * rect.height() / height)

    def nearest_holes(self, points) -> np.ndarray:
        """The hole nearest to each point in image pixels."""
        return np.linalg.norm(self.centers[None] - np.reshape(points, (-1, 1, 2)), axis=2).argmin(axis=1)

    def hole_at(self, position) -> int | None:
        """The hole a click at this widget position belongs to, or ``None``."""
        rect, (width, height) = self.picture_rect(), self._maze_size
        point = np.array([(position.x() - rect.x()) * width / rect.width(),
                          (position.y() - rect.y()) * height / rect.height()])
        hole = int(self.nearest_holes(point)[0])
        near = np.linalg.norm(self.centers[hole] - point) <= CLICK_REACH * self.radii[hole]
        return hole if near else None

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        hole = self.hole_at(event.position())
        if hole is None:
            self.missed.emit()
        else:
            self.holeClicked.emit(hole)

    def mouseDoubleClickEvent(self, event):
        """Don't mark the second half of a double click, which would add a repetitive error."""
        if self.hole_at(event.position()) is not None:
            self.doubleClicked.emit()

    def mouseMoveEvent(self, event):
        hole = self.hole_at(event.position())
        if hole != self._hover:
            self._hover = hole
            self.setCursor(Qt.CursorShape.ArrowCursor if hole is None else Qt.CursorShape.PointingHandCursor)
            self.update()

    def leaveEvent(self, event):
        self._hover = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        rect, image = self.picture_rect(), self._image()
        if image is not None:
            painter.drawImage(rect, image)
        painter.save()
        painter.translate(rect.topLeft())
        painter.scale(rect.width() / self._maze_size[0], rect.height() / self._maze_size[1])
        for hole, outline in enumerate(self._outlines):
            flashing = self._flash is not None and self._flash[0] == hole
            if not (self.show_maze or flashing or hole == self._hover):
                continue
            color = ESCAPE if hole == self.escape_hole else VISITED if hole in self.visited else UNVISITED
            wide = hole == self._hover or hole == self.escape_hole
            painter.setBrush(self._flash[1] if flashing else Qt.BrushStyle.NoBrush)
            for pen_color, pen_width in ((QColor(0, 0, 0, 150), 5 if wide else 3.5), (color, 3 if wide else 1.6)):
                pen = QPen(pen_color, pen_width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawPolygon(outline)
                painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.restore()
        if self._hover is not None:
            self._draw_hint(painter, rect)

    def _draw_hint(self, painter, rect):
        """Name the hole under the pointer, on the side away from the platform and the mouse."""
        text, color = self.hint(self._hover)
        if not text:
            return
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        size = painter.fontMetrics().size(0, text)
        width, height = size.width() + 14, size.height() + 6
        outward = self.centers[self._hover] - self.centers.mean(axis=0)
        outward = outward / max(np.linalg.norm(outward), 1e-9)
        distance = (self.radii[self._hover] * rect.width() / self._maze_size[0] + 8
                    + abs(outward[0]) * width / 2 + abs(outward[1]) * height / 2)
        center = self.to_widget(self.centers[self._hover])
        box = QRectF(center.x() + outward[0] * distance - width / 2,
                     center.y() + outward[1] * distance - height / 2, width, height)
        box.moveLeft(min(max(box.left(), 0), max(self.width() - width, 0)))
        box.moveTop(min(max(box.top(), 0), max(self.height() - height, 0)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 24, 30, 225))
        painter.drawRoundedRect(box, 5, 5)
        painter.setPen(QColor(color))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class ErrorAnnotator(VideoPlayer):
    """Click each hole the mouse visits; the errors are named and counted automatically."""

    TIMING_FAILED = "Frame timing unavailable; visits cannot be marked."

    def __init__(self, video_path, maze, escape_hole, *, start_frame=None, end_frame=None, frame_rate=None,
                 frame_rate_mode=None, max_trial_duration=None, visits=None, save=None):
        self.maze, self.escape_hole = maze, int(escape_hole)
        self._requested_trial = (start_frame, end_frame)
        self.trial = None  # First and last frame, known once the frame times are.
        self.visits = []
        self._save = save
        self._changed = False
        self._last_playing_frame = None
        super().__init__(video_path, frame_rate, frame_rate_mode, max_trial_duration)
        if visits is not None and len(visits):
            holes = self.canvas.nearest_holes(visits[["X", "Y"]].to_numpy(dtype=float))
            self.visits = [Visit(int(frame), int(hole), i)
                           for i, (frame, hole) in enumerate(zip(visits["Frame"], holes))]
        self._refresh()

    # --- window -----------------------------------------------------------------------------

    def initUI(self):
        self.videoWidget = self.canvas = MazeCanvas(self.maze, self.escape_hole)
        self.canvas.hint = self._hint
        self.canvas.holeClicked.connect(self.mark_visit)
        self.canvas.missed.connect(lambda: self._say("Click on a hole to mark a visit."))
        self.canvas.doubleClicked.connect(lambda: self._say("Double click: counted once."))
        self._create_player(self.canvas.videoSink())
        self.player.playbackStateChanged.connect(self._playback_state_changed)
        self._create_timeline()
        self.trialLabel = QLabel()
        self.trialLabel.setAlignment(Qt.AlignmentFlag.AlignRight)

        self._create_playback_buttons()
        self.startButton = QPushButton("Trial start")
        self.startButton.setToolTip("Go to the first frame of the marked trial (Home)")
        self.startButton.clicked.connect(self.go_to_start)
        self.speedBox = QComboBox()
        for speed in SPEEDS:
            self.speedBox.addItem(f"{speed:g}×", speed)
        self.speedBox.setCurrentIndex(SPEEDS.index(1.0))
        self.speedBox.setToolTip("Playback speed (Up and Down arrows)")
        self.speedBox.currentIndexChanged.connect(self._set_speed)
        self.mazeBox = QCheckBox("Show maze")
        self.mazeBox.setToolTip("Holes can still be clicked while the maze is hidden (M)")
        self.mazeBox.setChecked(True)
        self.mazeBox.toggled.connect(self._show_maze)
        controls = QHBoxLayout()
        for widget in (self.playButton, self.minusFrameButton, self.plusFrameButton, self.startButton,
                       QLabel("Speed"), self.speedBox, self.mazeBox):
            controls.addWidget(widget)
        controls.addStretch()

        self.countLabels = {}
        counts = QGridLayout()
        for row, name in enumerate(("Reference_error", "Working_error", "Repetitive_error")):
            symbol, text, _color = KINDS[name]
            number = self.countLabels[name] = QLabel("0")
            number.setStyleSheet("font-size: 22px; font-weight: bold;")
            number.setAlignment(Qt.AlignmentFlag.AlignRight)
            counts.addWidget(QLabel(f"{symbol}  {text}s"), row, 0)
            counts.addWidget(number, row, 1)
        self.escapeLabel = QLabel()
        self.escapeLabel.setWordWrap(True)
        self.visitTable = QTableWidget(0, 3)
        self.visitTable.setHorizontalHeaderLabels(["Time (s)", "Hole", "Counted as"])
        self.visitTable.verticalHeader().setVisible(False)
        self.visitTable.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.visitTable.setColumnWidth(0, 70)
        self.visitTable.setColumnWidth(1, 50)
        self.visitTable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.visitTable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.visitTable.setToolTip("Click a visit to go to its frame")
        self.visitTable.cellClicked.connect(self._go_to_visit)
        self.undoButton = QPushButton("Undo last click")
        self.undoButton.setToolTip("Ctrl+Z")
        self.undoButton.clicked.connect(self.undo)
        self.deleteButton = QPushButton("Delete selected")
        self.deleteButton.setToolTip("Delete")
        self.deleteButton.clicked.connect(self.delete_selected)
        edits = QHBoxLayout()
        edits.addWidget(self.undoButton)
        edits.addWidget(self.deleteButton)

        self.doneButton = QPushButton("Done")
        self.doneButton.setToolTip("Save this video's counts and go to the next video")
        self.doneButton.clicked.connect(self.finish_and_close)
        self.skipButton = QPushButton("Skip video")
        self.skipButton.clicked.connect(self.reject)
        self.abortButton = QPushButton("Abort labeling")
        self.abortButton.setToolTip("Stop here; videos already saved are kept.")
        self.abortButton.clicked.connect(self.abort_labeling)
        closing = QHBoxLayout()
        for button in (self.doneButton, self.skipButton, self.abortButton):
            closing.addWidget(button)

        side = QVBoxLayout()
        side.addLayout(counts)
        side.addWidget(self.escapeLabel)
        side.addWidget(self.visitTable, stretch=1)
        side.addLayout(edits)
        side.addLayout(closing)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(330)
        positions = QHBoxLayout()
        positions.addWidget(self.frameLabel)
        positions.addWidget(self.trialLabel)
        self.messageLabel = QLabel(
            "Click a hole each time the mouse visits it, and the escape hole when it finds that.")
        self.messageLabel.setWordWrap(True)
        left = QVBoxLayout()
        left.addWidget(self.canvas, stretch=1)
        left.addWidget(self.slider)
        left.addLayout(positions)
        left.addWidget(self.previewNote)
        left.addWidget(self.messageLabel)
        left.addLayout(controls)
        layout = QHBoxLayout(self)
        layout.addLayout(left, stretch=1)
        layout.addWidget(panel)
        # Keep the keyboard shortcuts working whatever was clicked last.
        for widget in (self.slider, self.speedBox, self.mazeBox, self.visitTable, *self.findChildren(QPushButton)):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.resize(1240, 760)

    def _timed_buttons(self):
        return [self.startButton, *super()._timed_buttons()]

    def _show_playback(self):
        self.canvas.show_playback()

    def _show_still_frame(self, image):
        self.canvas.show_still(image)

    def _clear_still_frame(self):
        self.canvas.clear()

    def _reset_marks(self):
        self.trial = None

    def _say(self, text):
        self.messageLabel.setText(text)

    def keyPressEvent(self, event):
        key, control = event.key(), event.modifiers() & Qt.KeyboardModifier.ControlModifier
        actions = {
            Qt.Key.Key_Space: self.toggle_play, Qt.Key.Key_Home: self.go_to_start,
            Qt.Key.Key_Up: lambda: self._change_speed(1), Qt.Key.Key_Down: lambda: self._change_speed(-1),
            Qt.Key.Key_M: self.mazeBox.toggle, Qt.Key.Key_Delete: self.delete_selected,
        }
        if control and key == Qt.Key.Key_Z:
            self.undo()
        elif not control and key in actions:
            actions[key]()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # --- playback ---------------------------------------------------------------------------

    def _apply_timing(self, generation, timing, error):
        super()._apply_timing(generation, timing, error)
        if generation != self._timing_generation or error:
            return
        try:
            first, last, _count = workflow._normalize_frame_range(
                Path(self.video_path), *self._requested_trial, fps=self.frame_rate,
                max_trial_duration=self.max_trial_duration, timing=self.timing)
        except (OSError, ValueError) as exc:
            self._set_timing_ready(False)
            self._say("Visits cannot be marked.")
            QMessageBox.critical(self, "Trial Not Usable", str(exc))
            return
        self.trial = first, last
        self._refresh()
        self.go_to_start()

    def go_to_start(self):
        if self.trial is not None:
            self._go_to(self.trial[0])

    def _go_to(self, frame):
        self.player.pause()
        self.show_frame(frame)
        self._position_changed()

    def _playback_state_changed(self, state):
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.playButton.setText("Pause" if playing else "Play")
        if not playing:
            self._last_playing_frame = None

    def _set_speed(self, _index=None):
        self.player.setPlaybackRate(self.speedBox.currentData())

    def _change_speed(self, step):
        self.speedBox.setCurrentIndex(min(len(SPEEDS) - 1, max(0, self.speedBox.currentIndex() + step)))

    def _show_maze(self, shown):
        self.canvas.show_maze = shown
        self.canvas.update()

    def update_slider(self, position):
        super().update_slider(position)
        self._position_changed()

    def update_displayed_frame(self, frame):
        super().update_displayed_frame(frame)
        if frame.isValid():
            self._position_changed()

    def _update_step_label(self):
        super()._update_step_label()
        self._position_changed()

    def _position_changed(self):
        """Show the trial time, and pause when playback reaches the end of the trial."""
        if self.trial is None or not self._timing_ready:
            return
        frame, (first, last) = self.current_frame(), self.trial
        self.trialLabel.setText(
            f"Trial time: {self.timing.elapsed(first, frame):.1f} of {self.timing.elapsed(first, last):.1f} s"
            if first <= frame <= last else "Before the trial" if frame < first else "After the trial")
        if self.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState or self._frame_preview_active:
            return
        previous, self._last_playing_frame = self._last_playing_frame, frame
        if previous is not None and previous < last <= frame:
            self._go_to(last)
            self._say("End of the marked trial. Click Done to save, or go back to check.")

    # --- visits -----------------------------------------------------------------------------

    def named_visits(self) -> list[tuple[Visit, str]]:
        """Every visit in order of time, with what it counts as."""
        self.visits.sort(key=lambda visit: (visit.frame, visit.serial))
        first, last = self.trial or (0, np.inf)
        inside = [first <= visit.frame <= last for visit in self.visits]
        kinds = iter(classify_visits(
            [visit.hole for visit, kept in zip(self.visits, inside) if kept], self.escape_hole))
        named, found = [], False
        for visit, kept in zip(self.visits, inside):
            kind = next(kinds) if kept else "Outside_trial"
            if kind is None:
                kind = "Not_counted" if found else "Escape_hole"
                found = True
            named.append((visit, kind))
        return named

    def scores(self) -> dict[str, float]:
        """The counts and the time to find the escape hole (infinity if never found)."""
        named = self.named_visits()
        found = next((visit.frame for visit, kind in named if kind == "Escape_hole"), None)
        return {
            **{name: sum(kind == name for _visit, kind in named) for name in self.countLabels},
            "Time_to_find_escape_box": (
                np.inf if found is None else float(self.timing.elapsed(self.trial[0], found))),
        }

    def visit_table(self) -> pd.DataFrame:
        """The visits as saved. Positions allow the visits to be read back after a new maze fit."""
        first = self.trial[0]
        return pd.DataFrame([{
            "Frame": visit.frame, "Trial_time_seconds": round(float(
                self.timing.seconds_at_frame(visit.frame) - self.timing.seconds_at_frame(first)), 3),
            "Hole": visit.hole, "X": round(self.canvas.centers[visit.hole][0], 1),
            "Y": round(self.canvas.centers[visit.hole][1], 1), "Counted_as": kind,
        } for visit, kind in self.named_visits()],
            columns=["Frame", "Trial_time_seconds", "Hole", "X", "Y", "Counted_as"])

    def _hint(self, hole):
        """What a click on *hole* would count as at the current position."""
        if self.trial is None or not self._timing_ready:
            return "", "#ffffff"
        frame = self.current_frame()
        if not self.trial[0] <= frame <= self.trial[1]:
            kind = "Outside_trial"
        else:
            earlier = [visit.hole for visit, name in self.named_visits()
                       if visit.frame <= frame and name != "Outside_trial"]
            kind = classify_visits([*earlier, hole], self.escape_hole)[-1] or (
                "Not_counted" if self.escape_hole in earlier else "Escape_hole")
        symbol, text, color = KINDS[kind]
        return f"Hole {hole}: {symbol} {text}", color

    def mark_visit(self, hole):
        """Record a visit to *hole* at the frame on screen."""
        if self.trial is None or not self._timing_ready:
            self._say("Frame times are still loading. Try again in a moment.")
            return
        frame = self._frame_to_mark()
        if frame is None:
            return
        if not self.trial[0] <= frame <= self.trial[1]:
            self._say("This frame is outside the marked trial, so the click was not counted.")
            return
        if any(visit.frame == frame and visit.hole == hole for visit in self.visits):
            self._say(f"Hole {hole} is already marked at this frame.")
            return
        visit = Visit(frame, hole, max((visit.serial for visit in self.visits), default=-1) + 1)
        self.visits.append(visit)
        self._changed = True
        self._refresh()
        kind = next(kind for other, kind in self.named_visits() if other is visit)
        symbol, text, color = KINDS[kind]
        self.canvas.flash(hole, color)
        self._say(f"Hole {hole}: {symbol} {text}")

    def undo(self):
        """Remove the visit that was marked last."""
        if self.visits:
            self._remove([max(self.visits, key=lambda visit: visit.serial)])

    def delete_selected(self):
        rows = {index.row() for index in self.visitTable.selectedIndexes()}
        self._remove([self.visits[row] for row in rows])

    def _remove(self, visits):
        if not visits:
            return
        self.visits = [visit for visit in self.visits if visit not in visits]
        self._changed = True
        self._refresh()
        self._say("Removed: " + ", ".join(f"hole {visit.hole}" for visit in visits))

    def _go_to_visit(self, row, _column=0):
        if self._timing_ready:
            self._go_to(self.visits[row].frame)

    def _refresh(self):
        """Update the counts, the list and the hole colors after any change."""
        named = self.named_visits()
        for name, label in self.countLabels.items():
            label.setText(str(sum(kind == name for _visit, kind in named)))
        first = self.trial[0] if self.trial else 0

        def seconds(frame):
            return f"{self.timing.seconds_at_frame(frame) - self.timing.seconds_at_frame(first):.1f}"

        found = next((visit.frame for visit, kind in named if kind == "Escape_hole"), None)
        ready = self.trial is not None
        self.escapeLabel.setText(
            "●  Escape hole not found yet" if found is None or not ready
            else f"●  Escape hole found at {seconds(found)} s")
        self.visitTable.clearSelection()
        self.visitTable.setRowCount(len(named))
        for row, (visit, kind) in enumerate(named):
            symbol, text, _color = KINDS[kind]
            for column, value in enumerate((seconds(visit.frame) if ready else "…", str(visit.hole),
                                            f"{symbol} {text.split(' (')[0]}")):
                item = QTableWidgetItem(value)
                item.setToolTip(text)
                self.visitTable.setItem(row, column, item)
        self.visitTable.scrollToBottom()
        self.canvas.visited = {visit.hole for visit, kind in named if kind != "Outside_trial"}
        self.canvas.update()

    # --- saving and closing -------------------------------------------------------------------

    def _save_visits(self) -> bool:
        """Save the counts; ``False`` if the user goes back or the file cannot be written."""
        if self.trial is None or not self._timing_ready:
            return False
        scores = self.scores()
        if np.isinf(scores["Time_to_find_escape_box"]):
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Escape Hole Not Marked")
            box.setText("You haven't clicked the escape hole. Did the mouse never visit it?")
            box.setInformativeText("All marked visits then count as errors, up to the end of the trial.")
            never = box.addButton("It never did: save", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(box.addButton("Keep annotating", QMessageBox.ButtonRole.RejectRole))
            box.exec()
            if box.clickedButton() is not never:
                return False
        if self._save is not None:
            try:
                self._save(self.visit_table(), scores)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Not Saved", f"{exc}\n\nIf the file is open in another program, such as "
                                                        "Excel, close it there and click Done again.")
                return False
        self.result, self._changed = scores, False
        return True

    def _settle_changes(self) -> bool:
        """Offer to save before closing. ``False`` keeps the window open."""
        if not self._changed:
            return True
        self.player.pause()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Unsaved Visits")
        box.setText("Save the visits you marked in this video?")
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is save:
            return self._save_visits()
        self._changed = box.clickedButton() is not discard
        return not self._changed

    def finish_and_close(self):
        self.player.pause()
        if self._save_visits():
            super().reject()

    def reject(self):
        if self._settle_changes():
            super().reject()

    def abort_labeling(self):
        if self._settle_changes():
            self.aborted = True
            super().reject()

    def closeEvent(self, event):
        event.ignore()  # reject() hides the window, unless the user cancels.
        self.reject()


def annotate_visits(video_path, maze, escape_hole, *, start_frame=None, end_frame=None, frame_rate=None,
                    frame_rate_mode=None, max_trial_duration=None, visits=None, save=None):
    """Open the annotation window for one video and return its hand scores.

    Parameters
    ----------
    video_path:
        Video to annotate.
    maze:
        Its fitted maze (``maze_registration_core.load_registration_json``).
    escape_hole:
        Number of the escape hole.
    start_frame, end_frame:
        The marked trial. Visits outside it are not counted.
    frame_rate, frame_rate_mode, max_trial_duration:
        The project's settings, so frames and the time limit match the analysis.
    visits:
        Table of visits saved earlier, to continue from. They are matched to
        the holes of *maze* by position, so they survive a new maze fit.
    save:
        Called as ``save(visits, scores)`` when the user saves. If it raises
        ``OSError`` or ``ValueError``, the message is shown and the window
        stays open.

    Returns
    -------
    dict or None
        ``Reference_error``, ``Working_error``, ``Repetitive_error`` and
        ``Time_to_find_escape_box`` (seconds, infinity if never found), or
        ``None`` if nothing was saved.

    Raises
    ------
    LabelingAborted
        If **Abort labeling** was clicked.
    """
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
    window = ErrorAnnotator(
        str(video_path), maze, escape_hole, start_frame=start_frame, end_frame=end_frame, frame_rate=frame_rate,
        frame_rate_mode=frame_rate_mode, max_trial_duration=max_trial_duration, visits=visits, save=save)
    window.setModal(True)
    window.exec()
    if window.aborted:
        raise LabelingAborted("Error annotation aborted by user")
    return window.result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python error_annotator.py path/to/project")
    workflow.annotate_errors(sys.argv[1])
