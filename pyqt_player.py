import os
import sys
import threading
import time
from pathlib import Path

import workflow
from frame_preview import FramePreviewWorker, can_preview
from project_config import LabelingAborted, positive_float, probability
from video_timing import VideoTiming, load_video_timing

# Some Linux systems require additional configuration to initialise the
# XCB OpenGL backend.  When the variable below is not set Qt may fail to
# create a window unless the user manually exports it.  To make the
# behaviour more robust we set a sensible default here before importing
# any Qt modules.  We also fall back to the "offscreen" platform plugin in
# headless environments so that the application can be constructed
# without an X server.
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_XCB_GL_INTEGRATION", "none")
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import (
    QApplication, QDialog, QPushButton, QVBoxLayout, QLabel,
    QFileDialog, QSlider, QHBoxLayout, QSizePolicy, QMessageBox,
    QStackedWidget, QCheckBox,
)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtCore import QEventLoop, QTimer, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap

# Force the use of software OpenGL where the native backend is
# unavailable which helps avoid errors such as "Could not initialize
# GLX" on certain Linux setups.
if sys.platform.startswith("linux") and QApplication.instance() is None:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL, True)


def _rgb_to_qimage(rgb):
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class _FramePreviewLabel(QLabel):
    """Aspect-preserving frame display used during exact frame-by-frame stepping."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source_pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(1, 1)
        self.setStyleSheet("background-color: black;")

    def set_frame_image(self, image):
        self._source_pixmap = QPixmap.fromImage(image) if image is not None else None
        self._update_scaled_pixmap()

    def clear_frame(self):
        self._source_pixmap = None
        self.clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self):
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        size = self.size()
        if size.width() <= 0 or size.height() <= 0:
            return
        scaled = self._source_pixmap.scaled(
            size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class VideoPlayer(QDialog):
    """Frame-accurate playback and stepping, shared by the trial marker and the error annotator."""

    _timing_loaded = pyqtSignal(int, object, str)
    # generation, requested frame, delivered frame, RGB array or None, error
    _preview_delivered = pyqtSignal(int, int, int, object, str)
    _preview_note = pyqtSignal(int, str)
    _preview_settled = pyqtSignal()
    PREVIEW_WAIT_MS = 10000
    TIMING_FAILED = "Frame timing unavailable; trial bounds cannot be saved."

    def __init__(self, video_path=None, frame_rate=None, frame_rate_mode=None, max_trial_duration=None):
        super().__init__()
        self.video_path = video_path
        self._frame_rate_override = frame_rate
        self._frame_rate_mode_override = frame_rate_mode
        self._max_trial_duration_override = max_trial_duration
        settings = self._configured_settings(video_path)
        self.frame_rate = positive_float(settings["video_fps"], "video_fps")
        self._read_settings(settings)
        self.timing = VideoTiming(fps=self.frame_rate)
        self._timing_ready = True
        self._timing_generation = 0
        self._preview = None
        self._frame_preview_active = False
        self._step_frame = None
        self._shown_frame = None
        self._step_observed_player_pos = None
        self._waiting_for_preview = False
        self.aborted = False
        self.initUI()
        self._timing_loaded.connect(self._apply_timing)
        self._preview_delivered.connect(self._show_preview_frame)
        self._preview_note.connect(self._show_preview_note)
        if self.video_path:
            self.load_video(preload=True)
        # For result storage
        self.result = None

    def _configured_settings(self, video_path):
        project_dir = Path(video_path).resolve().parent if video_path else Path.cwd()
        config = (
            workflow.load_project_config(project_dir)
            if (project_dir / workflow.CONFIG_FILE).exists()
            else workflow.load_default_config()
        )
        if self._frame_rate_override is not None:
            config["video_fps"] = self._frame_rate_override
        if self._frame_rate_mode_override is not None:
            config["frame_rate_mode"] = self._frame_rate_mode_override
        if self._max_trial_duration_override is not None:
            config["max_trial_duration"] = self._max_trial_duration_override
        return config

    def _read_settings(self, settings):
        """Take what this window needs from the settings of the video being opened."""
        self.max_trial_duration = positive_float(settings["max_trial_duration"], "max_trial_duration")

    def frame_at_position(self, milliseconds):
        if not self._timing_ready:
            raise RuntimeError("Frame timestamps are not ready")
        return self.timing.frame_at_seconds(milliseconds / 1000 - self.timing.playback_offset)

    def _player_current_frame(self):
        if self.timing.frame_count is not None:
            displayed = self.videoWidget.videoSink().videoFrame()
            if displayed.isValid() and displayed.startTime() >= 0:
                return self.frame_at_position(displayed.startTime() / 1000)
        return self.frame_at_position(self.player.position())

    def current_frame(self):
        if (
            self._frame_preview_active
            and self._step_frame is not None
            and self.player.position() == self._step_observed_player_pos
        ):
            return self._step_frame
        return self._player_current_frame()

    def _exit_frame_preview(self):
        self._frame_preview_active = False
        self._step_frame = None
        self._shown_frame = None
        self._step_observed_player_pos = None
        self._show_playback()
        self._preview_settled.emit()

    def _start_frame_preview(self, file_path):
        if not can_preview(file_path):
            return
        generation = self._timing_generation

        def deliver(requested, index, rgb, error):
            self._preview_delivered.emit(generation, requested, index, rgb, error)

        def note(text):
            self._preview_note.emit(generation, text)

        self._preview = FramePreviewWorker(file_path, deliver, note)

    def _close_frame_preview(self):
        if self._preview is not None:
            self._preview.stop()
            self._preview = None
        self._clear_still_frame()
        self._show_preview_note(self._timing_generation, "")
        self._exit_frame_preview()

    def _preview_pending(self):
        """True while a stepped frame is the marking position but is not on screen yet."""
        return (
            self._frame_preview_active
            and self._step_frame is not None
            and self._shown_frame != self._step_frame
            and self.player.position() == self._step_observed_player_pos
        )

    def _wait_for_preview(self):
        """Let a stepped frame reach the screen before it is marked."""
        if not self._preview_pending():
            return True
        if self._waiting_for_preview:
            return False
        self._waiting_for_preview = True
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        self._preview_settled.connect(loop.quit)
        deadline = time.monotonic() + self.PREVIEW_WAIT_MS / 1000
        try:
            while self._preview_pending() and time.monotonic() < deadline:
                timer.start(max(1, int((deadline - time.monotonic()) * 1000)))
                loop.exec()
        finally:
            timer.stop()
            self._preview_settled.disconnect(loop.quit)
            self._waiting_for_preview = False
        return not self._preview_pending()

    def _update_step_label(self):
        if self._step_frame is None:
            return
        loading = self._shown_frame != self._step_frame
        self.frameLabel.setText(f"Frame: {self._step_frame}" + (" (loading…)" if loading else ""))

    def _show_preview_frame(self, generation, requested, index, rgb, error):
        if generation != self._timing_generation or not self._frame_preview_active:
            return
        if error:
            if requested == self._step_frame:
                # The player is already at this frame's time; fall back to it.
                self._exit_frame_preview()
                self.frameLabel.setText(f"Frame preview unavailable: {error}")
            return
        if requested == self._step_frame and index != requested:
            # The request was past the last frame; stay on the last one.
            self._step_frame = index
            self._sync_player_to_step()
        self._show_still_frame(_rgb_to_qimage(rgb))
        self._shown_frame = index
        self._update_step_label()
        if index == self._step_frame:
            self._preview_settled.emit()

    def _show_preview_note(self, generation, text):
        if generation != self._timing_generation:
            return
        self.previewNote.setText(text)
        self.previewNote.setVisible(bool(text))

    def update_displayed_frame(self, frame):
        if self._frame_preview_active:
            return
        if self._timing_ready and self.timing.frame_count is not None and frame.isValid() and frame.startTime() >= 0:
            self._step_frame = None
            self._step_observed_player_pos = None
            self.frameLabel.setText(f"Frame: {self.frame_at_position(frame.startTime() / 1000)}")

    # The windows built on this class arrange these parts and add their own controls.

    def initUI(self):
        raise NotImplementedError

    def _show_playback(self):
        """Show the playing video instead of a stepped frame."""
        raise NotImplementedError

    def _show_still_frame(self, image):
        """Show a stepped frame, given as an upright ``QImage``."""
        raise NotImplementedError

    def _clear_still_frame(self):
        raise NotImplementedError

    def _reset_marks(self):
        """Forget what was marked, before another video is loaded."""
        raise NotImplementedError

    def _timed_buttons(self):
        """Buttons that need frame times, disabled until these are known."""
        return [self.minusFrameButton, self.plusFrameButton, self.doneButton]

    def _create_player(self, output):
        """Create the player, showing its frames in *output*: a video widget or video sink.

        ``self.videoWidget`` must exist and have a ``videoSink()``.
        """
        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoOutput(output)
        self.player.durationChanged.connect(self.update_slider_range)
        self.player.positionChanged.connect(self.update_slider)
        self.videoWidget.videoSink().videoFrameChanged.connect(self.update_displayed_frame)

    def _create_timeline(self):
        """Create the slider, the frame number and the note about approximate previews."""
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self.set_position)
        self.frameLabel = QLabel("Frame: 0")
        self.previewNote = QLabel()
        self.previewNote.setWordWrap(True)
        self.previewNote.setStyleSheet("color: #a15c00;")
        self.previewNote.setVisible(False)

    def _create_playback_buttons(self):
        self.playButton = QPushButton("Play")
        self.playButton.clicked.connect(self.toggle_play)
        # Step using the configured video clock with exact frame preview.
        self.minusFrameButton = QPushButton("-1 Frame")
        self.minusFrameButton.setToolTip("Step back one frame (Left arrow)")
        self.minusFrameButton.clicked.connect(self.minus_one_frame)
        self.plusFrameButton = QPushButton("+1 Frame")
        self.plusFrameButton.setToolTip("Step forward one frame (Right arrow)")
        self.plusFrameButton.clicked.connect(self.plus_one_frame)
        for button in (self.minusFrameButton, self.plusFrameButton):
            button.setAutoRepeat(True)
            button.setAutoRepeatDelay(350)
            button.setAutoRepeatInterval(80)

    def keyPressEvent(self, event):
        if self._timing_ready:
            if event.key() == Qt.Key.Key_Left:
                self.minus_one_frame()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Right:
                self.plus_one_frame()
                event.accept()
                return
        super().keyPressEvent(event)

    def load_video(self, preload=False):
        if preload and self.video_path:
            file_path = self.video_path
        else:
            file_path, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.m4v)")
        if file_path:
            self._close_frame_preview()
            settings = self._configured_settings(file_path)
            self._timing_generation += 1
            self.frame_rate = positive_float(settings["video_fps"], "video_fps")
            self._read_settings(settings)
            self.timing = VideoTiming(fps=self.frame_rate)
            self.video_path = file_path
            self._start_frame_preview(file_path)
            self._reset_marks()
            self.result = None
            self.aborted = False
            self._set_timing_ready(False)
            self.frameLabel.setText("Preparing frame-accurate controls; playback and scrubbing are available.")
            self.player.setSource(QUrl.fromLocalFile(file_path))
            self.playButton.setText("Play")
            self.setWindowTitle(os.path.basename(file_path))
            if settings["frame_rate_mode"] == "constant":
                # The configured FPS needs no timestamp scan.
                self._apply_timing(self._timing_generation, load_video_timing(file_path, settings), "")
            else:
                threading.Thread(target=self._load_timing,
                                 args=(self._timing_generation, file_path, settings), daemon=True).start()

    def _set_timing_ready(self, ready):
        self._timing_ready = ready
        for button in self._timed_buttons():
            button.setEnabled(ready)

    def _load_timing(self, generation, file_path, settings):
        # Only read timestamps on this worker. Qt updates stay on the GUI thread.
        try:
            timing, error = load_video_timing(file_path, settings), ""
        except Exception as exc:
            timing, error = None, str(exc) or type(exc).__name__
        try:
            self._timing_loaded.emit(generation, timing, error)
        except RuntimeError:
            pass  # The dialog/application may have been destroyed while loading.

    def _apply_timing(self, generation, timing, error):
        if generation != self._timing_generation:
            return  # Ignore an earlier video or a dialog that has been closed.
        if error:
            self.frameLabel.setText(self.TIMING_FAILED)
            QMessageBox.critical(self, "Video Timing Failed", error)
            return
        self.timing = timing
        self._set_timing_ready(True)
        self.update_slider(self.player.position())

    def abort_labeling(self):
        self.aborted = True
        self.result = None
        self.reject()

    def reject(self):
        self._timing_generation += 1
        self._close_frame_preview()
        self.player.stop()
        self.player.setSource(QUrl())
        super().reject()

    def closeEvent(self, event):
        self._timing_generation += 1
        self._close_frame_preview()
        self.player.stop()
        self.player.setSource(QUrl())
        super().closeEvent(event)

    def toggle_play(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.playButton.setText("Play")
        else:
            if self._frame_preview_active and self._step_frame is not None and self._timing_ready:
                pos = self.timing.milliseconds_at_frame(self._step_frame)
                duration = self.player.duration()
                if duration and duration > 0:
                    pos = min(duration, pos)
                self.player.setPosition(pos)
            self._exit_frame_preview()
            self.player.play()
            self.playButton.setText("Pause")

    def _frame_to_mark(self):
        """The frame on screen, after any stepped frame still decoding has arrived."""
        if not self._wait_for_preview():
            if self._step_frame is not None:
                self.frameLabel.setText(f"Frame: {self._step_frame} is still loading; mark it again once it appears.")
            return None
        return self.current_frame()

    def update_slider(self, position):
        if self._frame_preview_active:
            # Keep track of QMediaPlayer's async seek settling without letting
            # keyframe-snapped signals overwrite the exact stepped frame.
            self._step_observed_player_pos = self.player.position()
            return
        self._step_frame = None
        self._step_observed_player_pos = None
        self.slider.setValue(position)
        if self._timing_ready:
            frame_number = self.current_frame()
            self.frameLabel.setText(f"Frame: {frame_number}")

    def update_slider_range(self, duration):
        self.slider.setRange(0, duration)

    def set_position(self, position):
        self._exit_frame_preview()
        if self.timing.frame_count is not None:
            position = self.timing.milliseconds_at_frame(self.frame_at_position(position))
            duration = self.player.duration()
            if duration and duration > 0:
                position = min(duration, position)
        self.player.setPosition(position)

    def _sync_player_to_step(self):
        pos = self.timing.milliseconds_at_frame(self._step_frame)
        duration = self.player.duration()
        if duration and duration > 0:
            pos = min(duration, pos)
        was_blocked = self.slider.blockSignals(True)
        try:
            if self.slider.maximum() < pos and duration and duration > 0:
                self.slider.setRange(0, duration)
            self.slider.setValue(pos)
        finally:
            self.slider.blockSignals(was_blocked)
        self.player.setPosition(pos)
        self._step_observed_player_pos = self.player.position()

    def _step_by(self, delta):
        if not self._timing_ready:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.playButton.setText("Play")

        observed_pos = self.player.position()
        if (
            self._step_frame is not None
            and self._step_observed_player_pos is not None
            and observed_pos == self._step_observed_player_pos
        ):
            base_frame = self._step_frame
        else:
            base_frame = self._player_current_frame()

        self.show_frame(base_frame + delta)

    def show_frame(self, frame):
        """Go to an exact frame; its image follows from the background decoder."""
        frame = max(0, frame)
        frame_count = self.timing.frame_count
        if frame_count is None and self._preview is not None:
            frame_count = self._preview.frame_count
        if frame_count:
            frame = min(frame, frame_count - 1)

        # The target frame updates at once; its image follows from the
        # background decoder, so rapid clicks are never lost or queued.
        self._step_frame = frame
        if self._preview is not None:
            self._frame_preview_active = True
            self._update_step_label()
            self._preview.request(frame)
        self._sync_player_to_step()

    def minus_one_frame(self):
        self._step_by(-1)

    def plus_one_frame(self):
        self._step_by(1)

class VideoMarker(VideoPlayer):
    """Mark the first and last frame of a trial, and whether the mouse escaped."""

    def __init__(self, video_path=None, frame_rate=None, frame_rate_mode=None, escaped=None,
                 max_trial_duration=None, mouse_escaped_autocheck_fraction=None):
        # Initial state of the escape checkbox; not recorded yet means unticked.
        self._initial_escaped = bool(escaped)
        self._autocheck_fraction_override = mouse_escaped_autocheck_fraction
        self.escaped = None
        super().__init__(video_path, frame_rate, frame_rate_mode, max_trial_duration)

    def _read_settings(self, settings):
        super()._read_settings(settings)
        name = "mouse_escaped_autocheck_fraction"
        # A trial marked shorter than this fraction of max_trial_duration most likely
        # ended because the mouse went in, so the escape checkbox is ticked for it.
        self.autocheck_fraction = probability(
            settings[name] if self._autocheck_fraction_override is None else self._autocheck_fraction_override,
            name)

    def initUI(self):
        layout = QVBoxLayout()
        self.videoStack = QStackedWidget()
        self.videoStack.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.videoWidget = QVideoWidget()
        self.videoWidget.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.framePreviewLabel = _FramePreviewLabel()
        self.videoStack.addWidget(self.videoWidget)
        self.videoStack.addWidget(self.framePreviewLabel)
        self.videoStack.setCurrentWidget(self.videoWidget)

        self._create_player(self.videoWidget)
        layout.addWidget(self.videoStack, stretch=5)

        self._create_timeline()
        layout.addWidget(self.slider, stretch=1)
        layout.addWidget(self.frameLabel)
        layout.addWidget(self.previewNote)

        self.escapedCheckBox = QCheckBox("Mouse entered the escape box")
        # clicked reports the user's own changes only, not setChecked().
        self.escapedCheckBox.clicked.connect(self._escaped_checkbox_clicked)
        self._reset_escaped_checkbox()
        layout.addWidget(self.escapedCheckBox)

        btn_layout = QHBoxLayout()
        self._create_playback_buttons()
        btn_layout.addWidget(self.playButton)

        self.startButton = QPushButton("Set Start")
        self.startButton.clicked.connect(self.set_start)
        btn_layout.addWidget(self.startButton)

        btn_layout.addWidget(self.minusFrameButton)
        btn_layout.addWidget(self.plusFrameButton)

        self.endButton = QPushButton("Set End")
        self.endButton.clicked.connect(self.set_end)
        btn_layout.addWidget(self.endButton)

        self.doneButton = QPushButton("Done")
        self.doneButton.clicked.connect(self.finish_and_close)
        btn_layout.addWidget(self.doneButton)

        self.abortButton = QPushButton("Abort labeling")
        self.abortButton.setToolTip("Stop labeling remaining videos; previously saved bounds are kept.")
        self.abortButton.setAutoDefault(False)
        self.abortButton.setDefault(False)
        self.abortButton.clicked.connect(self.abort_labeling)
        btn_layout.addWidget(self.abortButton)
        layout.addLayout(btn_layout)

        self.start_frame = None
        self.end_frame = None
        self.setLayout(layout)
        self.setWindowTitle("Video Marker")
        self.resize(800, 600)
        self.setMinimumSize(800, 600)

    def _show_playback(self):
        if self.videoStack.currentWidget() is not self.videoWidget:
            self.videoStack.setCurrentWidget(self.videoWidget)

    def _show_still_frame(self, image):
        self.framePreviewLabel.set_frame_image(image)
        self.videoStack.setCurrentWidget(self.framePreviewLabel)

    def _clear_still_frame(self):
        self.framePreviewLabel.clear_frame()

    def _reset_marks(self):
        self.start_frame = self.end_frame = None
        self._reset_escaped_checkbox()

    def _timed_buttons(self):
        return [self.startButton, self.endButton, *super()._timed_buttons()]

    def set_start(self):
        if not self._timing_ready:
            return
        frame = self._frame_to_mark()
        if frame is None:
            return
        self.start_frame = frame
        self.frameLabel.setText(f"Frame: {self.start_frame} (Start)")
        self._update_escaped_checkbox()

    def set_end(self):
        if not self._timing_ready:
            return
        frame = self._frame_to_mark()
        if frame is None:
            return
        self.end_frame = frame
        self.frameLabel.setText(f"Frame: {self.end_frame} (End)")
        self._update_escaped_checkbox()

    def _reset_escaped_checkbox(self):
        self._escaped_set_by_user = False
        self._escaped_set_automatically = False
        self.escapedCheckBox.setChecked(self._initial_escaped)
        self.escapedCheckBox.setToolTip((
            "Ticked automatically when the marked trial is shorter than "
            f"{100 * self.autocheck_fraction:g}% of max_trial_duration. Untick it if the trial ended early "
            "without the mouse going in; tick it if the mouse went in later than that."
            if self.autocheck_fraction else "Tick it if the mouse went in."
        ) + " Saved as 'escaped' in video_config.csv.")

    def _escaped_checkbox_clicked(self):
        self._escaped_set_by_user = True

    def _update_escaped_checkbox(self):
        """Tick the escape checkbox when the marked trial ended well before the time limit.

        The user's own click always wins. Marking a later end afterwards takes
        back an automatic tick, but not one that was saved earlier.
        """
        if self._escaped_set_by_user or self.start_frame is None or self.end_frame is None:
            return
        if self.end_frame < self.start_frame:
            return
        elapsed = self.timing.elapsed(self.start_frame, self.end_frame)
        ended_early = elapsed < self.autocheck_fraction * self.max_trial_duration
        if ended_early and not self.escapedCheckBox.isChecked():
            self.escapedCheckBox.setChecked(True)
            self._escaped_set_automatically = True
        elif not ended_early and self._escaped_set_automatically:
            self.escapedCheckBox.setChecked(False)
            self._escaped_set_automatically = False

    def finish_and_close(self):
        if not self._timing_ready:
            return
        if self.start_frame is None or self.end_frame is None or self.end_frame < self.start_frame:
            QMessageBox.warning(self, "Incomplete selection", "Set start and end frames, with end at or after start.")
            return
        # Store result in instance before closing
        self.result = (self.start_frame, self.end_frame)
        self.escaped = self.escapedCheckBox.isChecked()
        self.accept()


def mark_video_frames(video_path=None, frame_rate=None, frame_rate_mode=None, *,
                      escaped=None, return_escaped=False, max_trial_duration=None,
                      mouse_escaped_autocheck_fraction=None):
    """Open the trial-marking player and return the chosen ``(start, end)`` frames.

    Parameters
    ----------
    video_path:
        Video to open.
    frame_rate, frame_rate_mode:
        Override the default ``video_fps`` and ``frame_rate_mode`` settings so
        frame numbers match the analysis. ``workflow.mark_start_end`` passes
        the project's values.
    escaped:
        Initial state of the **Mouse entered the escape box** checkbox.
        ``None`` (not recorded) starts it unticked. It is ticked automatically
        when the marked trial is shorter than ``mouse_escaped_autocheck_fraction``
        (default 0.9) of ``max_trial_duration``; once the user clicks it, their
        choice is kept.
    return_escaped:
        Also return the checkbox state.
    max_trial_duration, mouse_escaped_autocheck_fraction:
        Override these two settings (the first in seconds), used for the
        automatic tick. ``workflow.mark_start_end`` passes the project's values.

    Returns
    -------
    tuple or None
        ``(start_frame, end_frame)``, both included, or with
        ``return_escaped=True`` ``(start_frame, end_frame, escaped)``.
        ``None`` if the window was closed without clicking **Done**.

    Raises
    ------
    LabelingAborted
        If **Abort labeling** was clicked.
    """
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
    window = VideoMarker(video_path=video_path, frame_rate=frame_rate,
                         frame_rate_mode=frame_rate_mode, escaped=escaped,
                         max_trial_duration=max_trial_duration,
                         mouse_escaped_autocheck_fraction=mouse_escaped_autocheck_fraction)
    window.setModal(True)
    window.exec()
    if window.aborted:
        raise LabelingAborted("Trial-bound marking aborted by user")
    if window.result is None or not return_escaped:
        return window.result  # (start_frame, end_frame)
    return (*window.result, window.escaped)

# Usage:
if __name__ == '__main__':
    # The video path is supplied on the command line.
    filename = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        selection = mark_video_frames(filename)
    except LabelingAborted:
        print("Labeling aborted.")
    else:
        if selection is not None:
            print("Start:", selection[0])
            print("End:", selection[1])
