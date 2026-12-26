"""Select an escape-hole location with display-only gamma adjustment."""
import cv2
import numpy as np
import random
import sys
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QMessageBox,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal

from project_config import LabelingAborted
from video_orientation import open_upright_capture


def display_random_frame(video_path, config=None):
    """Load an image for coordinate selection using a fast, approximate seek.

    Preview images need no exact frame index or timestamp, so config's analysis
    clock is intentionally unused. Missing counts or failed seeks fall back to
    an available image without scanning the recording.
    """
    cap = open_upright_capture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if np.isfinite(total_frames) and total_frames >= 1:
            frame_number = random.randint(0, int(total_frames) - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Video has no decodable frames: {video_path}")
        return frame
    finally:
        cap.release()


def scale_frame(frame, target_width):
    height, width = frame.shape[:2]
    ratio = target_width / float(width)
    target_height = max(1, round(height * ratio))
    return cv2.resize(frame, (target_width, target_height)), ratio


def adjust_gamma(frame, gamma):
    """Gamma 1 is unchanged; higher values brighten. Never modify the source."""
    from project_config import positive_float
    gamma = positive_float(gamma, "gamma")
    table = np.rint(255 * (np.arange(256, dtype=float) / 255) ** (1 / gamma)).astype(np.uint8)
    return cv2.LUT(frame, table)


class ClickableImage(QLabel):
    pointClicked = pyqtSignal(object)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.pointClicked.emit(event.position())


class HoleSelectionDialog(QDialog):
    def __init__(self, video_path, config=None):
        super().__init__()
        self.video_path, self.config = video_path, config
        self.selected_coords = (None, None)
        self.aborted = False
        self.setWindowTitle("Please select the escape box")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.image_label = ClickableImage()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.image_label.pointClicked.connect(self.pick_point)
        self.status_label = QLabel("Click the escape hole to select it.")
        self.gamma_label = QLabel("Gamma: 1.00")
        self.gamma_slider = QSlider(Qt.Orientation.Horizontal)
        self.gamma_slider.setRange(25, 400)
        self.gamma_slider.setValue(100)
        self.gamma_slider.setToolTip("1.00 is the original image; higher gamma brightens dark regions.")
        self.gamma_slider.valueChanged.connect(self.update_gamma)
        self.pick_button = QPushButton("Pick another frame")
        self.pick_button.clicked.connect(self.try_another_frame)
        self.close_button = QPushButton("Close")
        self.close_button.setToolTip("Close without changing this video's selection and move to the next video.")
        self.close_button.clicked.connect(self.reject)
        self.abort_button = QPushButton("Abort labeling")
        self.abort_button.setToolTip("Stop labeling remaining videos; previously saved selections are kept.")
        self.abort_button.setAutoDefault(False)
        self.abort_button.setDefault(False)
        self.abort_button.clicked.connect(self.abort_labeling)
        buttons = QHBoxLayout()
        buttons.addWidget(self.pick_button)
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.abort_button)
        gamma_row = QHBoxLayout()
        gamma_row.addWidget(self.gamma_label)
        gamma_row.addWidget(self.gamma_slider)
        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label)
        layout.addLayout(buttons)
        layout.addWidget(self.status_label)
        layout.addLayout(gamma_row)
        self.pick_another_frame()

    def abort_labeling(self):
        self.aborted = True
        self.selected_coords = (None, None)
        self.reject()

    def pick_another_frame(self):
        self.original_frame = display_random_frame(self.video_path, self.config)
        height, width = self.original_frame.shape[:2]
        screen = self.screen().availableGeometry()
        target_width = max(1, int(min(1024, screen.width() - 80, (screen.height() - 200) * width / height)))
        self.scaled_frame, self.ratio = scale_frame(self.original_frame, target_width)
        # Fix the image rectangle so clicks never include QLabel padding.
        self.image_label.setFixedSize(self.scaled_frame.shape[1], self.scaled_frame.shape[0])
        self.update_gamma()

    def try_another_frame(self):
        try:
            self.pick_another_frame()
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, "Frame Failed", str(exc))

    def update_gamma(self, *args):
        gamma = self.gamma_slider.value() / 100
        self.gamma_label.setText(f"Gamma: {gamma:.2f}")
        corrected = adjust_gamma(self.scaled_frame, gamma)
        rgb = cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.image_label.setPixmap(QPixmap.fromImage(image))

    def pick_point(self, position):
        height, width = self.original_frame.shape[:2]
        x = int(position.x() * width / self.scaled_frame.shape[1])
        y = int(position.y() * height / self.scaled_frame.shape[0])
        if 0 <= x < width and 0 <= y < height:
            self.selected_coords = (x, y)
            self.accept()


def select_hole(video_path, config=None):
    """Show a random frame of a video and return the clicked point.

    Parameters
    ----------
    video_path:
        Video to show.
    config:
        Project settings; optional.

    Returns
    -------
    tuple
        ``(x, y)`` in video pixels, or ``(None, None)`` if the window was
        closed without a click.

    Raises
    ------
    LabelingAborted
        If **Abort labeling** was clicked.
    """
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
    dialog = HoleSelectionDialog(video_path, config)
    QTimer.singleShot(0, lambda: (dialog.raise_(), dialog.activateWindow()))
    dialog.exec()
    if dialog.aborted:
        raise LabelingAborted("Escape-hole labeling aborted by user")
    return dialog.selected_coords


if __name__ == '__main__':
    video = sys.argv[1] if len(sys.argv) > 1 else "DSCF0026.avi"
    try:
        print("Selected coordinates:", select_hole(video))
    except LabelingAborted:
        print("Labeling aborted.")
