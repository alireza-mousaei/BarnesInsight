"""Videos with rotation metadata use one upright frame in every part of the toolkit."""
import io
import json
import math
import os
import struct
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QApplication

import barnes_perspective as perspective
import frame_preview
import maze_qc
import maze_registration as gui
import maze_registration_core as core
import video_encoding
import video_orientation
import widget
import workflow
from tests.helpers import synthetic_project

# How a camera held at each angle would have stored an upright picture.
STORED = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


def write_rotated_video(path, frames, angle, fps=20):
    """Save upright *frames* turned as a camera would, with metadata asking for *angle* clockwise."""
    turned = [cv2.rotate(f, STORED[angle]) if angle in STORED else f for f in frames]
    height, width = turned[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("MPEG-4 encoder unavailable")
    for frame in turned:
        writer.write(frame)
    writer.release()
    if angle:
        # The track header ends with a 3x3 matrix, 40 bytes after its name.
        data = bytearray(path.read_bytes())
        start = data.index(b"tkhd") + 4 + 40
        cos, sin = (round(f(math.radians(angle)) * 65536) for f in (math.cos, math.sin))
        data[start:start + 36] = struct.pack(">9i", cos, sin, 0, -sin, cos, 0, 0, 0, 1 << 30)
        path.write_bytes(data)
    return path


def picture():
    """A frame that looks different in every orientation."""
    image = np.full((96, 160, 3), 120, np.uint8)
    image[8:40, 8:40] = (0, 0, 220)
    image[56:88, 120:152] = (220, 0, 0)
    image[8:40, 120:152] = (0, 220, 0)
    return image


class OrientationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def assert_upright(self, image, where):
        self.assertEqual(image.shape, picture().shape, where)
        self.assertLess(np.abs(image.astype(int) - picture()).mean(), 8, where)

    def test_every_reader_returns_the_upright_frame(self):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                video = write_rotated_video(self.root / f"v{angle}.mp4", [picture()] * 6, angle)
                self.assertEqual(video_orientation.clockwise_rotation(video), angle)
                self.assertEqual(workflow._read_video_metadata(video)[0], (160, 96))

                self.assert_upright(widget.display_random_frame(video), "escape-hole selection")
                self.assert_upright(core.estimate_background_image(video, 3)[0], "background")
                self.assert_upright(maze_qc.registration_source_image(
                    video, {"source_mode": "frame", "frame_index": 2})[0], "QC frame")
                self.assert_upright(maze_qc.registration_source_image(
                    video, {"sampled_frames": [0, 2, 4]})[0], "QC background")

                for source in (frame_preview.PyAVFrameSource(video), frame_preview.OpenCVFrameSource(video)):
                    try:
                        with self.subTest(source=source.name):
                            decoded = source.decode(3, 1, lambda: False, lambda *_: None)
                            self.assert_upright(source.to_rgb(decoded)[..., ::-1], "frame preview")
                    finally:
                        source.close()

                container, stream, width, height, _fps, _count = video_encoding.open_video_frames(video)
                try:
                    self.assertEqual((width, height), (160, 96))
                    rotation = video_orientation.clockwise_rotation(video)
                    image, _seconds = next(video_encoding.decoded_frames(container, stream, rotation))
                finally:
                    container.close()
                self.assert_upright(image, "review video")

                window = gui.MazeRegistrationWindow(video_path=video)
                try:
                    self.assertEqual(window.video_size, (160, 96))
                    self.assert_upright(window.current_frame, "maze review")
                    window.seek_frame(4)
                    self.assert_upright(window.current_frame, "maze review after seeking")
                finally:
                    window.close()

    def test_other_angles_and_unreadable_files_are_not_turned(self):
        tilted = write_rotated_video(self.root / "tilted.mp4", [picture()] * 3, 45)
        self.assertEqual(video_orientation.clockwise_rotation(tilted), 0)
        self.assert_upright(core.estimate_background_image(tilted, 3)[0], "tilted")
        self.assertEqual(video_orientation.clockwise_rotation(self.root / "missing.mp4"), 0)

    def test_perspective_editor_and_export_are_upright(self):
        video = write_rotated_video(self.root / "v.mp4", [picture()] * 4, 90)
        window = perspective.PerspectiveEditor()
        self.addCleanup(window.close)
        window.open_video(video)
        self.assertEqual(window.source_size, (160, 96))
        self.assert_upright(window.frame, "perspective editor")

        output = self.root / "corrected.mp4"
        perspective.export_video(video, output, np.eye(3), (160, 96), (160, 96))
        self.assertEqual(video_orientation.clockwise_rotation(output), 0)
        capture = cv2.VideoCapture(str(output))
        try:
            self.assert_upright(capture.read()[1], "exported video")
        finally:
            capture.release()

        # A correction from before 1.0.1 was made on the stored frame.
        old = self.root / "old.json"
        old.write_text(json.dumps({
            "schema": perspective.SCHEMA, "version": 1, "video": {"width": 160, "height": 96},
            "assumptions": "fixed camera; planar maze; raw decoded video orientation",
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rotation metadata"):
            window.load_calibration(old)


class RotatedProjectTests(unittest.TestCase):
    """The whole workflow gives a rotated recording the same results as an upright one."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name).resolve()
        seed, cls.config = synthetic_project(cls.root, fit_maze=False)
        capture = cv2.VideoCapture(str(seed))
        frame = capture.read()[1]
        capture.release()
        # A light strip on one side only makes the picture's shape and content one-way.
        frame = cv2.copyMakeBorder(frame, 0, 0, 0, 96, cv2.BORDER_CONSTANT, value=(240, 240, 240))
        cls.frames = [frame] * 60
        cls.dlc = pd.read_csv(cls.root / "trial_DLC.csv", header=[0, 1, 2], index_col=0)

    def project(self, angle):
        project = self.root / f"project_{angle}_{self._testMethodName[:20]}"
        project.mkdir()
        video = write_rotated_video(project / "trial.mp4", self.frames, angle)
        self.dlc.to_csv(project / "trial_DLC.csv")
        workflow.save_project_config(project, self.config | {"DLC_suffix": "_DLC", "frame_rate_mode": "constant"})
        pd.DataFrame([dict(video=str(video), start_frame=5, end_frame=59,
                           escape_box_coordinates="(942, 512)")]).to_csv(
            project / workflow.VIDEO_CONFIG_FILE, index=False)
        return project, video

    def quietly(self, function, *args, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return function(*args, **kwargs)

    def results(self, project):
        summary = self.quietly(workflow.detect_mazes, project, on_existing="overwrite")
        self.assertEqual(summary["error"].tolist(), [""])
        self.quietly(workflow.run_project, str(project), stop_on_error=True, on_existing="overwrite")
        return pd.read_csv(project / "all_indices.csv").iloc[0]

    def test_scores_and_review_videos_match_the_upright_recording(self):
        project, _video = self.project(0)
        upright = self.results(project)
        self.assertEqual(upright["Reference_error"], 0)
        self.assertGreater(upright["Time_interacting_with_escape_box"], 0)
        for angle in (90, 180):
            with self.subTest(angle=angle):
                project, video = self.project(angle)
                rotated = self.results(project)
                for column in ("Time_to_find_escape_box", "Reference_error", "Working_error", "Repetitive_error",
                               "Time_interacting_with_escape_box", "Time_interacting_with_non_escape_holes"):
                    self.assertAlmostEqual(rotated[column], upright[column], places=6, msg=column)
                self.assertAlmostEqual(
                    rotated["Total_distance_traveled"], upright["Total_distance_traveled"], delta=4)
                self.quietly(workflow.annotate_processed_videos, str(project), on_existing="overwrite")
                capture = cv2.VideoCapture(str(project / "trial_annotated.mp4"))
                for _ in range(11):  # The overlay starts with the trial, at frame 5.
                    image = capture.read()[1]
                capture.release()
                self.assertEqual(image.shape, self.frames[0].shape)
                # The escape hole is drawn in green on the hole itself.
                b, g, r = image[495:530, 925:960].reshape(-1, 3).astype(int).T
                self.assertTrue(((g - b > 50) & (g - r > 50)).any())

    def test_maze_files_fitted_on_the_stored_frame_must_be_fitted_again(self):
        project, video = self.project(180)
        self.quietly(workflow.detect_mazes, project, on_existing="overwrite")
        path = project / "trial_maze.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["video"].pop("orientation"), "upright")
        path.write_text(json.dumps(data), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Fit this maze again"):
            self.quietly(workflow.run_project, str(project), stop_on_error=True, on_existing="overwrite")
        window = gui.MazeRegistrationWindow(project_path=project)
        try:
            self.assertEqual(window.lbl_detection_state.text(), "Unfitted")
            self.assertIn("Fit this maze again", window.statusBar().currentMessage())
        finally:
            window.close()

        # Resuming detection replaces it, and the analysis accepts the new file.
        row = self.quietly(workflow.detect_mazes, project, on_existing="resume").iloc[0]
        self.assertFalse(row["reused"])
        core.require_upright_registration(path, video)
        self.quietly(workflow.run_project, str(project), stop_on_error=True, on_existing="overwrite")

        # Videos without rotation metadata keep their existing maze files.
        with patch.object(core, "clockwise_rotation", return_value=0):
            path.write_text(json.dumps(data), encoding="utf-8")
            core.require_upright_registration(path, video)


if __name__ == "__main__":
    unittest.main()
