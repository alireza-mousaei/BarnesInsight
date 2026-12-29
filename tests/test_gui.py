"""Project/calibration GUI settings, selection and frame marking."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtTest import QTest, QSignalSpy
from PyQt6.QtWidgets import QApplication

import workflow
import widget
from tests.helpers import wait_for_gui


class QtConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_marker_reads_project_fps_and_steps_fractional_rate(self):
        from pyqt_player import VideoMarker
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            workflow.save_project_config(project, {"video_fps": 29.97})
            with patch.object(VideoMarker, "load_video"):
                marker = VideoMarker(str(project / "video.avi"))
            self.addCleanup(marker.close)
            self.assertEqual(marker.frame_rate, 29.97)
            marker.player = Mock()
            marker.player.position.return_value = 2000
            marker.player.duration.return_value = 10000
            marker.set_start()
            self.assertEqual(marker.start_frame, 59)
            marker.plus_one_frame()
            target = marker.player.setPosition.call_args.args[0]
            self.assertEqual(marker.frame_at_position(target), 60)
            marker.player.position.return_value = target
            marker.minus_one_frame()
            self.assertEqual(marker.frame_at_position(marker.player.setPosition.call_args.args[0]), 59)
            marker.set_end()
            self.assertEqual(marker.end_frame, 60)
            with patch.object(VideoMarker, "load_video"):
                explicit = VideoMarker(str(project / "video.avi"), frame_rate=24)
            self.addCleanup(explicit.close)
            self.assertEqual(explicit.frame_at_position(2000), 48)

    def test_workflow_marker_uses_project_root_config_for_external_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            video = project / "external" / "trial.avi"
            video.parent.mkdir()
            video.touch()
            workflow.save_project_config(project, {"video_fps": 50, "frame_rate_mode": "constant",
                                                   "max_trial_duration": 90,
                                                   "mouse_escaped_autocheck_fraction": .75})
            pd.DataFrame([dict(video=str(video), start_frame=0, end_frame=0,
                               escape_box_coordinates="(0, 0)", dlc_file="")]).to_csv(
                project / workflow.VIDEO_CONFIG_FILE, index=False)
            with patch("pyqt_player.mark_video_frames", return_value=(50, 100)) as mark:
                workflow.mark_start_end(str(project))
                mark.assert_called_once_with(str(video), frame_rate=50, frame_rate_mode="constant",
                                             escaped=None, return_escaped=True, max_trial_duration=90,
                                             mouse_escaped_autocheck_fraction=.75)


class MarkerLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def marker(self):
        from pyqt_player import VideoMarker
        marker = VideoMarker()
        self.addCleanup(marker.close)
        marker.video_path = 'trial.mkv'
        marker.player = Mock()
        marker.player.position.return_value = 500
        marker.player.duration.return_value = 2000
        return marker

    def test_playback_and_scrubbing_are_responsive_while_precise_marking_waits(self):
        from video_timing import VideoTiming
        marker = self.marker()
        release = threading.Event()
        timing = VideoTiming(timestamps=[0, .1, .2, .3, .4, .7, 1, 1.3, 1.6, 1.9])
        def load(*args):
            release.wait(5)
            return timing
        with patch.object(marker, '_configured_settings', return_value={'video_fps': 999, 'frame_rate_mode': 'variable', 'max_trial_duration': 180, 'mouse_escaped_autocheck_fraction': .9}), \
             patch('pyqt_player.load_video_timing', side_effect=load):
            try:
                marker.load_video(preload=True)
                self.assertFalse(marker._timing_ready)
                for button in (marker.startButton, marker.endButton, marker.minusFrameButton,
                               marker.plusFrameButton, marker.doneButton):
                    self.assertFalse(button.isEnabled())
                self.assertTrue(marker.playButton.isEnabled())
                self.assertTrue(marker.slider.isEnabled())
                marker.set_start()
                marker.set_end()
                marker.plus_one_frame()
                marker.minus_one_frame()
                marker.finish_and_close()
                self.assertIsNone(marker.start_frame)
                self.assertIsNone(marker.end_frame)
                self.assertIsNone(marker.result)
                marker.player.setPosition.assert_not_called()
                marker.set_position(550)
                marker.player.setPosition.assert_called_once_with(550)
                marker.toggle_play()
                marker.player.play.assert_called_once_with()
                heartbeat = []
                QTimer.singleShot(0, lambda: heartbeat.append(True))
                self.app.processEvents()
                self.assertTrue(heartbeat)
            finally:
                release.set()
                wait_for_gui(lambda: marker._timing_ready)
        self.assertIs(marker.timing, timing)
        self.assertTrue(marker.doneButton.isEnabled())
        marker.set_start()
        self.assertEqual(marker.start_frame, 4)
        marker.plus_one_frame()
        self.assertEqual(marker.player.setPosition.call_args.args[0], 701)
        marker.player.position.return_value = 700
        marker.minus_one_frame()
        self.assertEqual(marker.player.setPosition.call_args.args[0], 401)
        marker.player.position.return_value = 2000
        marker.set_end()
        marker.finish_and_close()
        self.assertEqual(marker.result, (4, 9))

    def test_timestamp_failure_keeps_marking_disabled_without_an_approximate_fallback(self):
        marker = self.marker()
        with patch.object(marker, '_configured_settings', return_value={'video_fps': 30, 'frame_rate_mode': 'variable', 'max_trial_duration': 180, 'mouse_escaped_autocheck_fraction': .9}), \
             patch('pyqt_player.load_video_timing', side_effect=RuntimeError('bad timestamps')), \
             patch('pyqt_player.QMessageBox.critical') as error:
            marker.load_video(preload=True)
            wait_for_gui(lambda: error.called)
        self.assertIn('bad timestamps', error.call_args.args[2])
        self.assertFalse(marker.doneButton.isEnabled())
        self.assertFalse(marker._timing_ready)
        marker.set_start()
        marker.finish_and_close()
        self.assertIsNone(marker.result)

    def test_closed_or_replaced_videos_ignore_late_worker_errors(self):
        from video_timing import VideoTiming
        for close in (True, False):
            with self.subTest(close=close):
                marker = self.marker()
                release = threading.Event()
                ready = VideoTiming(timestamps=[0, .4, .8])
                signals = QSignalSpy(marker._timing_loaded)
                def load(path, settings):
                    if path == 'trial.mkv':
                        release.wait(5)
                        raise RuntimeError('old video failed')
                    return ready
                with patch.object(marker, '_configured_settings', return_value={'video_fps': 30, 'frame_rate_mode': 'variable', 'max_trial_duration': 180, 'mouse_escaped_autocheck_fraction': .9}), \
                     patch('pyqt_player.load_video_timing', side_effect=load), \
                     patch('pyqt_player.QMessageBox.critical') as error:
                    try:
                        marker.load_video(preload=True)
                        if close:
                            marker.reject()
                        else:
                            marker.video_path = 'next.mkv'
                            marker.load_video(preload=True)
                            wait_for_gui(lambda: marker._timing_ready)
                    finally:
                        release.set()
                        wait_for_gui(lambda: len(signals) == (1 if close else 2))
                        self.app.processEvents()
                    error.assert_not_called()
                    if close:
                        self.assertIsNone(marker.result)
                        self.assertFalse(marker._timing_ready)
                    else:
                        self.assertIs(marker.timing, ready)
                        self.assertEqual(marker.video_path, 'next.mkv')

    def test_constant_rate_marker_needs_no_worker_or_timestamp_scan(self):
        marker = self.marker()
        with patch.object(marker, '_configured_settings', return_value={'video_fps': 29.97, 'frame_rate_mode': 'constant', 'max_trial_duration': 180, 'mouse_escaped_autocheck_fraction': .9}), \
             patch('pyqt_player.threading.Thread') as worker, \
             patch('video_timing._read_timestamps', side_effect=AssertionError('no scan')):
            marker.load_video(preload=True)
        worker.assert_not_called()
        self.assertTrue(marker._timing_ready)
        self.assertTrue(marker.startButton.isEnabled())
        self.assertAlmostEqual(marker.timing.seconds_at_frame(60), 60 / 29.97)


class FramePreviewTests(unittest.TestCase):
    def assert_seeks(self, cap, *frames):
        """Only these seeks were made, on a capture set to return upright frames."""
        calls = [call.args for call in cap.set.call_args_list]
        self.assertEqual(calls[0], (widget.cv2.CAP_PROP_ORIENTATION_AUTO, 1))
        self.assertEqual(calls[1:], [(widget.cv2.CAP_PROP_POS_FRAMES, frame) for frame in frames])

    def test_random_preview_seeks_once_without_loading_the_analysis_clock(self):
        frame = np.zeros((8, 16, 3), np.uint8)
        for config in (None, {'frame_rate_mode': 'constant'}, {'frame_rate_mode': 'variable'}):
            with self.subTest(config=config):
                cap = Mock()
                cap.get.return_value = 5400
                cap.read.return_value = (True, frame)
                with patch.object(widget.cv2, 'VideoCapture', return_value=cap), \
                     patch.object(widget.random, 'randint', return_value=4050) as choose, \
                     patch('video_timing.load_video_timing', side_effect=AssertionError('no analysis clock')):
                    self.assertIs(widget.display_random_frame(Path('trial.mp4'), config), frame)
                choose.assert_called_once_with(0, 5399)
                self.assert_seeks(cap, 4050)
                cap.grab.assert_not_called()
                cap.read.assert_called_once_with()
                cap.release.assert_called_once_with()

    def test_missing_frame_counts_and_failed_seeks_use_a_bounded_fallback(self):
        frame = np.zeros((8, 16, 3), np.uint8)
        for count in (0, -1, np.nan, np.inf):
            with self.subTest(count=count):
                cap = Mock()
                cap.get.return_value = count
                cap.read.return_value = (True, frame)
                with patch.object(widget.cv2, 'VideoCapture', return_value=cap), \
                     patch.object(widget.random, 'randint') as choose:
                    self.assertIs(widget.display_random_frame('trial.mp4'), frame)
                choose.assert_not_called()
                self.assert_seeks(cap)
                cap.read.assert_called_once_with()
                cap.release.assert_called_once_with()
        cap = Mock()
        cap.get.return_value = 5400
        cap.read.side_effect = [(False, None), (True, frame)]
        with patch.object(widget.cv2, 'VideoCapture', return_value=cap), \
             patch.object(widget.random, 'randint', return_value=4050):
            self.assertIs(widget.display_random_frame('trial.mp4'), frame)
        self.assert_seeks(cap, 4050, 0)
        self.assertEqual(cap.read.call_count, 2)
        cap.release.assert_called_once_with()

    def test_unreadable_videos_fail_clearly_and_release_the_capture(self):
        for opened, reads, message in ((False, (False, None), 'Cannot open video'),
                                       (True, (False, None), 'no decodable frames'),
                                       (True, (True, None), 'no decodable frames')):
            with self.subTest(opened=opened, reads=reads):
                cap = Mock()
                cap.isOpened.return_value = opened
                cap.get.return_value = 0
                cap.read.return_value = reads
                with patch.object(widget.cv2, 'VideoCapture', return_value=cap), \
                     self.assertRaisesRegex(ValueError, message):
                    widget.display_random_frame('trial.mp4')
                self.assertEqual(cap.read.call_count, 2 if opened else 0)
                cap.release.assert_called_once_with()


class SelectionAndMarkerDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_gamma_is_non_destructive_persists_across_frames_and_keeps_click_coordinates(self):
        first = np.full((8, 16, 3), 32, np.uint8)
        second = np.full((8, 16, 3), 64, np.uint8)
        with patch('widget.display_random_frame', side_effect=[first, second]):
            dialog = widget.HoleSelectionDialog('unused.avi')
            self.addCleanup(dialog.close)
            self.assertEqual(dialog.image_label.pixmap().toImage().pixelColor(0, 0).red(), 32)
            dialog.gamma_slider.setValue(200)
            self.assertGreater(dialog.image_label.pixmap().toImage().pixelColor(0, 0).red(), 32)
            dialog.gamma_slider.setValue(100)
            self.assertEqual(dialog.image_label.pixmap().toImage().pixelColor(0, 0).red(), 32)
            dialog.gamma_slider.setValue(200)
            dialog.pick_another_frame()
            self.assertEqual(dialog.gamma_slider.value(), 200)
            self.assertEqual(dialog.image_label.pixmap().toImage().pixelColor(0, 0).red(), 128)
            dialog.show()
            self.app.processEvents()
            point = QPoint(int(4.5 * dialog.image_label.width() / 16), int(3.5 * dialog.image_label.height() / 8))
            QTest.mouseClick(dialog.image_label, Qt.MouseButton.RightButton, pos=point)
            self.assertEqual(dialog.selected_coords, (None, None))
            QTest.mouseClick(dialog.image_label, Qt.MouseButton.LeftButton, pos=point)
            self.assertEqual(dialog.selected_coords, (4, 3))
        np.testing.assert_array_equal(first, 32)
        np.testing.assert_array_equal(second, 64)

    def test_marker_rejects_missing_or_inverted_bounds(self):
        from pyqt_player import VideoMarker
        marker = VideoMarker()
        self.addCleanup(marker.close)
        with patch('PyQt6.QtWidgets.QMessageBox.warning') as warning:
            marker.finish_and_close()
            marker.start_frame, marker.end_frame = 2, 1
            marker.finish_and_close()
            self.assertEqual(warning.call_count, 2)
            self.assertIsNone(marker.result)
        marker.start_frame, marker.end_frame = 1, 2
        marker.finish_and_close()
        self.assertEqual(marker.result, (1, 2))

    def test_abort_labeling_buttons_signal_abort_and_stay_enabled_while_vfr_loads(self):
        import pyqt_player
        from project_config import LabelingAborted

        frame = np.full((8, 16, 3), 32, np.uint8)
        with patch('widget.display_random_frame', return_value=frame):
            dialog = widget.HoleSelectionDialog('unused.avi')
            self.addCleanup(dialog.close)
            self.assertFalse(dialog.aborted)
            self.assertFalse(dialog.abort_button.autoDefault())
            dialog.close_button.click()
            self.assertFalse(dialog.aborted)
            self.assertEqual(dialog.selected_coords, (None, None))
            dialog.abort_button.click()
            self.assertTrue(dialog.aborted)
            self.assertEqual(dialog.selected_coords, (None, None))

        with patch('widget.display_random_frame', return_value=frame), \
             patch.object(widget.HoleSelectionDialog, 'exec', lambda self: self.abort_button.click()):
            with self.assertRaises(LabelingAborted):
                widget.select_hole('unused.avi')

        marker = pyqt_player.VideoMarker()
        self.addCleanup(marker.close)
        marker.video_path = 'trial.mkv'
        marker.player = Mock()
        release = threading.Event()
        signals = QSignalSpy(marker._timing_loaded)
        def slow_load(*args):
            release.wait(5)
            raise RuntimeError('late failure after abort')
        with patch.object(marker, '_configured_settings', return_value={'video_fps': 30, 'frame_rate_mode': 'variable', 'max_trial_duration': 180, 'mouse_escaped_autocheck_fraction': .9}), \
             patch('pyqt_player.load_video_timing', side_effect=slow_load), \
             patch('pyqt_player.QMessageBox.critical') as error:
            try:
                marker.load_video(preload=True)
                self.assertFalse(marker._timing_ready)
                self.assertTrue(marker.abortButton.isEnabled())
                self.assertFalse(marker.abortButton.autoDefault())
                marker.abortButton.click()
                self.assertTrue(marker.aborted)
                self.assertIsNone(marker.result)
            finally:
                release.set()
                wait_for_gui(lambda: len(signals) == 1)
                self.app.processEvents()
            error.assert_not_called()

        with patch.object(pyqt_player.VideoMarker, 'load_video'), \
             patch.object(pyqt_player.VideoMarker, 'exec', lambda self: self.abortButton.click()):
            with self.assertRaises(LabelingAborted):
                pyqt_player.mark_video_frames('unused.avi')

    def test_escape_checkbox_starts_unticked_and_is_returned_on_request(self):
        import pyqt_player

        def finish(marker):
            marker._timing_ready = True
            marker.start_frame, marker.end_frame = 2, 9
            marker.finish_and_close()

        for saved, expected in ((None, False), (False, False), (True, True)):
            with self.subTest(saved=saved), patch.object(pyqt_player.VideoMarker, 'load_video'), \
                 patch.object(pyqt_player.VideoMarker, 'exec', finish):
                self.assertEqual(
                    pyqt_player.mark_video_frames('unused.avi', escaped=saved, return_escaped=True),
                    (2, 9, expected),
                )
                # Existing callers still get two values.
                self.assertEqual(pyqt_player.mark_video_frames('unused.avi', escaped=saved), (2, 9))

    def escape_marker(self, **kwargs):
        """A marker at 10 fps with a 100 s limit, so 90% of the limit is 900 frames."""
        from pyqt_player import VideoMarker
        with patch.object(VideoMarker, 'load_video'):
            marker = VideoMarker('unused.avi', frame_rate=10, frame_rate_mode='constant',
                                 max_trial_duration=100, **kwargs)
        self.addCleanup(marker.close)
        marker.player = Mock()
        return marker

    def mark(self, marker, start=None, end=None):
        for frame, button in ((start, marker.startButton), (end, marker.endButton)):
            if frame is not None:
                marker.player.position.return_value = frame * 100
                button.click()

    def test_early_end_ticks_the_escape_checkbox(self):
        for start, end, expected in ((50, 949, True), (50, 950, False), (50, 1050, False), (0, 899, True)):
            with self.subTest(start=start, end=end):
                marker = self.escape_marker()
                self.mark(marker, start)
                self.assertFalse(marker.escapedCheckBox.isChecked())
                self.mark(marker, end=end)
                self.assertEqual((marker.start_frame, marker.end_frame), (start, end))
                self.assertIs(marker.escapedCheckBox.isChecked(), expected)
                marker.finish_and_close()
                self.assertIs(marker.escaped, expected)

    def test_autocheck_fraction_sets_when_the_escape_checkbox_is_ticked(self):
        # The limit is 1000 frames. 0 turns the automatic tick off.
        for fraction, end, expected in ((.5, 499, True), (.5, 500, False), (1, 999, True), (1, 1000, False),
                                        (0, 10, False)):
            with self.subTest(fraction=fraction, end=end):
                marker = self.escape_marker(mouse_escaped_autocheck_fraction=fraction)
                self.mark(marker, 0, end)
                self.assertIs(marker.escapedCheckBox.isChecked(), expected)
                tip = marker.escapedCheckBox.toolTip()
                self.assertEqual(f"{100 * fraction:g}% of max_trial_duration" in tip, fraction > 0)
        self.assertIn("90% of max_trial_duration", self.escape_marker().escapedCheckBox.toolTip())
        with self.assertRaisesRegex(ValueError, "mouse_escaped_autocheck_fraction"):
            self.escape_marker(mouse_escaped_autocheck_fraction=90)

    def test_opening_a_video_uses_its_own_project_settings(self):
        from pyqt_player import VideoMarker
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            workflow.save_project_config(project, {"mouse_escaped_autocheck_fraction": .4, "max_trial_duration": 60})
            marker = VideoMarker()
            self.addCleanup(marker.close)
            self.assertEqual((marker.autocheck_fraction, marker.max_trial_duration), (.9, 180))
            with patch("pyqt_player.QFileDialog.getOpenFileName", return_value=(str(project / "trial.avi"), "")), \
                 patch.object(marker, "_start_frame_preview"), patch.object(marker, "_load_timing"):
                marker.load_video()
            self.assertEqual((marker.autocheck_fraction, marker.max_trial_duration), (.4, 60))
            self.assertIn("40% of max_trial_duration", marker.escapedCheckBox.toolTip())

    def test_escape_checkbox_follows_recorded_frame_times(self):
        from video_timing import VideoTiming
        for last, expected in ((89.9, True), (90.0, False)):
            with self.subTest(last=last):
                marker = self.escape_marker()
                marker.timing = VideoTiming(timestamps=[0, 1, last])
                marker.start_frame, marker.end_frame = 0, 2
                marker._update_escaped_checkbox()
                self.assertIs(marker.escapedCheckBox.isChecked(), expected)

    def test_users_escape_choice_is_kept_when_bounds_are_marked_again(self):
        marker = self.escape_marker()
        self.mark(marker, 0, 300)
        self.assertTrue(marker.escapedCheckBox.isChecked())
        marker.escapedCheckBox.click()
        self.mark(marker, 5, 310)
        self.assertFalse(marker.escapedCheckBox.isChecked())
        marker.finish_and_close()
        self.assertIs(marker.escaped, False)

        marker = self.escape_marker()
        marker.escapedCheckBox.click()  # Entry in the last seconds, ticked by hand.
        self.mark(marker, 0, 990)
        self.assertTrue(marker.escapedCheckBox.isChecked())

    def test_automatic_escape_tick_follows_corrected_bounds(self):
        marker = self.escape_marker()
        self.mark(marker, 0, 300)
        self.assertTrue(marker.escapedCheckBox.isChecked())
        self.mark(marker, end=1000)
        self.assertFalse(marker.escapedCheckBox.isChecked())
        self.mark(marker, start=500)  # Moving the start also shortens the trial.
        self.assertTrue(marker.escapedCheckBox.isChecked())

        marker = self.escape_marker()
        self.mark(marker, end=300)
        self.assertFalse(marker.escapedCheckBox.isChecked())
        self.mark(marker, start=400)  # End before start: not a trial yet.
        self.assertFalse(marker.escapedCheckBox.isChecked())

        saved = self.escape_marker(escaped=True)
        self.mark(saved, 0, 1000)  # A saved answer was not an automatic tick.
        self.assertTrue(saved.escapedCheckBox.isChecked())

    def test_frame_stepping_uses_exact_preview_and_handles_rapid_clicks(self):
        import cv2
        import pyqt_player

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "steps.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
            )
            try:
                self.assertTrue(writer.isOpened())
                for i in range(12):
                    # Distinct brightness per frame so we can verify the exact decoded image.
                    val = min(250, 20 + i * 20)
                    writer.write(np.full((48, 64, 3), val, np.uint8))
            finally:
                writer.release()

            marker = pyqt_player.VideoMarker(str(video), frame_rate=10, frame_rate_mode="constant")
            try:
                marker.player.stop()
                marker.player.setSource(pyqt_player.QUrl())
                marker.player = Mock()
                # Simulate Qt6 FFmpeg before Play: duration=0 and stale position=0 across rapid clicks.
                marker.player.duration.return_value = 0
                marker.player.position.return_value = 0
                marker.player.playbackState.return_value = pyqt_player.QMediaPlayer.PlaybackState.StoppedState

                def shown_value():
                    return marker.framePreviewLabel._source_pixmap.toImage().pixelColor(32, 24).red()

                # Five rapid +1 Frame clicks advance the target at once; none waits for
                # the previous image or for QMediaPlayer.
                for expected in range(1, 6):
                    marker.plus_one_frame()
                    self.assertEqual(marker.current_frame(), expected)
                    self.assertTrue(marker._frame_preview_active)
                wait_for_gui(lambda: marker._shown_frame == 5)
                self.assertIs(marker.videoStack.currentWidget(), marker.framePreviewLabel)
                self.assertEqual(marker.frameLabel.text(), "Frame: 5")
                self.assertAlmostEqual(shown_value(), 20 + 5 * 20, delta=6)

                # A stale async positionChanged signal from QMediaPlayer must not overwrite the stepped frame.
                marker.update_slider(0)
                self.assertEqual(marker.current_frame(), 5)
                marker.set_start()
                self.assertEqual(marker.start_frame, 5)

                # -1 Frame clicks show exactly the requested frames.
                for expected in (4, 3, 2):
                    marker.minus_one_frame()
                    self.assertEqual(marker.current_frame(), expected)
                    wait_for_gui(lambda: marker._shown_frame == expected)
                    self.assertAlmostEqual(shown_value(), 20 + expected * 20, delta=6)

                # Marking straight after a step waits until that frame is on screen.
                marker.plus_one_frame()
                marker.plus_one_frame()
                marker.set_end()
                self.assertEqual(marker.end_frame, 4)
                self.assertEqual(marker._shown_frame, 4)
                self.assertAlmostEqual(shown_value(), 20 + 4 * 20, delta=6)

                # Steps past the last frame stay on it.
                for _ in range(15):
                    marker.plus_one_frame()
                wait_for_gui(lambda: marker._shown_frame == 11)
                self.assertEqual(marker.current_frame(), 11)

                # Resuming Play exits preview mode and syncs QMediaPlayer to the stepped frame.
                marker.toggle_play()
                self.assertIs(marker.videoStack.currentWidget(), marker.videoWidget)
                self.assertFalse(marker._frame_preview_active)
                marker.player.play.assert_called_once_with()

                # Stepping again re-enters preview mode; dragging the slider exits it.
                marker.plus_one_frame()
                self.assertTrue(marker._frame_preview_active)
                marker.set_position(400)
                self.assertFalse(marker._frame_preview_active)
                self.assertIs(marker.videoStack.currentWidget(), marker.videoWidget)
            finally:
                marker.close()


    def test_marking_waits_for_a_slow_frame_and_reports_the_opencv_fallback(self):
        import frame_preview
        import pyqt_player

        class SlowSource:
            name = "opencv"
            frame_count = 50
            frame_nbytes = 12

            def decode(self, target, keep, superseded, store):
                time.sleep(0.3)
                frame = np.full((2, 2, 3), target, np.uint8)
                store(target, frame)
                return frame

            to_rgb = staticmethod(lambda frame: frame)
            nbytes = staticmethod(lambda frame: frame.nbytes)

            def close(self):
                pass

        def worker(path, deliver, note):
            return frame_preview.FramePreviewWorker(
                path, deliver, note,
                source_factory=lambda _path, cancelled: (SlowSource(), "Frame previews use OpenCV seeking"),
            )

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "slow.avi"
            video.write_bytes(b"placeholder")
            with patch.object(pyqt_player, "FramePreviewWorker", side_effect=worker):
                marker = pyqt_player.VideoMarker(str(video), frame_rate=10, frame_rate_mode="constant")
            self.addCleanup(marker.close)
            self.assertTrue(marker._timing_ready)
            marker.player = Mock()
            marker.player.duration.return_value = 0
            marker.player.position.return_value = 0
            marker.player.playbackState.return_value = pyqt_player.QMediaPlayer.PlaybackState.StoppedState
            wait_for_gui(lambda: not marker.previewNote.isHidden())
            self.assertIn("OpenCV", marker.previewNote.text())

            marker.plus_one_frame()
            self.assertEqual(marker.frameLabel.text(), "Frame: 1 (loading…)")
            marker.set_start()
            self.assertEqual(marker.start_frame, 1)
            self.assertEqual(marker._shown_frame, 1)
            self.assertEqual(marker.frameLabel.text(), "Frame: 1 (Start)")

            marker.plus_one_frame()
            with patch.object(pyqt_player.VideoMarker, "PREVIEW_WAIT_MS", 50):
                marker.set_end()
            self.assertIsNone(marker.end_frame)
            self.assertIn("still loading", marker.frameLabel.text())

if __name__ == "__main__":
    unittest.main()
