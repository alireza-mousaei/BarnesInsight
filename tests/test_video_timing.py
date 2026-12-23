"""Check real VFR recordings as well as clock arithmetic and CFR compatibility."""
import contextlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

import barnes_maze as bm
import workflow
from project_config import trial_end_frame
import os
from video_timing import VideoTiming, clear_timing_cache, load_video_timing
from tests.helpers import interaction_table, synthetic_project, wait_for_gui


class TimingTests(unittest.TestCase):
    def setUp(self):
        self._cache_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._cache_dir.cleanup)
        self._env = patch.dict(os.environ, {"BARNESINSIGHT_TIMING_CACHE_DIR": self._cache_dir.name})
        self._env.start()
        self.addCleanup(self._env.stop)
        clear_timing_cache()

    def test_explicit_constant_mode_uses_the_configured_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            workflow.save_project_config(project, {"video_fps": 29.97, "frame_rate_mode": "constant"})
            config = workflow.load_project_config(project)
            self.assertEqual(config["frame_rate_mode"], "constant")
            with patch("video_timing.subprocess.run") as probe:
                timing = load_video_timing(project / "no_video_needed.avi", config)
                probe.assert_not_called()
            self.assertAlmostEqual(timing.seconds_at_frame(60), 60 / 29.97)
            self.assertEqual(timing.frame_at_seconds(2), 59)
            self.assertEqual(timing.frame_at_seconds(timing.milliseconds_at_frame(60) / 1000), 60)
            self.assertEqual(trial_end_frame(10, 100, 29.97, 1, timing=timing), 39)

    def test_variable_clock_uses_presentation_intervals_and_nonzero_origin(self):
        timing = VideoTiming(timestamps=[5, 5.04, 5.12, 5.52, 5.72, 6.42])
        np.testing.assert_allclose(timing.seconds_at_frame([0, 2, 5]), [0, .12, 1.42])
        for position, expected in [(-1, 0), (0, 0), (.039, 0), (.04, 1), (.12, 2),
                                   (.51, 2), (.52, 3), (.72, 4), (1.42, 5), (100, 5)]:
            self.assertEqual(timing.frame_at_seconds(position), expected)
        self.assertEqual(trial_end_frame(1, 5, max_trial_duration=.68, timing=timing), 4)
        self.assertEqual(trial_end_frame(1, 5, max_trial_duration=.679, timing=timing), 3)
        for frame in range(timing.frame_count):
            self.assertEqual(timing.frame_at_seconds(timing.milliseconds_at_frame(frame) / 1000), frame)

    def test_invalid_timestamps_and_indices_are_rejected(self):
        for timestamps in ([], [0, 0], [1, 0], [0, np.nan], [0, np.inf], [[0, 1]]):
            with self.subTest(timestamps=timestamps), self.assertRaises(ValueError):
                VideoTiming(timestamps=timestamps)
        timing = VideoTiming(timestamps=[0, .1])
        for frame in (-1, .5, 2, np.nan):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                timing.seconds_at_frame(frame)
        with self.assertRaisesRegex(ValueError, "frame_rate_mode"):
            load_video_timing("unused", {"frame_rate_mode": "auto"})

    def test_variable_mode_reports_missing_ffprobe_and_missing_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mkv"
            video.touch()
            with patch("video_timing.subprocess.run", side_effect=FileNotFoundError):
                with self.assertRaisesRegex(RuntimeError, "Install FFmpeg"):
                    load_video_timing(video, {"frame_rate_mode": "variable"})
            with patch("video_timing.subprocess.run", return_value=Mock(stdout="frame,\n")):
                with self.assertRaisesRegex(ValueError, "No constant-rate fallback"):
                    load_video_timing(video, {"frame_rate_mode": "variable"})

    def test_timestamp_cache_is_invalidated_when_video_is_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mkv"
            video.touch()
            result = Mock(stdout="frame,0\nframe,0.2\nformat,0\n")
            with patch("video_timing.subprocess.run", return_value=result) as probe:
                first = load_video_timing(video, {"frame_rate_mode": "variable"})
                self.assertIs(load_video_timing(video, {"frame_rate_mode": "variable"}), first)
                video.write_bytes(b"new recording")
                load_video_timing(video, {"frame_rate_mode": "variable"})
                self.assertEqual(probe.call_count, 2)

    def test_indices_caps_latencies_speed_and_exports_use_the_same_clock(self):
        timing = VideoTiming(timestamps=[0, .1, .2, .6, 1.1, 1.3])
        data = interaction_table([0, 0, 1, 1, 0, 0])
        result, indices = bm.calculate_indices(data, 0, 1, 5, timing=timing,
                                               min_visit_seconds=0.1, max_gap_seconds=0.0,
                                               max_trial_duration=.8)
        self.assertEqual(result.Frame.tolist(), [1, 2, 3])
        np.testing.assert_allclose(result.Timestamp_seconds, [.1, .2, .6])
        np.testing.assert_allclose(result.Trial_time_seconds, [0, .1, .5])
        self.assertEqual(indices["Time_to_find_escape_box"], .1)
        self.assertEqual(indices["Time_to_enter_escape_box"], .5)
        self.assertEqual(indices["Total_distance_traveled"], 2)
        self.assertEqual(indices["Distance_traveled_before_escape"], 1)
        self.assertEqual(indices["Average_speed"], 4)
        data.loc[1, "Anterior_X"] = np.nan
        _, indices = bm.calculate_indices(data, 9, 1, 3, timing=timing)
        self.assertTrue(np.isnan(indices["Time_to_find_escape_box"]))
        self.assertEqual(indices["Distance_traveled_before_escape"], indices["Total_distance_traveled"])
        self.assertEqual(indices["Average_speed"], 2.5)
        _, indices = bm.calculate_indices(data, 0, 3, 3, timing=timing)
        self.assertEqual(indices["Time_to_enter_escape_box"], 0)
        self.assertEqual(indices["Average_speed"], 0)

    def test_timing_cache_has_expanded_lru_and_persistent_disk_cache(self):
        import video_timing
        self.assertEqual(video_timing._read_timestamps.cache_info().maxsize, 128)
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mkv"
            video.write_bytes(b"first version")
            result = Mock(stdout="frame,0.5\nframe,0.75\nframe,1.25\nformat,0.0\n")
            with patch("video_timing.subprocess.run", return_value=result) as probe:
                first = load_video_timing(video, {"frame_rate_mode": "variable"})
                self.assertEqual(probe.call_count, 1)
                self.assertIn("-skip_loop_filter", probe.call_args.args[0])
                self.assertIn("csv", probe.call_args.args[0])
                # Clear in-memory LRU cache only; disk cache must satisfy the reload without probing.
                clear_timing_cache(clear_disk=False)
                second = load_video_timing(video, {"frame_rate_mode": "variable"})
                self.assertEqual(probe.call_count, 1)
                np.testing.assert_allclose(second.timestamps, first.timestamps)
                self.assertAlmostEqual(second.playback_offset, 0.5)
                # Modifying the file invalidates both caches.
                video.write_bytes(b"modified recording with different size")
                load_video_timing(video, {"frame_rate_mode": "variable"})
                self.assertEqual(probe.call_count, 2)
            clear_timing_cache(clear_disk=True)
            self.assertEqual(list(Path(self._cache_dir.name).glob("*.npz")), [])

    def test_pyav_demux_falls_back_to_decode_and_then_ffprobe(self):
        import video_timing
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mkv"
            video.write_bytes(b"placeholder")
            decoded_clock = VideoTiming(timestamps=[0.0, 0.1, 0.3], playback_offset=0.25)
            with patch.object(video_timing, "_read_timestamps_pyav_demux", return_value=None) as demux, \
                 patch.object(video_timing, "_read_timestamps_pyav_decode", return_value=decoded_clock) as decode, \
                 patch.object(video_timing, "_read_timestamps_ffprobe", side_effect=AssertionError("should not run")):
                loaded = load_video_timing(video, {"frame_rate_mode": "variable"})
            demux.assert_called_once()
            decode.assert_called_once()
            self.assertIs(loaded, decoded_clock)
            clear_timing_cache(clear_disk=True)
            ffprobe_clock = VideoTiming(timestamps=[0.0, 0.2], playback_offset=0.0)
            with patch.object(video_timing, "_read_timestamps_pyav_demux", side_effect=OSError("bad container")), \
                 patch.object(video_timing, "_read_timestamps_ffprobe", return_value=ffprobe_clock) as probe:
                loaded = load_video_timing(video, {"frame_rate_mode": "variable"})
            probe.assert_called_once()
            self.assertIs(loaded, ffprobe_clock)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Install FFmpeg for real-video timing checks")
class VariableVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.cache_directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.cache_directory.cleanup)
        cls._cache_env = patch.dict(os.environ, {"BARNESINSIGHT_TIMING_CACHE_DIR": cls.cache_directory.name})
        cls._cache_env.start()
        cls.addClassCleanup(cls._cache_env.stop)
        clear_timing_cache()
        cls.project = Path(cls.directory.name)
        cls.video = cls.project / "irregular.mkv"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=10:duration=1",
            "-vf", r"setpts=if(lt(N\,4)\,N\,4+3*(N-4))/(10*TB)",
            "-fps_mode", "vfr", "-c:v", "ffv1", str(cls.video),
        ], check=True, capture_output=True)
        workflow.save_project_config(cls.project, {"frame_rate_mode": "variable", "video_fps": 999})
        cls.timing = load_video_timing(cls.video)
        cls.decoded = []
        cap = cv2.VideoCapture(str(cls.video))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cls.decoded.append(frame)
        cap.release()

    def test_real_frame_times_and_frame_count_ignore_average_fps_metadata(self):
        np.testing.assert_allclose(self.timing.timestamps, [0, .1, .2, .3, .4, .7, 1, 1.3, 1.6, 1.9])
        self.assertEqual(self.timing.frame_count, len(self.decoded))
        start, end, count = workflow._normalize_frame_range(self.video, 2, 0, timing=self.timing,
                                                           max_trial_duration=.8)
        self.assertEqual((start, end, count), (2, 6, 10))

    def test_player_uses_recorded_times_for_marking_and_one_frame_steps(self):
        from pyqt_player import QUrl, VideoMarker
        marker = VideoMarker(str(self.video))
        self.addCleanup(marker.close)
        wait_for_gui(lambda: marker._timing_ready)
        marker.player.stop()
        marker.player.setSource(QUrl())
        marker.player = Mock()
        marker.player.position.return_value = 500
        marker.player.duration.return_value = 2000
        marker.set_start()
        self.assertEqual(marker.start_frame, 4)
        marker.plus_one_frame()
        self.assertEqual(marker.player.setPosition.call_args.args[0], 701)
        marker.player.position.return_value = 700
        marker.minus_one_frame()
        self.assertEqual(marker.player.setPosition.call_args.args[0], 401)
        marker.player.position.return_value = 2000
        marker.set_end()
        self.assertEqual(marker.end_frame, 9)
        marker.plus_one_frame()
        self.assertEqual(marker.player.setPosition.call_args.args[0], 1901)
        marker.load_video(preload=True)
        wait_for_gui(lambda: marker._timing_ready)
        self.assertIsNone(marker.start_frame)
        self.assertIsNone(marker.end_frame)

    def test_player_accounts_for_video_starting_after_audio_and_marks_the_displayed_frame(self):
        from pyqt_player import VideoMarker
        with contextlib.ExitStack() as stack:
            directory = stack.enter_context(tempfile.TemporaryDirectory())
            video = Path(directory) / "delayed.mkv"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                "anullsrc=r=48000:cl=mono", "-itsoffset", "0.5", "-i", str(self.video),
                "-map", "1:v:0", "-map", "0:a:0", "-c:v", "copy", "-c:a", "flac", "-t", "2.5",
                str(video)], check=True, capture_output=True)
            timing = load_video_timing(video, {"frame_rate_mode": "variable"})
            np.testing.assert_allclose(timing.timestamps, self.timing.timestamps)
            self.assertAlmostEqual(timing.playback_offset, .5)
            marker = VideoMarker(str(video), frame_rate_mode="variable")
            stack.callback(marker.close)
            wait_for_gui(lambda: marker._timing_ready)
            self.assertEqual(marker.frame_at_position(950), 4)
            self.assertEqual(timing.milliseconds_at_frame(5), 1201)
            displayed = Mock()
            displayed.isValid.return_value = True
            displayed.startTime.return_value = 900000
            sink = Mock()
            sink.videoFrame.return_value = displayed
            with patch.object(marker.videoWidget, "videoSink", return_value=sink):
                marker.set_start()
                self.assertEqual(marker.start_frame, 4)

    def test_escape_picker_reads_a_real_vfr_image_without_a_timestamp_scan(self):
        import widget
        with patch('video_timing._read_timestamps', side_effect=AssertionError('no timestamp scan')), \
             patch('widget.random.randint', return_value=9):
            frame = widget.display_random_frame(str(self.video), {'frame_rate_mode': 'variable'})
        self.assertTrue(any(np.array_equal(frame, decoded) for decoded in self.decoded))

    def test_annotations_keep_original_frame_numbers(self):
        import annotate_video
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.avi"
            table = pd.DataFrame({"Frame": range(10), "Center_X": 32, "Center_Y": 32, "Radius": 5})
            csv_path = Path(directory) / "circles.csv"
            table.to_csv(csv_path, index=False)
            drawn = []
            original = annotate_video.cv2.circle
            def record(frame, *args):
                drawn.append(frame.copy())
                return original(frame, *args)
            with patch.object(annotate_video.cv2, "circle", side_effect=record):
                annotate_video.annotate_video_with_detections(str(self.video), str(csv_path), str(output))
            self.assertEqual(len(drawn), 10)
            for idx, (frame, source) in enumerate(zip(drawn, self.decoded)):
                errors = [float(np.abs(frame.astype(int) - cand.astype(int)).mean()) for cand in self.decoded]
                self.assertEqual(int(np.argmin(errors)), idx, errors)
                np.testing.assert_allclose(frame, source, atol=4)
            cap = cv2.VideoCapture(str(output))
            count = 0
            while cap.read()[0]:
                count += 1
            cap.release()
            self.assertEqual(count, 10)

    def test_variable_project_pipeline_uses_original_dlc_frame_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            source, config = synthetic_project(project, fit_maze=False)
            video = project / "variable.mkv"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-vf",
                r"setpts=if(lt(N\,20)\,N\,20+3*(N-20))/(20*TB)",
                "-fps_mode", "vfr", "-c:v", "ffv1", str(video)], check=True, capture_output=True)
            config["frame_rate_mode"] = "variable"
            config["video_fps"] = 123  # Ignored in this mode.
            workflow.save_project_config(project, config)
            video_cfg = workflow.load_video_config(project)
            video_cfg["video"] = str(video)
            video_cfg.to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
            workflow.detect_mazes(str(project))
            np.random.seed(7)
            workflow.run_project(str(project))
            batch = pd.read_csv(project / "all_indices.csv").iloc[0]
            merged = pd.read_csv(project / "variable_merged.csv")
            self.assertEqual(batch.Experiment_end, 25)
            self.assertEqual(batch.Time_to_enter_escape_box, 1.5)
            self.assertEqual(merged.Frame.max(), 25)
            self.assertAlmostEqual(merged.Timestamp_seconds.max(), 1.75)
            self.assertAlmostEqual(merged.Trial_time_seconds.max(), 1.5)

    def test_pyav_demux_decode_and_ffprobe_agree_across_vfr_bframes_and_audio_offset(self):
        import video_timing
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bframes = root / "vfr_bframes.mp4"
            encode = [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=10:duration=1",
                "-vf", r"setpts=if(lt(N\,4)\,N\,4+3*(N-4))/(10*TB)",
                "-fps_mode", "vfr", "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p",
            ]
            # Keep all packets visible for the fast-path comparison. Some FFmpeg
            # versions use an MP4 edit list that excludes the last packet.
            subprocess.run([*encode, "-use_editlist", "0", str(bframes)], check=True, capture_output=True)
            delayed = root / "delayed.mkv"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
                "-itsoffset", "0.5", "-i", str(self.video),
                "-map", "1:v:0", "-map", "0:a:0", "-c:v", "copy", "-c:a", "flac", "-t", "2.5",
                str(delayed),
            ], check=True, capture_output=True)
            for sample in (self.video, bframes, delayed):
                with self.subTest(video=sample.name):
                    demux = video_timing._read_timestamps_pyav_demux(str(sample))
                    decode = video_timing._read_timestamps_pyav_decode(str(sample))
                    probe = video_timing._read_timestamps_ffprobe(str(sample))
                    self.assertIsNotNone(demux)
                    np.testing.assert_allclose(demux.timestamps, probe.timestamps, atol=1e-5)
                    np.testing.assert_allclose(decode.timestamps, probe.timestamps, atol=1e-5)
                    self.assertAlmostEqual(demux.playback_offset, probe.playback_offset, places=5)
                    self.assertAlmostEqual(decode.playback_offset, probe.playback_offset, places=5)

            # With an edit list the final packet may be marked for discard.
            # The workflow must match the displayed frames even when the packet
            # scan declines the file and timing comes from the decoder.
            edited = root / "vfr_edited.mp4"
            subprocess.run([*encode, "-use_editlist", "1", str(edited)], check=True, capture_output=True)
            timing = load_video_timing(edited, {"frame_rate_mode": "variable"})
            probe = video_timing._read_timestamps_ffprobe(str(edited))
            np.testing.assert_allclose(timing.timestamps, probe.timestamps, atol=1e-5)
            self.assertAlmostEqual(timing.playback_offset, probe.playback_offset, places=5)


if __name__ == "__main__":
    unittest.main()
