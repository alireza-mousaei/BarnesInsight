"""Project loading, preflight validation, exports and entry-point parity."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import tempfile
import unittest
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

import annotate_video
import maze_registration_core as reg_core
import workflow
from output_files import write_csv
from video_timing import VideoTiming, load_video_timing
from tests.helpers import synthetic_project, dlc_table


def _simple_registration(num_holes: int = 4, image_size: tuple[int, int] = (640, 480)) -> reg_core.MazeRegistrationResult:
    cfg = reg_core.MazeTemplateConfig(num_holes=num_holes, ring_radius=0.88, hole_radius=0.05)
    h_mat = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return reg_core.build_registration_from_homography(h_mat, cfg, image=None, image_size=image_size)


class WorkflowPreflightTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name)
        self.video = self.project / "trial.avi"
        self.video.touch()
        self.pose = self.project / "trial_DLC.csv"
        dlc_table().to_csv(self.pose)
        self.config = workflow.load_default_config()
        self.config.update(num_of_holes=4, anterior_bodyparts=["front"], posterior_bodyparts=["back"],
                           DLC_suffix="_DLC", frame_rate_mode="constant", min_visit_seconds=0.05)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(workflow, "_normalize_frame_range", return_value=(0, 3, 4)))
        # The saved maze file is a placeholder; loading it returns the test's registration.
        (self.project / "trial_maze.json").write_text("{}")
        self.detector = self.stack.enter_context(
            patch.object(workflow.reg_core, "load_registration_json"))

    def analyze(self, **kwargs):
        kwargs.setdefault("on_existing", "overwrite")
        return workflow.recognize_maze_and_process(str(self.video), self.config, 0, 3,
                                                    kwargs.pop("coords", (20, 10)), **kwargs)

    def test_invalid_dlc_is_rejected_before_detection_or_export(self):
        dlc_table([0, 1, 3]).to_csv(self.pose)
        with self.assertRaisesRegex(ValueError, "every selected trial frame"):
            self.analyze()
        self.detector.assert_not_called()
        self.assertFalse((self.project / "trial_indices.csv").exists())

    def test_unselected_or_invalid_escape_coordinates_are_rejected_before_detection(self):
        for coords in ((0, 0), (np.nan, 1), (1,), None):
            with self.subTest(coords=coords), self.assertRaisesRegex(ValueError, "escape-hole"):
                self.analyze(coords=coords)
        self.detector.assert_not_called()

    def test_invalid_settings_fail_before_detection(self):
        for key, value in (("smoothing_window_seconds", -0.1), ("min_visit_seconds", -0.1),
                           ("max_gap_seconds", -0.1), ("anatomical_coherence_body_lengths", 0),
                           ("trajectory_smoothing_seconds", -0.1), ("physical_maze_diameter", 0),
                           ("critical_angle", np.inf), ("dlc_confidence_cutoff", 1.1)):
            original = self.config[key]
            self.config[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.analyze()
            self.config[key] = original
        self.detector.assert_not_called()

    def test_outputs_cannot_alias_each_other_or_the_tracking_input(self):
        original = self.pose.read_bytes()
        for suffixes in ({"merged": "_DLC.csv"}, {"indices": "_merged.csv"}, {"centroids": ".avi"}):
            with self.subTest(suffixes=suffixes), self.assertRaises(ValueError):
                self.analyze(output_suffixes=suffixes)
        self.detector.assert_not_called()
        self.assertEqual(self.pose.read_bytes(), original)

    def test_legacy_csv_maze_file_is_rejected_before_detection(self):
        legacy_csv = self.project / "trial_maze.csv"
        legacy_csv.write_text("Frame,Center_X,Center_Y,Radius,Cluster\n0,50,50,100,main_maze\n")
        with self.assertRaisesRegex(ValueError, "Legacy CSV maze files are no longer supported"):
            self.analyze(maze_file=str(legacy_csv))
        self.detector.assert_not_called()

    def test_empty_geometry_or_completely_missing_pose_does_not_export_zero_scores(self):
        previous = self.project / "trial_indices.csv"
        previous.write_text("previous successful results")
        for wrong_holes in (True, False):
            self.detector.return_value = _simple_registration(num_holes=6 if wrong_holes else 4)
            with self.subTest(wrong_holes=wrong_holes):
                if not wrong_holes:
                    table = dlc_table()
                    table.iloc[:, :] = np.nan
                    table.to_csv(self.pose)
                with self.assertRaisesRegex(ValueError, "does not match|number of holes|No usable"):
                    self.analyze()
            self.assertEqual(previous.read_text(), "previous successful results")
            self.assertFalse((self.project / "trial_event_timeline.csv").exists())


class ProjectFileTests(unittest.TestCase):
    def test_omitted_timing_mode_uses_current_default(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            self.assertEqual(workflow.load_project_config(project)["frame_rate_mode"], "variable")
            (project / workflow.CONFIG_FILE).write_text("video_fps: 29.97\n")
            self.assertEqual(workflow.load_project_config(project)["frame_rate_mode"], "variable")
            video = project / "video.avi"
            video.touch()
            clock = VideoTiming(timestamps=[0, .1])
            with patch("video_timing._read_timestamps", return_value=clock) as probe:
                timing = load_video_timing(video)
            probe.assert_called_once()
            self.assertIs(timing, clock)

    def test_discovery_excludes_directories_and_generated_review_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "folder.mp4").mkdir()
            for name in ("b.mp4", "a.MOV", "a_annotated.avi", "b_detections.avi"):
                (project / name).touch()
            table = workflow.create_video_config(project)
            self.assertEqual([Path(p).name for p in table.video], ["a.MOV", "b.mp4"])

    def test_invalid_video_lists_are_not_rewritten(self):
        for table in (pd.DataFrame({"wrong": ["video.avi"]}), pd.DataFrame({"video": [np.nan]}),
                      pd.DataFrame({"video": ["trial.mp4", "trial.avi"]}),
                      pd.DataFrame({"video": ["trial.avi", "trial.avi"]})):
            with self.subTest(table=table), tempfile.TemporaryDirectory() as directory:
                project = Path(directory)
                path = project / workflow.VIDEO_CONFIG_FILE
                table.to_csv(path, index=False)
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    workflow.load_video_config(project)
                self.assertEqual(path.read_bytes(), before)

    def test_cancelled_workflow_reselection_preserves_saved_tags(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "trial.avi").touch()
            workflow.save_project_config(project, {"frame_rate_mode": "constant"})
            pd.DataFrame([dict(video="trial.avi", start_frame=10, end_frame=30,
                               escape_box_coordinates="(20, 10)")]).to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
            with patch("builtins.input", return_value="y"), \
                 patch("widget.select_hole", return_value=(None, None)), \
                 patch("pyqt_player.mark_video_frames", return_value=None):
                workflow.select_escape_boxes(str(project))
                workflow.mark_start_end(str(project))
            saved = pd.read_csv(project / workflow.VIDEO_CONFIG_FILE).iloc[0]
            self.assertEqual((saved.start_frame, saved.end_frame), (10, 30))
            self.assertEqual(saved.escape_box_coordinates, "(20, 10)")

    def test_abort_labeling_breaks_batch_loops_and_keeps_saved_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            for name in ("a.avi", "b.avi", "c.avi"):
                (project / name).touch()
            workflow.save_project_config(project, {"frame_rate_mode": "constant"})
            pd.DataFrame([
                dict(video="a.avi", start_frame=0, end_frame=0, escape_box_coordinates="(0, 0)"),
                dict(video="b.avi", start_frame=10, end_frame=20, escape_box_coordinates="(30, 40)"),
                dict(video="c.avi", start_frame=50, end_frame=60, escape_box_coordinates="(70, 80)"),
            ]).to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)

            with patch("widget.select_hole", side_effect=[(11, 22), workflow.LabelingAborted()]) as select:
                workflow.select_escape_boxes(str(project), on_existing="overwrite")
            self.assertEqual(select.call_count, 2)
            saved = pd.read_csv(project / workflow.VIDEO_CONFIG_FILE)
            self.assertEqual(saved["escape_box_coordinates"].tolist(), ["(11, 22)", "(30, 40)", "(70, 80)"])

            with patch("pyqt_player.mark_video_frames", side_effect=[(5, 25), workflow.LabelingAborted()]) as mark:
                workflow.mark_start_end(str(project), on_existing="overwrite")
            self.assertEqual(mark.call_count, 2)
            saved = pd.read_csv(project / workflow.VIDEO_CONFIG_FILE)
            self.assertEqual(saved["start_frame"].tolist(), [5, 10, 50])
            self.assertEqual(saved["end_frame"].tolist(), [25, 20, 60])

    def test_atomic_csv_and_yaml_failures_preserve_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "result.csv"
            destination.write_text("previous")
            table = Mock()
            def broken(path, **kwargs):
                Path(path).write_text("partial")
                raise OSError("disk full")
            table.to_csv.side_effect = broken
            with self.assertRaisesRegex(OSError, "disk full"):
                write_csv(table, destination)
            self.assertEqual(destination.read_text(), "previous")
            config = Path(directory) / workflow.CONFIG_FILE
            config.write_text("previous config")
            with patch.object(workflow.yaml, "safe_dump", side_effect=ValueError("bad setting")):
                with self.assertRaises(ValueError):
                    workflow.save_project_config(Path(directory), {})
            self.assertEqual(config.read_text(), "previous config")
            self.assertEqual(len(list(Path(directory).iterdir())), 2)


class ProjectIntegrationTests(unittest.TestCase):
    def test_pipeline_filters_before_weighting_with_project_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            video, config = synthetic_project(project)
            config.update(maze_buffer_zone=-.1, average_mouse_body_length=20,
                          body_length_per_second_threshold=2, dlc_confidence_cutoff=.25)
            dlc_path = project / "trial_DLC.csv"
            data = pd.read_csv(dlc_path, header=[0, 1, 2], index_col=0)
            for part in workflow.DEFAULT_ANTERIOR + workflow.DEFAULT_POSTERIOR:
                data[("synthetic", part, "x")] = 512 if part in workflow.DEFAULT_ANTERIOR else 500
                data[("synthetic", part, "likelihood")] = .3
            data[("synthetic", "snout", "x")] = 520
            data[("synthetic", "snout", "likelihood")] = 1.0
            # 3 pixels in 0.05 seconds exceeds the configured 20 * 2 pixels/s.
            data.loc[6, ("synthetic", "snout", "x")] = 523
            # This marker is inside 1.1 radii but outside the configured 0.9 radii.
            data[("synthetic", "left_ear", "x")] = 1000
            data[("synthetic", "left_ear", "likelihood")] = 1.0
            # Reject every anterior point at frame 8, while the posterior moves
            # one pixel: recovery must follow it with the observed body vector.
            for part in workflow.DEFAULT_ANTERIOR:
                data.loc[8, ("synthetic", part, "x")] += 3
            for part in workflow.DEFAULT_POSTERIOR:
                data.loc[8, ("synthetic", part, "x")] += 1
            data.to_csv(dlc_path)
            workflow.save_project_config(project, config)
            config = workflow.load_project_config(project)
            _, centroids, _, _, _ = workflow.recognize_maze_and_process(
                str(video), config, 5, 35, (942, 512), dlc_file=str(dlc_path), save_intermediate=True,
            )
            self.assertTrue((project / "trial_maze.json").is_file())
            f = lambda p: .30 / (1 + np.exp(-9 * (p - .35))) + .70 / (1 + np.exp(-50 * (p - .75)))
            high = 1.0
            low = (f(.3) - f(0)) / (f(1) - f(0))
            expected = (520 * high + 2 * low * 512) / (high + 2 * low)
            frames = [5, 6, 7, 8, 9]
            expected_positions = [expected, 512, expected, expected + 1, expected]
            # Weighting runs in the maze plane; the fitted homography of this near-overhead
            # synthetic video is not exactly a similarity, so image positions differ by <1e-3 px.
            np.testing.assert_allclose(centroids.loc[frames, "Anterior_X"], expected_positions, atol=1e-3)
            saved = pd.read_csv(project / "trial_centroids.csv").set_index("Frame")
            np.testing.assert_allclose(saved.loc[frames, "Anterior_X"], expected_positions, atol=1e-3)
            for column in ("Anterior_plane_X", "Anterior_plane_Y", "Posterior_plane_X", "Posterior_plane_Y"):
                self.assertIn(column, saved.columns)

            # Resume rescores the video when the weighting changes.
            workflow.recognize_maze_and_process(
                str(video), config | {"keypoint_weighting": "linear"}, 5, 35, (942, 512), dlc_file=str(dlc_path),
                save_intermediate=True, on_existing="resume",
            )
            saved = pd.read_csv(project / "trial_centroids.csv").set_index("Frame")
            self.assertAlmostEqual(saved.loc[5, "Anterior_X"], (520 + 2 * .3 * 512) / (1 + 2 * .3), delta=1e-3)

    def test_batch_and_direct_analysis_produce_the_same_results_and_rounded_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            video, config = synthetic_project(project)
            workflow.run_project(str(project))
            self.assertTrue((project / "trial_maze.json").is_file())
            batch = pd.read_csv(project / "all_indices.csv").iloc[0]
            batch_merged = pd.read_csv(project / "trial_merged.csv")
            # Merged dataframe preserves frames * (num_holes + 1) rows with elliptical columns
            self.assertEqual(len(batch_merged), (35 - 5 + 1) * 7)
            for _, frame in batch_merged.groupby("Frame"):
                self.assertEqual(frame.Cluster.tolist(), ["0", "1", "2", "3", "4", "5", "main_maze"])
            for col in ("Center_X", "Center_Y", "Radius", "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle"):
                self.assertIn(col, batch_merged.columns)
                np.testing.assert_array_equal(batch_merged[col], batch_merged[col].round(2))
            for col in ("Timestamp_seconds", "Trial_time_seconds"):
                np.testing.assert_array_equal(batch_merged[col], batch_merged[col].round(5))
            state = json.loads((project / "trial_analysis_state.json").read_text())
            self.assertEqual(state["toolkit_version"], workflow.get_toolkit_version())
            batch_timeline = pd.read_csv(project / "trial_event_timeline.csv")
            self.assertEqual(batch_timeline.Frame.tolist(), list(range(5, 36)))
            for key in ("Reference_error", "Working_error", "Repetitive_error"):
                self.assertEqual(batch_timeline.iloc[-1][key], batch[key])
            self.assertEqual(batch.Experiment_end, 35)
            self.assertEqual(batch_merged.Frame.max(), 35)
            self.assertEqual(batch_merged.Cluster.nunique(), 7)
            self.assertGreaterEqual(batch.Time_to_find_escape_box, 0)
            self.assertLessEqual(batch.Time_to_find_escape_box, 1.5)

            _, _, _, _, indices = workflow.recognize_maze_and_process(
                str(video), config, 5, 59, (942, 512),
                dlc_file=str(project / "trial_DLC.csv"), on_existing="overwrite",
            )
            pd.testing.assert_frame_equal(pd.read_csv(project / "trial_event_timeline.csv"), batch_timeline)
            for key, value in indices.items():
                if key == "Notes":
                    continue
                if isinstance(value, float) and np.isnan(value):
                    self.assertTrue(pd.isna(batch[key]), key)  # e.g. Escaped, not recorded
                else:
                    self.assertEqual(value, batch[key], key)
            pd.testing.assert_frame_equal(pd.read_csv(project / "trial_merged.csv"), batch_merged)

    def test_detect_mazes_headless_batch_reused_by_run_project_and_annotator(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            video, _ = synthetic_project(project, fit_maze=False)

            summary = workflow.detect_mazes(str(project))
            self.assertEqual(len(summary), 1)
            row = summary.iloc[0]
            self.assertTrue(bool(row["accepted"]))
            self.assertEqual(int(row["supported_holes"]), 6)
            self.assertEqual(int(row["num_holes"]), 6)
            self.assertFalse(bool(row["reused"]))
            json_path = Path(row["json_path"])
            self.assertEqual(json_path, project / "trial_maze.json")
            self.assertTrue(json_path.is_file())

            # run_project reuses the saved JSON by default without re-running detection
            with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("must reuse JSON")):
                workflow.run_project(str(project))
            indices = pd.read_csv(project / "all_indices.csv").iloc[0]
            self.assertIn("trial_maze.json", str(indices["Notes"]))

            # annotate_video_with_detections directly accepts the saved _maze.json file
            out_video = project / "trial_json_preview.avi"
            annotate_video.annotate_video_with_detections(str(video), str(json_path), str(out_video))
            cap = cv2.VideoCapture(str(out_video))
            try:
                self.assertTrue(cap.isOpened())
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 60)
            finally:
                cap.release()

    def test_headless_local_ellipse_refinement_and_physical_maze_diameter_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            _, config = synthetic_project(project, fit_maze=False)

            # Opting out keeps the circular template projected by the homography.
            summary_glob = workflow.detect_mazes(str(project), refine_local=False)
            self.assertEqual(int(summary_glob.iloc[0]["local_ellipses"]), 0)

            # New projects refine the holes into local 5-DOF ellipses by default.
            summary_ell = workflow.detect_mazes(str(project), on_existing="overwrite")
            self.assertEqual(int(summary_ell.iloc[0]["local_ellipses"]), 6)
            loaded = reg_core.load_registration_json(project / "trial_maze.json")
            self.assertEqual(len(loaded.local_corrections), 6)
            for corr in loaded.local_corrections.values():
                self.assertIsNotNone(corr.semi_major)
                self.assertIsNotNone(corr.semi_minor)
                self.assertIsNotNone(corr.major_axis_angle_deg)

            # Uncalibrated default (physical_maze_diameter=None) stays in px / px/s
            workflow.run_project(str(project))
            px_row = pd.read_csv(project / "all_indices.csv").iloc[0]
            self.assertEqual(px_row["Total_distance_unit"], "px")
            self.assertEqual(px_row["Distance_before_escape_unit"], "px")
            self.assertEqual(px_row["Average_speed_unit"], "px/s")
            dist_px = float(px_row["Total_distance_traveled"])

            # Providing physical_maze_diameter (cm) auto-calibrates distance & speed to cm / cm/s
            config["physical_maze_diameter"] = 122.0
            workflow.save_project_config(project, config)
            workflow.run_project(str(project), on_existing="overwrite")
            cm_row = pd.read_csv(project / "all_indices.csv").iloc[0]
            self.assertEqual(cm_row["Total_distance_unit"], "cm")
            self.assertEqual(cm_row["Distance_before_escape_unit"], "cm")
            self.assertEqual(cm_row["Average_speed_unit"], "cm/s")
            # Outer platform radius in synthetic_project is 490 px (diameter 980 px)
            expected_cm = dist_px * (122.0 / 980.0)
            self.assertAlmostEqual(float(cm_row["Total_distance_traveled"]), expected_cm, delta=1.5)
            state = json.loads((project / "trial_analysis_state.json").read_text())
            calib = state["analysis_parameters"]["distance_calibration"]
            self.assertEqual(calib["mode"], "maze_plane_cm")
            self.assertEqual(calib["physical_maze_diameter_cm"], 122.0)
            self.assertAlmostEqual(calib["maze_plane_radius_px"], 490.0, delta=3.0)
            self.assertAlmostEqual(
                calib["cm_per_maze_plane_px"], 122.0 / (2.0 * calib["maze_plane_radius_px"])
            )


class WorkflowUtilityTests(unittest.TestCase):
    def test_analysis_core_imports_without_numba_matplotlib_or_gui_packages(self):
        code = '''
import builtins
original_import = builtins.__import__
def required_only(name, *args, **kwargs):
    if name.split('.')[0] in {'numba', 'matplotlib', 'PyQt6', 'widget'}:
        raise ImportError('Optional UI/retired dependency was imported: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = required_only
import barnes_maze
import workflow
import dlc_processing
import maze_registration_core
'''
        completed = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_csv_mover_handles_empty_suffix_and_does_not_move_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            videos, csvs = Path(directory) / 'videos', Path(directory) / 'csvs'
            videos.mkdir()
            csvs.mkdir()
            for name in ('trial.MP4', 'notes.txt'):
                (videos / name).touch()
            for name in ('trial.csv', 'trial.txt', 'notes.csv'):
                (csvs / name).write_text(name)
            workflow.move_matching_csvs(videos, csvs, {'DLC_suffix': ''})
            self.assertTrue((videos / 'trial.csv').exists())
            self.assertTrue((csvs / 'trial.txt').exists())
            self.assertTrue((csvs / 'notes.csv').exists())


if __name__ == "__main__":
    unittest.main()
