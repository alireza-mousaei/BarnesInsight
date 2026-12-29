"""Frame-aligned error counts, static scoreboards and fixed centroid colors."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

import annotate_video
import barnes_maze as bm
import maze_plane
import maze_registration_core as reg_core
import workflow
from tests.helpers import interaction_table, interaction_events, review_geometry, make_video
from project_config import trial_end_frame
from quality_checks import AnalysisQualityWarning
from video_timing import VideoTiming


ERROR_COLUMNS = list(annotate_video.ERROR_COLUMNS)


class ErrorTimelineTests(unittest.TestCase):
    def calculate(self, data, **kwargs):
        settings = dict(escape_box_cluster=3, start_frame=2, end_frame=28, fps=10,
                        min_visit_seconds=0.2, max_gap_seconds=0.0,
                        num_of_holes=4, return_event_timeline=True)
        settings.update(kwargs)
        return bm.calculate_indices(data, **settings)

    def test_each_visit_increments_once_and_escape_freezes_all_counts(self):
        data = interaction_events([(0, 3, 5), (1, 8, 9), (0, 12, 13),
                                   (0, 16, 17), (3, 20, 21), (2, 25, 26)])
        shuffled = data.sample(frac=1, random_state=4)
        before = shuffled.copy(deep=True)
        result, indices, timeline = self.calculate(shuffled)
        self.assertEqual(list(timeline.columns), ["Frame", *ERROR_COLUMNS])
        self.assertEqual(timeline.Frame.tolist(), list(range(2, 29)))
        expected = np.zeros((27, 3), dtype=int)
        for frame, counts in [(3, [1, 0, 0]), (8, [2, 0, 0]),
                              (12, [2, 1, 0]), (16, [2, 1, 1])]:
            expected[frame - 2:] = counts
        np.testing.assert_array_equal(timeline[ERROR_COLUMNS], expected)
        self.assertEqual([indices[name] for name in ERROR_COLUMNS], [2, 1, 1])
        self.assertEqual(timeline.iloc[-1][ERROR_COLUMNS].tolist(), [indices[name] for name in ERROR_COLUMNS])
        self.assertTrue(all(pd.api.types.is_integer_dtype(timeline[column]) for column in timeline))
        self.assertFalse(set(ERROR_COLUMNS).intersection(result.columns))
        pd.testing.assert_frame_equal(shuffled, before)
        # Existing callers can still unpack two results.
        old_table, old_indices = self.calculate(data, return_event_timeline=False)
        self.assertEqual(old_indices, indices)
        self.assertEqual(len(old_table), len(result))

    def test_gap_filling_and_minimum_duration_define_the_counted_events(self):
        data = interaction_events([(0, 2, 3), (0, 5, 6), (1, 10, 10), (0, 13, 15)])
        result, indices, timeline = self.calculate(data, start_frame=0, min_visit_seconds=0.3,
                                                  max_gap_seconds=0.1)
        # The two short bouts become one accepted event after filling frame 4.
        self.assertEqual(timeline.loc[timeline.Frame == 2, "Reference_error"].item(), 1)
        self.assertEqual(timeline.loc[timeline.Frame == 6, "Working_error"].item(), 0)
        self.assertEqual(timeline.loc[timeline.Frame == 13, "Working_error"].item(), 0)
        self.assertEqual(timeline.loc[timeline.Frame == 13, "Repetitive_error"].item(), 1)
        self.assertEqual([indices[name] for name in ERROR_COLUMNS], [1, 0, 1])
        self.assertEqual(result.loc[(result.Frame == 10) & (result.Cluster == 1), "Is_mouse_interacting"].item(), 0)

    def test_simultaneous_starts_select_one_hole_before_counting_visits(self):
        data = interaction_events([(0, 3, 4), (1, 3, 4), (0, 8, 9)])
        data['Body_angle'] = data.Cluster.map({0: 10., 1: 20.})
        data['Anterior_dist'] = 5.
        cleaned, indices, timeline = self.calculate(data)
        self.assertEqual(timeline.loc[timeline.Frame == 3, "Reference_error"].item(), 1)
        self.assertEqual([indices[name] for name in ERROR_COLUMNS], [1, 0, 1])
        self.assertLessEqual(cleaned.groupby('Frame').Is_mouse_interacting.sum().max(), 1)

    def test_repetitive_errors_are_excluded_from_working_errors(self):
        # Visits: 0 (ref), 1 (ref), 0 (work), 0 (rep), 0 (rep), 1 (work), 3 (escape).
        data = interaction_events([
            (0, 2, 3), (1, 6, 7), (0, 10, 11), (0, 14, 15),
            (0, 18, 19), (1, 22, 23), (3, 26, 27),
        ])
        _, indices, timeline = self.calculate(data)
        expected = np.zeros((27, 3), dtype=int)
        for frame, counts in [
            (2, [1, 0, 0]),
            (6, [2, 0, 0]),
            (10, [2, 1, 0]),
            (14, [2, 1, 1]),
            (18, [2, 1, 2]),
            (22, [2, 2, 2]),
        ]:
            expected[frame - 2:] = counts
        np.testing.assert_array_equal(timeline[ERROR_COLUMNS], expected)
        self.assertEqual([indices[name] for name in ERROR_COLUMNS], [2, 2, 2])
        # Every visit before escape increments exactly one error counter.
        rises = np.diff(np.vstack([np.zeros((1, 3), dtype=int), timeline[ERROR_COLUMNS].to_numpy()]), axis=0)
        self.assertTrue(np.all(np.isin(rises.sum(axis=1), [0, 1])))
        self.assertEqual(int(rises.sum()), 6)

    def test_interaction_times_and_first_hole_deviation_use_cleaned_visits(self):
        # Escape hole 3 of 4; each frame lasts 0.1 s.
        data = interaction_events([(0, 3, 5), (1, 8, 9), (0, 12, 13),
                                   (0, 16, 17), (3, 20, 21), (2, 25, 26)])
        _, indices, _ = self.calculate(data)
        self.assertEqual(indices["Time_interacting_with_escape_box"], 0.2)
        # Holes 0 (0.3 + 0.2 + 0.2 s), 1 (0.2 s) and 2 (0.2 s, after escape) all count.
        self.assertEqual(indices["Time_interacting_with_non_escape_holes"], 1.1)
        # First visit is hole 0, one position from hole 3 on a 4-hole maze.
        self.assertEqual(indices["First_hole_angle_deviation"], 90.0)
        # A bout removed as too short counts for nothing.
        _, short, _ = self.calculate(interaction_events([(1, 4, 4), (2, 8, 10)]))
        self.assertEqual(short["Time_interacting_with_non_escape_holes"], 0.3)
        self.assertEqual(short["First_hole_angle_deviation"], 90.0)
        _, direct, _ = self.calculate(interaction_events([(3, 4, 6), (1, 9, 10)]))
        self.assertEqual(direct["First_hole_angle_deviation"], 0.0)
        self.assertEqual(direct["Time_interacting_with_escape_box"], 0.3)
        _, opposite, _ = self.calculate(interaction_events([(1, 4, 6)]))
        self.assertEqual(opposite["First_hole_angle_deviation"], 180.0)
        _, forty, _ = self.calculate(interaction_events([(1, 4, 6)]), escape_box_cluster=38,
                                     num_of_holes=40)
        self.assertAlmostEqual(forty["First_hole_angle_deviation"], 27.0)

    def test_unavailable_interaction_measures_are_nan(self):
        _, none, _ = self.calculate(interaction_events([]))
        self.assertTrue(np.isnan(none["First_hole_angle_deviation"]))
        self.assertTrue(np.isnan(none["Time_to_find_escape_box"]))
        # Tracked but never at a hole: zero time, not missing.
        self.assertEqual(none["Time_interacting_with_escape_box"], 0.0)
        self.assertEqual(none["Time_interacting_with_non_escape_holes"], 0.0)
        untracked = interaction_events([(0, 3, 5)])
        untracked[["Anterior_X", "Posterior_X"]] = np.nan
        _, missing, _ = self.calculate(untracked)
        self.assertTrue(np.isnan(missing["Time_interacting_with_escape_box"]))
        self.assertTrue(np.isnan(missing["Time_interacting_with_non_escape_holes"]))

    def test_interaction_time_follows_variable_frame_timestamps(self):
        timing = VideoTiming(timestamps=[0, .1, .2, .6, 1.1, 1.3, 1.7, 2.1])
        data = interaction_events([(0, 2, 4)], frames=8)
        _, indices, _ = self.calculate(data, start_frame=1, end_frame=7, timing=timing,
                                       min_visit_seconds=0.1)
        # Frames 2-4 last 0.4 + 0.5 + 0.2 s.
        self.assertEqual(indices["Time_interacting_with_non_escape_holes"], 1.1)

    def test_no_events_and_missing_geometry_frames_still_produce_a_full_trial_clock(self):
        data = interaction_events([])
        data = data.loc[data.Frame != 7]
        _, indices, timeline = self.calculate(data)
        self.assertEqual(timeline.Frame.tolist(), list(range(2, 29)))
        self.assertFalse(timeline[ERROR_COLUMNS].to_numpy().any())
        self.assertEqual([indices[name] for name in ERROR_COLUMNS], [0, 0, 0])
        self.assertTrue(np.isnan(indices["Time_to_find_escape_box"]))

    def test_variable_timing_trial_cap_uses_original_frame_numbers(self):
        timing = VideoTiming(timestamps=[0, .1, .2, .6, 1.1, 1.3, 1.7, 2.1])
        data = interaction_events([(0, 2, 4)], frames=8)
        _, indices, timeline = self.calculate(data, start_frame=1, end_frame=7, timing=timing,
                                              max_trial_duration=.7, min_visit_seconds=0.1)
        self.assertEqual(timeline.Frame.tolist(), [1, 2, 3])
        self.assertEqual(timeline.Reference_error.tolist(), [0, 1, 1])
        self.assertEqual(indices["Experiment_end"], 3)


class TimelineWorkflowTests(unittest.TestCase):
    def test_processed_annotation_forwards_toggle_and_custom_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory).resolve()
            video = project / "trial.v1.avi"
            pd.DataFrame([dict(video=video.name)]).to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
            workflow.save_project_config(project, workflow.load_default_config())
            video.touch()
            (project / "trial.v1_merged.csv").touch()
            with patch.object(annotate_video, "annotate_video_with_csv", return_value="annotated.mp4") as render:
                workflow.annotate_processed_videos(str(project))
                self.assertTrue(render.call_args.kwargs["show_live_indices"])
                self.assertEqual(render.call_args.kwargs["event_timeline_path"], str(project / "trial.v1_event_timeline.csv"))
                workflow.annotate_processed_videos(str(project), show_live_indices=False)
                self.assertFalse(render.call_args.kwargs["show_live_indices"])
                (project / "trial.v1_custom.csv").touch()
                workflow.annotate_processed_videos(str(project), output_suffixes={"merged": "_custom.csv", "event_timeline": "_events.csv"})
                self.assertEqual(render.call_args.args[1], str(project / "trial.v1_custom.csv"))
                self.assertEqual(render.call_args.kwargs["event_timeline_path"], str(project / "trial.v1_events.csv"))

    def test_analysis_exports_timeline_with_intermediate_saving_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            video = project / "trial.v1.avi"
            make_video(video, frames=30)
            parts = workflow.DEFAULT_ANTERIOR + workflow.DEFAULT_POSTERIOR
            columns = pd.MultiIndex.from_product([["scorer"], parts, ["x", "y", "likelihood"]])
            dlc = project / "trial.v1_DLC.csv"
            pd.DataFrame(np.ones((30, len(columns))), columns=columns).to_csv(dlc)
            data = interaction_events([(0, 3, 5), (1, 8, 9), (0, 12, 13), (0, 16, 17), (3, 20, 21)])
            geometry = review_geometry(range(30))
            extra = geometry.copy()
            extra["Cluster"] += 2
            extra["Center_X"] += 100
            geometry = pd.concat([geometry, extra], ignore_index=True)
            config = workflow.load_default_config()
            config.update(num_of_holes=4, min_visit_seconds=0.01, max_gap_seconds=0.0)
            quality = Mock(accepted=True, status="good", heuristic_score=99.0, supported_hole_count=4)
            mock_reg = Mock(quality=quality, registration_source={})
            # The maze plane is the identity here; scoring functions are mocked below.
            plane = Mock(radius_px=100.0)
            plane.to_plane.side_effect = lambda points: np.asarray(points, dtype=float).reshape(-1, 2)
            plane.describe.return_value = {}
            (project / "trial.v1_maze.json").write_text("{}")  # Placeholder; loading is mocked.
            with patch.object(workflow.reg_core, "load_registration_json", return_value=mock_reg), \
                 patch.object(workflow.reg_core, "registration_to_dataframe", return_value=geometry), \
                 patch.object(workflow.maze_plane, "maze_plane_from_registration", return_value=plane), \
                 patch.object(workflow.maze_plane, "plane_geometry_template",
                              return_value=geometry.loc[geometry.Frame == 0].drop(columns="Frame")), \
                 patch.object(workflow.maze_plane, "rectify_keypoints", side_effect=lambda data, _plane: data), \
                 patch.object(workflow.maze_plane, "centroids_for_export", side_effect=lambda data, _plane: data), \
                 patch.object(workflow.maze_plane, "table_to_image", side_effect=lambda data, *_: data), \
                 patch.object(bm, "dlc_to_centroids", return_value=pd.DataFrame()), \
                 patch.object(bm, "merge_and_calculate_distances", return_value=data), \
                 patch.object(bm, "match_escape_box_to_cluster", return_value=3):
                *_, indices = workflow.recognize_maze_and_process(str(video), config, 2, 28, (30, 30),
                                                                 dlc_file=str(dlc), save_intermediate=False)
            timeline = pd.read_csv(project / "trial.v1_event_timeline.csv")
            self.assertEqual(timeline.Frame.tolist(), list(range(2, 29)))
            self.assertEqual(timeline.iloc[-1][ERROR_COLUMNS].tolist(), [indices[name] for name in ERROR_COLUMNS])
            self.assertTrue((project / "trial.v1_merged.csv").exists())
            self.assertFalse((project / "trial.v1_centroids.csv").exists())
            exported = pd.read_csv(project / "trial.v1_indices.csv").set_index("metric")["value"]
            self.assertEqual(float(exported["Distance_traveled_before_escape"]), 18)
            self.assertEqual(exported["Distance_before_escape_unit"], "px")

    def test_real_video_export_contains_scoreboard_and_all_source_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "trial.avi"
            make_video(video)
            merged = video.with_name("trial_merged.csv")
            review_geometry(range(8)).to_csv(merged, index=False)
            timeline = pd.DataFrame([[frame, int(frame >= 2), int(frame >= 4), int(frame >= 4)]
                                     for frame in range(8)], columns=["Frame", *ERROR_COLUMNS])
            timeline.to_csv(video.with_name("trial_event_timeline.csv"), index=False)
            output = annotate_video.annotate_video_with_csv(str(video), str(merged), show_live_indices=True,
                                                           config={"frame_rate_mode": "constant"})
            capture = cv2.VideoCapture(output)
            frames = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
            capture.release()
            self.assertEqual(len(frames), 8)
            self.assertLess(frames[0][460, 10].mean(), 30)  # black scoreboard backing
            self.assertGreater(frames[0][460, 400].mean(), 180)  # rest of image remains light
            self.assertGreater(np.abs(frames[0][395:478, :160].astype(float) - frames[5][395:478, :160]).sum(), 100)


class ScoringTests(unittest.TestCase):
    def test_default_duration_comes_from_shared_configuration(self):
        defaults = workflow.load_default_config()
        defaults["max_trial_duration"] = 2
        with patch("project_config.load_default_config", return_value=defaults):
            result, indices = bm.calculate_indices(interaction_table([0] * 100), 1, 0, 99, fps=10)
        self.assertEqual(indices["Experiment_end"], 20)
        self.assertEqual(result.Frame.max(), 20)

    def test_cleaned_flags_and_searched_match_counted_events(self):
        flags = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]
        data = pd.concat([interaction_table(flags, "49"), interaction_table([1] * 18, "main_maze")], ignore_index=True)
        # Nonsequential row order must not change chronological searched status.
        data = data.sample(frac=1, random_state=7)
        result, indices = bm.calculate_indices(data, 49, 0, 17, fps=10, num_of_holes=50,
                                               min_visit_seconds=0.4, max_gap_seconds=0.2)
        holes = result[result.Cluster == "49"].sort_values("Frame")
        self.assertEqual(holes.Is_mouse_interacting.tolist(), [0] * 6 + [1] * 10 + [0] * 2)
        self.assertEqual(holes.Searched.tolist(), [0] * 6 + [1] * 12)
        self.assertTrue((result.loc[result.Cluster == "main_maze", ["Is_mouse_interacting", "Searched"]] == 0).all().all())
        self.assertEqual(indices["Time_to_find_escape_box"], 0.6)
        self.assertEqual(indices["Reference_error"], 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video_merged.csv"
            result.to_csv(path, index=False)
            saved = pd.read_csv(path)
            self.assertEqual(saved.Is_mouse_interacting.sum(), 10)

    def test_export_and_metrics_use_configurable_trial_limit(self):
        data = interaction_table([1] * 100, 0)
        result, indices = bm.calculate_indices(data, 0, 10, 99, fps=20,
                                               max_trial_duration=1.5, min_visit_seconds=0.1)
        self.assertEqual(result.Frame.tolist(), list(range(10, 41)))
        self.assertEqual(indices["Experiment_end"], 40)
        self.assertEqual(indices["Time_to_enter_escape_box"], 1.5)
        self.assertEqual(indices["Total_distance_traveled"], 30)
        self.assertEqual(indices["Distance_traveled_before_escape"], 0)
        self.assertEqual(trial_end_frame(10, 99, 29.97, 1), 39)

    def test_distance_before_escape_uses_first_accepted_event_and_known_path(self):
        # Reject the single-frame contact at frame 1; accept frames 3–4.
        data = interaction_table([0, 1, 0, 1, 1, 0, 0], 1)
        positions = np.array([[0, 0], [3, 0], [3, 4], [6, 4], [6, 8], [9, 8], [9, 12]])
        for prefix in ("Anterior", "Posterior"):
            data[[prefix + "_X", prefix + "_Y"]] = positions
        # main_maze radius=200 px -> diameter=400 px -> physical_maze_diameter=100 cm gives 0.25 cm/px
        main_rows = data.assign(Cluster="main_maze", Is_mouse_interacting=0, Radius=200.0)
        repeated = pd.concat([data.assign(Radius=10.0), main_rows], ignore_index=True)
        repeated = repeated.sample(frac=1, random_state=2)
        for diam_cm, expected, unit in ((None, 10, "px"), (100.0, 2.5, "cm")):
            with self.subTest(diam_cm=diam_cm):
                _, indices = bm.calculate_indices(repeated, 1, 0, 6, fps=10,
                    min_visit_seconds=0.2, max_gap_seconds=0.0, physical_maze_diameter=diam_cm)
                self.assertEqual(indices["Time_to_find_escape_box"], .3)
                self.assertEqual(indices["Distance_traveled_before_escape"], expected)
                self.assertEqual(indices["Distance_before_escape_unit"], unit)
                self.assertEqual(indices["Total_distance_traveled"], 21 if diam_cm is None else 5.25)

    def test_distance_before_escape_handles_no_escape_sparse_pose_and_single_position(self):
        data = interaction_table([0] * 6)
        data.loc[2:3, ["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]] = np.nan
        _, indices = bm.calculate_indices(data, 1, 1, 5)
        self.assertTrue(np.isnan(indices["Time_to_find_escape_box"]))
        self.assertEqual(indices["Distance_traveled_before_escape"], 4)
        self.assertEqual(indices["Distance_traveled_before_escape"], indices["Total_distance_traveled"])
        with_maze = pd.concat([data.assign(Radius=5.0), data.assign(Cluster="main_maze", Radius=100.0)], ignore_index=True)
        _, indices = bm.calculate_indices(with_maze, 0, 1, 1, physical_maze_diameter=100.0)
        self.assertEqual(indices["Distance_traveled_before_escape"], 0)
        self.assertEqual(indices["Distance_before_escape_unit"], "cm")

    def test_distance_before_escape_excludes_positions_after_escape_when_pose_is_missing(self):
        data = interaction_table([0, 0, 0, 1, 1, 0])
        data.loc[3, ["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]] = np.nan
        _, indices = bm.calculate_indices(data, 0, 0, 5, fps=10, min_visit_seconds=0.2, max_gap_seconds=0.0)
        self.assertEqual(indices["Distance_traveled_before_escape"], 2)
        self.assertEqual(indices["Total_distance_traveled"], 5)


class ScoringQualityTests(unittest.TestCase):
    def test_overlap_without_geometry_warns_and_stays_unassigned(self):
        data = pd.concat([interaction_table([1] * 4, c) for c in (0, 1)], ignore_index=True)
        with self.assertWarnsRegex(AnalysisQualityWarning, "Ambiguous hole assignment"):
            cleaned, indices = bm.calculate_indices(data, 1, 0, 3, fps=10, num_of_holes=2, min_visit_seconds=0.1)
        self.assertIn("No hole was assigned", indices["Notes"])
        self.assertNotIn("cluster ordering", indices["Notes"])
        self.assertEqual(cleaned.Is_mouse_interacting.sum(), 0)
        self.assertTrue(np.isnan(indices['Time_to_find_escape_box']))

    def test_coverage_notes_include_absent_rows_and_do_not_change_distance_convention(self):
        data = interaction_table([0] * 4).drop(index=1)
        _, indices = bm.calculate_indices(data, 1, 0, 3, num_of_holes=2)
        self.assertIn("3/4 frames (75.0%)", indices["Notes"])
        self.assertEqual(indices["Total_distance_traveled"], 3)
        self.assertIn("distance bridges gaps", indices["Notes"])

    def test_missing_tracking_in_low_level_call_is_not_silent(self):
        data = interaction_table([0] * 4)
        data[["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]] = np.nan
        with self.assertWarnsRegex(AnalysisQualityWarning, "No usable"):
            _, indices = bm.calculate_indices(data, 1, 0, 3, num_of_holes=2)
        self.assertIn("0/4", indices["Notes"])

    def test_invalid_event_inputs_are_rejected_instead_of_coerced(self):
        data = interaction_table([0] * 4)
        for kwargs in ({"min_visit_seconds": -0.1}, {"max_gap_seconds": -1},
                       {"trajectory_smoothing_seconds": -0.1}, {"start_frame": .5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bm.calculate_indices(data, 1, **(dict(start_frame=0, end_frame=3, num_of_holes=2) | kwargs))
        for bad in (pd.concat([data, data.iloc[[0]]]), data.assign(Is_mouse_interacting=2)):
            with self.assertRaises(ValueError):
                bm.calculate_indices(bad, 1, 0, 3, num_of_holes=2)

    def test_fractional_trial_bounds_are_rejected_and_metadata_failures_release_capture(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.get.return_value = 10
        with patch.object(workflow.cv2, "VideoCapture", return_value=cap):
            with self.assertRaisesRegex(ValueError, "start_frame"):
                workflow._normalize_frame_range(Path("video.avi"), .5, 3)
        cap.release.assert_called_once()
        cap.reset_mock()
        cap.get.return_value = np.nan
        with patch.object(workflow.cv2, "VideoCapture", return_value=cap):
            with self.assertRaises(ValueError):
                workflow._normalize_frame_range(Path("video.avi"), 0, 3)
        cap.release.assert_called_once()


class DistanceValidationTests(unittest.TestCase):
    def test_physical_maze_diameter_calibration_validation_and_oblique_maze_plane(self):
        # Single-frame sparse pose with valid main_maze reports cm / cm/s
        data = interaction_table([0]).assign(Radius=5.0)
        with_maze = pd.concat([data, data.assign(Cluster="main_maze", Radius=500.0)], ignore_index=True)
        _, indices = bm.calculate_indices(with_maze, 0, 0, 0, physical_maze_diameter=122.0)
        self.assertEqual(indices['Total_distance_unit'], 'cm')
        self.assertEqual(indices['Average_speed_unit'], 'cm/s')

        # A requested cm calibration without a main_maze radius fails instead of reporting px
        with self.assertRaisesRegex(ValueError, 'valid main_maze Radius'):
            bm.calculate_indices(data, 0, 0, 0, physical_maze_diameter=122.0)
        _, pixels = bm.calculate_indices(data, 0, 0, 0)
        self.assertEqual(pixels['Total_distance_unit'], 'px')

        # Invalid physical_maze_diameter values fail clearly
        for bad in (0, -1, np.nan, np.inf, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'physical_maze_diameter'):
                bm.calculate_indices(with_maze, 0, 0, 0, physical_maze_diameter=bad)

        # Oblique view: horizontal radius 400 px, vertical radius 200 px (2:1 foreshortening),
        # diameter 120 cm -> radius 60 cm. Scoring in the maze plane removes the foreshortening.
        h_norm_to_img = np.array([[400.0, 0.0, 500.0], [0.0, 200.0, 300.0], [0.0, 0.0, 1.0]], dtype=float)
        cfg = reg_core.MazeTemplateConfig(num_holes=8, ring_radius=0.8, hole_radius=0.05)
        reg = reg_core.build_registration_from_homography(h_norm_to_img, cfg, image=None, image_size=(1000, 600))
        plane = maze_plane.maze_plane_from_registration(reg)
        self.assertAlmostEqual(plane.radius_px, np.sqrt(400.0 * 200.0))
        # Walk 200 px horizontally (= 0.5 radius = 30 cm), then 100 px vertically (= 0.5 radius = 30 cm)
        image_pts = np.array([[500.0, 300.0], [700.0, 300.0], [700.0, 400.0]])
        plane_pts = plane.to_plane(image_pts)
        np.testing.assert_allclose(np.linalg.norm(np.diff(plane_pts, axis=0), axis=1), [0.5 * plane.radius_px] * 2)
        walk = interaction_table([0, 0, 0])
        for prefix in ("Anterior", "Posterior"):
            walk[[prefix + "_X", prefix + "_Y"]] = plane_pts
        walk = pd.concat([walk, walk.assign(Cluster="main_maze", Radius=plane.radius_px)], ignore_index=True)
        _, obl_indices = bm.calculate_indices(walk, 0, 0, 2, fps=1.0, physical_maze_diameter=120.0)
        self.assertEqual(obl_indices['Total_distance_unit'], 'cm')
        self.assertEqual(obl_indices['Average_speed_unit'], 'cm/s')
        self.assertAlmostEqual(obl_indices['Total_distance_traveled'], 60.0, places=2)
        self.assertAlmostEqual(obl_indices['Average_speed'], 30.0, places=2)


class CenteredTimeBasedAndDenoisingTests(unittest.TestCase):
    def test_centered_smoothing_has_zero_onset_lag_and_symmetric_response(self):
        n = 9
        maze = pd.DataFrame([
            [f, 10.0, 0.0, 2.0, 0] for f in range(n)
        ] + [
            [f, 50.0, 0.0, 2.0, 1] for f in range(n)
        ] + [
            [f, 90.0, 0.0, 2.0, 2] for f in range(n)
        ] + [
            [f, 50.0, 0.0, 200.0, 'main_maze'] for f in range(n)
        ], columns=['Frame', 'Center_X', 'Center_Y', 'Radius', 'Cluster'])
        cases = [
            # Step bout [3..5]: exact onset=3 and offset=5 preserved under both 0.2s (3-frame) and 0.4s (5-frame) windows.
            (0, [0, 0, 0, 1, 1, 1, 0, 0, 0], 0.2, [0, 0, 0, 1, 1, 1, 0, 0, 0]),
            (0, [0, 0, 0, 1, 1, 1, 0, 0, 0], 0.4, [0, 0, 0, 1, 1, 1, 0, 0, 0]),
            # Isolated 1-frame spike at frame 4 is suppressed cleanly.
            (1, [0, 0, 0, 0, 1, 0, 0, 0, 0], 0.2, [0, 0, 0, 0, 0, 0, 0, 0, 0]),
            # 1-frame dropout at frame 4 inside a bout is filled symmetrically without shifting edges.
            (2, [0, 0, 1, 1, 0, 1, 1, 0, 0], 0.2, [0, 0, 1, 1, 1, 1, 1, 0, 0]),
        ]
        for cluster, raw_flags, win_sec, expected in cases:
            hx = {0: 10.0, 1: 50.0, 2: 90.0}[cluster]
            pose = pd.DataFrame({
                'Frame': range(n),
                'Anterior_X': [hx if f else hx + 100.0 for f in raw_flags],
                'Anterior_Y': [0.0 if f else 100.0 for f in raw_flags],
                'Posterior_X': [hx - 5.0 if f else hx + 100.0 for f in raw_flags],
                'Posterior_Y': [0.0 if f else 105.0 for f in raw_flags],
            })
            merged = bm.merge_and_calculate_distances(
                maze, pose, 0, n - 1, hotspot_radius=5, critical_angle=45,
                smoothing_window_seconds=win_sec, fps=10,
            )
            with self.subTest(cluster=cluster, win_sec=win_sec):
                got = merged.loc[merged.Cluster == cluster].sort_values('Frame')['Is_mouse_interacting'].tolist()
                self.assertEqual(got, expected)
                self.assertEqual(merged.loc[merged.Cluster == 'main_maze', 'Is_mouse_interacting'].sum(), 0)

    def test_vfr_time_based_smoothing_gap_bridging_and_min_visit_duration(self):
        # Fast region: frames 0..4 have dt=0.05s; slow region: frames 4..8 have dt=0.25s.
        timing = VideoTiming(timestamps=[0.00, 0.05, 0.10, 0.15, 0.20, 0.45, 0.70, 0.95, 1.20])
        # Hole 0: 2-frame bout at [1, 2] lasts 0.10s (<0.20s -> rejected).
        # Hole 1: 1-frame bout at [5] lasts 0.25s (>=0.20s -> accepted).
        # Hole 2: bouts at [0..1] and [3..4] with 1-frame gap at 2 (0.05s <= 0.15s -> bridged to 1 visit);
        #         plus bouts at [5] and [7] with 1-frame gap at 6 (0.25s > 0.15s -> NOT bridged).
        h0 = interaction_table([0, 1, 1, 0, 0, 0, 0, 0, 0], 0).assign(Body_angle=10.0, Anterior_dist=2.0)
        h1 = interaction_table([0, 0, 0, 0, 0, 1, 0, 0, 0], 1).assign(Body_angle=10.0, Anterior_dist=2.0)
        h2 = interaction_table([1, 1, 0, 1, 1, 0, 0, 0, 0], 2).assign(Body_angle=20.0, Anterior_dist=2.0)
        # First check holes 0 and 1 separately so there are no cross-hole overlaps.
        data_a = pd.concat([h0, h1], ignore_index=True)
        cleaned_a, indices_a = bm.calculate_indices(
            data_a, escape_box_cluster=3, start_frame=0, end_frame=8,
            num_of_holes=4, timing=timing, min_visit_seconds=0.20, max_gap_seconds=0.0,
        )
        self.assertEqual(cleaned_a.loc[cleaned_a.Cluster == 0, 'Is_mouse_interacting'].sum(), 0)
        self.assertEqual(cleaned_a.loc[cleaned_a.Cluster == 1, 'Is_mouse_interacting'].tolist(),
                         [0, 0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(indices_a['Reference_error'], 1)

        # Check gap bridging: fast gap at frame 2 (0.05s <= 0.15s) bridges,
        # while slow gap at frame 6 (0.25s > 0.15s) remains two separate visits.
        h2_both = interaction_table([1, 1, 0, 1, 1, 0, 0, 0, 0], 2)
        h2_split = interaction_table([0, 0, 0, 0, 0, 1, 0, 1, 0], 0)
        data_b = pd.concat([h2_both, h2_split], ignore_index=True)
        cleaned_b, indices_b = bm.calculate_indices(
            data_b, escape_box_cluster=3, start_frame=0, end_frame=8,
            num_of_holes=4, timing=timing, min_visit_seconds=0.20, max_gap_seconds=0.15,
        )
        self.assertEqual(cleaned_b.loc[cleaned_b.Cluster == 2, 'Is_mouse_interacting'].tolist(),
                         [1, 1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(cleaned_b.loc[cleaned_b.Cluster == 0, 'Is_mouse_interacting'].tolist(),
                         [0, 0, 0, 0, 0, 1, 0, 1, 0])
        # Hole 2 (1 visit) + Hole 0 (2 consecutive visits -> 1 ref + 0 working + 1 repetitive)
        self.assertEqual(indices_b['Reference_error'], 2)
        self.assertEqual(indices_b['Working_error'], 0)
        self.assertEqual(indices_b['Repetitive_error'], 1)

    def test_trajectory_denoising_reduces_jitter_and_preserves_linear_motion(self):
        n = 61
        t = np.arange(n, dtype=float) / 30.0
        # Exact noise-free straight line: distance = sqrt(200^2 + 100^2) = 223.6068
        clean = interaction_table([0] * n)
        for prefix in ('Anterior', 'Posterior'):
            clean[prefix + '_X'] = 100.0 * t
            clean[prefix + '_Y'] = 50.0 * t
        _, raw_clean = bm.calculate_indices(clean, 1, 0, n - 1, fps=30, trajectory_smoothing_seconds=0.0)
        _, smooth_clean = bm.calculate_indices(clean, 1, 0, n - 1, fps=30, trajectory_smoothing_seconds=0.25)
        self.assertAlmostEqual(raw_clean['Total_distance_traveled'], smooth_clean['Total_distance_traveled'], places=2)

        # Alternating +/-2 px perpendicular jitter inflates raw distance; denoising recovers near-true path.
        jittered = interaction_table([0] * n)
        jitter = np.where(np.arange(n) % 2 == 0, 2.0, -2.0)
        for prefix in ('Anterior', 'Posterior'):
            jittered[prefix + '_X'] = 100.0 * t
            jittered[prefix + '_Y'] = jitter
        _, raw_jit = bm.calculate_indices(jittered, 1, 0, n - 1, fps=30, trajectory_smoothing_seconds=0.0)
        _, smooth_jit = bm.calculate_indices(jittered, 1, 0, n - 1, fps=30, trajectory_smoothing_seconds=0.25)
        self.assertGreater(raw_jit['Total_distance_traveled'], 280.0)
        self.assertLess(smooth_jit['Total_distance_traveled'], 210.0)
        self.assertGreater(smooth_jit['Total_distance_traveled'], 195.0)

    def test_trajectory_denoising_handles_vfr_and_does_not_smear_across_gaps(self):
        # Variable timestamps (alternating 0.02s and 0.06s steps) on a jittered straight line.
        steps = np.tile([0.02, 0.06], 25)
        timestamps = np.r_[0.0, np.cumsum(steps)]
        timing = VideoTiming(timestamps=timestamps)
        n = len(timestamps)
        jitter = np.where(np.arange(n) % 2 == 0, 2.0, -2.0)
        data = interaction_table([0] * n)
        for prefix in ('Anterior', 'Posterior'):
            data[prefix + '_X'] = 100.0 * timestamps
            data[prefix + '_Y'] = jitter
        _, raw = bm.calculate_indices(data, 1, 0, n - 1, timing=timing, trajectory_smoothing_seconds=0.0)
        _, denoised = bm.calculate_indices(data, 1, 0, n - 1, timing=timing, trajectory_smoothing_seconds=0.25)
        true_dist = 100.0 * timestamps[-1]
        self.assertGreater(raw['Total_distance_traveled'], true_dist + 60.0)
        self.assertLess(abs(denoised['Total_distance_traveled'] - true_dist), 10.0)

        # Two clean linear segments separated by a 3-second gap must not smear across the break.
        seg_times = np.r_[np.linspace(0.0, 0.5, 11), np.linspace(3.5, 4.0, 11)]
        seg_xy = np.vstack([
            np.column_stack([np.linspace(0.0, 50.0, 11), np.zeros(11)]),
            np.column_stack([np.linspace(200.0, 250.0, 11), np.full(11, 100.0)]),
        ])
        smoothed = bm._smooth_trajectory(seg_xy, seg_times, 0.25)
        np.testing.assert_allclose(smoothed, seg_xy, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
