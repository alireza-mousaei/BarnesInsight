"""Confidence weighting, canonical settings, and final-output quality warnings."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
import yaml

import dlc_processing
from dlc_processing import dlc_to_centroids, filter_dlc_detections, confidence_weight
from project_config import (
    DEFAULT_CONFIG_PATH, KEYPOINT_WEIGHTINGS, UnknownSettingWarning, config_mapping, load_default_config,
    normalize_video_config, validate_analysis_config,
)
from quality_checks import (
    MissingMouseCoordinatesWarning, TrackingRejected, checked_frames, reject_poor_tracking, trial_quality_notes,
    warn_missing_mouse_coordinates,
)
from tests.helpers import detections, maze, template_sections
from video_timing import VideoTiming
import workflow


def centroids(start=0, end=1000):
    return pd.DataFrame({"Frame": np.arange(start, end + 1), "Anterior_X": 2.,
                         "Anterior_Y": 0., "Posterior_X": 0., "Posterior_Y": 0.})


def lose_mouse(data, first, last, columns=None):
    result = data.copy()
    columns = columns or ["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]
    result.loc[result.Frame.between(first, last), columns] = np.nan
    return result


class ConfigurationTests(unittest.TestCase):
    def test_init_copies_commented_template_and_fills_only_project_path(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / 'new project'
            workflow.init_project(str(project))
            expected = DEFAULT_CONFIG_PATH.read_text().replace(
                'project_path: ""', 'project_path: ' + json.dumps(str(project.resolve())))
            self.assertEqual((project / workflow.CONFIG_FILE).read_text(), expected)
            loaded = workflow.load_project_config(project)
            self.assertEqual(loaded["dlc_confidence_cutoff"], .2)
            self.assertNotIn("dlc_sigmoid_p0", loaded)
            self.assertNotIn("dlc_sigmoid_k", loaded)
            self.assertTrue((project / workflow.VIDEO_CONFIG_FILE).exists())

    def test_template_groups_every_setting_in_four_sections(self):
        sections = template_sections()
        self.assertEqual(list(sections), ["1. YOUR PROJECT", "2. SCORING", "3. ADVANCED", "4. WARNINGS AND DISPLAY"])
        project, scoring, advanced, display = sections.values()
        self.assertEqual([*project, *scoring, *advanced, *display], list(load_default_config()))
        self.assertLessEqual({"DLC_suffix", "video_fps", "max_trial_duration", "physical_maze_diameter"}, set(project))
        self.assertLessEqual({"hotspot_radius", "critical_angle", "min_visit_seconds"}, set(scoring))
        self.assertIn("maze_registration", advanced)
        self.assertIn("annotation_colors", display)

    def test_automatic_config_creation_preserves_comments_too(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            workflow.load_project_config(project)
            text = (project / workflow.CONFIG_FILE).read_text()
            self.assertIn('# Weight of an accepted keypoint with likelihood p;', text)
            self.assertIn('# Automatic geometric maze registration settings', text)

    def test_misspelled_settings_warn_with_a_suggestion_and_use_the_default(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            path = project / workflow.CONFIG_FILE
            path.write_text("critical_angel: 30\nhotspot_radius: 20\nzzz: 1\n"
                            "maze_registration:\n  sensitivty: 2.0\n  hole_radius: 0.05\n")
            with self.assertWarns(UnknownSettingWarning) as caught:
                config = workflow.load_project_config(project)
            message = str(caught.warning)
            self.assertIn(str(path), message)
            self.assertIn("'critical_angel' (did you mean 'critical_angle'?)", message)
            self.assertIn("'maze_registration.sensitivty' (did you mean 'maze_registration.sensitivity'?)", message)
            self.assertIn("unknown setting 'zzz';", message)
            self.assertNotIn("hotspot_radius", message)
            self.assertEqual((config["critical_angle"], config["hotspot_radius"]), (45, 20))
            self.assertEqual(config["maze_registration"]["sensitivity"], 1.0)
            self.assertEqual(config["maze_registration"]["hole_radius"], 0.05)

            # Complete, partial and older files with only real settings do not warn.
            for text in (DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), "num_of_holes: 20\n", "toolkit_version: 0.9\n",
                         "maze_registration: null\n"):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text[:30]), warnings.catch_warnings():
                    warnings.simplefilter("error", UnknownSettingWarning)
                    workflow.load_project_config(project)

    def test_settings_require_a_mapping_and_preserve_metadata_without_migration(self):
        for settings in ([], "not a mapping", None):
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "mapping"):
                config_mapping(settings)
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            settings = {"max_trial_duration": 45, "maze_buffer_zone": .2,
                        "custom_metadata": {"cohort": "A"}}
            workflow.save_project_config(project, settings)
            self.assertEqual(yaml.safe_load((project / workflow.CONFIG_FILE).read_text()), settings)
            config = workflow.load_project_config(project)
            self.assertEqual(config["max_trial_duration"], 45)
            self.assertEqual(config["maze_buffer_zone"], .2)
            self.assertEqual(config["custom_metadata"], {"cohort": "A"})


class VideoConfigCompatibilityTests(unittest.TestCase):
    def test_shared_normalizer_copies_input_and_preserves_legacy_paths_and_metadata(self):
        original = pd.DataFrame({'file_name': ['nested/trial.avi', r'E:\old\other.mp4'],
                                 'dlc_file': ['pose/trial.csv', np.nan], 'cohort': ['A', 'B'],
                                 'start_frame': [10, 20], 'end_frame': [30, 40]})
        before = original.copy(deep=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            normalized = normalize_video_config(original, root)
            self.assertEqual(normalized.video.tolist(), [str((root / 'nested/trial.avi').resolve()), r'E:\old\other.mp4'])
            self.assertEqual(normalized.dlc_file.tolist(), [str((root / 'pose/trial.csv').resolve()), ''])
            self.assertEqual(normalized.cohort.tolist(), ['A', 'B'])
            self.assertEqual(normalized.start_frame.tolist(), [10, 20])
            self.assertEqual(normalized.end_frame.tolist(), [30, 40])
            self.assertEqual(normalized.escape_box_coordinates.tolist(), ['(0, 0)'] * 2)
            self.assertEqual(list(root.iterdir()), [])
        pd.testing.assert_frame_equal(original, before)

    def test_reserved_dlc_escape_settings_remain_in_defaults_and_project_round_trips(self):
        defaults = load_default_config()
        self.assertEqual(defaults['escape_box_detection_mode'], 'manual')
        self.assertEqual(defaults['escape_box_marker_names'], [])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = dict(defaults, escape_box_detection_mode='dlc',
                            escape_box_marker_names=['escape_box'])
            workflow.save_project_config(root, settings)
            reloaded = workflow.load_project_config(root)
        self.assertEqual(reloaded['escape_box_detection_mode'], 'dlc')
        self.assertEqual(reloaded['escape_box_marker_names'], ['escape_box'])

    def test_older_csv_preserves_windows_paths_bounds_coordinates_and_blank_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            original = pd.DataFrame({
                "video": [r"E:\old_project\trial_a.mp4", r"E:\old_project\trial_b.mp4"],
                "start_frame": [161, 203], "end_frame": [5549, 5608],
                "escape_box_coordinates": ["(1406, 729)", "(1629, 575)"], "dlc_file": ["", ""],
            })
            path = project / workflow.VIDEO_CONFIG_FILE
            original.to_csv(path, index=False)
            loaded = workflow.load_video_config(project)
            pd.testing.assert_frame_equal(loaded, original)
            pd.testing.assert_frame_equal(pd.read_csv(path, keep_default_na=False), original)

    def test_older_filename_column_and_missing_optional_columns_are_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            pd.DataFrame({"file_name": ["trial.mp4"], "start_frame": [10], "end_frame": [30],
                          "escape_box_coordinates": ["(20, 10)"]}).to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
            loaded = workflow.load_video_config(project)
            self.assertEqual(loaded.iloc[0].video, str((project / "trial.mp4").resolve()))
            self.assertEqual(loaded.iloc[0].dlc_file, "")
            self.assertEqual((loaded.iloc[0].start_frame, loaded.iloc[0].end_frame), (10, 30))
            self.assertEqual(loaded.iloc[0].escape_box_coordinates, "(20, 10)")


class SigmoidCentroidTests(unittest.TestCase):
    def test_double_sigmoid_matches_formula_and_normalizes_endpoints(self):
        def logistic(x):
            return 1 / (1 + np.exp(-x))
        def f(x):
            return .30 * logistic(9 * (x - .35)) + .70 * logistic(50 * (x - .75))
        values = np.array([[0, .1999, .20], [.35, .75, 1]])
        expected = np.where(values >= .20, (f(values) - f(0)) / (f(1) - f(0)), 0)
        np.testing.assert_allclose(confidence_weight(values), expected, rtol=1e-14)
        self.assertEqual(confidence_weight(0), 0)
        self.assertEqual(confidence_weight(1), 1)
        self.assertGreater(confidence_weight(.20), 0)
        self.assertTrue(np.all(np.diff(confidence_weight(np.linspace(0, 1, 1001))) >= 0))

    def test_weighting_setting_chooses_the_function_and_rejects_other_names(self):
        self.assertEqual(set(dlc_processing.KEYPOINT_WEIGHTS), set(KEYPOINT_WEIGHTINGS))
        data = detections({"nose": [[0, 0, .5]], "ear": [[30, 0, 1]], "hip": [[60, 0, 1]]})

        def anterior(**settings):
            return dlc_to_centroids(data, ["nose", "ear"], ["hip"], 0, 0, maze_df=maze([0]), **settings).iloc[0, 1]

        self.assertAlmostEqual(anterior(keypoint_weighting="linear"), 30 / 1.5)
        self.assertAlmostEqual(anterior(), 30 / (1 + float(confidence_weight(.5))))
        self.assertEqual(anterior(), anterior(keypoint_weighting="double_sigmoid"))
        config = load_default_config()
        self.assertEqual(config["keypoint_weighting"], "double_sigmoid")
        for value in ("sigmoid", "Linear", None, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "keypoint_weighting"):
                validate_analysis_config(config | {"keypoint_weighting": value})
        with self.assertRaisesRegex(ValueError, "keypoint_weighting"):
            anterior(keypoint_weighting="sigmoid")

    def test_default_cutoff_and_sigmoid_calculate_the_expected_centroid(self):
        data = detections({"low": [[0, 0, .1999]], "boundary": [[10, 0, .2]],
                           "high": [[20, 0, .9]], "hip": [[30, 0, .9]]})
        result = dlc_to_centroids(data, ["low", "boundary", "high"], ["hip"], 0, 0,
                                  maze_df=maze([0]))
        f = lambda p: .30 / (1 + np.exp(-9 * (p - .35))) + .70 / (1 + np.exp(-50 * (p - .75)))
        low = (f(.2) - f(0)) / (f(1) - f(0))
        high = (f(.9) - f(0)) / (f(1) - f(0))
        self.assertAlmostEqual(result.iloc[0].Anterior_X, (10 * low + 20 * high) / (low + high))
        self.assertAlmostEqual(result.iloc[0].Posterior_X, 30)
        filtered = filter_dlc_detections(data, maze([0]))
        self.assertTrue(filtered.low.isna().all())
        self.assertEqual(filtered.boundary.iloc[0], 10)

    def test_low_confidence_cannot_seed_speed_history_or_be_restored_by_custom_weights(self):
        data = detections({"nose": [[0, 0, .1], [100, 0, .9], [101, 0, .9]]})
        filtered = filter_dlc_detections(data, maze(range(3)), fps=10)
        self.assertEqual(filtered.nose.notna().tolist(), [False, True, True])
        custom = dlc_to_centroids(data, ["nose"], ["nose"], 0, 2, maze_df=maze(range(3)),
                                  fps=10, weight_function=np.ones_like)
        self.assertTrue(np.isnan(custom.iloc[0].Anterior_X))
        self.assertEqual(custom.iloc[1].Anterior_X, 100)

    def test_configured_hard_cutoff_and_weighting_floor_both_apply(self):
        data = detections({"nose": [[0, 0, .19], [0, 0, .3]],
                           "ear": [[10, 0, .9]] * 2, "hip": [[20, 0, .9]] * 2})
        result = dlc_to_centroids(data, ["nose", "ear"], ["hip"], 0, 1,
                                  maze_df=maze(range(2)), dlc_confidence_cutoff=0)
        self.assertAlmostEqual(result.iloc[0].Anterior_X, 10)
        self.assertLess(result.iloc[1].Anterior_X, 10)
        strict = dlc_to_centroids(data, ["nose", "ear"], ["hip"], 0, 1,
                                  maze_df=maze(range(2)), dlc_confidence_cutoff=.5)
        np.testing.assert_allclose(strict.Anterior_X, 10)
        for value in (-.1, 1.1, np.nan, np.inf):
            with self.subTest(cutoff=value), self.assertRaisesRegex(ValueError, "dlc_confidence_cutoff"):
                filter_dlc_detections(data, maze(range(2)), dlc_confidence_cutoff=value)

    def test_buffer_zone_is_extra_radius_and_zero_is_valid(self):
        data = detections({"nose": [[11, 0, 1]]})
        self.assertFalse(filter_dlc_detections(data, maze([0], radii=10), maze_buffer_zone=0).nose.notna().any())
        self.assertTrue(filter_dlc_detections(data, maze([0], radii=10), maze_buffer_zone=.1).nose.notna().all())


class MissingMouseQualityTests(unittest.TestCase):
    def warn(self, data, timing=None):
        warn_missing_mouse_coordinates(data, 0, 1000, timing=timing or VideoTiming(fps=10))

    def test_exact_two_seconds_is_allowed_but_longer_missing_runs_warn(self):
        data = centroids()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.warn(lose_mouse(data, 100, 119))
        self.assertFalse(caught)
        with self.assertWarnsRegex(MissingMouseCoordinatesWarning, "2.10 s"):
            self.warn(lose_mouse(data, 100, 120))

    def test_trial_edges_are_removed_before_missing_run_duration_is_measured(self):
        data = lose_mouse(lose_mouse(centroids(), 0, 39), 961, 1000)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.warn(data)
            self.warn(lose_mouse(centroids(), 0, 44))  # The checked part is exactly 2 seconds.
        self.assertFalse(caught)
        with self.assertWarns(MissingMouseCoordinatesWarning):
            self.warn(lose_mouse(centroids(), 0, 45))

    def test_one_missing_centroid_does_not_warn_and_missing_rows_do(self):
        data = lose_mouse(centroids(), 100, 500, ["Anterior_X", "Anterior_Y"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.warn(data)
        self.assertFalse(caught)
        data = centroids().loc[lambda table: ~table.Frame.between(100, 125)]
        with self.assertWarns(MissingMouseCoordinatesWarning):
            self.warn(data)

    def test_variable_timestamps_control_missing_duration(self):
        increments = np.full(100, .01)
        increments[40:42] = [.9, 1.2]
        timing = VideoTiming(fps=1000, timestamps=np.r_[0, increments.cumsum()])
        data = lose_mouse(centroids(end=100), 40, 41)
        with self.assertWarnsRegex(MissingMouseCoordinatesWarning, "2.10 s"):
            warn_missing_mouse_coordinates(data, 0, 100, timing=timing)

    def test_selected_trial_offset_and_multiple_gaps_produce_one_summary(self):
        data = lose_mouse(lose_mouse(centroids(100, 1100), 100, 139), 1061, 1100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_missing_mouse_coordinates(data, 100, 1100, timing=VideoTiming(fps=10))
        self.assertFalse(caught)
        data = lose_mouse(lose_mouse(data, 200, 220), 400, 425)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_missing_mouse_coordinates(data, 100, 1100, timing=VideoTiming(fps=10))
        self.assertEqual(len(caught), 1)
        self.assertIn("2 interval(s)", str(caught[0].message))

    def test_centroid_pipeline_raises_one_summary_for_both_missing_groups(self):
        tracks = {part: [[0 if part == "nose" else 10, 0, 0 if 20 <= frame <= 45 else 1]
                         for frame in range(101)] for part in ("nose", "hip")}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = dlc_to_centroids(detections(tracks), ["nose"], ["hip"], 0, 100,
                                      maze_df=maze(range(101)), fps=10)
        missing = [w for w in caught if issubclass(w.category, MissingMouseCoordinatesWarning)]
        self.assertEqual(len(missing), 1)
        self.assertTrue(result.loc[20:45, ["Anterior_X", "Posterior_X"]].isna().all().all())

    def test_coverage_is_checked_in_the_middle_of_the_trial_only(self):
        # 1001 trial frames, 100 to 1100: the outer 2.5% (25 frames) at each end is ignored.
        frames = np.arange(100, 1101)
        whole = centroids(0, 1200)
        self.assertEqual(trial_quality_notes(whole, frames), "n/a")
        outside = lose_mouse(lose_mouse(whole, 0, 124), 1076, 1200)
        self.assertEqual(trial_quality_notes(outside, frames), "n/a")
        for lost in (125, 600, 1075):
            with self.subTest(lost=lost):
                notes = trial_quality_notes(lose_mouse(outside, lost, lost), frames)
                self.assertIn("950/951 frames (99.9%) in the middle 95% of the trial", notes)
        # One of the two centroids is not enough, and absent rows count as missing.
        self.assertIn("949/951", trial_quality_notes(lose_mouse(whole, 300, 301, ["Anterior_X"]), frames))
        self.assertIn("949/951", trial_quality_notes(whole[~whole.Frame.isin([300, 301])], frames))
        # Tracking at the edges still counts as usable tracking.
        notes = trial_quality_notes(lose_mouse(whole, 125, 1075), frames)
        self.assertIn(" 0/951 ", notes)
        self.assertNotIn("No usable", notes)

    def test_one_setting_chooses_the_checked_part_for_every_tracking_check(self):
        frames = np.arange(100, 1101)
        for fraction, first, last in ((None, 125, 1075), (.95, 125, 1075), (.9, 150, 1050), (1, 100, 1100)):
            with self.subTest(fraction=fraction):
                checked = checked_frames(frames, fraction)
                self.assertEqual((checked[0], checked[-1]), (first, last))
                # Tracking lost just outside the checked part counts for no check, and just inside for all.
                outside = lose_mouse(lose_mouse(centroids(100, 1100), 0, first - 1), last + 1, 1200)
                inside = lose_mouse(outside, first, first)
                options = dict(timing=VideoTiming(fps=10), tracking_check_fraction=fraction)
                self.assertEqual(trial_quality_notes(outside, frames, tracking_check_fraction=fraction), "n/a")
                self.assertIn(f"in the middle {100 * (fraction or .95):g}% of the trial",
                              trial_quality_notes(inside, frames, tracking_check_fraction=fraction))
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    warn_missing_mouse_coordinates(outside, 100, 1100, max_seconds=0, **options)
                with self.assertWarns(MissingMouseCoordinatesWarning):
                    warn_missing_mouse_coordinates(inside, 100, 1100, max_seconds=0, **options)
                limits = dict(max_gap_seconds=.01, max_missing_orientation=0, **options)
                reject_poor_tracking(outside, 100, 1100, **limits)
                with self.assertRaises(TrackingRejected):
                    reject_poor_tracking(inside, 100, 1100, **limits)
        # Short trials always keep a frame to check.
        for length in range(1, 6):
            self.assertGreater(len(checked_frames(np.arange(length), 1e-12)), 0)

    def test_gap_warning_time_can_be_changed_or_turned_off(self):
        tracks = {part: [[0 if part == "nose" else 10, 0, 0 if 20 <= frame < 30 else 1]
                         for frame in range(101)] for part in ("nose", "hip")}
        for setting, expected in (({}, 0), ({"tracking_gap_warning_seconds": 1}, 0),
                                  ({"tracking_gap_warning_seconds": .9}, 1),
                                  ({"tracking_gap_warning_seconds": None}, 0)):
            with self.subTest(setting=setting), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                dlc_to_centroids(detections(tracks), ["nose"], ["hip"], 0, 100, maze_df=maze(range(101)),
                                 fps=10, **setting)
                self.assertEqual(len(caught), expected)
                if expected:
                    self.assertIn("longer than 0.9 seconds", str(caught[0].message))

    def test_trials_are_rejected_only_beyond_the_limits_that_are_set(self):
        def reject(data, **limits):
            reject_poor_tracking(data, 0, 1000, timing=VideoTiming(fps=10), **limits)

        gap = lose_mouse(centroids(), 200, 249)  # 5 s, in 50 of the 951 checked frames.
        reject(lose_mouse(centroids(), 0, 1000))  # No limits set.
        reject(gap, max_gap_seconds=5, max_missing_orientation=50 / 951)
        with self.assertRaisesRegex(TrackingRejected, r"5\.00 s in frames 200–249 \(tracking_gap_rejection_seconds is 4\.9\)"):
            reject(gap, max_gap_seconds=4.9)
        with self.assertRaisesRegex(TrackingRejected, r"50 of 951 frames \(5\.3%\).*max_missing_orientation is 0\.05"):
            reject(gap, max_missing_orientation=.05)
        # One centroid is a position but no orientation, so it is no gap.
        one = lose_mouse(centroids(), 200, 249, ["Posterior_X", "Posterior_Y"])
        reject(one, max_gap_seconds=.1)
        with self.assertRaises(TrackingRejected):
            reject(one, max_missing_orientation=.05)
        # The longest gap decides, not the total.
        reject(lose_mouse(lose_mouse(centroids(), 200, 229), 231, 260), max_gap_seconds=3)
        both = lose_mouse(lose_mouse(centroids(), 300, 349, ["Anterior_X"]), 400, 440)
        with self.assertRaisesRegex(TrackingRejected, "4.10 s in frames 400–440.*; 91 of 951"):
            reject(both, max_gap_seconds=1, max_missing_orientation=0)

    def test_tracking_settings_are_validated(self):
        config = load_default_config()
        for name in ("tracking_gap_rejection_seconds", "max_missing_orientation"):
            self.assertIsNone(config[name])
        validate_analysis_config(config | {
            "tracking_gap_rejection_seconds": 3, "max_missing_orientation": .2, "tracking_gap_warning_seconds": None,
            "centroid_reconstruction_seconds": 0, "tracking_check_fraction": 1})
        for name, values in {
            "tracking_gap_rejection_seconds": (0, -1, np.nan, True), "max_missing_orientation": (-.1, 20, True),
            "tracking_gap_warning_seconds": (-1, np.inf), "centroid_reconstruction_seconds": (-1, np.nan),
            "tracking_check_fraction": (0, 95, True),
        }.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    validate_analysis_config(config | {name: value})

    def test_duplicate_centroid_frames_raise_without_deprecation_warning(self):
        data = pd.concat([centroids(end=20), centroids(end=0)], ignore_index=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaisesRegex(ValueError, "Centroid frame numbers must be unique"):
                warn_missing_mouse_coordinates(data, 0, 20, timing=VideoTiming(fps=10))
        self.assertFalse(caught)


if __name__ == "__main__":
    unittest.main()
