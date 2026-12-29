"""Regression checks for hard pose filters and replaceable confidence weights."""
import unittest
import tempfile
from pathlib import Path
from tests.helpers import detections, maze, dlc_table
from dlc_processing import load_dlc_csv

import numpy as np
import pandas as pd

from dlc_processing import dlc_to_centroids, filter_dlc_detections, interpolate_relative_centroids, linear_confidence_weights
from video_timing import VideoTiming


class DlcProcessingTests(unittest.TestCase):
    def test_linear_weights_include_low_confidence_without_cutoff_or_fallback(self):
        data = detections({"nose": [[0, 10, .9]], "ear": [[20, 30, .1]],
                           "hip": [[30, 0, .25]], "tail": [[50, 20, .75]]})
        original = data.copy(deep=True)
        result = dlc_to_centroids(data, ["nose", "ear"], ["hip", "tail"], 0, 0,
                                  maze_df=maze([0]), dlc_confidence_cutoff=0,
                                  weight_function=linear_confidence_weights)
        np.testing.assert_allclose(result.iloc[0], [0, 2, 12, 45, 15])
        pd.testing.assert_frame_equal(data, original)

    def test_maze_filter_uses_each_frame_and_radius_and_includes_circle_boundary(self):
        frames = [10, 11, 12, 13]
        data = detections({"nose": [[11, 0, 1], [11.01, 0, 1], [25, 0, 1], [25, 0, 1]],
                           "extra_marker": [[1000, 0, 1]] * 4}, frames)
        geometry = maze(frames, centers=[0, 0, 20, 0], radii=[10, 10, 10, 20])
        hole = maze([11], radii=1000).assign(Cluster="0")
        geometry = pd.concat([geometry, hole]).sample(frac=1, random_state=7)
        original = geometry.copy(deep=True)
        filtered = filter_dlc_detections(data, geometry, fps=1)
        self.assertEqual(filtered.nose.notna().tolist(), [True, False, True, False])
        self.assertTrue(filtered.extra_marker.isna().all())
        expanded = filter_dlc_detections(data, geometry, maze_buffer_zone=.25, fps=1)
        self.assertTrue(expanded.nose.notna().all())
        pd.testing.assert_frame_equal(geometry, original)

    def test_speed_filter_overrides_high_confidence_and_accepts_return_after_spike(self):
        data = detections({"nose": [[0, 0, .99], [40, 0, 1], [2, 0, .99]],
                           "ear": [[2, 0, .1], [3, 0, .1], [4, 0, .1]]})
        settings = dict(average_mouse_body_length=10, body_length_per_second_threshold=2, fps=10,
                        dlc_confidence_cutoff=0)
        filtered = filter_dlc_detections(data, maze(range(3)), **settings)
        self.assertTrue(filtered.loc[1, ["nose", "nose.1", "nose.2"]].isna().all())
        self.assertEqual(filtered.loc[2, "nose"], 2)
        result = dlc_to_centroids(data, ["nose", "ear"], ["ear"], 0, 2,
                                  maze_df=maze(range(3)), weight_function=linear_confidence_weights, **settings)
        self.assertAlmostEqual(result.loc[1, "Anterior_X"], 3)
        self.assertAlmostEqual(result.loc[2, "Anterior_X"], (2 * .99 + 4 * .1) / 1.09)

        # Even a replacement assigning weight to zero must not restore the jump.
        uniform = dlc_to_centroids(data, ["nose", "ear"], ["ear"], 0, 2,
                                   maze_df=maze(range(3)), weight_function=np.ones_like, **settings)
        np.testing.assert_allclose(uniform.Anterior_X, [1, 3, 3])

    def test_speed_scales_with_configured_length_speed_limit_and_fps(self):
        data = detections({"nose": [[0, 0, 1], [51, 0, 1]]})
        geometry = maze([0, 1])
        # Defaults are 50 pixels * 10 body lengths/s = 500 pixels/s.
        self.assertTrue(np.isnan(filter_dlc_detections(data, geometry, fps=10).loc[1, "nose"]))
        for settings in (dict(average_mouse_body_length=60, fps=10),
                         dict(body_length_per_second_threshold=11, fps=10), dict(fps=5)):
            with self.subTest(settings=settings):
                self.assertEqual(filter_dlc_detections(data, geometry, **settings).loc[1, "nose"], 51)

    def test_variable_timestamps_control_speed_and_keep_exact_boundary(self):
        data = detections({"nose": [[0, 0, 1], [2, 0, 1], [10, 0, 1]]})
        settings = dict(average_mouse_body_length=10, body_length_per_second_threshold=2)
        variable = filter_dlc_detections(data, maze(range(3)), fps=123,
                                         timing=VideoTiming(timestamps=[5, 5.02, 5.5]), **settings)
        self.assertEqual(variable.nose.notna().tolist(), [True, False, True])
        constant = filter_dlc_detections(data, maze(range(3)), fps=10, **settings)
        self.assertEqual(constant.nose.notna().tolist(), [True, True, False])

    def test_frame_gaps_use_elapsed_time_since_last_accepted_point(self):
        frames = [0, 5, 10]
        data = detections({"nose": [[0, 0, 1], [np.nan, 0, 1], [20, 0, 1]]}, frames)
        filtered = filter_dlc_detections(data, maze(frames), fps=10,
                                         average_mouse_body_length=10, body_length_per_second_threshold=2)
        self.assertEqual(filtered.nose.notna().tolist(), [True, False, True])

    def test_trial_uses_original_frame_labels_and_pretrial_speed_history(self):
        frames = [0, 2, 3, 8]
        data = detections({"nose": [[0, 0, 1], [100, 0, 1], [2, 0, 1], [10, 0, 1]],
                           "ear": [[1, 0, 1], [2, 0, 1], [3, 0, 1], [11, 0, 1]]}, frames)
        result = dlc_to_centroids(data, ["nose", "ear"], ["ear"], 2, 3, maze_df=maze(frames),
                                  fps=10, average_mouse_body_length=10, body_length_per_second_threshold=2)
        self.assertEqual(result.Frame.tolist(), [2, 3])
        np.testing.assert_allclose(result.Anterior_X, [2, 2.5])

    def test_interpolation_uses_only_accepted_centroids(self):
        data = detections({"nose": [[3, 4, 1], [80, 0, 1], [5, 4, 1]],
                           "hip": [[0, 0, 1], [1, 0, 1], [2, 0, 1]]})
        result = dlc_to_centroids(data, ["nose"], ["hip"], 0, 2, maze_df=maze(range(3)),
                                  fps=10, average_mouse_body_length=10, body_length_per_second_threshold=2)
        np.testing.assert_allclose(result[["Anterior_X", "Anterior_Y"]], [[3, 4], [4, 4], [5, 4]])

    def test_centroid_pipeline_uses_recorded_times_for_relative_interpolation(self):
        data = detections({"nose": [[3, 4, 1]] + [[3, 4, 0]] * 3, "hip": [[0, 0, 1]] * 4})
        timing = VideoTiming(timestamps=[0, .1, 2, 2.001])
        result = dlc_to_centroids(data, ["nose"], ["hip"], 0, 3, maze_df=maze(range(4)),
                                  fps=1000, timing=timing)
        np.testing.assert_allclose(result.loc[:2, ["Anterior_X", "Anterior_Y"]], [[3, 4]] * 3)
        self.assertTrue(result.loc[3, ["Anterior_X", "Anterior_Y"]].isna().all())
        constant = dlc_to_centroids(data, ["nose"], ["hip"], 0, 3, maze_df=maze(range(4)), fps=2)
        np.testing.assert_allclose(constant[["Anterior_X", "Anterior_Y"]], [[3, 4]] * 4)

    def test_invalid_coordinates_and_confidences_cannot_contribute_on_either_axis(self):
        invalid = [[10, np.nan, 1], [np.inf, 0, 1], [10, 0, np.nan], [10, 0, np.inf],
                   [10, 0, 0], [10, 0, -1], [10, 0, 1.1]]
        data = detections({"nose": invalid, "ear": [[2, 3, .5]] * len(invalid)})
        result = dlc_to_centroids(data, ["nose", "ear"], ["ear"], 0, len(data) - 1,
                                  maze_df=maze(range(len(data))))
        np.testing.assert_allclose(result.Anterior_X, 2)
        np.testing.assert_allclose(result.Anterior_Y, 3)

    def test_missing_or_invalid_maze_geometry_rejects_all_points_without_fallback(self):
        data = detections({"nose": [[10, 0, 1]] * 4})
        geometry = maze([1, 2, 3], radii=[0, np.nan, -1])
        filtered = filter_dlc_detections(data, geometry)
        self.assertTrue(filtered.isna().all().all())
        result = dlc_to_centroids(data, ["nose"], ["nose"], 0, 3, maze_df=geometry)
        self.assertTrue(result.drop(columns="Frame").isna().all().all())
        outside = dlc_to_centroids(data, ["nose"], ["nose"], 0, 3,
                                   maze_df=maze(range(4), radii=1))
        self.assertTrue(outside.drop(columns="Frame").isna().all().all())

    def test_replaceable_weights_and_zero_total_weight(self):
        data = detections({"nose": [[0, 0, .9]], "ear": [[10, 20, .1]]})
        settings = dict(maze_df=maze([0]), dlc_confidence_cutoff=0)
        squared = dlc_to_centroids(data, ["nose", "ear"], ["ear"], 0, 0,
                                   weight_function=np.square, **settings)
        self.assertAlmostEqual(squared.iloc[0].Anterior_X, 10 / 82)
        self.assertAlmostEqual(squared.iloc[0].Anterior_Y, 20 / 82)
        zero = dlc_to_centroids(data, ["nose", "ear"], ["ear"], 0, 0,
                                weight_function=np.zeros_like, **settings)
        self.assertTrue(zero.drop(columns="Frame").isna().all().all())
        with self.assertRaisesRegex(ValueError, "weight_function"):
            dlc_to_centroids(data, ["nose", "ear"], ["ear"], 0, 0,
                             weight_function=lambda values: -values, **settings)

    def test_invalid_filter_settings_and_ambiguous_frame_tables_raise(self):
        data = detections({"nose": [[0, 0, 1], [1, 0, 1]]})
        for key in ("average_mouse_body_length", "body_length_per_second_threshold"):
            for value in (0, -1, np.nan, np.inf):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    filter_dlc_detections(data, maze([0, 1]), **{key: value})
        for value in (-1, -2, np.nan, np.inf):
            with self.subTest(buffer=value), self.assertRaisesRegex(ValueError, "maze_buffer_zone"):
                filter_dlc_detections(data, maze([0, 1]), maze_buffer_zone=value)
        with self.assertRaisesRegex(ValueError, "one main_maze"):
            filter_dlc_detections(data, maze([0, 0]))
        with self.assertRaisesRegex(ValueError, "unique and increasing"):
            filter_dlc_detections(data.iloc[::-1], maze([0, 1]))


class RelativeInterpolationTests(unittest.TestCase):
    @staticmethod
    def centroids(anterior, posterior, frames=None):
        return pd.DataFrame({
            "Frame": range(len(anterior)) if frames is None else frames,
            "Anterior_X": np.asarray(anterior)[:, 0], "Anterior_Y": np.asarray(anterior)[:, 1],
            "Posterior_X": np.asarray(posterior)[:, 0], "Posterior_Y": np.asarray(posterior)[:, 1],
        })

    def test_missing_anterior_follows_posterior_with_same_distance_and_angle(self):
        data = self.centroids([[3, 4], [np.nan, np.nan], [np.nan, np.nan]],
                              [[0, 0], [10, 5], [20, 10]])
        original = data.copy(deep=True)
        result = interpolate_relative_centroids(data, timing=VideoTiming(fps=1))
        np.testing.assert_allclose(result[["Anterior_X", "Anterior_Y"]], [[3, 4], [13, 9], [23, 14]])
        pd.testing.assert_frame_equal(result[["Frame", "Posterior_X", "Posterior_Y"]],
                                      data[["Frame", "Posterior_X", "Posterior_Y"]])
        pd.testing.assert_frame_equal(data, original)

    def test_missing_posterior_uses_future_body_vector_at_leading_edge(self):
        data = self.centroids([[13, 9], [23, 14], [33, 19]],
                              [[np.nan, np.nan], [np.nan, np.nan], [30, 15]])
        result = interpolate_relative_centroids(data, timing=VideoTiming(fps=1))
        np.testing.assert_allclose(result[["Posterior_X", "Posterior_Y"]], [[10, 5], [20, 10], [30, 15]])
        pd.testing.assert_frame_equal(result[["Anterior_X", "Anterior_Y"]], data[["Anterior_X", "Anterior_Y"]])

    def test_closest_anchor_preserves_its_angle_and_earlier_anchor_wins_ties(self):
        data = self.centroids([[2, 0]] + [[np.nan, np.nan]] * 3 + [[4, 2]],
                              [[x, 0] for x in range(5)])
        result = interpolate_relative_centroids(data, timing=VideoTiming(fps=1))
        np.testing.assert_allclose(result[["Anterior_X", "Anterior_Y"]],
                                   [[2, 0], [3, 0], [4, 0], [3, 2], [4, 2]])

    def test_two_second_windows_from_each_side_do_not_propagate_into_long_gap(self):
        data = self.centroids([[2, 0]] + [[np.nan, np.nan]] * 9 + [[12, 0]],
                              [[x, 0] for x in range(11)])
        result = interpolate_relative_centroids(data, timing=VideoTiming(fps=1))
        self.assertEqual(result.index[result.Anterior_X.notna()].tolist(), [0, 1, 2, 8, 9, 10])
        np.testing.assert_allclose(result.loc[[1, 2, 8, 9], "Anterior_X"], [3, 4, 10, 11])

    def test_reconstruction_time_can_be_changed_or_turned_off(self):
        data = self.centroids([[2, 0]] + [[np.nan, np.nan]] * 4, [[x, 0] for x in range(5)])
        for seconds, rebuilt in ((0, 0), (1, 1), (3.5, 3), (None, 2)):
            with self.subTest(seconds=seconds):
                result = interpolate_relative_centroids(data, timing=VideoTiming(fps=1), max_gap_seconds=seconds)
                self.assertEqual(result.Anterior_X.notna().sum(), 1 + rebuilt)
        tracks = {"nose": [[0, 0, 1]] + [[0, 0, 0]] * 4, "hip": [[-10, 0, 1]] * 5}
        for seconds, rebuilt in ((0, 0), (1, 1), (None, 2)):
            result = dlc_to_centroids(detections(tracks), ["nose"], ["hip"], 0, 4, maze_df=maze(range(5)), fps=1,
                                      centroid_reconstruction_seconds=seconds)
            self.assertEqual(result.Anterior_X.notna().sum(), 1 + rebuilt)
        with self.assertRaisesRegex(ValueError, "centroid_reconstruction_seconds"):
            interpolate_relative_centroids(data, timing=VideoTiming(fps=1), max_gap_seconds=-1)

    def test_variable_timestamps_include_two_seconds_but_not_time_beyond_it(self):
        data = self.centroids([[np.nan, np.nan], [4, 4]] + [[np.nan, np.nan]] * 3,
                              [[x, 0] for x in range(5)])
        timing = VideoTiming(fps=1000, timestamps=[10, 10.1, 12.1, 12.1001, 14.5])
        result = interpolate_relative_centroids(data, timing=timing)
        self.assertEqual(result.Anterior_X.notna().tolist(), [True, True, True, False, False])
        np.testing.assert_allclose(result.loc[[0, 2], ["Anterior_X", "Anterior_Y"]], [[3, 4], [5, 4]])

    def test_sparse_original_frame_numbers_and_configured_fps_set_time_limit(self):
        data = self.centroids([[3, 4], [np.nan, np.nan], [np.nan, np.nan]],
                              [[0, 0], [10, 5], [20, 10]], frames=[30, 50, 51])
        data.index = [100, 200, 300]
        result = interpolate_relative_centroids(data, timing=VideoTiming(fps=10))
        self.assertEqual(result.index.tolist(), data.index.tolist())
        self.assertEqual(result.Frame.tolist(), [30, 50, 51])
        np.testing.assert_allclose(result.loc[200, ["Anterior_X", "Anterior_Y"]], [13, 9])
        self.assertTrue(result.loc[300, ["Anterior_X", "Anterior_Y"]].isna().all())

    def test_both_missing_and_alternating_missing_groups_cannot_create_new_anchors(self):
        data = self.centroids([[3, 4], [np.nan, np.nan], [5, 4], [np.nan, np.nan]],
                              [[0, 0], [np.nan, np.nan], [np.nan, np.nan], [3, 0]])
        result = interpolate_relative_centroids(data, timing=VideoTiming(fps=1))
        self.assertTrue(result.loc[1].drop("Frame").isna().all())
        np.testing.assert_allclose(result.loc[2, ["Posterior_X", "Posterior_Y"]], [2, 0])
        self.assertTrue(result.loc[3, ["Anterior_X", "Anterior_Y"]].isna().all())
        unpaired = data.loc[[2, 3]]
        pd.testing.assert_frame_equal(interpolate_relative_centroids(unpaired, timing=VideoTiming(fps=1)),
                                      unpaired)


class DLCInputTests(unittest.TestCase):
    def load(self, table, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.csv"
            table.to_csv(path)
            return load_dlc_csv(path, ["front", "back"],
                                **(dict(start_frame=0, end_frame=3, total_frames=4) | kwargs))

    def test_coordinate_labels_control_axis_order_and_missing_values_are_allowed(self):
        table = dlc_table().iloc[:, [2, 1, 0, 4, 5, 3]]
        table.loc[2, ("tracker", "front", "x")] = np.nan
        loaded = self.load(table)
        np.testing.assert_allclose(loaded["front"], [20, 20, np.nan, 20], equal_nan=True)
        self.assertEqual(loaded["front.1"].tolist(), [10] * 4)
        self.assertEqual(loaded["front.2"].tolist(), [.9] * 4)
        self.assertEqual(loaded["back"].tolist(), [15] * 4)

    def test_missing_trial_rows_and_invalid_frame_identifiers_are_rejected(self):
        for frames in ([0, 1, 3], [0, 1, 1, 3], [0, 2, 1, 3], [0, .5, 2, 3],
                       [-1, 0, 1, 2], [0, 1, 2, 4], [0, 1, 2, np.nan], []):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                self.load(dlc_table(frames))

    def test_rows_outside_selected_trial_need_not_be_present(self):
        loaded = self.load(dlc_table(range(3, 6)), start_frame=3, end_frame=5, total_frames=10)
        self.assertEqual(loaded.index.tolist(), [3, 4, 5])

    def test_all_missing_first_frame_is_retained_with_or_without_index_name(self):
        for name in (None, "Frame"):
            table = dlc_table()
            table.index.name = name
            table.iloc[0, :] = np.nan
            with self.subTest(index_name=name):
                loaded = self.load(table)
                self.assertEqual(loaded.index.tolist(), [0, 1, 2, 3])
                self.assertTrue(loaded.iloc[0].isna().all())

    def test_ambiguous_headers_and_nonnumeric_data_fail_clearly(self):
        base = dlc_table()
        multi = base.copy()
        multi.columns = pd.MultiIndex.from_tuples([(s, "mouse", p, a) for s, p, a in base.columns])
        second = base.copy()
        second.columns = pd.MultiIndex.from_tuples([("second", p, a) for _, p, a in base.columns])
        bad_value = base.astype(object)
        bad_value.iloc[1, 0] = "not a coordinate"
        for table in (multi, pd.concat([base, second], axis=1),
                      pd.concat([base, base.iloc[:, :1]], axis=1), base.iloc[:, :-1], bad_value):
            with self.subTest(columns=table.columns), self.assertRaises(ValueError):
                self.load(table)


class AnatomicalCoherenceTests(unittest.TestCase):
    def test_rejects_frame_zero_teleport_before_speed_history_is_seeded(self):
        # On frame 0, snout teleports to (200, 0) while 3 other landmarks sit near (0, 0).
        # With body_length=50 and coherence=1.5 (max 75 px), snout is rejected at frame 0
        # so frames 1 and 2 at (10, 0) and (12, 0) are NOT poisoned by speed filtering.
        data = detections({
            "snout": [[200, 0, 0.99], [10, 0, 0.99], [12, 0, 0.99]],
            "left_ear": [[0, -5, 0.99], [2, -5, 0.99], [4, -5, 0.99]],
            "right_ear": [[0, 5, 0.99], [2, 5, 0.99], [4, 5, 0.99]],
            "hip": [[-20, 0, 0.99], [-18, 0, 0.99], [-16, 0, 0.99]],
        })
        geom = maze(range(3), radii=300.0)
        settings = dict(average_mouse_body_length=50, body_length_per_second_threshold=5, fps=10)
        with_coherence = filter_dlc_detections(data, geom, anatomical_coherence_body_lengths=1.5, **settings)
        self.assertEqual(with_coherence["snout"].notna().tolist(), [False, True, True])
        self.assertEqual(with_coherence["left_ear"].notna().tolist(), [True, True, True])

        # Without coherence filtering, frame 0 seeds speed history at 200 px and rejects frame 1!
        without_coherence = filter_dlc_detections(data, geom, anatomical_coherence_body_lengths=None, **settings)
        self.assertEqual(without_coherence["snout"].notna().tolist(), [True, False, False])

    def test_mid_trial_outlier_boundary_and_two_keypoint_protection(self):
        # Exact boundary 1.5 * 40 = 60 px is accepted; 60.5 px is rejected.
        data = detections({
            "a": [[0, 0, 0.9], [0, 0, 0.9]],
            "b": [[0, 0, 0.9], [0, 0, 0.9]],
            "c": [[0, 0, 0.9], [0, 0, 0.9]],
            "d": [[60.0, 0, 0.9], [60.5, 0, 0.9]],
        })
        filtered = filter_dlc_detections(
            data, maze([0, 1], radii=200.0),
            average_mouse_body_length=40, body_length_per_second_threshold=100,
            anatomical_coherence_body_lengths=1.5, fps=10,
        )
        self.assertEqual(filtered["d"].notna().tolist(), [True, False])
        self.assertTrue(filtered[["a", "b", "c"]].notna().all().all())

        # With only 2 valid keypoints on a frame, median cannot disambiguate which jumped; skip coherence.
        two_part = detections({"nose": [[0, 0, 0.9]], "hip": [[100, 0, 0.9]]})
        kept = filter_dlc_detections(
            two_part, maze([0], radii=200.0),
            average_mouse_body_length=20, anatomical_coherence_body_lengths=1.5,
        )
        self.assertTrue(kept[["nose", "hip"]].notna().all().all())

    def test_invalid_anatomical_coherence_setting_raises(self):
        data = detections({"nose": [[0, 0, 0.9]]})
        for bad in (0, -1.5, np.nan, np.inf, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "anatomical_coherence_body_lengths"):
                filter_dlc_detections(data, maze([0]), anatomical_coherence_body_lengths=bad)


if __name__ == "__main__":
    unittest.main()
