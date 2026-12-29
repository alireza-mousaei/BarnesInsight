"""Geometry-based exclusive visits, event cleanup, and label-independent scoring."""
import itertools
import unittest
import warnings

import numpy as np
import pandas as pd

import annotate_video as annotation
import barnes_maze as bm
from quality_checks import AnalysisQualityWarning
from tests.helpers import geometry, interaction_table
from video_timing import VideoTiming


ERRORS = ['Reference_error', 'Working_error', 'Repetitive_error']


def candidates(angles, distances, flags=None):
    angles, distances = np.asarray(angles, dtype=float), np.asarray(distances, dtype=float)
    flags = np.ones_like(angles, dtype=int) if flags is None else np.asarray(flags, dtype=int)
    return pd.concat([
        interaction_table(flags[:, hole], hole).assign(
            Body_angle=angles[:, hole], Anterior_dist=distances[:, hole])
        for hole in range(angles.shape[1])
    ], ignore_index=True)


class ExclusiveVisitTests(unittest.TestCase):
    def calculate(self, data, **kwargs):
        settings = dict(escape_box_cluster=3, start_frame=int(data.Frame.min()),
                        end_frame=int(data.Frame.max()), num_of_holes=4, fps=10,
                        min_visit_seconds=0.1, max_gap_seconds=0.0, return_event_timeline=True)
        settings.update(kwargs)
        return bm.calculate_indices(data, **settings)

    def test_smaller_angle_wins_even_when_the_other_hole_is_closer(self):
        data = candidates([[20, 10]] * 4, [[1, 8]] * 4)
        before = data.copy(deep=True)
        with warnings.catch_warnings(record=True) as caught:
            cleaned, metrics, timeline = self.calculate(data)
        self.assertFalse(caught)
        self.assertEqual(metrics['Notes'], 'n/a')
        self.assertEqual(metrics['Reference_error'], 1)
        self.assertEqual(cleaned.groupby('Frame').Is_mouse_interacting.sum().tolist(), [1] * 4)
        self.assertEqual(cleaned.loc[cleaned.Cluster == 0, 'Searched'].tolist(), [0] * 4)
        self.assertEqual(cleaned.loc[cleaned.Cluster == 1, 'Searched'].tolist(), [1] * 4)
        self.assertEqual(timeline.Reference_error.tolist(), [1] * 4)
        pd.testing.assert_frame_equal(data, before)

    def test_full_float64_angles_and_tie_break_by_shorter_anterior_distance(self):
        # Full float64 precision distinguishes 10.003 from 10.004 even when 10.004 is closer.
        distinct = candidates([[10.004, 10.003, 20]] * 4, [[1, 8, 1]] * 4)
        cleaned, metrics, _ = self.calculate(distinct)
        self.assertEqual(cleaned.loc[cleaned.Is_mouse_interacting == 1, 'Cluster'].tolist(), [1] * 4)
        self.assertEqual(metrics['Reference_error'], 1)
        # Tied angles within float64 tolerance break by shorter anterior distance.
        tied_angle = candidates([[10.0, 10.0 + 1e-13, 20]] * 4, [[8, 3, 1]] * 4)
        cleaned, metrics, _ = self.calculate(tied_angle)
        self.assertEqual(cleaned.loc[cleaned.Is_mouse_interacting == 1, 'Cluster'].tolist(), [1] * 4)
        self.assertEqual(metrics['Reference_error'], 1)

    def test_inactive_holes_and_main_maze_cannot_win(self):
        data = candidates([[0, 10, 20]] * 4, [[0, 8, 1]] * 4, [[0, 1, 1]] * 4)
        maze = interaction_table([1] * 4, 'main_maze').assign(Body_angle=0., Anterior_dist=0.)
        cleaned, _, _ = self.calculate(pd.concat([data, maze], ignore_index=True))
        self.assertEqual(cleaned.loc[cleaned.Is_mouse_interacting == 1, 'Cluster'].tolist(), [1] * 4)
        self.assertFalse(cleaned.loc[cleaned.Cluster == 'main_maze', 'Searched'].any())

    def test_ties_and_missing_geometry_warn_without_assigning_an_arbitrary_hole(self):
        cases = [
            candidates([[10, 10]] * 4, [[3, 3]] * 4),
            candidates([[np.nan, np.inf]] * 4, [[1, 2]] * 4),
            candidates([[10, 20]] * 4, [[np.nan, np.nan]] * 4),
            candidates([[10, 20]] * 4, [[1, 2]] * 4).drop(columns=['Body_angle', 'Anterior_dist']),
        ]
        for data in cases:
            with self.subTest(data=data), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                cleaned, metrics, timeline = self.calculate(data, escape_box_cluster=0)
            quality = [item for item in caught if issubclass(item.category, AnalysisQualityWarning)]
            self.assertEqual(len(quality), 1)
            self.assertIn('4 scoring frame(s), starting at frame 0', str(quality[0].message))
            self.assertIn('No hole was assigned', metrics['Notes'])
            self.assertTrue(np.isnan(metrics['Time_to_find_escape_box']))
            self.assertFalse(cleaned[['Is_mouse_interacting', 'Searched']].to_numpy().any())
            self.assertFalse(timeline[ERRORS].to_numpy().any())

    def test_valid_geometry_wins_over_unusable_competing_candidates(self):
        data = candidates([[np.nan, np.inf, -1, 181, 10]] * 4, [[1] * 5] * 4)
        with warnings.catch_warnings(record=True) as caught:
            cleaned, _, _ = self.calculate(data, num_of_holes=6, escape_box_cluster=5)
        self.assertFalse(caught)
        self.assertEqual(cleaned.loc[cleaned.Is_mouse_interacting == 1, 'Cluster'].tolist(), [4] * 4)

    def test_ambiguity_does_not_fall_back_to_a_worse_angle(self):
        data = candidates([[10, 10, 20]] * 4, [[3, 3, 1]] * 4)
        with self.assertWarns(AnalysisQualityWarning):
            cleaned, _, _ = self.calculate(data)
        self.assertFalse(cleaned.Is_mouse_interacting.any())

    def test_events_shortened_by_selection_are_removed_without_restoring_losers(self):
        data = candidates([[10, 20]] * 2 + [[20, 10]] * 4, [[5, 5]] * 6)
        cleaned, metrics, timeline = self.calculate(data, min_visit_seconds=0.3)
        self.assertFalse(cleaned.loc[cleaned.Cluster == 0, 'Is_mouse_interacting'].any())
        self.assertEqual(cleaned.loc[cleaned.Cluster == 1, 'Is_mouse_interacting'].tolist(), [0, 0, 1, 1, 1, 1])
        self.assertEqual(timeline.Reference_error.tolist(), [0, 0, 1, 1, 1, 1])
        self.assertEqual(metrics['Reference_error'], 1)

    def visits(self, winners, flags=None, **kwargs):
        """Score frames where hole ``winners[i]`` has the smaller angle; ``None`` is an exact tie."""
        angles = [[20 if w is None else 10 if w == hole else 20 for hole in range(3)] for w in winners]
        flags = np.ones((len(winners), 3), dtype=int) if flags is None else flags
        cleaned, metrics, _ = self.calculate(
            candidates(angles, [[5, 5, 5]] * len(winners), flags), min_visit_seconds=0.3, **kwargs)
        table = cleaned.pivot(index='Frame', columns='Cluster', values='Is_mouse_interacting')
        assigned = [next((hole for hole in table if row[hole]), None) for _, row in table.iterrows()]
        return assigned, [metrics[name] for name in ERRORS], metrics

    def test_a_dropped_overlap_win_does_not_split_a_visit(self):
        # Hole 1 wins 0.2 s inside a visit to hole 0, which is too short to be a visit.
        assigned, errors, metrics = self.visits([0] * 4 + [1] * 2 + [0] * 5)
        self.assertEqual(assigned, [0] * 11)
        self.assertEqual(errors, [1, 0, 0])
        self.assertAlmostEqual(metrics['Time_interacting_with_non_escape_holes'], 1.1)
        # So do several short wins in a row, by different neighbors.
        assigned, errors, _ = self.visits([0] * 3 + [1] * 2 + [2] * 2 + [0] * 3)
        self.assertEqual((assigned, errors), ([0] * 10, [1, 0, 0]))

    def test_a_visit_to_another_hole_still_separates_two_visits(self):
        assigned, errors, _ = self.visits([0] * 4 + [1] * 3 + [0] * 4)
        self.assertEqual(assigned, [0] * 4 + [1] * 3 + [0] * 4)
        self.assertEqual(errors, [2, 1, 0])

    def test_visits_stay_apart_when_the_hole_was_not_active_in_between(self):
        winners = [0] * 4 + [1] * 2 + [0] * 4
        flags = np.ones((10, 3), dtype=int)
        flags[5, 0] = 0  # The mouse left hole 0 on one frame.
        assigned, errors, _ = self.visits(winners, flags)
        self.assertEqual(assigned, [0] * 4 + [None] * 2 + [0] * 4)
        self.assertEqual(errors, [1, 0, 1])

    def test_rejoining_never_extends_a_visit_at_its_ends(self):
        assigned, errors, _ = self.visits([1] * 2 + [0] * 4 + [1] * 2)
        self.assertEqual((assigned, errors), ([None] * 2 + [0] * 4 + [None] * 2, [1, 0, 0]))

    def test_ties_inside_a_visit_are_rejoined_and_only_unassigned_ties_are_noted(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            assigned, errors, metrics = self.visits([0] * 3 + [None] * 2 + [0] * 3)
        self.assertEqual((assigned, errors), ([0] * 8, [1, 0, 0]))
        self.assertEqual((caught, metrics['Notes']), ([], 'n/a'))
        with self.assertWarnsRegex(AnalysisQualityWarning, '1 scoring frame.*starting at frame 7'):
            assigned, _, _ = self.visits([0] * 3 + [None] + [0] * 3 + [None])
        self.assertEqual(assigned, [0] * 7 + [None])

    def test_gap_filling_cannot_swallow_a_visit_to_another_hole(self):
        flags = [[1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]]
        data = candidates([[10, 20]] * 2 + [[20, 10]] * 3 + [[10, 20]] * 2,
                          [[5, 5]] * 7, flags)
        cleaned, metrics, timeline = self.calculate(data, min_visit_seconds=0.2, max_gap_seconds=0.3)
        self.assertEqual(cleaned.loc[cleaned.Cluster == 0, 'Is_mouse_interacting'].tolist(), [1, 1, 0, 0, 0, 1, 1])
        self.assertEqual(cleaned.loc[cleaned.Cluster == 1, 'Is_mouse_interacting'].tolist(), [0, 0, 1, 1, 1, 0, 0])
        self.assertEqual([metrics[name] for name in ERRORS], [2, 1, 0])
        self.assertEqual(timeline.loc[timeline.Frame == 5, 'Working_error'].item(), 1)

    def test_rolling_smoothing_overlap_is_resolved_using_the_current_pose(self):
        maze = geometry([[frame, 10, y, 1, hole]
                         for frame in range(4) for hole, y in enumerate((-5, 5))])
        centroids = pd.DataFrame(dict(Frame=range(4), Anterior_X=10., Anterior_Y=[-5., -5., 5., 5.],
                                      Posterior_X=0., Posterior_Y=0.))
        merged = bm.merge_and_calculate_distances(maze, centroids, 0, 3,
                                                 hotspot_radius=12, critical_angle=20,
                                                 smoothing_window_seconds=0.4, fps=10)
        self.assertEqual(merged.loc[merged.Frame == 2, 'Is_mouse_interacting'].sum(), 2)
        cleaned, metrics, timeline = self.calculate(merged, escape_box_cluster=1,
                                                    num_of_holes=2, min_visit_seconds=0.2)
        self.assertEqual(cleaned.loc[cleaned.Is_mouse_interacting == 1].sort_values('Frame').Cluster.tolist(), [0, 0, 1, 1])
        self.assertEqual(metrics['Time_to_find_escape_box'], .2)
        self.assertEqual([metrics[name] for name in ERRORS], [1, 0, 0])
        self.assertEqual(annotation._escape_found_frame(cleaned), 2)
        active = cleaned.loc[cleaned.Frame == 2]
        self.assertEqual(sum(annotation._annotation_color(row) == annotation.DEFAULT_COLORS["active_hole"]
                             for _, row in active.iterrows()), 1)
        self.assertEqual(timeline.Reference_error.tolist(), [1] * 4)

    def test_relabeling_and_row_order_cannot_change_visits_escape_or_scoreboard(self):
        visits = [0, 0, 1, 1, 0, 0, -1, 0, 0, 3, 3, -1]
        angles, distances, flags = np.full((12, 4), 40.), np.ones((12, 4)), np.zeros((12, 4), dtype=int)
        for frame, hole in enumerate(visits):
            if hole >= 0:
                flags[frame, [hole, (hole + 1) % 4]] = 1
                angles[frame, hole], distances[frame, hole] = 10., 5.
        data = candidates(angles, distances, flags)
        expected, metrics, timeline = self.calculate(data, min_visit_seconds=0.2)
        self.assertEqual([metrics[name] for name in ERRORS], [2, 1, 1])
        self.assertEqual(metrics['Time_to_find_escape_box'], .9)
        expected_flags = expected.set_index(['Frame', 'Cluster'])[['Is_mouse_interacting', 'Searched', 'Is_escape_box']].sort_index()
        for permutation in itertools.permutations(range(4)):
            mapping = dict(enumerate(permutation))
            # String IDs mirror tables read back from CSV alongside main_maze.
            changed = data.assign(Cluster=data.Cluster.map(mapping).astype(str)).sample(frac=1, random_state=7)
            actual, scores, clock = self.calculate(changed, escape_box_cluster=mapping[3], min_visit_seconds=0.2)
            # The first-hole angle depends on where holes sit around the ring, so
            # only rotations and mirror images of the ring must keep it.
            ring_symmetry = any(
                all(permutation[i] == (permutation[0] + sign * i) % 4 for i in range(4))
                for sign in (1, -1)
            )
            angle = 'First_hole_angle_deviation'
            if ring_symmetry:
                self.assertEqual(scores[angle], metrics[angle])
            self.assertEqual({k: v for k, v in scores.items() if k != angle},
                             {k: v for k, v in metrics.items() if k != angle})
            pd.testing.assert_frame_equal(clock, timeline)
            actual['Cluster'] = actual.Cluster.astype(int).map({new: old for old, new in mapping.items()})
            flags = actual.set_index(['Frame', 'Cluster'])[expected_flags.columns].sort_index()
            pd.testing.assert_frame_equal(flags, expected_flags)

    def test_variable_timing_and_trial_cap_apply_before_exclusive_selection(self):
        data = candidates([[10, 20]] * 2 + [[20, 10]] * 3, [[5, 5]] * 5)
        data['Frame'] += 2
        timing = VideoTiming(timestamps=[0, .1, .3, .5, 1., 1.7, 2.])
        cleaned, metrics, timeline = self.calculate(data, start_frame=2, end_frame=6,
            escape_box_cluster=1, timing=timing, max_trial_duration=.8)
        self.assertEqual(cleaned.Frame.max(), 4)
        self.assertEqual(timeline.Frame.tolist(), [2, 3, 4])
        self.assertEqual(metrics['Time_to_find_escape_box'], .7)
        self.assertEqual(annotation._escape_found_frame(cleaned), 4)
        self.assertEqual([metrics[name] for name in ERRORS], [1, 0, 0])


if __name__ == '__main__':
    unittest.main()
