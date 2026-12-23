"""Table precision, escape-hole matching and registration quality notes."""
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import barnes_maze as bm
import maze_registration_core as reg_core
from quality_checks import AnalysisQualityWarning, EscapeHoleMatchWarning
from tests.helpers import dlc_table, geometry, interaction_table, make_video
from video_timing import VideoTiming


class MazePrecisionTests(unittest.TestCase):
    def test_registration_expansion_keeps_float64_and_export_formatter_rounds(self):
        cfg = reg_core.MazeTemplateConfig(num_holes=6, ring_radius=0.88, hole_radius=0.045)
        h_mat = np.array([
            [200.123456, 0.0, 320.234567],
            [0.0, 150.345678, 240.456789],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        reg = reg_core.build_registration_from_homography(h_mat, cfg, image=None, image_size=(640, 480))
        expanded = reg_core.registration_to_dataframe(reg, frame_count=3)

        # In-memory geometry keeps full float64 precision (not pre-rounded to 2 decimals)
        hole0 = expanded[(expanded.Frame == 0) & (expanded.Cluster == 0)].iloc[0]
        self.assertGreater(abs(hole0.Center_X - round(hole0.Center_X, 2)), 1e-6)
        self.assertGreater(abs(hole0.Ellipse_radius_1 - round(hole0.Ellipse_radius_1, 2)), 1e-6)

        exported = bm.format_table_for_export(expanded)
        for col in ("Center_X", "Center_Y", "Radius", "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle"):
            np.testing.assert_array_equal(exported[col], expanded[col].round(2))

    def test_merged_table_keeps_float64_in_memory_and_export_formatter_rounds_csv(self):
        data = interaction_table([0, 0, 1, 1])
        data['Center_X'], data['Center_Y'], data['Radius'] = 100.123456, 200.987654, 15.55555
        data['Ellipse_radius_1'], data['Ellipse_radius_2'], data['Ellipse_angle'] = 18.23456, 12.87654, 33.33333
        original = data.copy(deep=True)
        clock = VideoTiming(timestamps=[0, .1234564, .2345678, .3456789])
        scored, indices = bm.calculate_indices(data, 0, 1, 3, timing=clock,
            min_visit_seconds=0.05, max_gap_seconds=0.0, max_trial_duration=.1111114)
        self.assertEqual(indices['Experiment_end'], 2)
        # In-memory scored table retains full float64 precision.
        np.testing.assert_allclose(scored.Timestamp_seconds, [.1234564, .2345678], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scored.Trial_time_seconds, [0.0, .1111114], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scored.Center_X, [100.123456, 100.123456], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scored.Center_Y, [200.987654, 200.987654], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scored.Radius, [15.55555, 15.55555], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scored.Ellipse_radius_1, [18.23456, 18.23456], rtol=0, atol=1e-12)
        self.assertEqual(clock.seconds_at_frame(1), .1234564)
        pd.testing.assert_frame_equal(data, original)
        # Export formatter rounds geometry & ellipse columns (2 decimals) and timestamps (5 decimals).
        exported = bm.format_table_for_export(scored)
        self.assertEqual(exported.Timestamp_seconds.tolist(), [.12346, .23457])
        self.assertEqual(exported.Trial_time_seconds.tolist(), [0, .11111])
        self.assertEqual(exported.Center_X.tolist(), [100.12, 100.12])
        self.assertEqual(exported.Center_Y.tolist(), [200.99, 200.99])
        self.assertEqual(exported.Radius.tolist(), [15.56, 15.56])
        self.assertEqual(exported.Ellipse_radius_1.tolist(), [18.23, 18.23])
        self.assertEqual(exported.Ellipse_radius_2.tolist(), [12.88, 12.88])
        self.assertEqual(exported.Ellipse_angle.tolist(), [33.33, 33.33])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'maze.csv'
            exported.to_csv(path, index=False)
            pd.testing.assert_frame_equal(pd.read_csv(path), exported.reset_index(drop=True))


class EscapeMatchAndQualityNotesTests(unittest.TestCase):
    def test_escape_hole_match_warns_only_when_distance_exceeds_threshold(self):
        # 4 holes at radius 100 around (200, 200), radius=10 -> min_spacing=141.42 -> threshold=70.71 px.
        data = geometry([
            [0, 200, 200, 120, 'main_maze'],
            [0, 300, 200, 10, 0], [0, 200, 300, 10, 1],
            [0, 100, 200, 10, 2], [0, 200, 100, 10, 3],
        ])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertEqual(bm.match_escape_box_to_cluster(data, (350, 200), num_of_holes=4), 0)
        self.assertFalse(caught)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertEqual(bm.match_escape_box_to_cluster(data, (380, 200), num_of_holes=4), 0)
        matches = [w for w in caught if issubclass(w.category, EscapeHoleMatchWarning)]
        self.assertEqual(len(matches), 1)
        self.assertIn('80.00 px', str(matches[0].message))
        # Single-hole table uses 2 * radius = 20 px threshold.
        single = geometry([[0, 200, 200, 120, 'main_maze'], [0, 300, 200, 10, 0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertEqual(bm.match_escape_box_to_cluster(single, (319, 200), num_of_holes=1), 0)
        self.assertFalse(caught)
        with self.assertWarns(EscapeHoleMatchWarning):
            self.assertEqual(bm.match_escape_box_to_cluster(single, (325, 200), num_of_holes=1), 0)

    def test_workflow_refuses_unapproved_poor_registration_and_notes_approved_one(self):
        import workflow

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            video = project / 'trial.avi'
            make_video(video, frames=4)  # 640x480
            pose = project / 'trial_DLC.csv'
            table = dlc_table(range(4))
            for part in ('front', 'back'):
                table[('tracker', part, 'x')] = 320.0
                table[('tracker', part, 'y')] = 240.0
            table.to_csv(pose)

            cfg = reg_core.MazeTemplateConfig(num_holes=6, ring_radius=0.88, hole_radius=0.045)
            h_mat = np.array([[180.0, 0.0, 320.0], [0.0, 180.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            poor_reg = reg_core.build_registration_from_homography(
                h_mat, cfg, image=None, image_size=(640, 480),
            )
            poor_reg.quality = reg_core.RegistrationQualityReport(
                geometric_valid=True,
                boundary_median_error_px=12.0,
                boundary_rmse_px=14.0,
                boundary_edge_coverage=0.35,
                supported_hole_count=2,
                supported_hole_fraction=2.0 / 6.0,
                matched_candidate_count=2,
                unmatched_candidate_count=4,
                hole_center_median_error_px=6.5,
                hole_center_normalized_error=0.8,
                weak_hole_ids=[2, 3, 4, 5],
                foreshortening_ratio=1.0,
                estimated_tilt_degrees=0.0,
                heuristic_score=0.25,
                status="poor",
                accepted=False,
                notes=["Poor fit for testing"],
            )

            config = workflow.load_default_config()
            config.update(num_of_holes=6, anterior_bodyparts=['front'], posterior_bodyparts=['back'],
                          DLC_suffix='_DLC', frame_rate_mode='constant', min_visit_seconds=0.05)
            def analyze():
                return workflow.recognize_maze_and_process(
                    str(video), config, 0, 3, (1200, 240), dlc_file=str(pose), on_existing='overwrite',
                )

            (project / 'trial_maze.json').write_text('{}')  # Placeholder; loading is mocked.
            # A manual nudge is not approval: the poor fit is still refused.
            poor_reg.registration_source = {'manually_adjusted': True}
            with patch.object(workflow.reg_core, 'load_registration_json', return_value=poor_reg):
                with self.assertRaisesRegex(reg_core.MazeRegistrationNotApproved, 'status poor'):
                    analyze()
            self.assertFalse((project / 'trial_indices.csv').exists())

            poor_reg.registration_source = reg_core.with_user_review(
                poor_reg.registration_source, approved=True, quality=poor_reg.quality
            )
            with patch.object(workflow.reg_core, 'load_registration_json', return_value=poor_reg), \
                 warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                *_, indices = analyze()
            self.assertTrue(any(issubclass(w.category, AnalysisQualityWarning) for w in caught))
            self.assertTrue(any(issubclass(w.category, EscapeHoleMatchWarning) for w in caught))
            self.assertIn('status poor was below the automatic acceptance threshold', indices['Notes'])
            self.assertIn('approved by a person', indices['Notes'])
            self.assertIn('exceeding threshold', indices['Notes'])
            self.assertEqual(indices['Maze_registration_status'], 'poor')
            self.assertTrue(indices['Maze_user_approved'])
            self.assertTrue(indices['Maze_manually_adjusted'])


if __name__ == '__main__':
    unittest.main()
