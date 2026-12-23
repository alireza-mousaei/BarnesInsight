"""Numeric merged-row ordering and the installed toolkit's metadata version."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

import barnes_maze as bm
import barnes_perspective as perspective
import maze_registration_core as reg_core
import project_config
import workflow
from tests.helpers import geometry, interaction_table
from workflow_state import signature, write_record, read_record, record_matches, recorded_outputs_intact


class MergedOrderingTests(unittest.TestCase):
    def assert_frame_order(self, data):
        self.assertTrue(data.Frame.is_monotonic_increasing)
        self.assertEqual(data.index.tolist(), list(range(len(data))))
        for _, frame in data.groupby('Frame'):
            self.assertEqual(frame.Cluster.astype(str).tolist(), ['0', '2', '10', 'main_maze'])

    def test_distance_merge_sorts_mixed_numeric_ids_without_changing_the_input(self):
        rows = geometry([[frame, 0 if cluster == 'main_maze' else int(cluster) + 10, 0, 5, cluster]
                         for cluster in (10, 'main_maze', '2', 0) for frame in (2, 0, 1)])
        rows = rows.sample(frac=1, random_state=11)
        before = rows.copy(deep=True)
        pose = pd.DataFrame({'Frame': [0, 1, 2], 'Anterior_X': 2., 'Anterior_Y': 0.,
                             'Posterior_X': 0., 'Posterior_Y': 0.})
        result = bm.merge_and_calculate_distances(rows, pose, 0, 2, smoothing_window_seconds=0.0)
        self.assert_frame_order(result)
        pd.testing.assert_frame_equal(rows, before)

    def test_scored_exports_sort_numerically_and_preserve_metrics_and_timeline(self):
        data = pd.concat([interaction_table(flags, cluster) for cluster, flags in (
            (10, [0] * 8), ('main_maze', [1] * 8),
            ('2', [0, 1, 1, 0, 0, 0, 0, 0]), (0, [0, 0, 0, 0, 1, 1, 0, 0]))], ignore_index=True)
        settings = dict(escape_box_cluster=10, start_frame=0, end_frame=7, fps=10,
                        num_of_holes=11, min_visit_seconds=0.1, max_gap_seconds=0.0,
                        return_event_timeline=True)
        expected, metrics, timeline = bm.calculate_indices(data, **settings)
        shuffled = data.sample(frac=1, random_state=9)
        before = shuffled.copy(deep=True)
        actual, actual_metrics, actual_timeline = bm.calculate_indices(shuffled, **settings)
        self.assert_frame_order(actual)
        pd.testing.assert_frame_equal(actual, expected)
        # NaN-aware: an escape hole that is never visited gives NaN latency.
        pd.testing.assert_series_equal(pd.Series(actual_metrics), pd.Series(metrics))
        pd.testing.assert_frame_equal(actual_timeline, timeline)
        pd.testing.assert_frame_equal(shuffled, before)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trial_merged.csv'
            actual.to_csv(path, index=False)
            self.assert_frame_order(pd.read_csv(path))


class ToolkitVersionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        replacement = patch.object(project_config, 'TOOLKIT_VERSION', '7.8.9')
        replacement.start()
        self.addCleanup(replacement.stop)

    def set_version(self, value):
        project_config.TOOLKIT_VERSION = value

    def test_version_is_a_single_module_constant_independent_of_yaml(self):
        self.assertNotIn('toolkit_version', project_config.load_default_config())
        with patch.object(project_config, 'load_default_config', side_effect=AssertionError('version must not read YAML')):
            self.assertEqual(project_config.get_toolkit_version(), '7.8.9')
        self.set_version('7.8.10')
        self.assertEqual(project_config.get_toolkit_version(), '7.8.10')
        for value in (None, '', ' ', 1, .9):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'TOOLKIT_VERSION'):
                self.set_version(value)
                project_config.get_toolkit_version()

    def test_existing_project_version_cannot_override_the_installed_toolkit(self):
        path = self.root / workflow.CONFIG_FILE
        path.write_text('toolkit_version: "0.0.1"\nframe_rate_mode: constant\n', encoding='utf-8')
        before = path.read_bytes()
        config = workflow.load_project_config(self.root)
        self.assertNotIn('toolkit_version', config)
        self.assertEqual(path.read_bytes(), before)
        workflow.save_project_config(self.root, config | {'toolkit_version': 'stale'})
        self.assertNotIn('toolkit_version', yaml.safe_load(path.read_text()))

    def test_all_metadata_writers_stamp_current_version_and_keep_schema_versions(self):
        import math
        import numpy as np

        output = self.root / 'result.csv'
        output.write_text('complete')
        state = self.root / 'state.json'
        write_record(state, 'signature', [output], complete=True, toolkit_version='stale')
        correction = self.root / 'correction.json'
        original = {'schema': perspective.SCHEMA, 'version': 1, 'toolkit_version': 'stale'}
        perspective.write_json(correction, original)
        self.assertEqual(original['toolkit_version'], 'stale')

        reg_json = self.root / 'video_maze.json'
        h_mat = reg_core.params_to_homography(np.array([320.0, 240.0, math.log(200.0), math.log(200.0), 0.0, 0.0, 0.0, 0.0]))
        reg_res = reg_core.build_registration_from_homography(
            h_mat, reg_core.MazeTemplateConfig(num_holes=4), image_size=(640, 480)
        )
        reg_core.save_registration_json(reg_json, reg_res)
        for path in (state, correction, reg_json):
            with self.subTest(path=path):
                self.assertEqual(json.loads(path.read_text())['toolkit_version'], '7.8.9')
        self.assertEqual(read_record(state)['version'], 1)
        self.assertEqual(json.loads(correction.read_text())['version'], 1)
        self.assertEqual(json.loads(reg_json.read_text())['version'], 1)

    def test_version_changes_invalidate_resume_but_preserve_historical_records(self):
        output = self.root / 'result.csv'
        output.write_text('complete')
        state = self.root / 'state.json'
        first = signature({'setting': 1}, [output])
        write_record(state, first, [output], complete=True)
        self.assertTrue(record_matches(state, first, [output]))
        self.set_version('7.8.10')
        self.assertNotEqual(signature({'setting': 1}, [output]), first)
        self.assertFalse(record_matches(state, first, [output]))
        self.assertTrue(recorded_outputs_intact(state))
        self.assertEqual(read_record(state)['toolkit_version'], '7.8.9')


if __name__ == '__main__':
    unittest.main()
