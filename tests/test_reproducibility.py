"""Run-time parameter snapshots, provenance, failures, and environment inventory."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import project_config
import reproducibility as repro
import workflow
from tests.helpers import synthetic_project


class ReproducibilityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.object(repro, 'collect_environment', return_value={
            'python': {'version': 'test-python'}, 'platform': {'system': 'test-platform'},
            'installed_dependencies': [{'name': 'numpy', 'version': 'test-version'}]})
        environment.start()
        self.addCleanup(environment.stop)

    def reports(self):
        return [(path, json.loads(path.read_text())) for path in sorted((self.root / 'run_reports').glob('*.json'))]

    def test_standalone_snapshots_are_unique_frozen_and_do_not_claim_historical_execution(self):
        config = project_config.load_default_config()
        config.update(max_trial_duration=25, custom_metadata={'groups': np.array([1, 2]), 'missing': np.nan})
        table = pd.DataFrame([{'video': 'trial.avi', 'start_frame': 3, 'end_frame': 100,
                               'escape_box_coordinates': '(20, 30)', 'condition': 'control'}])
        first = workflow.create_reproducibility_report(self.root, config=config, video_config=table)
        original = first.read_bytes()
        config['max_trial_duration'] = 999
        table.loc[0, 'condition'] = 'changed'
        second = workflow.create_reproducibility_report(self.root, config=config, video_config=table)
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), original)
        data = json.loads(original)
        self.assertEqual(data['status'], 'snapshot')
        self.assertEqual(data['kind'], 'configuration_snapshot')
        self.assertEqual(data['videos'][0]['status'], 'not_run')
        self.assertEqual(data['configuration']['max_trial_duration'], 25)
        self.assertEqual(data['configuration']['custom_metadata'], {'groups': [1, 2], 'missing': None})
        self.assertEqual(data['video_configuration'][0]['condition'], 'control')
        self.assertEqual(data['toolkit_version'], project_config.get_toolkit_version())
        self.assertNotIn('toolkit_version', data['configuration'])
        self.assertIn('confidence_weight', data['software_sources']['fixed_algorithm_sources'])
        self.assertEqual(len(data['software_sources']['sha256']['barnes_maze.py']), 64)
        self.assertIn('snapshot', first.with_suffix('.log').read_text())

    def test_completed_and_resumed_runs_preserve_actual_parameters_and_source_run(self):
        video, config = synthetic_project(self.root)
        csv = self.root / 'video_config.csv'
        table = pd.read_csv(csv)
        table.loc[0, 'dlc_file'] = str(self.root / 'trial_DLC.h5')
        table.to_csv(csv, index=False)  # Matching CSV must still take precedence.
        workflow.run_project(self.root)
        first, data = self.reports()[0]
        original = first.read_bytes()
        row = data['videos'][0]
        parameters = row['analysis_parameters']
        self.assertEqual(data['status'], 'completed')
        self.assertEqual(row['status'], 'completed')
        self.assertEqual(parameters['configuration_source'], 'run.configuration')
        self.assertEqual(parameters['requested_bounds']['end_frame'], 59)
        self.assertEqual(parameters['effective_bounds'], {'start_frame': 5, 'end_frame': 35})
        self.assertEqual(Path(parameters['input_files']['pose']['path']).name, 'trial_DLC.csv')
        self.assertEqual(len(parameters['input_files']['pose']['sha256']), 64)
        self.assertEqual(parameters['anterior_bodyparts'], config['anterior_bodyparts'] or workflow.DEFAULT_ANTERIOR)
        self.assertIn('min_visit_seconds', parameters['function_defaults']['calculate_indices'])
        self.assertIn('auto_register_maze', data['software_sources']['fixed_algorithm_sources'])
        self.assertEqual(parameters['timing']['video_frame_count'], 60)
        self.assertEqual(len(parameters['timing']['timestamps_sha256']), 64)
        self.assertEqual(set(parameters['outputs']), {'merged', 'indices', 'event_timeline'})
        self.assertEqual(row['source_run']['run_id'], data['run_id'])
        config['critical_angle'] = 1
        workflow.save_project_config(self.root, config)
        self.assertEqual(first.read_bytes(), original)
        self.assertNotEqual(workflow.load_project_config(self.root)['critical_angle'], data['configuration']['critical_angle'])
        config['critical_angle'] = data['configuration']['critical_angle']
        workflow.save_project_config(self.root, config)
        with patch.object(workflow, 'detect_maze_for_video', side_effect=AssertionError('do not rerun')), \
             patch.object(workflow, 'load_video_timing', side_effect=AssertionError('do not scan timestamps')):
            workflow.run_project(self.root, on_existing='resume')
        second = self.reports()[-1][1]
        self.assertEqual(second['videos'][0]['status'], 'reused')
        self.assertEqual(second['videos'][0]['source_run']['run_id'], data['run_id'])
        self.assertNotEqual(second['run_id'], data['run_id'])
        self.assertEqual(first.read_bytes(), original)
        # Old output bundles have no truthful parameter/environment provenance.
        (self.root / 'trial_analysis_state.json').unlink()
        workflow.run_project(self.root, on_existing='resume')
        legacy = self.reports()[-1][1]['videos'][0]
        self.assertEqual(legacy['status'], 'reused')
        self.assertEqual(legacy['provenance_status'], 'original_parameters_unknown')
        self.assertIsNone(legacy['analysis_parameters'])
        self.assertIsNone(legacy['analysis_toolkit_version'])

    def test_errors_and_keyboard_interrupts_finalize_the_report_without_being_swallowed(self):
        synthetic_project(self.root)
        cases = (
            (RuntimeError('forced analysis failure'), 'failed', {'stop_on_error': True}),
            (KeyboardInterrupt(), 'interrupted', {}),
        )
        for exception, status, options in cases:
            with self.subTest(status=status), patch.object(workflow, 'recognize_maze_and_process', side_effect=exception):
                with self.assertRaises(type(exception)):
                    workflow.run_project(self.root, on_existing='overwrite', **options)
            path, data = self.reports()[-1]
            self.assertEqual(data['status'], status)
            self.assertEqual(data['videos'][0]['status'], status)
            self.assertEqual(data['error']['type'], type(exception).__name__)
            self.assertIsNotNone(data['finished_utc'])
            self.assertIn('RUN FINISHED', path.with_suffix('.log').read_text())

    def test_a_failing_video_is_recorded_and_the_batch_continues(self):
        synthetic_project(self.root)
        with patch.object(workflow, 'recognize_maze_and_process', side_effect=RuntimeError('forced analysis failure')):
            workflow.run_project(self.root, on_existing='overwrite')
        path, data = self.reports()[-1]
        self.assertEqual(data['status'], 'completed_with_failures')
        self.assertEqual(data['videos'][0]['status'], 'failed')
        self.assertEqual(data['videos'][0]['error']['type'], 'RuntimeError')
        self.assertNotIn('error', data)
        table = pd.read_csv(self.root / 'all_indices.csv')
        self.assertEqual(table['file_name'].tolist(), ['trial.avi'])
        self.assertIn('forced analysis failure', table.loc[0, 'Notes'])

    def test_missing_inputs_are_reported_and_declining_does_not_create_another_report(self):
        pd.DataFrame({'video': ['missing.avi']}).to_csv(self.root / 'video_config.csv', index=False)
        with patch.object(workflow, 'recognize_maze_and_process') as analyze:
            workflow.run_project(self.root)
        analyze.assert_not_called()
        data = self.reports()[-1][1]
        self.assertEqual(data['status'], 'completed_with_skips')
        self.assertEqual(data['videos'][0]['status'], 'missing')
        (self.root / 'all_indices.csv').write_text('existing')
        before = list((self.root / 'run_reports').iterdir())
        workflow.run_project(self.root, on_existing='skip')
        self.assertEqual(list((self.root / 'run_reports').iterdir()), before)

    def test_failed_run_keeps_only_parameters_resolved_in_that_run(self):
        synthetic_project(self.root)
        with patch.object(workflow.reg_core, 'load_registration_json', side_effect=RuntimeError('maze load failed')):
            workflow.run_project(self.root)
        first = self.reports()[-1][1]
        self.assertEqual(first['status'], 'completed_with_failures')
        self.assertIn('maze load failed', first['videos'][0]['error']['message'])
        parameters = first['videos'][0]['analysis_parameters']
        self.assertEqual(parameters['effective_bounds'], {'start_frame': 5, 'end_frame': 35})
        self.assertEqual(parameters['configuration_source'], 'run.configuration')
        # Failing before parameter resolution must not borrow the prior run's state.
        with patch.object(workflow, 'load_video_timing', side_effect=ValueError('timing failed')):
            with self.assertRaisesRegex(ValueError, 'timing failed'):
                workflow.run_project(self.root, on_existing='overwrite', stop_on_error=True)
        second = self.reports()[-1][1]
        self.assertNotEqual(first['run_id'], second['run_id'])
        self.assertIsNone(second['videos'][0]['analysis_parameters'])

    def test_reporting_failure_does_not_hide_the_original_analysis_error(self):
        synthetic_project(self.root)
        with patch.object(workflow, 'recognize_maze_and_process', side_effect=ValueError('original failure')), \
             patch.object(repro.ProjectRunReport, 'finish', side_effect=OSError('disk full')):
            with self.assertWarnsRegex(RuntimeWarning, 'Could not finalize'), self.assertRaisesRegex(ValueError, 'original failure'):
                workflow.run_project(self.root, stop_on_error=True)


class EnvironmentInventoryTests(unittest.TestCase):
    def test_distribution_and_platform_inventory_handles_missing_optional_tools(self):
        distribution = Mock()
        distribution.metadata = {'Name': 'Example-Package'}
        distribution.version = '1.2.3'
        distribution.locate_file.return_value = '/environment/packages'
        with patch.object(repro.importlib.metadata, 'distributions', return_value=[distribution]), \
             patch.object(repro.shutil, 'which', return_value=None):
            data = repro.collect_environment()
        self.assertEqual(data['installed_dependencies'], [{'name': 'Example-Package', 'version': '1.2.3',
                                                          'location': '/environment/packages'}])
        self.assertIn('version', data['python'])
        self.assertIn('machine', data['platform'])
        self.assertIsNone(data['external_tools']['ffprobe']['version'])
        self.assertEqual(data['dependency_inventory_errors'], [])


if __name__ == '__main__':
    unittest.main()
