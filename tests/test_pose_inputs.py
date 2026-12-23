"""Equivalent CSV/H5 inputs and deterministic CSV precedence."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dlc_processing import load_dlc_csv, load_dlc_data, resolve_dlc_file, read_dlc_csv_table
from tests.helpers import dlc_table


@unittest.skipUnless(importlib.util.find_spec('tables'), 'H5 checks require optional PyTables')
class PoseInputTests(unittest.TestCase):
    def test_h5_and_csv_normalize_identically_including_missing_frame_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pose.h5'
            table = dlc_table()
            table.iloc[0] = np.nan
            table = table.iloc[:, [2, 0, 1, 5, 3, 4]]
            table.to_hdf(path, key='df_with_missing')
            actual = load_dlc_data(path, ['front', 'back'], start_frame=0, end_frame=3, total_frames=4)
            table.to_csv(path.with_suffix('.csv'))
            expected = load_dlc_csv(path.with_suffix('.csv'), ['front', 'back'], start_frame=0, end_frame=3, total_frames=4)
            pd.testing.assert_frame_equal(actual, expected)
            self.assertTrue(actual.iloc[0].isna().all())

    def test_csv_always_wins_and_a_broken_csv_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pose.h5'
            dlc_table().to_hdf(path, key='df_with_missing')
            changed = dlc_table() + 1
            changed.to_csv(path.with_suffix('.csv'))
            self.assertEqual(resolve_dlc_file(path), path.with_suffix('.csv'))
            actual = load_dlc_data(path, ['front'], start_frame=0, end_frame=3, total_frames=4)
            np.testing.assert_allclose(actual.front, 21)
            path.with_suffix('.csv').write_text('broken preferred CSV')
            with self.assertRaises(ValueError):
                load_dlc_data(path, ['front'], start_frame=0, end_frame=3, total_frames=4)

    def test_h5_validation_rejects_bad_frames_ambiguous_tables_and_animals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pose.h5'
            for index in ([0, 1, 1, 3], [0, 1, 3, 4], [0, 1, 2, 5]):
                table = dlc_table()
                table.index = index
                table.to_hdf(path, key='df_with_missing', mode='w')
                with self.subTest(index=index), self.assertRaises(ValueError):
                    load_dlc_data(path, ['front'], start_frame=0, end_frame=3, total_frames=4)
            table = dlc_table()
            table.columns = pd.MultiIndex.from_tuples([(s, 'mouse', p, c) for s, p, c in table.columns])
            table.to_hdf(path, key='df_with_missing', mode='w')
            with self.assertRaisesRegex(ValueError, 'one animal'):
                load_dlc_data(path, ['front'], start_frame=0, end_frame=3, total_frames=4)
            path.unlink()
            dlc_table().to_hdf(path, key='first')
            dlc_table().to_hdf(path, key='second')
            with self.assertRaisesRegex(ValueError, 'unambiguous'):
                load_dlc_data(path, ['front'], start_frame=0, end_frame=3, total_frames=4)

    def test_perspective_imports_h5_and_prefers_its_csv_sibling(self):
        from barnes_perspective import transform_dlc_csv
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'pose.h5'
            table = dlc_table()
            table.iloc[0] = np.nan
            table.to_hdf(source, key='df_with_missing')
            before = source.read_bytes()
            matrix = np.array([[1, 0, 7], [0, 1, -2], [0, 0, 1]], dtype=float)
            output = root / 'corrected.csv'
            transform_dlc_csv(source, output, matrix)
            converted = read_dlc_csv_table(output)
            np.testing.assert_allclose(converted[('tracker', 'front', 'x')], [np.nan, 27, 27, 27])
            np.testing.assert_allclose(converted[('tracker', 'front', 'likelihood')], [np.nan, .9, .9, .9])
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(converted.index.tolist(), [0, 1, 2, 3])
            (table + 1).to_csv(source.with_suffix('.csv'))
            transform_dlc_csv(source, output, matrix)
            converted = read_dlc_csv_table(output)
            np.testing.assert_allclose(converted[('tracker', 'front', 'x')], [np.nan, 28, 28, 28])


if __name__ == '__main__':
    unittest.main()
