"""Installer checks must protect existing directories and Python environments."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import install


class InstallationTests(unittest.TestCase):
    def test_existing_data_directory_is_rejected_without_running_installation(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            data = directory / 'important.csv'
            data.write_text('original data')
            with patch.object(sys, 'argv', ['install.py', '--environment', name]), \
                 patch.object(install.shutil, 'which', return_value='ffmpeg'), \
                 patch.object(install.subprocess, 'run') as run, \
                 patch.object(install.venv.EnvBuilder, 'create') as create, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                install.main()
            create.assert_not_called()
            run.assert_not_called()
            self.assertEqual(data.read_text(), 'original data')

    def test_missing_media_tools_or_mismatched_python_stop_before_pip(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / 'pyvenv.cfg').write_text('existing environment')
            with patch.object(sys, 'argv', ['install.py', '--environment', name]), \
                 patch.object(install.shutil, 'which', return_value=None), \
                 patch.object(install.subprocess, 'run') as run, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                install.main()
            run.assert_not_called()
            with patch.object(sys, 'argv', ['install.py', '--environment', name]), \
                 patch.object(install.shutil, 'which', return_value='ffmpeg'), \
                 patch.object(install.subprocess, 'check_output', return_value='3.10'), \
                 patch.object(install.subprocess, 'run') as run, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                install.main()
            run.assert_not_called()

    def test_resume_uses_the_requested_environment_and_repository_requirements(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / 'pyvenv.cfg').write_text('existing environment')
            version = f'{sys.version_info.major}.{sys.version_info.minor}'
            with patch.object(sys, 'argv', ['install.py', '--environment', name, '--test']), \
                 patch.object(install.shutil, 'which', return_value='ffmpeg'), \
                 patch.object(install.subprocess, 'check_output', return_value=version), \
                 patch.object(install.subprocess, 'run') as run, \
                 patch.object(install.venv.EnvBuilder, 'create') as create, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(install.main(), 0)
            create.assert_not_called()
            removal, installation, check = [call.args[0] for call in run.call_args_list]
            # opencv-python shares its files with opencv-python-headless, so it has to go first.
            self.assertEqual(removal[-3:], ['uninstall', '--yes', 'opencv-python'])
            self.assertEqual(installation[0], str(install.environment_python(directory.resolve())))
            self.assertEqual(installation[-1], str(install.ROOT / 'requirements-dev.txt'))
            self.assertEqual(check[-2:], ['pip', 'check'])


if __name__ == '__main__':
    unittest.main()
