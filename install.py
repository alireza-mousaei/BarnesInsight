#!/usr/bin/env python3
"""Create an isolated toolkit environment on Windows, Linux, or macOS."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent
SUPPORTED_PYTHON = {(3, 12)}


def environment_python(directory):
    return directory / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Also install optional dependencies used by all tests')
    parser.add_argument('--environment', type=Path, default=ROOT / '.venv', help='Virtual environment directory (default: .venv beside this script)')
    args = parser.parse_args()
    if sys.version_info[:2] not in SUPPORTED_PYTHON:
        parser.error('Use Python 3.12 to create the tested toolkit environment.')
    missing = [tool for tool in ('ffmpeg', 'ffprobe') if shutil.which(tool) is None]
    if missing:
        parser.error('Install FFmpeg and put both ffmpeg and ffprobe on PATH first. '
                     'See docs/installation.md. Missing: ' + ', '.join(missing))
    directory = args.environment.expanduser().resolve()
    if directory.exists() and not (directory / 'pyvenv.cfg').is_file():
        parser.error(f'{directory} already exists and is not a virtual environment; choose another --environment.')
    python = environment_python(directory)
    if directory.exists():
        version = subprocess.check_output([str(python), '-c', 'import sys; print("%d.%d" % sys.version_info[:2])'], text=True).strip()
        expected = f'{sys.version_info.major}.{sys.version_info.minor}'
        if version != expected:
            parser.error(f'Existing environment uses Python {version}; run the installer with that Python or choose a new directory.')
        # Toolkit 1.0.1 and earlier installed opencv-python. opencv-python-headless replaces it and has the
        # same files, so removing opencv-python after installing the other would break it.
        subprocess.run([str(python), '-m', 'pip', 'uninstall', '--yes', 'opencv-python'], check=True)
    else:
        venv.EnvBuilder(with_pip=True).create(directory)
    requirements = ROOT / ('requirements-dev.txt' if args.test else 'requirements.txt')
    subprocess.run([str(python), '-m', 'pip', 'install', '--only-binary=:all:', '-r', str(requirements)], check=True)
    subprocess.run([str(python), '-m', 'pip', 'check'], check=True)
    print(f'\nInstalled toolkit environment: {directory}')
    prefix = '& ' if os.name == 'nt' else ''
    print(f'Start Jupyter Lab: {prefix}"{python}" -m jupyterlab')
    if args.test:
        print(f'Run checks: {prefix}"{python}" "{ROOT / "scripts" / "run_checks.py"}"')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f'Installation failed: {exc}', file=sys.stderr)
        sys.exit(1)
