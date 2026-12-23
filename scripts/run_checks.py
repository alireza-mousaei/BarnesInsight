#!/usr/bin/env python3
"""Run the complete test suite and save dependency/platform diagnostics for CI."""
import ast
import contextlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    os.environ.setdefault('QT_MEDIA_BACKEND', 'ffmpeg')
    if os.name == 'nt' and os.environ.get('QT_QPA_PLATFORM') == 'offscreen':
        fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
        if fonts.is_dir():
            os.environ.setdefault('QT_QPA_FONTDIR', str(fonts))
    directory = ROOT / 'test-results'
    directory.mkdir(exist_ok=True)
    (directory / 'platform.json').write_text(json.dumps({
        'python': sys.version, 'executable': sys.executable,
        'platform': platform.platform(), 'machine': platform.machine(),
    }, indent=2) + '\n', encoding='utf-8')
    for name, arguments in (('packages', [sys.executable, '-m', 'pip', 'freeze']),
                            ('ffmpeg', ['ffmpeg', '-version']), ('ffprobe', ['ffprobe', '-version'])):
        with (directory / (name + '.txt')).open('w', encoding='utf-8') as stream:
            subprocess.run(arguments, check=True, stdout=stream, stderr=subprocess.STDOUT)
    # Missing dependencies/tools must fail CI, rather than silently skipping a feature.
    for module in ('av', 'tables', 'PyQt6.QtMultimedia', 'cv2'):
        importlib.import_module(module)
    import cv2
    (directory / 'opencv-build.txt').write_text(cv2.getBuildInformation(), encoding='utf-8')
    for folder in (ROOT, ROOT / 'tests', ROOT / 'scripts'):
        for path in folder.glob('*.py'):
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    notebook = json.loads((ROOT / 'Analysis_workflow.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']), filename='Analysis_workflow.ipynb')
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), top_level_dir=str(ROOT))
    with (directory / 'unittest.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    summary = {'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
               'skipped': [{'test': str(test), 'reason': reason} for test, reason in result.skipped]}
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if not result.wasSuccessful() or result.skipped:
        print((directory / 'unittest.log').read_text(encoding='utf-8'))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
