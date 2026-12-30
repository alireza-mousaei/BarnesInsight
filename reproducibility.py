"""Frozen project-run reports, environment inventory, and readable progress logs."""
from datetime import datetime, timezone
import ast
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

from output_files import atomic_output
from project_config import get_toolkit_version
from workflow_state import file_stamp


def json_snapshot(value):
    """Copy report data into strict JSON types, including numpy/pandas scalars."""
    if isinstance(value, dict):
        return {str(key): json_snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_snapshot(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if callable(value):
        return {'callable': f'{getattr(value, "__module__", "")}.{getattr(value, "__qualname__", type(value).__name__)}'}
    if hasattr(value, 'tolist'):
        return json_snapshot(value.tolist())
    if hasattr(value, 'item'):
        return json_snapshot(value.item())
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    return str(value)


def input_details(path, *, include_text=False, hash_content=False):
    """Record file stats, optionally hashing content or embedding configuration text."""
    try:
        result = file_stamp(path)
        if include_text and not result.get('missing'):
            data = Path(path).read_bytes()
            result.update(sha256=hashlib.sha256(data).hexdigest(), text=data.decode('utf-8'))
        elif hash_content and not result.get('missing'):
            digest = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            result['sha256'] = digest.hexdigest()
        return result
    except (OSError, UnicodeError) as exc:
        return {'path': str(Path(path).resolve()), 'error': f'{type(exc).__name__}: {exc}'}


def _command(arguments, cwd=None):
    try:
        result = subprocess.run(arguments, cwd=cwd, check=True, capture_output=True, text=True, timeout=5)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def loaded_module_versions():
    versions = {}
    for name in ('numpy', 'pandas', 'scipy', 'cv2', 'yaml', 'tqdm', 'av', 'tables', 'movement',
                 'PyQt6.QtCore'):
        module = sys.modules.get(name)
        for attribute in ('__version__', 'PYQT_VERSION_STR', 'QT_VERSION_STR'):
            value = getattr(module, attribute, None)
            if value is not None:
                versions[f'{name}.{attribute}'] = str(value)
    return versions


def collect_environment():
    """Inventory installed distributions without importing optional dependencies."""
    packages, errors = [], []
    try:
        for distribution in importlib.metadata.distributions():
            try:
                packages.append({'name': distribution.metadata.get('Name') or 'unknown',
                                 'version': str(distribution.version or 'unknown'),
                                 'location': str(distribution.locate_file(''))})
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
    except (OSError, ValueError) as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    tools = {}
    for name in ('ffmpeg', 'ffprobe'):
        executable = shutil.which(name)
        output = _command([executable, '-version']) if executable else None
        tools[name] = {'executable': executable, 'version': output.splitlines()[0] if output else None}
    return {'python': {'version': sys.version, 'implementation': platform.python_implementation(),
                       'executable': sys.executable, 'prefix': sys.prefix},
            'platform': {'system': platform.system(), 'release': platform.release(),
                         'version': platform.version(), 'machine': platform.machine(),
                         'processor': platform.processor(), 'cpu_count': os.cpu_count()},
            'installed_dependencies': sorted(packages, key=lambda item: (item['name'].casefold(), item['version'], item['location'])),
            'dependency_inventory_errors': errors, 'external_tools': tools,
            'loaded_module_versions': loaded_module_versions(),
            'thread_settings': {key: os.environ[key] for key in
                                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM')
                                if key in os.environ}}


def source_manifest():
    root = Path(__file__).resolve().parent
    files = {}
    for path in sorted([*root.glob('*.py'), root / 'default_project_config.yaml']):
        try:
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            files[path.name] = {'error': str(exc)}
    commit = _command(['git', 'rev-parse', 'HEAD'], root)
    dirty = _command(['git', 'status', '--porcelain', '--untracked-files=no'], root) if commit else None
    algorithms = {}
    # Capture weighting functions and registration choices directly from their source,
    # without maintaining a second set of numerical constants in the logger.
    for filename, function in (('dlc_processing.py', 'confidence_weight'),
                               ('dlc_processing.py', 'linear_confidence_weights'),
                               ('maze_registration_core.py', 'auto_register_maze')):
        try:
            source = (root / filename).read_text(encoding='utf-8')
            node = next(item for item in ast.parse(source).body if isinstance(item, ast.FunctionDef) and item.name == function)
            algorithms[function] = ast.get_source_segment(source, node)
        except (OSError, SyntaxError, StopIteration) as exc:
            algorithms[function] = {'error': str(exc)}
    return {'directory': str(root), 'sha256': files, 'git_commit': commit,
            'git_tracked_changes': bool(dirty) if dirty is not None else None,
            'fixed_algorithm_sources': algorithms}


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


class ProjectRunReport:
    """Append a readable log per event; checkpoint JSON periodically and on exit."""
    def __init__(self, project_path, configuration, video_configuration, *, run_options=None, kind='analysis'):
        root = Path(project_path).expanduser().resolve()
        directory = root / 'run_reports'
        directory.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex
        name = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S.%fZ_') + self.run_id[:8]
        self.path, self.log_path = directory / (name + '.json'), directory / (name + '.log')
        self.started = time.monotonic()
        self.last_saved = self.started
        self.active = None
        rows = json.loads(video_configuration.to_json(orient='records', date_format='iso', double_precision=15))
        self.data = {'schema': 'barnes-project-run-v1', 'run_id': self.run_id, 'kind': kind,
                     'toolkit_version': get_toolkit_version(), 'project_path': str(root),
                     'started_utc': _utc_now(), 'updated_utc': _utc_now(), 'finished_utc': None,
                     'status': 'running', 'configuration': json_snapshot(configuration),
                     'run_options': json_snapshot(run_options or {}), 'video_configuration': rows,
                     'environment': collect_environment(), 'software_sources': source_manifest(),
                     'configuration_files': {name: input_details(root / name, include_text=True)
                                             for name in ('project_config.yaml', 'video_config.csv')},
                     'videos': [{'position': index, 'video': row['video'],
                                 'status': 'not_run' if kind == 'configuration_snapshot' else 'pending'}
                                for index, row in enumerate(rows)]}
        with self.log_path.open('x', encoding='utf-8') as stream:
            stream.write('Barnes maze reproducibility report\n'
                         'JSON snapshots accompany this log; timestamps are UTC.\n\n')
            stream.write(json.dumps(self.data, indent=2, allow_nan=False) + '\n')
        self.save(force=True)

    def save(self, *, force=False):
        if force or time.monotonic() - self.last_saved >= 10:
            self.data['updated_utc'] = _utc_now()
            with atomic_output(self.path) as temporary:
                temporary.write_text(json.dumps(self.data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            self.last_saved = time.monotonic()

    def update_video(self, position, status, **details):
        parameters = details.get('analysis_parameters')
        if parameters is not None:
            parameters = json_snapshot(parameters)
            if parameters.get('configuration') == self.data['configuration']:
                parameters.pop('configuration')
                parameters['configuration_source'] = 'run.configuration'
            details['analysis_parameters'] = parameters
        entry = self.data['videos'][position]
        entry.update(json_snapshot(details), status=status, updated_utc=_utc_now())
        self.active = position if status == 'running' else None
        with self.log_path.open('a', encoding='utf-8') as stream:
            stream.write(f'\nVIDEO {position + 1}: {status}\n' + json.dumps(entry, indent=2, allow_nan=False) + '\n')
        self.save()

    def finish(self, status, error=None):
        self.data.update(status=status, finished_utc=_utc_now(), elapsed_seconds=round(time.monotonic() - self.started, 3))
        self.data['environment']['loaded_module_versions'] = loaded_module_versions()
        if error is not None:
            self.data['error'] = json_snapshot(error)
        with self.log_path.open('a', encoding='utf-8') as stream:
            stream.write('\nRUN FINISHED\n' + json.dumps({key: self.data[key] for key in
                         ('status', 'finished_utc', 'elapsed_seconds', 'error') if key in self.data}, indent=2) + '\n')
        self.save(force=True)
