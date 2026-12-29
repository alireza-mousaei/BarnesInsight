"""Shared defaults and validation for notebook, GUI, and analysis entry points."""
import difflib
import math
from pathlib import Path, PureWindowsPath

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("default_project_config.yaml")
# The release version lives here, independently of portable project settings.
TOOLKIT_VERSION = "1.0.1"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")

# Maze template limits, relative to an outer platform radius of 1.0. Shared by
# config validation, the registration engine and the registration GUI so a
# setting accepted in one place is accepted everywhere.
NUM_HOLES_RANGE = (4, 400)
RING_RADIUS_RANGE = (0.15, 0.99)
HOLE_RADIUS_RANGE = (0.005, 0.30)
MAX_RING_PLUS_HOLE = 1.08

# Choices for keypoint_weighting; dlc_processing.KEYPOINT_WEIGHTS has their functions.
KEYPOINT_WEIGHTINGS = ("double_sigmoid", "linear")


class LabelingAborted(Exception):
    """Raised when a user aborts an interactive batch labeling session."""


class UnknownSettingWarning(UserWarning):
    """project_config.yaml has a name that is not a setting, often a misspelling."""


def load_default_config() -> dict:
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def get_toolkit_version() -> str:
    """Read the installed toolkit's version, independent of project overrides."""
    version = TOOLKIT_VERSION
    if not isinstance(version, str) or not version.strip():
        raise ValueError('TOOLKIT_VERSION in project_config.py must be a nonempty string')
    return version.strip()


def config_mapping(settings: dict) -> dict:
    """Require a settings mapping without translating historical names."""
    if not isinstance(settings, dict):
        raise ValueError("Project configuration must contain a mapping of settings")
    return settings


def unknown_settings(settings: dict, known: dict, prefix: str = "") -> list[str]:
    """Describe each name in *settings* that is not in *known*, with the closest real name.

    *known* is the default configuration, which lists every setting.
    """
    found = []
    for key, value in settings.items():
        if key in known:
            if isinstance(value, dict) and isinstance(known[key], dict):
                found += unknown_settings(value, known[key], f"{prefix}{key}.")
        elif prefix or key != "toolkit_version":  # Written by early versions.
            close = difflib.get_close_matches(str(key), [str(name) for name in known], n=1)
            hint = f" (did you mean '{prefix}{close[0]}'?)" if close else ""
            found.append(f"unknown setting '{prefix}{key}'{hint}")
    return found


def normalize_video_config(table, project_path):
    """Validate a copied video table for both GUI and workflow, without file I/O.

    Retain older filename columns, optional fields, Windows absolute paths and
    additional metadata. Callers decide whether normalized values are saved.
    """
    project_path = Path(project_path)
    result = table.copy()
    if 'file_name' in result.columns and 'video' not in result.columns:
        result = result.rename(columns={'file_name': 'video'})
    if 'video' not in result.columns or result['video'].apply(
            lambda value: not isinstance(value, str) or not value.strip()).any():
        raise ValueError('video_config.csv must contain a nonempty video path on every row')

    def resolve_path(value):
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            return value
        return str((project_path / value).resolve())

    result['video'] = result['video'].apply(resolve_path)
    if 'dlc_file' in result.columns:
        result['dlc_file'] = result['dlc_file'].apply(
            lambda value: resolve_path(value) if isinstance(value, str) and value else '')
    else:
        result['dlc_file'] = ''
    for column, default in (('start_frame', 0), ('end_frame', 0), ('escape_box_coordinates', '(0, 0)')):
        if column not in result.columns:
            result[column] = default
    duplicates = duplicate_video_names(result['video'])
    if duplicates:
        raise ValueError(
            'Every video in a project needs its own file name (ignoring the extension and letter '
            "case), because all outputs are saved in the project folder under the video's name. "
            'Rename or remove: ' + '; '.join(', '.join(group) for group in duplicates)
        )
    return result


def video_name_key(value) -> str:
    """The output base name of a video path: its name without extension, case-folded.

    Works for POSIX and Windows paths alike.
    """
    return PureWindowsPath(str(value)).stem.casefold()


def duplicate_video_names(videos) -> list[list[str]]:
    """Groups of video paths that share an output base name (see :func:`video_name_key`)."""
    groups: dict[str, list[str]] = {}
    for video in videos:
        groups.setdefault(video_name_key(video), []).append(str(video))
    return [paths for paths in groups.values() if len(paths) > 1]


_ESCAPED_TRUE = {"true", "t", "yes", "y", "1", "1.0"}
_ESCAPED_FALSE = {"false", "f", "no", "n", "0", "0.0"}
_ESCAPED_MISSING = {"", "nan", "none", "na", "n/a"}


def escaped_flag(value):
    """Read the optional ``escaped`` entry of ``video_config.csv``.

    Returns ``True`` (the mouse entered the escape box), ``False`` (it did
    not) or ``None`` (not recorded: a blank cell, NaN or no column at all).
    Accepts booleans, 1/0 and yes/no or true/false text in any letter case.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return bool(value)
    text = str(value).strip().lower()
    if text in _ESCAPED_MISSING:
        return None
    if text in _ESCAPED_TRUE:
        return True
    if text in _ESCAPED_FALSE:
        return False
    raise ValueError(f"escaped must be True, False or empty, not {value!r}")


def positive_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def nonnegative_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite nonnegative number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def probability(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return value


def fit_score(value, name: str) -> float:
    """A maze fit score, from 0 to 100."""
    if isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 100.0:
        raise ValueError(f"{name} must be between 0 and 100")
    return float(value)


def nonnegative_int(value, name: str) -> int:
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(number)


def validate_template_radii(ring_radius: float, hole_radius: float, *, prefix: str = "") -> None:
    """Check ring and hole radii (relative to outer radius 1.0) against the shared limits."""
    low, high = RING_RADIUS_RANGE
    if not math.isfinite(ring_radius) or not low <= ring_radius <= high:
        raise ValueError(f"{prefix}ring_radius must lie in [{low}, {high}] relative to outer radius 1.0")
    low, high = HOLE_RADIUS_RANGE
    if not math.isfinite(hole_radius) or not low <= hole_radius <= high:
        raise ValueError(f"{prefix}hole_radius must lie in [{low}, {high}] relative to outer radius 1.0")
    if ring_radius + hole_radius > MAX_RING_PLUS_HOLE:
        raise ValueError(f"{prefix}ring_radius + {prefix}hole_radius cannot exceed {MAX_RING_PLUS_HOLE}")


def validate_maze_config(config):
    """Validate geometric maze registration settings without requiring tracking or trial settings."""
    holes = hole_count(config["num_of_holes"])
    if not NUM_HOLES_RANGE[0] <= holes <= NUM_HOLES_RANGE[1]:
        raise ValueError(f"num_of_holes must be between {NUM_HOLES_RANGE[0]} and {NUM_HOLES_RANGE[1]}")
    reg = config.get("maze_registration")
    if reg is None:
        return
    if not isinstance(reg, dict):
        raise ValueError("maze_registration must be a mapping of settings")
    validate_template_radii(
        positive_float(reg.get("ring_radius", 0.88), "maze_registration.ring_radius"),
        positive_float(reg.get("hole_radius", 0.045), "maze_registration.hole_radius"),
        prefix="maze_registration.",
    )
    sens = positive_float(reg.get("sensitivity", 1.0), "maze_registration.sensitivity")
    if not (0.25 <= sens <= 3.0):
        raise ValueError("maze_registration.sensitivity must be between 0.25 and 3.0")
    for flag_key in ("use_background", "optimize_template_radii", "estimate_ring_radius", "refine_local"):
        if flag_key in reg and not isinstance(reg[flag_key], bool):
            raise ValueError(f"maze_registration.{flag_key} must be a YAML boolean (true or false)")
    bg_samples = nonnegative_int(reg.get("background_samples", 25), "maze_registration.background_samples")
    if bg_samples < 3:
        raise ValueError("maze_registration.background_samples must be at least 3")
    bg_method = reg.get("background_method", "median")
    if not isinstance(bg_method, str) or bg_method.strip().lower() not in ("median", "mean"):
        raise ValueError("maze_registration.background_method must be 'median' or 'mean'")
    if reg.get("initial_diameter_px") is not None:
        positive_float(reg["initial_diameter_px"], "maze_registration.initial_diameter_px")
    if reg.get("initial_orientation_deg") is not None:
        orient = reg["initial_orientation_deg"]
        if isinstance(orient, bool) or not math.isfinite(float(orient)):
            raise ValueError("maze_registration.initial_orientation_deg must be a finite number")
    for key in ("min_goodness_of_fit", "auto_fit_target"):
        if reg.get(key) is not None:
            fit_score(reg[key], f"maze_registration.{key}")
    if reg.get("hole_offset_tolerance") is not None:
        positive_float(reg["hole_offset_tolerance"], "maze_registration.hole_offset_tolerance")
    if reg.get("min_matching_holes_ratio") is not None:
        probability(reg["min_matching_holes_ratio"], "maze_registration.min_matching_holes_ratio")
    direction = reg.get("numbering_direction", "clockwise")
    if direction not in ("clockwise", "counterclockwise"):
        raise ValueError("maze_registration.numbering_direction must be 'clockwise' or 'counterclockwise'")


def validate_analysis_config(config):
    """Validate effective settings before expensive detection or any exports."""
    validate_maze_config(config)
    validate_frame_rate_mode(config["frame_rate_mode"])
    for key in ("video_fps", "max_trial_duration", "average_mouse_body_length",
                "body_length_per_second_threshold"):
        positive_float(config[key], key)
    if config.get("anatomical_coherence_body_lengths") is not None:
        positive_float(config["anatomical_coherence_body_lengths"], "anatomical_coherence_body_lengths")
    probability(config["dlc_confidence_cutoff"], "dlc_confidence_cutoff")
    validate_keypoint_weighting(config["keypoint_weighting"])
    buffer = float(config["maze_buffer_zone"])
    if not math.isfinite(buffer) or buffer <= -1:
        raise ValueError("maze_buffer_zone must be finite and greater than -1")
    for key in ("smoothing_window_seconds", "min_visit_seconds", "max_gap_seconds",
                "centroid_reconstruction_seconds"):
        nonnegative_float(config[key], key)
    validate_check_fraction(config["tracking_check_fraction"])
    if config["tracking_gap_warning_seconds"] is not None:
        nonnegative_float(config["tracking_gap_warning_seconds"], "tracking_gap_warning_seconds")
    if config["tracking_gap_rejection_seconds"] is not None:
        positive_float(config["tracking_gap_rejection_seconds"], "tracking_gap_rejection_seconds")
    if config["max_missing_orientation"] is not None:
        probability(config["max_missing_orientation"], "max_missing_orientation")
    if config.get("trajectory_smoothing_seconds") is not None:
        nonnegative_float(config["trajectory_smoothing_seconds"], "trajectory_smoothing_seconds")
    angle, hotspot = float(config["critical_angle"]), float(config["hotspot_radius"])
    if not math.isfinite(angle) or not 0 <= angle <= 180:
        raise ValueError("critical_angle must be between 0 and 180 degrees")
    if not math.isfinite(hotspot) or hotspot < 0:
        raise ValueError("hotspot_radius must be finite and nonnegative")
    if config.get("physical_maze_diameter") is not None:
        positive_float(config["physical_maze_diameter"], "physical_maze_diameter")


def hole_count(value) -> int:
    number = positive_float(value, "num_of_holes")
    if not number.is_integer():
        raise ValueError("num_of_holes must be an integer")
    return int(number)


def validate_frame_rate_mode(value):
    if value not in ("constant", "variable"):
        raise ValueError("frame_rate_mode must be 'constant' or 'variable'")
    return value


def validate_keypoint_weighting(value):
    if value not in KEYPOINT_WEIGHTINGS:
        raise ValueError("keypoint_weighting must be 'double_sigmoid' or 'linear'")
    return value


def validate_check_fraction(value) -> float:
    fraction = probability(value, "tracking_check_fraction")
    if not fraction:
        raise ValueError("tracking_check_fraction must be greater than 0")
    return fraction


def annotation_colors(config=None) -> dict[str, tuple[int, int, int]]:
    """The annotated-video colors as (red, green, blue), with the defaults for any left out."""
    colors = dict(load_default_config()["annotation_colors"])
    chosen = (config or {}).get("annotation_colors")
    if chosen is not None and not isinstance(chosen, dict):
        raise ValueError("annotation_colors must be a mapping of settings")
    colors.update({name: value for name, value in (chosen or {}).items() if name in colors})
    for name, value in colors.items():
        if (not isinstance(value, (list, tuple)) or len(value) != 3
                or any(type(part) is not int or not 0 <= part <= 255 for part in value)):
            raise ValueError(f"annotation_colors.{name} must be [red, green, blue], each a whole number "
                             f"from 0 to 255, not {value!r}")
    return {name: tuple(value) for name, value in colors.items()}


def trial_end_frame(start_frame, end_frame, fps=None, max_trial_duration=None, *, timing=None) -> int:
    """Cap an inclusive trial window at the last frame within its time limit."""
    defaults = load_default_config() if fps is None or max_trial_duration is None else {}
    duration = positive_float(
        defaults["max_trial_duration"] if max_trial_duration is None else max_trial_duration,
        "max_trial_duration",
    )
    if timing is not None:
        return timing.cap_end_frame(start_frame, end_frame, duration)
    fps = positive_float(defaults["video_fps"] if fps is None else fps, "video_fps")
    return min(int(end_frame), int(start_frame) + math.floor(duration * fps))
