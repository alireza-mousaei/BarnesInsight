"""Project manager for Barnes maze analysis workflow.

The module exposes a set of functions that can be imported and called from
regular Python scripts or Jupyter notebooks.  A project directory contains a
YAML file with global settings and a CSV file with per-video parameters.

Central workflow::

    import workflow

    project = "/path/to/my_project"
    workflow.init_project(project)           # create YAML/CSV configs
    workflow.select_escape_boxes(project)    # interactively mark escape boxes
    workflow.mark_start_end(project)         # interactively mark start/end
    workflow.detect_mazes_gui(project)       # OR workflow.detect_mazes(project)
    workflow.run_project(project)            # add the tracking and calculate indices
    workflow.annotate_processed_videos(project)  # render annotated review videos
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import shutil
import traceback
import warnings
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

import maze_plane
import maze_registration_core as reg_core
from output_files import atomic_output, same_file, write_csv
from project_config import (
    DEFAULT_CONFIG_PATH,
    LabelingAborted,
    VIDEO_EXTENSIONS,
    UnknownSettingWarning,
    annotation_colors,
    config_mapping,
    duplicate_video_names,
    escaped_flag,
    get_toolkit_version,
    hole_count,
    load_default_config,
    nonnegative_int,
    normalize_video_config,
    trial_end_frame,
    unknown_settings,
    validate_analysis_config,
    validate_frame_rate_mode,
    validate_maze_config,
    video_name_key,
)
from quality_checks import (
    AnalysisQualityWarning, EscapeHoleMatchWarning, MissingMouseCoordinatesWarning, MissingVideoWarning,
    TrackingFileWarning, reject_poor_tracking,
)
from reproducibility import ProjectRunReport, input_details, json_snapshot
from tracking_files import (
    TRACKING_SUFFIXES, find_tracking_file, load_tracking_data, resolve_tracking_file,
)
from video_orientation import open_upright_capture
from video_timing import load_video_timing
from workflow_results import (
    combine_all_indices_csv,
    compile_indices_csv,
    legacy_analysis_complete,
    read_indices,
)
from workflow_state import (
    existing_action,
    read_record,
    record_matches,
    recorded_outputs_intact,
    signature,
    write_record,
)

# ---------------------------------------------------------------------------
# Configuration handling
# ---------------------------------------------------------------------------
CONFIG_FILE = "project_config.yaml"
VIDEO_CONFIG_FILE = "video_config.csv"
MAZE_JSON_SUFFIX = reg_core.MAZE_JSON_SUFFIX
maze_json_path = reg_core.maze_json_path

DEFAULT_ANTERIOR = [
    "snout",
    "left_ear",
    "right_ear",
    "thorax",
]
DEFAULT_POSTERIOR = ["hip", "left_hindpaw", "right_hindpaw", "base_of_tail"]

ANNOTATED_SUFFIX = "_annotated.mp4"
OUTPUT_SUFFIXES = {
    "centroids": "_centroids.csv",
    "merged": "_merged.csv",
    "indices": "_indices.csv",
    "event_timeline": "_event_timeline.csv",
}
ANALYSIS_STATE_SUFFIX = "_analysis_state.json"
ANNOTATION_STATE_SUFFIX = "_annotation_state.json"
MAZE_QC_FOLDER = Path("run_reports") / "maze_qc"
MAZE_BACKUP_FOLDER = Path("run_reports") / "maze_backups"
# Outputs written by the toolkit itself; never listed as input videos.
_OUTPUT_VIDEO_ENDINGS = ("_annotated", "_detections")


def project_output_path(project_path: str | Path, video: str | Path, suffix: str) -> Path:
    """Where a project saves an output of *video*: ``<project>/<video name><suffix>``.

    Every per-video output (maze file, analysis tables, review video, figure)
    is saved in the project folder, wherever the video itself is stored, so
    video names must be unique within a project.
    """
    return Path(project_path) / f"{Path(video).stem}{suffix}"


def project_maze_json(project_path: str | Path, video: str | Path, *, adopt: bool = True) -> Path:
    """The project's maze file for *video*: ``<project>/<video name>_maze.json``.

    Older versions saved it beside the video. With ``adopt=True``, such a file
    is copied into the project folder the first time it is needed (the
    original is left in place), so reviewed fits carry over.
    """
    destination = project_output_path(project_path, video, MAZE_JSON_SUFFIX)
    legacy = maze_json_path(video)
    if adopt and not destination.exists() and legacy.is_file() and not same_file(legacy, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(destination) as temporary:
            shutil.copy2(legacy, temporary)
    return destination


def maze_qc_image_path(project_path: str | Path, video: str | Path) -> Path:
    """``<project>/run_reports/maze_qc/<video name>_maze_qc.png``."""
    return Path(project_path) / MAZE_QC_FOLDER / f"{Path(video).stem}_maze_qc.png"


def _project_videos(project_path: Path, video_cfg: pd.DataFrame) -> list[Path]:
    """Absolute paths of the videos listed in *video_cfg*."""
    videos = []
    for raw in video_cfg["video"]:
        video = Path(str(raw))
        videos.append(video if video.is_absolute() else (project_path / video).resolve())
    return videos


def merge_dict(base: dict, updates: dict) -> None:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge_dict(base[k], v)
        else:
            base[k] = v


def save_project_config(project_path: Path, config: dict) -> None:
    """Save configuration to YAML keeping key order."""
    settings = config_mapping(config).copy()
    settings.pop("toolkit_version", None)
    with atomic_output(project_path / CONFIG_FILE) as temporary:
        temporary.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def _copy_default_project_config(project_path: Path) -> None:
    """Copy the commented template and fill only its project_path text value."""
    destination = project_path / CONFIG_FILE
    with atomic_output(destination) as temporary:
        shutil.copyfile(DEFAULT_CONFIG_PATH, temporary)
        lines = temporary.read_text(encoding="utf-8").splitlines(keepends=True)
        for index, line in enumerate(lines):
            if line.startswith("project_path:"):
                lines[index] = "project_path: " + json.dumps(str(project_path.resolve())) + "\n"
                break
        temporary.write_text("".join(lines), encoding="utf-8")


def load_project_config(project_path: Path) -> dict:
    """Return the project's settings as a dictionary.

    Settings in ``project_config.yaml`` are merged over the toolkit defaults,
    so any setting missing from the file takes its default value. Names that
    are not settings, such as misspelled ones, give a warning. If the
    project has no ``project_config.yaml`` yet, a commented copy of
    ``default_project_config.yaml`` is written there first.
    """
    cfg_path = project_path / CONFIG_FILE
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        data = config_mapping(data)
        config = copy.deepcopy(load_default_config())
        unknown = unknown_settings(data, config)
        if unknown:
            warnings.warn(
                f"{cfg_path}: ignored {'; '.join(unknown)}. Settings missing from the file use "
                "their default values.",
                UnknownSettingWarning, stacklevel=2,
            )
        merge_dict(config, data)
    else:
        config = copy.deepcopy(load_default_config())
        config["project_path"] = str(project_path.resolve())
        _copy_default_project_config(project_path)
    config.pop("toolkit_version", None)
    validate_frame_rate_mode(config["frame_rate_mode"])
    return config


def find_videos(folders: Iterable[str | Path], *, recursive: bool = False) -> list[Path]:
    """Videos in *folders* (and their subfolders when *recursive*), sorted by path.

    Review videos the toolkit wrote (``*_annotated``, ``*_detections``) are
    left out.
    """
    found: dict[str, Path] = {}
    for folder in folders:
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise NotADirectoryError(f"Video folder not found: {folder}")
        for candidate in (folder.rglob("*") if recursive else folder.iterdir()):
            if (
                candidate.is_file()
                and candidate.suffix.lower() in VIDEO_EXTENSIONS
                and not candidate.stem.endswith(_OUTPUT_VIDEO_ENDINGS)
            ):
                found.setdefault(str(candidate.resolve()), candidate.resolve())
    return [found[key] for key in sorted(found)]


def create_video_config(
    project_path: Path,
    *,
    video_folders: Optional[Iterable[str | Path]] = None,
    recursive: bool = False,
    on_existing=None,
    _write=True,
) -> pd.DataFrame:
    """Create ``video_config.csv`` listing the videos with default values.

    Videos are collected from *video_folders* (default: the project folder),
    including subfolders when *recursive* is true. Every video needs its own
    file name, because all outputs are saved in the project folder under it.
    With ``on_existing="resume"``, rows already in the file are kept and only
    new videos are added.
    """
    project_path = Path(project_path)
    destination = project_path / VIDEO_CONFIG_FILE
    action = existing_action(destination.exists(), on_existing, label=str(destination))
    if action == "skip":
        return pd.read_csv(destination)
    if video_folders is None:
        folders = [project_path]
    elif isinstance(video_folders, (str, Path)):
        folders = [video_folders]
    else:
        folders = list(video_folders)
    files = [str(video) for video in find_videos(folders, recursive=recursive)]
    df = pd.DataFrame(
        {
            "video": files,
            "start_frame": [0] * len(files),
            "end_frame": [0] * len(files),
            "escape_box_coordinates": ["(0, 0)"] * len(files),
            "dlc_file": [""] * len(files),
        }
    )
    if action == "resume":
        saved = normalize_video_config(pd.read_csv(destination), project_path)
        known = set(saved.video)
        df = pd.concat([saved, df.loc[~df.video.isin(known)]], ignore_index=True)
    duplicates = duplicate_video_names(df.video)
    if duplicates:
        raise ValueError(
            "Every video in a project needs its own file name (ignoring the extension and letter "
            "case), because all outputs are saved in the project folder under the video's name. "
            "Rename or remove: " + "; ".join(", ".join(group) for group in duplicates)
        )
    if _write:
        write_csv(df, destination, index=False)
    return df


def load_video_config(project_path: Path, *, write_back=True) -> pd.DataFrame:
    """Load per-video configuration creating a default CSV if missing."""
    cfg_path = project_path / VIDEO_CONFIG_FILE
    if cfg_path.exists():
        df = pd.read_csv(cfg_path)
    else:
        df = create_video_config(project_path, _write=write_back)

    df = normalize_video_config(df, project_path)
    if write_back:
        write_csv(df, cfg_path, index=False)
    return df


def init_project(
    path: str,
    *,
    video_folders: Optional[Iterable[str | Path]] = None,
    recursive: bool = False,
    on_existing=None,
) -> None:
    """Set up a BarnesInsight project folder.

    Writes ``project_config.yaml`` (a commented copy of
    ``default_project_config.yaml``) and ``video_config.csv`` (one row per
    video, with empty trial bounds, escape hole and tracking file). The folder
    is created if needed. All outputs of the project are saved in this folder,
    wherever the videos are stored.

    Parameters
    ----------
    path:
        Project folder.
    video_folders:
        Folders to collect videos from (default: the project folder). Videos
        can be spread over several folders, but each needs its own file name
        (ignoring the extension and letter case); a clash is an error.
    recursive:
        Also collect videos from subfolders of *video_folders*.
    on_existing:
        What to do when project files already exist: ``"skip"`` keeps them,
        ``"overwrite"`` replaces both files, and ``"resume"`` keeps the
        settings and existing rows and adds new videos. ``None`` asks.
    """
    project_path = Path(path)
    project_path.mkdir(parents=True, exist_ok=True)
    config_path = project_path / CONFIG_FILE
    video_config_path = project_path / VIDEO_CONFIG_FILE
    action = existing_action(
        config_path.exists() or video_config_path.exists(),
        on_existing,
        label=f"Project files in {project_path}",
    )
    if action == "skip":
        print("Keeping existing project files.")
        return
    if action == "overwrite" or not config_path.exists():
        _copy_default_project_config(project_path)
    table = create_video_config(
        project_path, video_folders=video_folders, recursive=recursive, on_existing=action,
    )
    print(f"Created new project in {project_path} with {len(table)} video(s)")


# ---------------------------------------------------------------------------
# Maze Geometry Registration (Headless & GUI Batch, JSON Format)
# ---------------------------------------------------------------------------

def _read_video_metadata(video_path: Path) -> tuple[Optional[tuple[int, int]], Optional[float], int]:
    """Read upright (width, height), fps, and reported frame count without decoding the whole video."""
    cap = open_upright_capture(video_path)
    try:
        if not cap.isOpened():
            return None, None, 0
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count_raw = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        size = (width, height) if width > 0 and height > 0 else None
        fps = fps_raw if math.isfinite(fps_raw) and fps_raw > 0 else None
        return size, fps, max(0, count_raw)
    finally:
        cap.release()


class ReviewedMazeExistsError(FileExistsError):
    """A maze JSON that a person saved, adjusted or approved would be replaced."""


def _saved_registration_source(path: str | Path) -> Optional[dict]:
    """Return the registration_source of a saved maze JSON, or None if unreadable."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    source = data.get("registration_source") if isinstance(data, dict) else None
    return source if isinstance(source, dict) else {}


def is_reviewed_maze_json(path: str | Path) -> bool:
    """True when a saved maze JSON was saved, adjusted or approved in the registration GUI."""
    path = Path(path)
    return path.is_file() and reg_core.is_user_reviewed(_saved_registration_source(path))


def backup_maze_json(
    path: str | Path,
    *,
    backup_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """Copy an existing maze JSON to ``run_reports/maze_backups/<name>.<UTC time>.bak.json``."""
    path = Path(path)
    if not path.is_file():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination_dir = Path(backup_dir) if backup_dir is not None else path.parent / MAZE_BACKUP_FOLDER
    destination_dir.mkdir(parents=True, exist_ok=True)
    backup = destination_dir / f"{path.stem}.{stamp}.bak.json"
    with atomic_output(backup) as temporary:
        shutil.copy2(path, temporary)
    return backup


def _reviewed_maze_message(path: Path) -> str:
    return (
        f"{path.name} was saved, adjusted or approved in the maze registration GUI; "
        "keeping it. Pass replace_reviewed_maze=True to re-detect it (a backup is kept)."
    )


def detect_maze_for_video(
    video_path: str | Path,
    config: Optional[dict] = None,
    *,
    output_path: Optional[str | Path] = None,
    save: bool = True,
    refine_local: Optional[bool] = None,
    use_background: Optional[bool] = None,
    background_method: Optional[str] = None,
    background_samples: Optional[int] = None,
    replace_reviewed_maze: bool = False,
    progress=None,
    cancelled=None,
    _fit_image: Optional[list] = None,
) -> reg_core.MazeRegistrationResult:
    """Run headless geometric maze registration on a single video and save ``<video>_maze.json``.

    The file is saved at *output_path*, or beside the video when that is not
    given; :func:`detect_mazes` saves into the project folder instead. No QC
    image is made here (``detect_mazes`` makes one).

    By default (``use_background=True`` in ``default_project_config.yaml``), a
    representative background image is estimated across ``background_samples``
    uniformly distributed frames (``background_method='median'`` or ``'mean'``) so
    moving animals do not occlude the maze. Pass ``use_background=False`` to fit
    the first frame directly, or override ``background_method`` /
    ``background_samples`` per call.

    New projects fit local ellipses after the global fit and check for shape
    and radius outliers in the maze plane. To skip this step, pass
    ``refine_local=False`` or set ``maze_registration.refine_local`` to false
    in ``project_config.yaml``.

    An existing JSON at the destination is copied to
    ``run_reports/maze_backups/<name>.<UTC time>.bak.json`` before it is replaced.
    A JSON that was saved, adjusted or approved in the registration GUI is never
    replaced unless ``replace_reviewed_maze=True``; :class:`ReviewedMazeExistsError`
    is raised instead, before any decoding.
    """
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Video file not found: {video}")
    dest = Path(output_path) if output_path is not None else maze_json_path(video)
    if save and not replace_reviewed_maze and is_reviewed_maze_json(dest):
        raise ReviewedMazeExistsError(_reviewed_maze_message(dest))
    if refine_local is not None and not isinstance(refine_local, bool):
        raise ValueError("refine_local must be a boolean (True or False)")
    if use_background is not None and not isinstance(use_background, bool):
        raise ValueError("use_background must be a boolean (True or False)")
    if background_method is not None:
        if not isinstance(background_method, str) or background_method.strip().lower() not in ("median", "mean"):
            raise ValueError("background_method must be 'median' or 'mean'")
    if background_samples is not None:
        if isinstance(background_samples, bool) or not isinstance(background_samples, int) or background_samples < 3:
            raise ValueError("background_samples must be an integer >= 3")

    effective = load_default_config()
    if config is not None:
        merge_dict(effective, config_mapping(config))
    effective.pop("toolkit_version", None)
    validate_maze_config(effective)

    tmpl_cfg, opts, use_bg, bg_samples = reg_core.registration_settings_from_project_config(effective)
    bg_method = str((effective.get("maze_registration") or {}).get("background_method", "median")).strip().lower()
    if refine_local is not None:
        opts.refine_local = refine_local
    if use_background is not None:
        use_bg = use_background
    if background_method is not None:
        bg_method = background_method.strip().lower()
    if background_samples is not None:
        bg_samples = background_samples

    size, fps, frame_count = _read_video_metadata(video)
    if size is None:
        raise ValueError(f"Cannot open video: {video}")

    sampled_frames: list[int] = []
    if use_bg and (frame_count == 0 or frame_count >= 3):
        sample_target = min(bg_samples, frame_count) if frame_count >= 3 else bg_samples
        img, sampled_frames = reg_core.estimate_background_image(
            video,
            num_samples=sample_target,
            method=bg_method,
            progress=progress,
            cancelled=cancelled,
        )
        src_meta = {
            "video_path": str(video.resolve()),
            "frame_count": int(frame_count) if frame_count > 0 else None,
            "fps": float(fps) if fps is not None else None,
            "source_mode": "background",
            "background_method": bg_method,
            "frame_index": None,
            "sampled_frames": list(sampled_frames),
            "timestamp_sec": None,
            "method": "headless_auto_registration",
        }
    else:
        cap = open_upright_capture(video)
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video}")
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok or img is None:
            raise ValueError(f"Could not decode first frame from: {video}")
        src_meta = {
            "video_path": str(video.resolve()),
            "frame_count": int(frame_count) if frame_count > 0 else None,
            "fps": float(fps) if fps is not None else None,
            "source_mode": "frame",
            "frame_index": 0,
            "sampled_frames": [],
            "timestamp_sec": 0.0,
            "method": "headless_auto_registration",
        }

    result = reg_core.auto_register_maze(
        img,
        config=tmpl_cfg,
        options=opts,
        registration_source=src_meta,
        progress=progress,
        cancelled=cancelled,
    )
    if _fit_image is not None:
        _fit_image.append(img)

    if save:
        if same_file(dest, video):
            raise ValueError("Maze JSON output must not overwrite the source video")
        backup = backup_maze_json(dest)
        if backup is not None:
            result.registration_source["replaced_json_backup"] = str(backup)
        reg_core.save_registration_json(
            dest,
            result,
            video_path=video.resolve(),
            fps=fps,
            frame_count=frame_count if frame_count > 0 else None,
        )
    return result


def _escape_click(value) -> Optional[tuple[float, float]]:
    if not _valid_escape_coordinates(value):
        return None
    x, y = literal_eval(value) if isinstance(value, str) else value
    return float(x), float(y)


def _escape_click_for(project_path: Path, video: Path) -> Optional[tuple[float, float]]:
    """The escape-hole click saved for *video* in ``video_config.csv``, if any."""
    try:
        table = load_video_config(project_path, write_back=False)
    except Exception:
        return None
    key = video_name_key(video)
    for _, row in table.iterrows():
        if video_name_key(row["video"]) == key:
            return _escape_click(row["escape_box_coordinates"])
    return None


def _match_escape_hole(result: reg_core.MazeRegistrationResult, click) -> int:
    """The hole an escape-hole click is assigned to, as in the analysis (in the maze plane)."""
    import barnes_maze as bm

    plane = maze_plane.maze_plane_from_registration(result)
    template = maze_plane.plane_geometry_template(result, plane)
    holes = maze_plane.expand_template(template, np.array([0], dtype=np.int64))
    point = plane.to_plane(np.asarray(click, dtype=float))[0]
    if not np.isfinite(point).all():
        raise ValueError("the click lies beyond the maze plane's horizon")
    # QC can run in parallel. Changing process-wide warning filters here
    # could hide a warning from another video.
    return int(bm.match_escape_box_to_cluster(
        holes, point, num_of_holes=result.template.num_holes, warn_if_far=False,
    ))


def save_maze_qc(
    project_path: str | Path,
    video: str | Path,
    result: Optional[reg_core.MazeRegistrationResult] = None,
    *,
    image: Optional[np.ndarray] = None,
    _escape_coordinates=None,
) -> Optional[Path]:
    """Save the QC image of a video's maze fit in ``run_reports/maze_qc/``.

    ``detect_mazes`` and the review window (``detect_mazes_gui``) call this
    after every fit they save, so the folder always shows each video's current
    fit: the maze drawn on the image it was fitted on, with the fit's status,
    score and review. When the escape hole has been selected, the click and
    the hole it is assigned to are drawn too. *result* defaults to the saved
    ``<video>_maze.json``; *image* is the image the fit was made on, rebuilt
    from the video when not given. A failure only gives a warning; returns the
    image path, or ``None``.
    """
    project_path = Path(project_path)
    video = Path(video)
    destination = maze_qc_image_path(project_path, video)
    try:
        import maze_qc

        if result is None:
            maze_file = project_maze_json(project_path, video)
            reg_core.require_upright_registration(maze_file, video)
            result = reg_core.load_registration_json(maze_file)
        click = (_escape_click_for(project_path, video) if _escape_coordinates is None
                 else _escape_click(_escape_coordinates))
        escape_hole = None
        if click is not None:
            try:
                escape_hole = _match_escape_hole(result, click)
            except Exception:
                escape_hole = None
        return maze_qc.save_maze_qc_image(
            destination, video, result, image=image, escape_hole=escape_hole, escape_click=click,
        )
    except Exception as exc:
        warnings.warn(f"Could not save the maze QC image for {video.name}: {exc}", RuntimeWarning)
        return None


def _detection_row(video_file, json_dest, expected_holes, result=None, **fields) -> dict:
    """One detect_mazes() summary row; *result* fills the quality columns."""
    row = {
        "video": str(video_file),
        "json_path": str(json_dest),
        "status": "",
        "accepted": False,
        "supported_holes": 0,
        "num_holes": expected_holes,
        "local_ellipses": 0,
        "heuristic_score": np.nan,
        "reused": False,
        "reviewed": False,
        "approved": False,
        "backup_path": "",
        "warnings": "",
        "error": "",
    }
    if result is not None:
        q = result.quality
        row.update(
            status=q.status if q else "unknown",
            accepted=bool(q.accepted) if q else False,
            supported_holes=int(q.supported_hole_count) if q else 0,
            local_ellipses=sum(
                1 for c in result.local_corrections.values()
                if c.source != "none" and c.semi_major is not None
            ),
            heuristic_score=float(q.heuristic_score) if q else np.nan,
            reviewed=reg_core.is_user_reviewed(result),
            approved=reg_core.is_user_approved(result),
            backup_path=str(result.registration_source.get("replaced_json_backup") or ""),
            warnings=" ".join(q.notes) if q else "",
        )
    row.update(fields)
    return row


def _load_saved_detection(json_dest: Path, video_file: Path, expected_holes: int):
    reg_core.require_upright_registration(json_dest, video_file)
    loaded = reg_core.load_registration_json(json_dest)
    size, _fps, _fc = _read_video_metadata(video_file)
    if loaded.template.num_holes != expected_holes:
        raise ValueError(
            f"Saved hole count ({loaded.template.num_holes}) != configured ({expected_holes})"
        )
    if size is not None and tuple(loaded.image_size) != size:
        raise ValueError(f"Saved dimensions {loaded.image_size} != video {size}")
    return loaded


def detect_mazes(
    path: str | Path,
    *,
    refine_local: Optional[bool] = None,
    use_background: Optional[bool] = None,
    background_method: Optional[str] = None,
    background_samples: Optional[int] = None,
    replace_reviewed_maze: bool = False,
    on_existing=None,
    max_workers: int = 2,
) -> pd.DataFrame:
    """Headless batch maze geometry detection for all configured videos in a project.

    Saves per-video ``<video_stem>_maze.json`` files in the project folder and
    returns a QC summary DataFrame. Right after each fit, a QC image of it is
    saved as ``run_reports/maze_qc/<video_stem>_maze_qc.png`` (see
    :func:`save_maze_qc`); a kept fit without one gets one too. A maze file
    that an older version saved beside the video is copied into the project
    folder and used. By default, each video is registered on a multi-frame
    background image (``use_background=True``, ``background_method='median'`` or
    ``'mean'``, ``background_samples=25``) to suppress moving animals. New projects
    fit a local ellipse to each hole and check for shape and radius outliers.
    Pass ``refine_local=False`` to skip this step. Videos flagged as poor/unaccepted can
    be inspected, refined and approved in ``workflow.detect_mazes_gui(project_path)``.

    Up to ``max_workers`` videos are processed concurrently (default 2).
    Use 1 for serial processing. Each worker holds its own sampled frames.
    The summary follows the order in ``video_config.csv`` regardless of when
    individual fits complete.

    Replacing a JSON keeps a timestamped copy under
    ``run_reports/maze_backups/<name>.<UTC time>.bak.json``. JSON files
    saved, adjusted or approved in the registration GUI are kept even when
    ``on_existing='overwrite'``, unless ``replace_reviewed_maze=True``.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if refine_local is not None and not isinstance(refine_local, bool):
        raise ValueError("refine_local must be a boolean (True or False)")
    if use_background is not None and not isinstance(use_background, bool):
        raise ValueError("use_background must be a boolean (True or False)")
    if background_method is not None:
        if not isinstance(background_method, str) or background_method.strip().lower() not in ("median", "mean"):
            raise ValueError("background_method must be 'median' or 'mean'")
    if background_samples is not None:
        if isinstance(background_samples, bool) or not isinstance(background_samples, int) or background_samples < 3:
            raise ValueError("background_samples must be an integer >= 3")
    project_path = Path(path)
    config = load_project_config(project_path)
    validate_maze_config(config)
    video_cfg = load_video_config(project_path, write_back=False)
    expected_holes = hole_count(config["num_of_holes"])

    videos = _project_videos(project_path, video_cfg)

    existing = any(
        project_maze_json(project_path, v, adopt=False).exists() or maze_json_path(v).is_file()
        for v in videos
    )
    action = existing_action(existing, on_existing, label="Maze detection JSON files")

    # The normalized video table guarantees unique output names. Capture
    # coordinates once so QC workers never reread the entire CSV per video.
    coordinates = video_cfg["escape_box_coordinates"].tolist()
    cancelled = Event()

    def detect_one(index: int) -> dict:
        video = videos[index]
        try:
            dest = project_maze_json(project_path, video, adopt=video.exists())
            if not video.exists():
                return _detection_row(
                    video, dest, expected_holes, status="missing", error="Video file not found",
                )

            reviewed = not replace_reviewed_maze and is_reviewed_maze_json(dest)
            if dest.is_file() and (action in ("skip", "resume") or reviewed):
                try:
                    loaded = _load_saved_detection(dest, video, expected_holes)
                except Exception as exc:
                    if action == "skip" or reviewed:
                        error = str(exc)
                        if reviewed:
                            error += (
                                "; this reviewed JSON was kept. Fix it in detect_mazes_gui() or pass "
                                "replace_reviewed_maze=True to re-detect it."
                            )
                        return _detection_row(
                            video, dest, expected_holes, status="invalid", reviewed=reviewed, error=error,
                        )
                else:
                    if not maze_qc_image_path(project_path, video).is_file():
                        save_maze_qc(project_path, video, loaded, _escape_coordinates=coordinates[index])
                    return _detection_row(video, dest, expected_holes, loaded, reused=True)

            if action == "skip":
                return _detection_row(video, dest, expected_holes, status="skipped")

            fit_image: list[np.ndarray] = []
            result = detect_maze_for_video(
                video, config, output_path=dest, save=True,
                refine_local=refine_local,
                use_background=use_background,
                background_method=background_method,
                background_samples=background_samples,
                replace_reviewed_maze=replace_reviewed_maze,
                cancelled=cancelled.is_set,
                _fit_image=fit_image,
            )
            # Draw QC here so a completed future retains only the summary row.
            save_maze_qc(
                project_path, video, result, image=fit_image[0] if fit_image else None,
                _escape_coordinates=coordinates[index],
            )
            return _detection_row(video, dest, expected_holes, result)
        except Exception as exc:
            return _detection_row(
                video, project_output_path(project_path, video, MAZE_JSON_SUFFIX),
                expected_holes, status="error", error=f"{type(exc).__name__}: {exc}",
            )

    count = len(videos)
    with tqdm(total=count, desc="Detecting maze geometry", unit="video", dynamic_ncols=True) as progress:
        if max_workers == 1 or count < 2:
            rows = []
            for index in range(count):
                rows.append(detect_one(index))
                progress.update()
        else:
            rows = [None] * count
            pool = ThreadPoolExecutor(max_workers=min(max_workers, count))
            try:
                pending = {pool.submit(detect_one, i): i for i in range(count)}
                for future in as_completed(pending):
                    rows[pending[future]] = future.result()
                    progress.update()
            finally:
                # On a notebook interrupt, stop in-flight sampling/fitting
                # and discard queued jobs instead of processing the rest.
                cancelled.set()
                pool.shutdown(wait=True, cancel_futures=True)
    return pd.DataFrame(rows)


def detect_mazes_gui(
    path: str | Path | Iterable[str | Path],
    *,
    config: Optional[dict] = None,
) -> list[str]:
    """Open the interactive batch maze registration GUI on a project directory or videos.

    Allows stepping through all videos with ``< 1 of X >``, inspecting or refining
    automatically detected geometry, and clicking **Save to Detections** to write
    ``<video>_maze.json``. Opened on a project folder, maze files are read from
    and saved to the project folder, and each save also updates the fit's QC
    image in ``run_reports/maze_qc/``. Returns canonical JSON paths saved
    during the session.
    """
    from maze_registration import launch_batch_registration

    return launch_batch_registration(path, config=config)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def _normalize_frame_range(
    video_path: Path,
    start_frame: Optional[int],
    end_frame: Optional[int],
    *,
    fps=None,
    max_trial_duration=None,
    timing=None,
) -> tuple[int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Unable to open video file: {video_path}")
        total_frames = (
            timing.frame_count
            if timing is not None and timing.frame_count is not None
            else int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        )
    finally:
        capture.release()

    if total_frames <= 0:
        raise ValueError(f"Unable to determine frame count for {video_path}")

    start = nonnegative_int(start_frame, "start_frame") if start_frame is not None else 0
    end = nonnegative_int(end_frame, "end_frame") if end_frame not in (None, 0) else total_frames - 1
    end = min(end, total_frames - 1)

    if start >= total_frames:
        raise ValueError(
            f"start_frame {start} is beyond the total frame count ({total_frames})"
        )
    if end < start:
        raise ValueError(
            f"end_frame {end} must be greater than or equal to start_frame {start}"
        )

    end = trial_end_frame(start, end, fps, max_trial_duration, timing=timing)
    return start, end, total_frames


def _resolve_dlc_path(
    video: Path, dlc_suffix: str, explicit_path: Optional[str], *, folder: Optional[Path] = None
) -> Path:
    """The video's tracking file: *explicit_path* (a relative path is taken from
    *folder*), else ``<video name><DLC_suffix>`` in *folder*, with any ending
    listed in ``tracking_files.TRACKING_SUFFIXES``.

    *folder* is where the outputs go: the project folder for project runs, and
    the video's folder (the default) for a video analyzed on its own.
    """
    video = Path(video)
    folder = Path(folder) if folder is not None else video.parent
    if explicit_path:
        dlc_path = Path(explicit_path)
        if not dlc_path.is_absolute():
            dlc_path = (folder / dlc_path).resolve()
        return resolve_tracking_file(dlc_path)
    return find_tracking_file(folder, video.stem + dlc_suffix)


def _output_paths(base_path: Path, suffixes: Dict[str, str]) -> Dict[str, Path]:
    if any(
        not isinstance(suffix, str)
        or not suffix.endswith(".csv")
        or "/" in suffix
        or "\\" in suffix
        for suffix in suffixes.values()
    ):
        raise ValueError("Analysis output suffixes must be CSV filename suffixes")
    paths = {
        key: base_path.with_name(base_path.name + suffix)
        for key, suffix in suffixes.items()
    }
    values = list(paths.values())
    if any(same_file(first, second) for index, first in enumerate(values) for second in values[index + 1:]):
        raise ValueError("Analysis output paths must be distinct")
    return paths


def _analysis_state(
    video,
    config,
    start,
    end,
    coords,
    *,
    dlc_file=None,
    maze_file=None,
    save_intermediate=None,
    anterior_bodyparts=None,
    posterior_bodyparts=None,
    output_suffixes=None,
    escaped=None,
    output_dir=None,
):
    """Build a cheap request signature before decoding or timestamp scanning."""
    video = Path(video).resolve()
    pose = _resolve_dlc_path(video, config["DLC_suffix"], dlc_file, folder=output_dir)
    sources = [video, pose]
    if maze_file is not None:
        sources.append(Path(maze_file))
    # A changed scoring/registration implementation should not reuse stale results.
    sources += [
        Path(__file__).with_name(name)
        for name in (
            "barnes_maze.py",
            "dlc_processing.py",
            "maze_geometry.py",
            "maze_plane.py",
            "maze_registration_core.py",
            "quality_checks.py",
            "tracking_files.py",
            "video_orientation.py",
            "video_timing.py",
        )
    ]
    save_intermediate = (
        config["save_all_generated_dataframes"]
        if save_intermediate is None
        else save_intermediate
    )
    settings = dict(
        # Changing one of these does not change the scores.
        config={key: value for key, value in config.items()
                if key not in ("annotation_colors", "mouse_escaped_autocheck_fraction")},
        start=start,
        end=end,
        coords=list(coords),
        save_intermediate=save_intermediate,
        anterior=list(anterior_bodyparts or config["anterior_bodyparts"] or DEFAULT_ANTERIOR),
        posterior=list(posterior_bodyparts or config["posterior_bodyparts"] or DEFAULT_POSTERIOR),
        suffixes=OUTPUT_SUFFIXES | (output_suffixes or {}),
        escaped=escaped,
    )
    return signature(settings, sources)


def _required_analysis_outputs(outputs, save_intermediate=False):
    keys = ["merged", "event_timeline", "indices"]
    if save_intermediate:
        keys.append("centroids")
    return [outputs[key] for key in keys]


def _analysis_is_complete(outputs, state_path, request_signature, *, save_intermediate=False):
    required = _required_analysis_outputs(outputs, save_intermediate)
    if state_path.exists():
        return record_matches(state_path, request_signature, required)
    return all(p.is_file() and p.stat().st_size for p in required) and legacy_analysis_complete(outputs)


def _with_escaped(indices: dict, escaped: Optional[bool]) -> dict:
    """Insert ``Escaped`` after ``Time_to_enter_escape_box`` (NaN when not recorded)."""
    value = np.nan if escaped is None else bool(escaped)
    result = {}
    for key, item in indices.items():
        result[key] = item
        if key == "Time_to_enter_escape_box":
            result["Escaped"] = value
    result.setdefault("Escaped", value)
    return result


class MissingMazeFileError(FileNotFoundError):
    """Raised when a video has no saved maze file to analyze with."""


def _missing_maze_message(video: Path, maze_json: Path) -> str:
    return (
        f"No maze file for {Path(video).name}: {maze_json} does not exist. Fit the maze "
        "first with workflow.detect_mazes(PROJECT_DIR) or workflow.detect_mazes_gui(PROJECT_DIR)."
    )


def recognize_maze_and_process(
    filename: str,
    config: dict,
    start_frame: Optional[int],
    end_frame: Optional[int],
    escape_box_coordinates,
    *,
    dlc_file: Optional[str] = None,
    save_intermediate: Optional[bool] = None,
    anterior_bodyparts: Optional[Iterable[str]] = None,
    posterior_bodyparts: Optional[Iterable[str]] = None,
    output_suffixes: Optional[Dict[str, str]] = None,
    maze_file: Optional[str] = None,
    escaped: Optional[bool] = None,
    output_dir: Optional[str | Path] = None,
    on_existing=None,
    _run_context=None,
) -> Optional[tuple]:
    """Run the full analysis pipeline on a single video with its saved maze file.

    The maze must already be fitted: the video's ``<video>_maze.json`` (or
    ``maze_file``) is loaded and never re-detected here. Create it with
    :func:`detect_mazes`, :func:`detect_mazes_gui` or
    :func:`detect_maze_for_video`; :class:`MissingMazeFileError` is raised if
    it does not exist. Fits below the automatic acceptance threshold are
    refused unless a person approved them in the GUI.

    Pose filtering, centroids, hole interactions, body angles, distances and
    speed are computed in the maze plane (see ``maze_plane``): the registered
    maze floor at one uniform scale. Exported positions are mapped back to image
    pixels so overlays line up with the video.

    ``escaped`` records whether the mouse entered the escape box at the marked
    end (the ``escaped`` column of ``video_config.csv``). It is exported as
    ``Escaped`` (``NaN`` when ``None``), and as ``False`` when
    ``max_trial_duration`` cuts the trial before the marked end. It does not
    change any other measure.

    Outputs are saved in *output_dir* as ``<video name>_merged.csv`` and so
    on; ``run_project`` passes the project folder. Without *output_dir* they
    are saved beside the video. The maze file defaults to
    ``<output_dir>/<video name>_maze.json``, and the tracking file is
    ``<output_dir>/<video name><DLC_suffix>.csv`` (or another ending in
    ``tracking_files.TRACKING_SUFFIXES``) unless *dlc_file* is given; a
    relative *dlc_file* is taken from *output_dir*.

    Returns
    -------
    tuple
        A tuple of ``(maze_df, centroids_df, merged_df_final, merged_df, indices)``
        with image-pixel positions. Skip returns ``None``. A completed resume
        loads the scored merged CSV and indices; the unsaved intermediate
        dataframe entries are ``None``.
    """
    import barnes_maze as bm

    input_video = Path(filename)
    if not input_video.exists():
        raise FileNotFoundError(f"Video file not found: {input_video}")

    effective_config = load_default_config()
    merge_dict(effective_config, config_mapping(config))
    effective_config.pop("toolkit_version", None)
    config = effective_config
    validate_analysis_config(config)

    save_intermediate = (
        config["save_all_generated_dataframes"] if save_intermediate is None else save_intermediate
    )
    suffixes = OUTPUT_SUFFIXES | (output_suffixes or {})

    out_dir = Path(output_dir) if output_dir is not None else input_video.parent
    base_path = out_dir / input_video.stem
    outputs = _output_paths(base_path, suffixes)
    dlc_path = _resolve_dlc_path(input_video, config["DLC_suffix"], dlc_file, folder=out_dir)
    if any(
        same_file(output, source)
        for output in outputs.values()
        for source in (input_video, dlc_path)
    ):
        raise ValueError("Analysis outputs must not overwrite the source video or tracking file")

    state_path = base_path.with_name(base_path.name + ANALYSIS_STATE_SUFFIX)
    action = existing_action(
        state_path.exists() or any(p.exists() for p in outputs.values()),
        on_existing,
        label=f"Analysis outputs for {input_video.name}",
    )
    if action == "skip":
        return None

    coordinates = np.asarray(escape_box_coordinates, dtype=float)
    if coordinates.shape != (2,) or not np.isfinite(coordinates).all() or np.all(coordinates == 0):
        raise ValueError("Select a finite escape-hole x/y position; (0, 0) is an unselected placeholder")
    escaped = escaped_flag(escaped)

    resolved_maze_json = (
        Path(maze_file) if maze_file is not None
        else project_maze_json(out_dir, input_video) if output_dir is not None
        else maze_json_path(input_video)
    )
    if resolved_maze_json.suffix.lower() != ".json":
        raise ValueError(
            "Legacy CSV maze files are no longer supported; provide a <video>_maze.json registration file."
        )
    if not resolved_maze_json.is_file():
        raise MissingMazeFileError(_missing_maze_message(input_video, resolved_maze_json))

    anterior_bodyparts = list(anterior_bodyparts) if anterior_bodyparts is not None else None
    posterior_bodyparts = list(posterior_bodyparts) if posterior_bodyparts is not None else None

    request_signature = _analysis_state(
        input_video,
        config,
        start_frame,
        end_frame,
        escape_box_coordinates if escape_box_coordinates is not None else [],
        dlc_file=dlc_file,
        maze_file=resolved_maze_json,
        save_intermediate=save_intermediate,
        anterior_bodyparts=list(anterior_bodyparts) if anterior_bodyparts is not None else None,
        posterior_bodyparts=list(posterior_bodyparts) if posterior_bodyparts is not None else None,
        output_suffixes=output_suffixes,
        escaped=escaped,
        output_dir=out_dir if output_dir is not None else None,
    )
    required = _required_analysis_outputs(outputs, save_intermediate)
    if action == "resume" and _analysis_is_complete(
        outputs, state_path, request_signature, save_intermediate=save_intermediate
    ):
        if not state_path.exists():
            write_record(
                state_path,
                request_signature,
                required,
                complete=True,
                maze_file=str(resolved_maze_json.resolve()),
            )
        return None, None, pd.read_csv(outputs["merged"]), None, read_indices(outputs["indices"])

    requested_bounds = {"start_frame": start_frame, "end_frame": end_frame}
    timing = load_video_timing(input_video, config)
    start_frame, end_frame, video_frames = _normalize_frame_range(
        input_video,
        start_frame,
        end_frame,
        fps=config["video_fps"],
        max_trial_duration=config["max_trial_duration"],
        timing=timing,
    )

    if not dlc_path.exists():
        if dlc_file:
            raise FileNotFoundError(f"Tracking file not found: {dlc_path} (given as dlc_file)")
        raise FileNotFoundError(
            f"No tracking file for {input_video.name}: expected {dlc_path} (or .h5, .hdf5, .slp, .nwb "
            "or .json). Put it there (workflow.move_matching_dlc_files can do this) or give its path in "
            "the dlc_file column of video_config.csv."
        )

    extra_notes: list[str] = []

    def _capture_notes(func, *args, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = func(*args, **kwargs)
        for item in caught:
            if issubclass(item.category, (EscapeHoleMatchWarning, MissingMouseCoordinatesWarning,
                                          TrackingFileWarning)):
                extra_notes.append(str(item.message))
            warnings.warn(item.message, item.category, stacklevel=3)
        return result

    anterior = list(anterior_bodyparts or config["anterior_bodyparts"] or DEFAULT_ANTERIOR)
    posterior = list(posterior_bodyparts or config["posterior_bodyparts"] or DEFAULT_POSTERIOR)
    dlc_df, tracking_source = _capture_notes(
        load_tracking_data,
        dlc_path,
        anterior + posterior,
        start_frame=start_frame,
        end_frame=end_frame,
        total_frames=video_frames,
    )

    analysis_parameters = json_snapshot({
        "configuration": config,
        "requested_bounds": requested_bounds,
        "effective_bounds": {"start_frame": start_frame, "end_frame": end_frame},
        "escape_box_coordinates": coordinates.tolist(),
        "escaped": escaped,
        "anterior_bodyparts": anterior,
        "posterior_bodyparts": posterior,
        "tracking": tracking_source,
        "save_intermediate": save_intermediate,
        "smoothing_window_seconds": config["smoothing_window_seconds"],
        "min_visit_seconds": config["min_visit_seconds"],
        "max_gap_seconds": config["max_gap_seconds"],
        "anatomical_coherence_body_lengths": config.get("anatomical_coherence_body_lengths"),
        "trajectory_smoothing_seconds": config.get("trajectory_smoothing_seconds"),
        "function_defaults": {
            name: {
                key: arg.default
                for key, arg in inspect.signature(getattr(bm, name)).parameters.items()
                if arg.default is not inspect.Parameter.empty
            }
            for name in ("dlc_to_centroids", "merge_and_calculate_distances", "calculate_indices")
        },
        "input_files": {
            "video": input_details(input_video),
            "pose": input_details(dlc_path, hash_content=True),
            "maze": input_details(resolved_maze_json, hash_content=True),
        },
        "maze_geometry_mode": "saved_json_geometry",
        "timing": {
            "clock": "presentation_timestamps" if timing.timestamps is not None else "constant",
            "configured_fps": config["video_fps"],
            "constant_fps": timing.fps if timing.timestamps is None else None,
            "video_frame_count": video_frames,
            "trial_start_seconds": timing.seconds_at_frame(start_frame),
            "trial_end_seconds": timing.seconds_at_frame(end_frame),
            "timestamps_sha256": (
                hashlib.sha256(timing.timestamps.astype("<f8").tobytes()).hexdigest()
                if timing.timestamps is not None
                else None
            ),
        },
        "outputs": {key: str(value.resolve()) for key, value in outputs.items() if value in required},
    })
    write_record(
        state_path,
        request_signature,
        analysis_parameters=analysis_parameters,
        project_run=_run_context,
        maze_file=str(resolved_maze_json.resolve()),
    )

    if _trial_not_marked(requested_bounds["start_frame"], requested_bounds["end_frame"]):
        note = (
            "No trial start or end was marked: scored from the first frame to the last, or up to "
            f"max_trial_duration ({config['max_trial_duration']} s)."
        )
        extra_notes.append(note)
        if _run_context is None:  # run_project() warns once for all its videos.
            warnings.warn(f"{input_video.name}: {note}", AnalysisQualityWarning, stacklevel=2)

    reg_core.require_upright_registration(resolved_maze_json, input_video)
    reg_result = reg_core.load_registration_json(resolved_maze_json)
    extra_notes.extend(
        reg_core.check_registration_approved(reg_result, label=resolved_maze_json.name)
    )
    analysis_parameters["maze_registration"] = json_snapshot(
        reg_core.registration_summary(reg_result)
        | {"approved_utc": reg_result.registration_source.get("approved_utc")}
    )

    # Geometry is stationary; frames before the trial give the speed filter its history.
    geometry_frames = np.arange(end_frame + 1, dtype=np.int64)
    video_size, _fps, _fc = _read_video_metadata(input_video)
    maze_df = reg_core.registration_to_dataframe(
        reg_result,
        frames=geometry_frames,
        expected_holes=config["num_of_holes"],
        expected_size=video_size,
    )
    detected_ids = pd.to_numeric(maze_df["Cluster"], errors="coerce").dropna().unique()
    if len(detected_ids) != hole_count(config["num_of_holes"]):
        raise ValueError(
            "The selected trial does not contain the configured number of holes; "
            "inspect maze detections before scoring"
        )

    # Score in the maze plane: uniform scale across the maze, holes are circles.
    plane = maze_plane.maze_plane_from_registration(reg_result)
    plane_template = maze_plane.plane_geometry_template(reg_result, plane)
    plane_maze_df = maze_plane.expand_template(plane_template, geometry_frames)
    image_template = maze_df.loc[maze_df["Frame"] == geometry_frames[0]]
    analysis_parameters["maze_plane"] = json_snapshot(plane.describe())

    escape_plane = plane.to_plane(coordinates)[0]
    if not np.isfinite(escape_plane).all():
        raise ValueError("The selected escape-hole position lies beyond the maze plane's horizon")
    escape_box_cluster = _capture_notes(
        bm.match_escape_box_to_cluster,
        plane_maze_df.loc[plane_maze_df["Frame"] == geometry_frames[0]],
        escape_plane,
        num_of_holes=config["num_of_holes"],
    )
    analysis_parameters["escape_box_cluster"] = int(escape_box_cluster)
    centroids_plane = _capture_notes(
        bm.dlc_to_centroids,
        maze_plane.rectify_keypoints(dlc_df, plane),
        anterior,
        posterior,
        start_frame,
        end_frame,
        maze_df=plane_maze_df,
        maze_buffer_zone=config["maze_buffer_zone"],
        dlc_confidence_cutoff=config["dlc_confidence_cutoff"],
        keypoint_weighting=config["keypoint_weighting"],
        average_mouse_body_length=config["average_mouse_body_length"],
        body_length_per_second_threshold=config["body_length_per_second_threshold"],
        anatomical_coherence_body_lengths=config.get("anatomical_coherence_body_lengths"),
        centroid_reconstruction_seconds=config["centroid_reconstruction_seconds"],
        tracking_gap_warning_seconds=config["tracking_gap_warning_seconds"],
        tracking_check_fraction=config["tracking_check_fraction"],
        timing=timing,
    )
    centroids_df = maze_plane.centroids_for_export(centroids_plane, plane)
    if save_intermediate:
        write_csv(centroids_df, outputs["centroids"], index=False)
    reject_poor_tracking(
        centroids_plane,
        start_frame,
        end_frame,
        timing=timing,
        max_gap_seconds=config["tracking_gap_rejection_seconds"],
        max_missing_orientation=config["max_missing_orientation"],
        tracking_check_fraction=config["tracking_check_fraction"],
    )

    merged_plane = bm.merge_and_calculate_distances(
        plane_maze_df,
        centroids_plane,
        start_frame,
        end_frame,
        hotspot_radius=config["hotspot_radius"],
        critical_angle=config["critical_angle"],
        smoothing_window_seconds=config["smoothing_window_seconds"],
        fps=config["video_fps"],
        timing=timing,
    )
    pose = merged_plane[["Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"]].to_numpy(dtype=float)
    if not np.isfinite(pose).all(axis=1).any():
        raise ValueError(
            "No usable anterior/posterior centroid pair in the selected trial; "
            "check the tracking file, confidence filters, and maze geometry before scoring"
        )
    phys_diam = config.get("physical_maze_diameter")
    analysis_parameters["distance_calibration"] = json_snapshot(
        {
            "mode": "maze_plane_cm",
            "physical_maze_diameter_cm": float(phys_diam),
            "maze_plane_radius_px": plane.radius_px,
            "cm_per_maze_plane_px": float(phys_diam) / (2.0 * plane.radius_px),
        }
        if phys_diam is not None
        else {"mode": "maze_plane_px", "maze_plane_radius_px": plane.radius_px}
    )

    merged_final_plane, indices, event_timeline = bm.calculate_indices(
        merged_plane,
        escape_box_cluster,
        start_frame,
        end_frame,
        fps=config["video_fps"],
        num_of_holes=config["num_of_holes"],
        min_visit_seconds=config["min_visit_seconds"],
        max_gap_seconds=config["max_gap_seconds"],
        physical_maze_diameter=phys_diam,
        max_trial_duration=config["max_trial_duration"],
        timing=timing,
        return_event_timeline=True,
        trajectory_smoothing_seconds=config.get("trajectory_smoothing_seconds"),
        tracking_check_fraction=config["tracking_check_fraction"],
    )
    merged_df = maze_plane.table_to_image(merged_plane, image_template, plane)
    merged_df_final = maze_plane.table_to_image(merged_final_plane, image_template, plane)
    notes = [] if indices.get("Notes", "n/a") == "n/a" else [indices["Notes"]]
    notes.extend(extra_notes)
    notes.append(f"Saved maze geometry used: {resolved_maze_json.name}.")
    # An entry after the max_trial_duration cap lies outside the scored trial:
    # the capped time is then censored, so report Escaped as False.
    requested_end = requested_bounds["end_frame"]
    marked_end = min(
        video_frames - 1 if requested_end in (None, 0) else int(requested_end), video_frames - 1
    )
    escaped_reported = escaped
    if escaped and end_frame < marked_end:
        escaped_reported = False
        notes.append(
            f"Trial capped at max_trial_duration ({config['max_trial_duration']} s) before the "
            "marked end; Escaped is False because the marked entry came after the cap."
        )
    indices["Notes"] = " ".join(notes) or "n/a"
    indices = _with_escaped(indices, escaped_reported)
    indices.update(reg_core.registration_summary(reg_result))

    write_csv(bm.format_table_for_export(merged_df_final), outputs["merged"], index=False)
    write_csv(event_timeline, outputs["event_timeline"], index=False)
    index_rows = pd.DataFrame(indices.items(), columns=["metric", "value"])
    write_csv(index_rows, outputs["indices"], index=False, na_rep="NaN")

    # Record completion against the inputs read at the start (including the
    # saved maze JSON), so resume skips decoding unless an input or setting changes.
    write_record(
        state_path,
        request_signature,
        required,
        complete=True,
        analysis_parameters=analysis_parameters,
        project_run=_run_context,
        maze_file=str(resolved_maze_json.resolve()),
    )

    return maze_df, centroids_df, merged_df_final, merged_df, indices


def _trial_not_marked(start, end) -> bool:
    """True when neither the first nor the last frame of the trial is set (0 or empty)."""
    return all(value is None or pd.isna(value) or value == 0 for value in (start, end))


def _warn_missing_videos(videos: Iterable[Path]) -> None:
    """Warn once, on behalf of the calling batch step, about videos that do not exist."""
    missing = [str(video) for video in videos if not video.exists()]
    if missing:
        warnings.warn(
            f"{len(missing)} video(s) not found and skipped: {', '.join(missing)}. Check the "
            f"'video' column of {VIDEO_CONFIG_FILE}.",
            MissingVideoWarning, stacklevel=3,
        )


def _report_missing_video(report, position, video_file) -> None:
    report.update_video(
        position, "missing", note="Video file not found; skipped.",
        input_files={"video": input_details(video_file)},
    )


def create_reproducibility_report(path: str, *, config=None, video_config=None) -> Path:
    """Save a current-settings snapshot and environment inventory, without analysis.

    Actual runs are logged automatically by run_project(). A snapshot does not
    claim to recover the settings that produced pre-existing result files.
    Return the unique JSON path; its readable companion has the .log suffix.
    """
    project_path = Path(path).expanduser().resolve()
    if not project_path.is_dir():
        raise NotADirectoryError(project_path)
    effective = load_project_config(project_path) if config is None else load_default_config()
    if config is not None:
        merge_dict(effective, config_mapping(config))
    effective.pop("toolkit_version", None)
    table = (
        load_video_config(project_path, write_back=False)
        if video_config is None
        else normalize_video_config(video_config, project_path)
    )
    report = ProjectRunReport(project_path, effective, table, kind="configuration_snapshot")
    report.finish("snapshot")
    return report.path


def run_project(
    path: str,
    *,
    stop_on_error: bool = False,
    on_existing=None,
) -> None:
    """Score every configured video; resume keeps complete results and retries the rest.

    Each video is analyzed with its saved ``<video>_maze.json``. The maze is
    not fitted here: run :func:`detect_mazes` or :func:`detect_mazes_gui`
    first. Videos without a maze file are listed before the run starts and
    then fail with :class:`MissingMazeFileError`. Missing videos are skipped,
    and videos without a marked trial are scored from their first frame; both
    give a warning.

    A video that fails (for example, a missing maze file or an unapproved
    below-threshold maze fit) is recorded in the run report and in
    ``all_indices.csv`` and the remaining videos are still processed; pass
    ``stop_on_error=True`` to stop at the first failure instead. Save a new
    JSON/readable run report under ``run_reports``.

    All outputs are saved in the project folder, wherever the videos are, and
    each video's tracking file is expected there as
    ``<video name><DLC_suffix>.csv`` (or another ending in
    ``tracking_files.TRACKING_SUFFIXES``), unless the ``dlc_file`` column of
    ``video_config.csv`` gives its path (a relative path is taken from the
    project folder).
    """
    project_path = Path(path)
    video_cfg = load_video_config(project_path, write_back=False)
    videos = _project_videos(project_path, video_cfg)
    existing = (project_path / "all_indices.csv").exists() or any(
        project_output_path(project_path, video, suffix).exists()
        for video in videos
        for suffix in (*OUTPUT_SUFFIXES.values(), ANALYSIS_STATE_SUFFIX)
    )
    action = existing_action(existing, on_existing, label="Project analysis outputs")
    if action == "skip":
        return
    config = load_project_config(project_path)
    without_maze = [
        video.name for video in videos
        if video.exists() and not project_maze_json(project_path, video).is_file()
    ]
    if without_maze:
        print(
            f"{len(without_maze)} video(s) have no maze file and will fail: "
            f"{', '.join(without_maze)}. Fit the maze first with "
            "workflow.detect_mazes(PROJECT_DIR) or workflow.detect_mazes_gui(PROJECT_DIR)."
        )
    _warn_missing_videos(videos)
    unmarked = [
        video.name for video, start, end in zip(videos, video_cfg["start_frame"], video_cfg["end_frame"])
        if video.exists() and _trial_not_marked(start, end)
    ]
    if unmarked:
        warnings.warn(
            f"No trial start or end is marked for {len(unmarked)} video(s): {', '.join(unmarked)}. "
            "They are scored from the first frame to the last, or up to max_trial_duration "
            f"({config['max_trial_duration']} s). Mark them with workflow.mark_start_end(PROJECT_DIR).",
            AnalysisQualityWarning, stacklevel=2,
        )
    report = ProjectRunReport(
        project_path,
        config,
        video_cfg,
        run_options={
            "on_existing": on_existing,
            "selected_action": action,
            "stop_on_error": stop_on_error,
        },
    )
    print(f"Reproducibility report: {report.path}")
    try:
        failures = _run_project_videos(
            project_path, config, video_cfg, action, report, stop_on_error=stop_on_error,
        )
    except BaseException as exc:
        _finish_failed_report(report, exc)
        raise
    report.finish("completed_with_failures" if failures else _completion_status(report))
    if failures:
        print(f"{len(failures)} video(s) failed and were skipped:")
        for name, message in failures:
            print(f"  - {name}: {message}")
    print(f"Saved run report: {report.path}\nReadable log: {report.log_path}")


def _error_details(exc: BaseException) -> dict:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    }


def _completion_status(report) -> str:
    """Final status of a run in which nothing failed."""
    skipped = any(row["status"] in ("missing", "skipped") for row in report.data["videos"])
    return "completed_with_skips" if skipped else "completed"


def _finish_failed_report(report, exc: BaseException) -> None:
    """Close the run report of a batch that *exc* stopped, without hiding *exc*."""
    error = _error_details(exc)
    try:
        if report.active is not None:
            _record_video_failure(report, report.active, exc, error)
        report.finish("failed" if isinstance(exc, Exception) else "interrupted", error)
    except Exception as report_error:
        warnings.warn(f"Could not finalize the run report: {report_error}", RuntimeWarning)


def _record_video_failure(report, position, exc, error) -> None:
    """Mark one video failed in the run report, keeping its recorded parameters."""
    entry = report.data["videos"][position]
    state = read_record(entry.get("state_file", ""))
    origin = state.get("project_run") or {}
    parameters = (
        state.get("analysis_parameters")
        if state.get("signature") == entry.get("requested_signature")
        and origin.get("run_id") == report.run_id
        else None
    )
    report.update_video(
        position,
        "failed" if isinstance(exc, Exception) else "interrupted",
        error=error,
        analysis_parameters=parameters,
    )


def _run_project_videos(project_path, config, video_cfg, action, report, *, stop_on_error=False):
    """Process each configured video; return ``[(file name, error message)]`` for failures."""
    all_indices = []
    failures = []

    def _save_all_indices():
        write_csv(pd.DataFrame(all_indices), project_path / "all_indices.csv", index=False, na_rep="NaN")

    videos = tqdm(
        video_cfg.iterrows(), total=len(video_cfg), desc="Calculating indices", unit="video", dynamic_ncols=True,
    )
    for position, (_, row) in enumerate(videos, start=1):
        video_file = Path(row["video"])
        if not video_file.is_absolute():
            video_file = (project_path / video_file).resolve()
        state_path = project_output_path(project_path, video_file, ANALYSIS_STATE_SUFFIX)
        report.update_video(
            position - 1, "running", video=str(video_file.resolve()), state_file=str(state_path)
        )
        if not video_file.exists():
            _report_missing_video(report, position - 1, video_file)
            continue
        try:
            indices = _run_one_project_video(
                project_path, position, video_file, row, config, action, state_path, report,
            )
        except Exception as exc:
            if stop_on_error:
                raise
            message = f"{type(exc).__name__}: {exc}"
            _record_video_failure(report, position - 1, exc, _error_details(exc))
            failures.append((video_file.name, message))
            all_indices.append({
                "file_name": video_file.name,
                "video_path": str(video_file.resolve()),
                "Notes": f"Analysis failed: {message}",
            })
            _save_all_indices()
            continue
        all_indices.append(
            {"file_name": video_file.name, "video_path": str(video_file.resolve())} | indices
        )
        _save_all_indices()
    return failures


def _run_one_project_video(project_path, position, video_file, row, config, action, state_path, report):
    """Analyze or reuse one video's results and update its run-report entry."""
    start = row["start_frame"] if not pd.isna(row["start_frame"]) else None
    end = row["end_frame"] if not pd.isna(row["end_frame"]) else None
    coords = row["escape_box_coordinates"]
    coords = literal_eval(coords) if isinstance(coords, str) else coords
    try:
        escaped = escaped_flag(row.get("escaped"))
    except ValueError as exc:
        raise ValueError(f"video_config.csv, column 'escaped': {exc}") from None
    maze_path = project_maze_json(project_path, video_file)
    if not maze_path.is_file():
        raise MissingMazeFileError(_missing_maze_message(video_file, maze_path))
    geometry = str(maze_path)
    outputs = _output_paths(project_path / video_file.stem, OUTPUT_SUFFIXES)
    pose_path = _resolve_dlc_path(
        video_file, config["DLC_suffix"], row.get("dlc_file") or None, folder=project_path,
    )
    request_signature = _analysis_state(
        video_file,
        config,
        start,
        end,
        coords,
        dlc_file=row.get("dlc_file") or None,
        maze_file=geometry,
        escaped=escaped,
        output_dir=project_path,
    )
    report.update_video(
        position - 1,
        "running",
        input_files={
            "video": input_details(video_file),
            "pose": input_details(pose_path),
            "maze": input_details(geometry),
        },
        requested_bounds={"start_frame": start, "end_frame": end},
        escape_box_coordinates=coords,
        maze_file=geometry,
        requested_signature=request_signature,
    )
    if action == "resume" and _analysis_is_complete(
        outputs,
        state_path,
        request_signature,
        save_intermediate=config["save_all_generated_dataframes"],
    ):
        if not state_path.exists():
            write_record(
                state_path,
                request_signature,
                _required_analysis_outputs(outputs, config["save_all_generated_dataframes"]),
                complete=True,
                maze_file=geometry,
            )
        indices = read_indices(outputs["indices"])
        state = read_record(state_path)
        parameters = state.get("analysis_parameters")
        report.update_video(
            position - 1,
            "reused",
            analysis_parameters=parameters,
            provenance_status="recorded" if parameters else "original_parameters_unknown",
            source_run=state.get("project_run"),
            analysis_toolkit_version=state.get("toolkit_version") if parameters else None,
            completion_record_toolkit_version=state.get("toolkit_version"),
            indices=indices,
            analysis_signature=state.get("signature"),
        )
        return indices
    _, _, _, _, indices = recognize_maze_and_process(
        str(video_file),
        config,
        start,
        end,
        coords,
        dlc_file=row.get("dlc_file") or None,
        maze_file=geometry,
        escaped=escaped,
        output_dir=project_path,
        on_existing="overwrite",
        _run_context={"run_id": report.run_id, "report_file": str(report.path)},
    )
    state = read_record(state_path)
    report.update_video(
        position - 1,
        "completed",
        analysis_parameters=state.get("analysis_parameters"),
        provenance_status="recorded" if state.get("analysis_parameters") else "not_available",
        source_run=state.get("project_run"),
        analysis_toolkit_version=state.get("toolkit_version"),
        indices=indices,
        analysis_signature=state.get("signature"),
    )
    return indices


def annotate_processed_videos(
    path: str,
    *,
    show_live_indices: bool = True,
    hardware: bool = False,
    whimsical: bool = False,
    output_suffixes: Optional[Dict[str, str]] = None,
    on_existing=None,
) -> None:
    """Annotate processed videos, optionally showing a lower-left error scoreboard.

    Writes ``<video>_annotated.mp4`` in the project folder (H.264,
    multithreaded libx264 via FFmpeg) with each frame at its source
    presentation time. Pass hardware=True to try NVIDIA NVENC with
    libx264 as the fallback. Scoreboards use the saved
    event timeline from the same analysis run. Set show_live_indices=False for
    older outputs without an event timeline, or to export only the
    geometry/centroid overlays. Set whimsical=True for floating error markers
    and a party popper at the first escape-hole visit. Effects need the
    timeline even when the scoreboard is hidden.

    Missing videos are skipped with a warning. A run report under
    ``run_reports`` records what happened to each video.
    """
    project_path = Path(path)
    video_cfg = load_video_config(project_path, write_back=False)
    action = existing_action(
        any(
            project_output_path(project_path, video, ANNOTATED_SUFFIX).exists()
            for video in video_cfg.video
        ),
        on_existing,
        label="Annotated videos",
    )
    if action == "skip":
        return
    config = load_project_config(project_path)
    annotation_colors(config)  # Refuse an unusable color before rendering anything.
    videos = _project_videos(project_path, video_cfg)
    _warn_missing_videos(videos)
    options = dict(show_live_indices=show_live_indices, hardware=hardware, whimsical=whimsical)
    report = ProjectRunReport(
        project_path, config, video_cfg, kind="annotation",
        run_options={"on_existing": on_existing, "selected_action": action, **options},
    )
    try:
        _annotate_project_videos(
            project_path, config, videos, action, report,
            suffixes=OUTPUT_SUFFIXES | (output_suffixes or {}), **options,
        )
    except BaseException as exc:
        _finish_failed_report(report, exc)
        raise
    report.finish(_completion_status(report))
    print(f"Saved run report: {report.path}")


def _annotate_project_videos(
    project_path, config, videos, action, report, *, suffixes, show_live_indices, hardware, whimsical,
):
    """Render each processed video, recording its outcome in *report*."""
    from annotate_video import annotate_video_with_csv

    for position, video_file in enumerate(videos):
        report.update_video(position, "running", video=str(video_file))
        if not video_file.exists():
            _report_missing_video(report, position, video_file)
            continue

        merged_csv = project_output_path(project_path, video_file, suffixes["merged"])

        if not merged_csv.exists():
            print(f"Skipping {video_file}: merged CSV not found ({merged_csv})")
            report.update_video(position, "skipped", note=f"Merged CSV not found: {merged_csv}")
            continue

        timeline_csv = project_output_path(project_path, video_file, suffixes["event_timeline"])
        analysis_state = project_output_path(project_path, video_file, ANALYSIS_STATE_SUFFIX)
        analysis_inputs = [merged_csv]
        if show_live_indices or whimsical:
            analysis_inputs.append(timeline_csv)
        if analysis_state.exists() and not recorded_outputs_intact(analysis_state, analysis_inputs):
            print(
                f"Skipping {video_file}: analysis is incomplete or its outputs changed; resume analysis first"
            )
            report.update_video(position, "skipped", note="Analysis is incomplete or its outputs changed.")
            continue
        destination = project_output_path(project_path, video_file, ANNOTATED_SUFFIX)
        state = project_output_path(project_path, video_file, ANNOTATION_STATE_SUFFIX)
        sources = [video_file, *analysis_inputs]
        code_files = ["annotate_video.py", "video_encoding.py", "video_orientation.py"]
        if whimsical:
            code_files += ["annotation_effects.py", "trajectory_plot.py"]
        code_source = [Path(__file__).with_name(name) for name in code_files]
        request_signature = signature(
            dict(config=config, show_live_indices=show_live_indices, hardware=hardware, whimsical=whimsical),
            sources + code_source,
        )
        if action == "resume" and record_matches(state, request_signature, [destination]):
            print(f"Keeping completed annotation for {video_file.name}")
            report.update_video(position, "reused", output=str(destination))
            continue
        write_record(state, request_signature)
        output_path = annotate_video_with_csv(
            str(video_file),
            str(merged_csv),
            str(destination),
            config=config,
            show_live_indices=show_live_indices,
            event_timeline_path=str(timeline_csv),
            hardware=hardware,
            whimsical=whimsical,
        )
        write_record(state, request_signature, [destination], complete=True)
        report.update_video(position, "completed", output=str(output_path))
        print(f"Annotated video saved to {output_path}")


def generate_trajectory_plots(
    path: str | Path,
    *,
    cmap: str = "viridis",
    dpi: int = 300,
    rectify: bool = True,
    point: str = "midpoint",
    start_color=None,
    end_color=None,
    show_escape_hole: bool = True,
    show_hole_numbers: bool = False,
    show_errors: bool = True,
    line_width: float = 2.0,
    output_suffix: str = "_trajectory.png",
    output_suffixes: Optional[Dict[str, str]] = None,
    on_existing=None,
) -> list[Path]:
    """Export 300 DPI matplotlib maze-outline & gradient trajectory PNGs for each processed video.

    Uses each video's saved ``_merged.csv`` (and ``_maze.json`` when ``rectify=True``)
    to render the maze layout and a continuous colormap-gradient mouse path
    (default ``viridis``) with explicit Start and End color indicators. With
    ``show_errors`` (default), each reference, working and repetitive error
    from ``_event_timeline.csv`` is marked on the path with its own symbol.
    """
    from trajectory_plot import save_trajectory_figure

    project_path = Path(path)
    video_cfg = load_video_config(project_path, write_back=False)
    videos = _project_videos(project_path, video_cfg)

    existing = any(project_output_path(project_path, v, output_suffix).exists() for v in videos)
    action = existing_action(existing, on_existing, label="Trajectory figures")
    if action == "skip":
        return []

    config = load_project_config(project_path)
    suffixes = OUTPUT_SUFFIXES | (output_suffixes or {})
    physical_diam = config.get("physical_maze_diameter")
    fps_cfg = config.get("video_fps")
    saved: list[Path] = []

    for video_file in videos:
        merged_csv = project_output_path(project_path, video_file, suffixes["merged"])
        if not merged_csv.exists():
            print(f"Skipping {video_file.name}: merged CSV not found ({merged_csv})")
            continue

        destination = project_output_path(project_path, video_file, output_suffix)
        if action == "resume" and destination.is_file():
            print(f"Keeping existing trajectory figure: {destination.name}")
            saved.append(destination)
            continue

        maze_json = project_maze_json(project_path, video_file)
        timing = None
        fps_for_plot = float(fps_cfg) if fps_cfg is not None else None
        if video_file.is_file():
            try:
                timing = load_video_timing(video_file, config)
            except Exception:
                timing = None

        timeline_csv = project_output_path(project_path, video_file, suffixes["event_timeline"])
        out = save_trajectory_figure(
            merged_csv,
            destination,
            maze_json_path=maze_json if maze_json.is_file() else None,
            event_timeline=timeline_csv if show_errors and timeline_csv.is_file() else None,
            dpi=dpi,
            physical_maze_diameter=physical_diam,
            rectify=rectify,
            point=point,
            cmap=cmap,
            start_color=start_color,
            end_color=end_color,
            show_escape_hole=show_escape_hole,
            show_hole_numbers=show_hole_numbers,
            title=video_file.stem,
            line_width=line_width,
            fps=fps_for_plot,
            timing=timing,
        )
        saved.append(out)
        print(f"Trajectory figure saved to {out}")

    return saved


def _valid_escape_coordinates(value):
    try:
        value = literal_eval(value) if isinstance(value, str) else value
        coords = np.asarray(value, dtype=float)
        return coords.shape == (2,) and np.isfinite(coords).all() and np.any(coords != 0)
    except (ValueError, TypeError, SyntaxError):
        return False


def _valid_trial_bounds(start, end):
    try:
        start = nonnegative_int(start, "start_frame")
        end = nonnegative_int(end, "end_frame")
        return end >= start and (start, end) != (0, 0)
    except (ValueError, TypeError, OverflowError):
        return False


def select_escape_boxes(path: str, *, on_existing=None) -> None:
    """Click the escape hole in each video and save it to ``video_config.csv``.

    Opens a window per video showing a random frame; click the escape hole.
    **Pick another frame** shows a different frame and the gamma slider
    brightens dark images. **Close** keeps the video's saved selection and
    moves on; **Abort labeling** stops, keeping what was saved. The CSV is
    saved after each video. The clicked point is matched to the nearest
    fitted hole during analysis, so it only needs to be inside the hole.

    Parameters
    ----------
    path:
        Project folder.
    on_existing:
        If selections already exist: ``"skip"``, ``"overwrite"`` (redo every
        video) or ``"resume"`` (only videos without a valid selection).
        ``None`` asks.
    """
    from widget import select_hole

    project_path = Path(path)
    df = load_video_config(project_path, write_back=False)
    # Malformed saved values also require an explicit decision before editing.
    existing = ~df.escape_box_coordinates.astype(str).isin(["(0, 0)", "(0,0)"])
    action = existing_action(existing.any(), on_existing, label="Escape box selections")
    if action == "skip":
        return
    config = load_project_config(project_path)

    processed = 0
    for idx, row in df.iterrows():
        coords_val = row["escape_box_coordinates"]
        if action == "resume" and _valid_escape_coordinates(coords_val):
            continue

        video_file = Path(row["video"])
        if not video_file.is_absolute():
            video_file = (project_path / video_file).resolve()
        if not video_file.exists():
            print(f"Skipping missing file {video_file}")
            continue

        print(f"Selecting escape box for {video_file}")
        try:
            coords = select_hole(str(video_file), config=config)
        except LabelingAborted:
            print("Escape-hole labeling aborted; previously saved selections were kept.")
            break
        if not _valid_escape_coordinates(coords):
            print("No escape box selected; keeping the saved coordinates")
            continue
        else:
            coords_str = str(coords)
        df.at[idx, "escape_box_coordinates"] = coords_str

        # Save progress after each video in case the process is interrupted
        write_csv(df, project_path / VIDEO_CONFIG_FILE, index=False)
        processed += 1
    print(f"Updated escape box coordinates for {processed} videos")


def mark_start_end(path: str, *, on_existing=None) -> None:
    """Mark each trial's first and last frame and save them to ``video_config.csv``.

    Opens a player per video. Step with **-1 Frame** / **+1 Frame** or play,
    then click **Set Start** and **Set End** and **Done**. Frame numbers
    follow the project's ``frame_rate_mode`` and ``video_fps``, so they match
    the frames used in the analysis. **Mouse entered the escape box** is
    ticked automatically when the marked trial is shorter than
    ``mouse_escaped_autocheck_fraction`` (default 0.9) of
    ``max_trial_duration``; correct it when that is wrong. The answer is saved
    in an ``escaped`` column (True/False), which is added the first time it is
    needed.
    **Abort labeling** stops, keeping what was saved. The CSV is saved after
    each video.

    Parameters
    ----------
    path:
        Project folder.
    on_existing:
        If trial bounds already exist: ``"skip"``, ``"overwrite"`` (redo every
        video) or ``"resume"`` (only videos without valid bounds). ``None``
        asks.
    """
    from pyqt_player import mark_video_frames

    project_path = Path(path)
    df = load_video_config(project_path, write_back=False)
    action = existing_action(
        ((df.start_frame != 0) | (df.end_frame != 0)).any(),
        on_existing,
        label="Trial start/end selections",
    )
    if action == "skip":
        return
    config = load_project_config(project_path)

    processed = 0
    for idx, row in df.iterrows():
        if action == "resume" and _valid_trial_bounds(row.start_frame, row.end_frame):
            continue

        video_file = Path(row["video"])
        if not video_file.is_absolute():
            video_file = (project_path / video_file).resolve()
        if not video_file.exists():
            print(f"Skipping missing file {video_file}")
            continue

        print(f"Marking start/end for {video_file}")
        try:
            # Rows come from the table as first read; the column may be added during the loop.
            saved_escaped = escaped_flag(row.get("escaped"))
        except ValueError:
            saved_escaped = None
        try:
            selection = mark_video_frames(
                str(video_file),
                frame_rate=config["video_fps"],
                frame_rate_mode=config["frame_rate_mode"],
                escaped=saved_escaped,
                return_escaped=True,
                max_trial_duration=config["max_trial_duration"],
                mouse_escaped_autocheck_fraction=config["mouse_escaped_autocheck_fraction"],
            )
        except LabelingAborted:
            print("Trial start/end labeling aborted; previously saved bounds were kept.")
            break
        if not selection or not _valid_trial_bounds(*selection[:2]):
            print("No start/end selected; keeping the saved trial bounds")
            continue
        start, end = map(int, selection[:2])
        df.at[idx, "start_frame"] = start
        df.at[idx, "end_frame"] = end
        if len(selection) > 2 and selection[2] is not None:
            if "escaped" not in df.columns:
                df["escaped"] = pd.Series([""] * len(df), index=df.index, dtype=object)
            else:
                df["escaped"] = df["escaped"].astype(object)
            df.at[idx, "escaped"] = bool(selection[2])

        # Save progress after each video in case the process is interrupted
        write_csv(df, project_path / VIDEO_CONFIG_FILE, index=False)
        processed += 1
    print(f"Updated start/end frames for {processed} videos")


def annotate_errors(path: str, *, on_existing=None) -> Path:
    """Count errors by hand, by clicking the holes the mouse visits in each video.

    Opens a player per video with the fitted maze drawn on it. Click a hole
    each time the mouse visits it: the first visit to a hole is counted as a
    reference error, going back to the hole visited last as a repetitive error
    and any other return as a working error, as in the analysis. Counting stops
    at the first click on the escape hole. The toolkit's own scores are not
    shown, so they cannot influence yours.

    Each video needs its escape hole, its trial bounds and a maze file that the
    analysis would accept. A video that is not ready is listed and skipped.

    The counts are saved after each video to
    ``<project>/parameter_screen/hand_scores.csv``, which
    ``Parameter_screen.ipynb`` compares with the analysis, and every marked
    visit to ``hand_scores_visits.csv`` beside it. Other rows and columns in
    these files are kept. **Skip video** moves on without saving, and
    **Abort labeling** stops.

    Parameters
    ----------
    path:
        Project folder.
    on_existing:
        If some videos already have hand scores: ``"skip"``, ``"overwrite"``
        (count every video again, starting with no visits) or ``"resume"``
        (only videos without hand scores). ``None`` asks. A video's old counts
        are replaced when its new ones are saved.

    Returns
    -------
    pathlib.Path
        The hand-score file.
    """
    import hand_scores
    from error_annotator import annotate_visits

    project_path = Path(path)
    config = load_project_config(project_path)
    table = load_video_config(project_path, write_back=False)
    scores_file = hand_scores.write_hand_score_template(project_path)
    visits_file = hand_scores.visits_path(scores_file)
    done = hand_scores.scored_videos(scores_file)
    videos = _project_videos(project_path, table)
    action = existing_action(
        any(video_name_key(video) in done for video in videos), on_existing, label="Hand scores")
    if action == "skip":
        return scores_file

    processed = 0
    for video, (_, row) in zip(videos, table.iterrows()):
        if action == "resume" and video_name_key(video) in done:
            continue
        try:
            if not video.exists():
                raise FileNotFoundError(f"{video} does not exist")
            click = _escape_click(row["escape_box_coordinates"])
            if click is None:
                raise ValueError("no escape hole is selected (workflow.select_escape_boxes)")
            if _trial_not_marked(row["start_frame"], row["end_frame"]):
                raise ValueError("no trial start or end is marked (workflow.mark_start_end)")
            maze_file = project_maze_json(project_path, video)
            if not maze_file.exists():
                raise MissingMazeFileError(_missing_maze_message(video, maze_file))
            reg_core.require_upright_registration(maze_file, video)
            maze = reg_core.load_registration_json(maze_file)
            reg_core.check_registration_approved(maze, label=maze_file.name)
            escape_hole = _match_escape_hole(maze, click)
        except (OSError, ValueError, reg_core.MazeRegistrationNotApproved) as exc:
            print(f"Skipping {video.name}: {exc}")
            continue

        def save(visits, scores, video=video):
            # The counts go last: a video counts as done once they are there.
            hand_scores.save_visits(visits_file, video, visits)
            hand_scores.save_hand_score(scores_file, video, scores)

        print(f"Counting errors in {video}")
        try:
            result = annotate_visits(
                video, maze, escape_hole,
                start_frame=row["start_frame"], end_frame=row["end_frame"],
                frame_rate=config["video_fps"], frame_rate_mode=config["frame_rate_mode"],
                max_trial_duration=config["max_trial_duration"],
                save=save,
            )
        except LabelingAborted:
            print("Error annotation stopped; saved counts were kept.")
            break
        if result is None:
            print("Not saved; any earlier counts for this video were kept")
        else:
            processed += 1
    print(f"Saved error counts for {processed} videos in {scores_file}")
    return scores_file


def move_matching_csvs(
    videos_dir: str, csv_dir: str, config: dict, *, recursive: bool = True, on_existing=None
) -> list[Path]:
    """Like :func:`move_matching_dlc_files`, for ``.csv`` files only."""
    return _move_matching_pose_files(
        videos_dir, csv_dir, config, {".csv"}, recursive=recursive, on_existing=on_existing
    )


# Choices of move_matching_dlc_files, with the file endings that each one moves.
DLC_FILE_TYPES = {
    "csv": {".csv"}, "h5": {".h5", ".hdf5"}, "slp": {".slp"}, "nwb": {".nwb"}, "json": {".json"},
}


def move_matching_dlc_files(
    videos_dir: str,
    pose_dir: str,
    config: dict,
    *,
    file_type: str = "csv",
    recursive: bool = True,
    on_existing=None,
) -> list[Path]:
    """Move each video's tracking file into *videos_dir* (normally the project folder).

    A file matches a video when it is named ``<video name><DLC_suffix>``
    (``config["DLC_suffix"]``; pass the result of :func:`load_project_config`).
    Only one file type is moved: ``file_type="csv"`` (the default) moves
    ``.csv`` files and ``file_type="h5"`` moves ``.h5``/``.hdf5`` files, so
    DeepLabCut's CSV and H5 copies of the same tracking are never both moved.
    ``"slp"``, ``"nwb"`` and ``"json"`` move the files with that ending.
    The videos are those in *videos_dir* and, when it is a project folder,
    those listed in its ``video_config.csv``, wherever they are stored.

    With *recursive* (the default), files are collected from every subfolder
    of *pose_dir*, so tracking output spread over several folders is gathered
    into one place. When a video has more than one matching file, none of
    them is moved and they are listed, so the right one can be chosen by
    hand. Files are copied and then deleted from their source folder, so a
    failed copy loses nothing. Returns the paths of the moved files.
    """
    key = str(file_type).strip().lower().lstrip(".")
    key = "h5" if key == "hdf5" else key
    if key not in DLC_FILE_TYPES:
        raise ValueError(f"file_type must be one of {', '.join(DLC_FILE_TYPES)}, not {file_type!r}")
    return _move_matching_pose_files(
        videos_dir, pose_dir, config, DLC_FILE_TYPES[key], recursive=recursive, on_existing=on_existing
    )


def _move_matching_pose_files(videos_dir, csv_dir, config, extensions, *, recursive=True, on_existing=None):
    """Move pose files named ``<video name><DLC_suffix><ext>`` from *csv_dir*
    (and its subfolders when *recursive*) into *videos_dir*.

    Example:
        video: my_video.mp4
        csv:   my_video_DLC.csv   (where DLC_suffix = "_DLC")
    """
    import os

    videos_dir = Path(videos_dir)
    csv_dir = Path(csv_dir)
    if not videos_dir.is_dir():
        raise NotADirectoryError(f"Project folder not found: {videos_dir}")
    if not csv_dir.is_dir():
        raise NotADirectoryError(f"Tracking folder not found: {csv_dir}")
    dlc_suffix = config["DLC_suffix"]

    # Only videos participate in tracking-file matching.
    video_basenames = {
        entry.stem
        for entry in videos_dir.iterdir()
        if (
            entry.is_file()
            and entry.suffix.lower() in VIDEO_EXTENSIONS
            and not entry.stem.endswith(_OUTPUT_VIDEO_ENDINGS)
        )
    }
    if (videos_dir / VIDEO_CONFIG_FILE).is_file():
        configured = load_video_config(videos_dir, write_back=False)
        video_basenames |= {Path(video).stem for video in _project_videos(videos_dir, configured)}

    if recursive:
        sources = []
        for folder, subfolders, files in os.walk(csv_dir):
            subfolders.sort()
            sources += [Path(folder) / name for name in sorted(files)]
    else:
        sources = sorted(entry for entry in csv_dir.iterdir() if entry.is_file())

    candidates: dict[str, list[Path]] = {}
    for source in sources:
        if source.suffix.lower() not in extensions or not source.stem.endswith(dlc_suffix):
            continue
        video_base_name = source.stem[:-len(dlc_suffix)] if dlc_suffix else source.stem
        if video_base_name in video_basenames:
            # One group per video, so x.h5 and x.hdf5 also count as two files.
            candidates.setdefault(source.stem.casefold(), []).append(source)

    pairs, ambiguous = [], []
    for found in candidates.values():
        # A file already in the project folder stays where it is.
        found = [source for source in found if not same_file(source, videos_dir / source.name)]
        if len(found) == 1:
            pairs.append((found[0], videos_dir / found[0].name))
        elif len(found) > 1:
            ambiguous.append(found)

    action = existing_action(
        any(dst.exists() for _, dst in pairs),
        on_existing,
        label="Matching tracking files in the project folder",
    )
    moved = []
    if action != "skip":
        for source, destination in pairs:
            if action == "resume" and destination.exists() and destination.stat().st_size > 0:
                continue
            # The source and old destination survive a failed copy, including when
            # the input and video directories are on different filesystems.
            with atomic_output(destination) as temporary:
                shutil.copy2(source, temporary)
            source.unlink()
            moved.append(destination)
    print(f"Moved {len(moved)} tracking file(s) into {videos_dir}")
    if ambiguous:
        listing = "\n".join("  " + ", ".join(str(path) for path in group) for group in ambiguous)
        message = (
            f"{len(ambiguous)} video(s) have more than one matching tracking file, so none of them "
            f"was moved; move the right one into {videos_dir} by hand:\n{listing}"
        )
        print(message)
        warnings.warn(message, RuntimeWarning)
    in_use = {path: find_tracking_file(path.parent, path.stem) for path in moved}
    shadowed = {path: used for path, used in in_use.items() if not same_file(path, used)}
    if shadowed:
        message = (
            "When tracking files share a name, the analysis reads the first of "
            f"{', '.join(TRACKING_SUFFIXES)}, so these moved files will not be used:\n"
            + "\n".join(f"  {path} ({used.name} is read)" for path, used in shadowed.items())
        )
        print(message)
        warnings.warn(message, RuntimeWarning)
    return moved
