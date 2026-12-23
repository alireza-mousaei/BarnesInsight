"""Recover per-video metrics and pool project summaries with source provenance."""
import os
from pathlib import Path, PureWindowsPath
import warnings

import pandas as pd

from output_files import same_file, write_csv
from project_config import VIDEO_EXTENSIONS
from workflow_state import existing_action, recorded_outputs_intact


def _path_name(value):
    return PureWindowsPath(value).name if "\\" in str(value) else Path(value).name


def read_indices(path):
    """Read the metric/value format without treating textual metrics as missing."""
    table = pd.read_csv(path, keep_default_na=False, dtype={"metric": str, "value": str})
    if list(table.columns) != ["metric", "value"] or table.empty:
        raise ValueError("Expected a nonempty metric,value indices CSV")
    if (table.metric.astype(str).str.strip().eq("").any()
            or table.metric.duplicated().any()):
        raise ValueError("Metric names must be nonempty and unique")
    result = {}
    for metric, value in table.itertuples(index=False, name=None):
        if str(value).strip() == "NaN":
            result[metric] = float("nan")  # How unavailable indices are written.
            continue
        try:
            result[metric] = pd.to_numeric(value) if str(value).strip() else value
        except (ValueError, TypeError):
            result[metric] = value
    return result


def legacy_analysis_complete(outputs):
    """Conservatively check older exports, which have no completion record."""
    try:
        indices = read_indices(outputs["indices"])
        start, end = int(indices["Experiment_start"]), int(indices["Experiment_end"])
        errors = ["Reference_error", "Working_error", "Repetitive_error"]
        timeline = pd.read_csv(outputs["event_timeline"])
        if (start < 0 or end < start or not set(["Frame", *errors]).issubset(timeline)
                or timeline.Frame.tolist() != list(range(start, end + 1))
                or any(float(timeline.iloc[-1][key]) != float(indices[key]) for key in errors)):
            return False
        columns = pd.read_csv(outputs["merged"], nrows=0).columns
        if not {"Frame", "Cluster", "Center_X", "Center_Y", "Radius"}.issubset(columns):
            return False
        frames = set()
        for chunk in pd.read_csv(outputs["merged"], usecols=["Frame"], chunksize=100000):
            frames.update(chunk.Frame)
        return frames == set(range(start, end + 1))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def _full_path(value, root):
    value = str(value)
    # Preserve paths recorded on another operating system.
    if PureWindowsPath(value).is_absolute():
        return value
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (root / path).resolve())


def _configured_videos(root):
    config = root / "video_config.csv"
    if not config.is_file():
        return []
    try:
        table = pd.read_csv(config, keep_default_na=False, dtype=str)
        if "video" not in table and "file_name" in table:
            table = table.rename(columns={"file_name": "video"})
        if "video" not in table:
            raise ValueError("Missing video column")
        return [_full_path(value, root) for value in table.video if str(value).strip()]
    except (OSError, ValueError) as exc:
        warnings.warn(f"Could not read video paths from {config}: {exc}", UserWarning)
        return []


def _video_for_indices(path, configured, root=None):
    base = path.name[:-len("_indices.csv")]
    matches = [value for value in configured
               if "\\" not in str(value) and Path(value).with_suffix("") == path.with_name(base)]
    if len(matches) == 1:
        return matches[0]
    if root is not None and path.parent == root:
        # Outputs are saved in the project folder, wherever the video is stored.
        matches = [value for value in configured
                   if PureWindowsPath(value).stem.casefold() == base.casefold()]
        if len(matches) == 1:
            return matches[0]
    candidates = sorted(p for p in path.parent.iterdir()
                        if p.is_file() and p.stem == base and p.suffix.lower() in VIDEO_EXTENSIONS)
    if len(candidates) == 1:
        return str(candidates[0].resolve())
    if len(candidates) > 1:
        warnings.warn(f"Ambiguous video extension for {path}; retaining the extensionless path", UserWarning)
    return str(path.with_name(base).resolve())


def compile_indices_csv(path, *, output_path=None, recursive=False, on_existing=None):
    """Write all_indices.csv from available *_indices.csv, without running analysis.

    Reads the indices files in the project folder (where analysis saves them)
    and, for projects analysed by older versions, beside the videos listed in
    the project's video_config.csv when the project folder has none.
    Resume rebuilds the table from current inputs, avoiding duplicate rows.
    Invalid files are reported and skipped. No valid inputs leave the output intact.
    """
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    destination = Path(output_path).expanduser().resolve() if output_path else root / "all_indices.csv"
    action = existing_action(destination.exists(), on_existing, label=str(destination))
    if action == "skip":
        return pd.read_csv(destination, keep_default_na=False, dtype={"file_name": str, "video_path": str})
    configured = _configured_videos(root)
    paths = set(root.rglob("*_indices.csv") if recursive else root.glob("*_indices.csv"))
    for video in configured:
        if os.name != "nt" and "\\" in str(video) and PureWindowsPath(video).is_absolute():
            continue
        source = Path(video)
        candidate = source.with_name(source.stem + "_indices.csv")
        if candidate.is_file() and not (root / candidate.name).is_file():
            paths.add(candidate.resolve())
    paths = {p.resolve() for p in paths}
    if destination.name not in {"all_indices.csv", "master_indices.csv"} and any(
            same_file(p, destination) for p in paths):
        raise ValueError("The combined output must not overwrite a per-video indices file")
    rows = []
    for source in sorted(paths):
        if source.name in {"all_indices.csv", "master_indices.csv"} or same_file(source, destination):
            continue
        try:
            state = source.with_name(source.name[:-len("_indices.csv")] + "_analysis_state.json")
            if state.exists() and not recorded_outputs_intact(state, [source]):
                raise ValueError("Analysis is incomplete or its outputs have changed; resume analysis first")
            indices = read_indices(source)
            video = _video_for_indices(source, configured, root)
            rows.append(indices | {"file_name": _path_name(video), "video_path": video,
                                   "indices_file": str(source.resolve())})
        except (OSError, ValueError) as exc:
            warnings.warn(f"Skipping indices file {source}: {exc}", UserWarning)
    result = pd.DataFrame(rows)
    if not result.empty:
        leading = ["file_name", "video_path", "indices_file"]
        result = result[leading + [name for name in result if name not in leading]]
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_csv(result, destination, index=False, na_rep="NaN")
    return result


def combine_all_indices_csv(base_dir, *, output_path=None, on_existing=None):
    """Recursively write master_indices.csv; file_name identifies the full video path.

    Keep a row for each project/video pair, even when projects share a source video.
    Resume rebuilds rather than appends. Source summaries are never modified.
    """
    root = Path(base_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    destination = Path(output_path).expanduser().resolve() if output_path else root / "master_indices.csv"
    action = existing_action(destination.exists(), on_existing, label=str(destination))
    if action == "skip":
        return pd.read_csv(destination, keep_default_na=False, dtype={"file_name": str, "video_path": str})
    tables = []
    if destination.name == "all_indices.csv":
        raise ValueError("The master output must be distinct from project all_indices.csv summaries")
    for source in sorted(root.rglob("all_indices.csv")):
        if same_file(source, destination):
            continue
        try:
            table = pd.read_csv(source, keep_default_na=False, dtype={"file_name": str, "video_path": str})
            if table.empty or "file_name" not in table:
                raise ValueError("Expected a nonempty project summary with file_name")
            configured = _configured_videos(source.parent)
            videos = []
            for _, row in table.iterrows():
                name = str(row["file_name"])
                recorded = str(row.get("video_path", "")).strip()
                matches = [p for p in configured if _path_name(p) == name]
                if not recorded and len(matches) > 1:
                    raise ValueError(f"Ambiguous configured video path for {name}")
                value = recorded or (matches[0] if len(matches) == 1 else name)
                if not value.strip():
                    raise ValueError("Empty video name")
                videos.append(_full_path(value, source.parent))
            table["video_name"] = [_path_name(p) for p in videos]
            table["file_name"] = videos
            table["video_path"] = videos
            table["source_path"] = str(source.parent)
            table["source_all_indices_csv"] = str(source)
            tables.append(table)
        except (OSError, ValueError) as exc:
            warnings.warn(f"Skipping project summary {source}: {exc}", UserWarning)
    result = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if not result.empty:
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_csv(result, destination, index=False, na_rep="NaN")
    return result
