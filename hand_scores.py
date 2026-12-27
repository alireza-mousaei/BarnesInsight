"""Hand scores used to check and tune the analysis settings.

``hand_scores.csv`` has one row per video. It can be typed in, or filled by the
annotation window (``workflow.annotate_errors``), which also saves every marked
visit beside it in ``hand_scores_visits.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import workflow
from output_files import write_csv
from project_config import video_name_key

FOLDER = "parameter_screen"
ERROR_COUNTS = ("Reference_error", "Working_error", "Repetitive_error")
MEASURES = ERROR_COUNTS + (
    "Total_errors", "Time_to_find_escape_box", "Time_interacting_with_escape_box",
    "Time_interacting_with_non_escape_holes", "First_hole_angle_deviation",
)
TEMPLATE_MEASURES = ERROR_COUNTS + ("Time_to_find_escape_box",)
NEVER = {"never", "none", "not found"}
VISIT_COLUMNS = ["video", "Frame", "Trial_time_seconds", "Hole", "X", "Y", "Counted_as"]


def hand_scores_path(project_dir) -> Path:
    """Where a project's hand scores are kept: ``<project>/parameter_screen/hand_scores.csv``."""
    return Path(project_dir) / FOLDER / "hand_scores.csv"


def visits_path(scores_path) -> Path:
    """The file with the marked visits behind a hand-score file: ``<name>_visits.csv`` beside it."""
    scores_path = Path(scores_path)
    return scores_path.with_name(f"{scores_path.stem}_visits.csv")


def write_hand_score_template(project_dir, path=None) -> Path:
    """Write a CSV with one row per project video, ready to fill in. Never overwrites."""
    path = hand_scores_path(project_dir) if path is None else Path(path)
    if path.exists():
        return path
    videos = workflow.load_video_config(Path(project_dir), write_back=False)["video"]
    table = pd.DataFrame({"video": [Path(video).name for video in videos], "animal": ""})
    for name in TEMPLATE_MEASURES:
        table[name] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(table, path, index=False)
    return path


def _read_text_table(path) -> tuple[pd.DataFrame, str]:
    """The file's cells as text, and its separator.

    Spreadsheets write ``;`` between cells where ``,`` is the decimal mark.
    """
    with open(path, encoding="utf-8-sig") as file:
        header = file.readline()
    separator = max(",;\t", key=header.count)
    table = pd.read_csv(path, dtype=str, keep_default_na=False, sep=separator, encoding="utf-8-sig")
    table.columns = [str(column).strip() for column in table.columns]
    if "video" not in table:
        raise ValueError(f"{path} needs a 'video' column")
    return table, separator


def load_hand_scores(path) -> pd.DataFrame:
    """Read the hand scores, indexed by video name without extension.

    Blank cells were not scored and are left out of the comparison. ``never``
    means that the mouse never did it (such as never visiting the escape hole)
    and is read as infinity. Rows with no scores are dropped.
    """
    table, separator = _read_text_table(path)
    names = [name for name in MEASURES if name in table]
    if not names:
        raise ValueError(f"{path} needs at least one of these columns: {', '.join(MEASURES)}")
    other = set(table.columns) - {"video", "animal", *names}
    if other:
        print(f"Columns not used: {', '.join(sorted(other))}")

    def number(text, row, column):
        text = str(text).strip()
        if not text:
            return np.nan
        if text.lower() in NEVER:
            if column in ERROR_COUNTS + ("Total_errors",):
                raise ValueError(f"{row}, {column}: write 0 for no errors, or leave it blank if not scored")
            return np.inf
        try:
            value = float(text if separator == "," else text.replace(",", "."))
        except ValueError:
            raise ValueError(f"{row}, {column}: '{text}' is not a number, 'never' or blank") from None
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{row}, {column}: '{text}' must be 0 or more, 'never' or blank")
        return value

    videos = [Path(str(video).strip()).stem for video in table["video"]]
    hand = pd.DataFrame(
        {name: [number(text, video, name) for text, video in zip(table[name], videos)] for name in names},
        index=pd.Index(videos, name="video"),
    )
    animal = table["animal"].str.strip().tolist() if "animal" in table else [""] * len(table)
    hand["animal"] = [value or video for value, video in zip(animal, videos)]
    hand = hand[hand[names].notna().any(axis=1)]
    if hand.empty:
        raise ValueError(f"No hand scores have been entered in {path} yet")
    if "" in hand.index:
        raise ValueError(f"A row in {path} has scores but no video name")
    if hand.index.has_duplicates:
        raise ValueError(f"Listed more than once: {', '.join(hand.index[hand.index.duplicated()])}")
    return hand.dropna(axis=1, how="all")


def scored_videos(path) -> set[str]:
    """Keys (see ``video_name_key``) of the videos that already have a score in the file."""
    if not Path(path).exists():
        return set()
    table, _separator = _read_text_table(path)
    names = [name for name in MEASURES if name in table]
    filled = table[names].apply(lambda column: column.str.strip() != "").any(axis=1)
    return {video_name_key(video.strip()) for video in table.loc[filled, "video"]}


def save_hand_score(path, video, scores: dict) -> None:
    """Fill in one video's row, keeping every other cell of the file as it is.

    *scores* maps measures to numbers, with infinity for ``never``. A missing
    row or column is added. An existing ``Total_errors`` entry is updated, so
    it cannot contradict the new counts.
    """
    path = Path(path)
    table, separator = _read_text_table(path)
    keys = [video_name_key(name.strip()) for name in table["video"]]
    key = video_name_key(video)
    if key not in keys:
        table.loc[len(table)] = ""
        table.loc[len(table) - 1, "video"] = Path(video).name
        keys.append(key)
    row = keys.index(key)
    if "Total_errors" in table and table.loc[row, "Total_errors"].strip():
        scores = scores | {"Total_errors": sum(scores[name] for name in ERROR_COUNTS)}
    for name, value in scores.items():
        if name not in table:
            table[name] = ""
        text = "never" if np.isinf(value) else f"{round(float(value), 2):g}"
        table.loc[row, name] = text if separator == "," else text.replace(".", ",")
    # Excel needs the byte-order mark to read accented names, so keep it if it was there.
    marked = path.read_bytes().startswith(b"\xef\xbb\xbf")
    write_csv(table, path, index=False, sep=separator, encoding="utf-8-sig" if marked else "utf-8")


def load_visits(path, video) -> pd.DataFrame:
    """One video's saved visits, in order; empty if none were saved."""
    if not Path(path).exists():
        return pd.DataFrame(columns=VISIT_COLUMNS)
    table = pd.read_csv(path)
    mine = [video_name_key(name) == video_name_key(video) for name in table["video"]]
    return table[mine].reset_index(drop=True)


def save_visits(path, video, visits: pd.DataFrame) -> None:
    """Replace one video's visits and keep those of the other videos."""
    path = Path(path)
    tables = [visits.assign(video=Path(video).name)[VISIT_COLUMNS]]
    if path.exists():
        table = pd.read_csv(path)
        others = [video_name_key(name) != video_name_key(video) for name in table["video"]]
        tables.insert(0, table[others])
    write_csv(pd.concat([table for table in tables if len(table)] or tables[-1:]), path, index=False)
