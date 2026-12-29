"""Screen BarnesInsight's visit-scoring settings against hand-scored videos.

Used by ``Parameter_screen.ipynb``. The result can help you choose settings, but
it should not decide them: it shows which values agree best with one set of hand
scores, and human judgment can itself be biased and can drift within a video.

Each video goes through the normal pipeline (``recognize_maze_and_process``)
once, in a temporary folder, and its tracking and maze tables are kept from the
point where the five settings come in. Every combination of settings is then
scored from those tables with the toolkit's own cleaning functions. ``Trial.check``
compares such a score with ``barnes_maze.calculate_indices``. Nothing in the
project is changed.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import itertools
import json
import tempfile
from ast import literal_eval
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from scipy.stats import t as student_t
from tqdm.auto import tqdm

import barnes_maze as bm
import maze_plane
import workflow
from hand_scores import ERROR_COUNTS, MEASURES, load_hand_scores, write_hand_score_template
from maze_geometry import ellipse_contains
from project_config import escaped_flag, get_toolkit_version, validate_analysis_config

# Slowest to change first: neighboring combinations then share most of their work.
PARAMETERS = (
    "hotspot_radius", "critical_angle", "smoothing_window_seconds", "max_gap_seconds", "min_visit_seconds",
)
UNITS = {
    "hotspot_radius": "px", "critical_angle": "°", "smoothing_window_seconds": "s",
    "max_gap_seconds": "s", "min_visit_seconds": "s",
}
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MEASURE_COLORS = dict(zip(ERROR_COUNTS + ("Total_errors",), (BLUE, ORANGE, AQUA, YELLOW)))
MISMATCH_CMAP = LinearSegmentedColormap.from_list(
    "mismatch", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)


# ---------------------------------------------------------------------------
# Values to test
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Range:
    """Evenly spaced values from ``start`` to ``stop``, both included when the step fits."""

    start: float
    stop: float
    step: float


def expand_values(spec) -> list[float]:
    """The sorted values described by a :class:`Range`, or a list with duplicates removed."""
    if isinstance(spec, Range):
        if spec.step <= 0 or spec.stop < spec.start:
            raise ValueError("a range needs a step above 0 and an end that is not below its start")
        count = int(np.floor((spec.stop - spec.start) / spec.step + 1e-9)) + 1
        if count > 1000:
            raise ValueError("this step gives more than 1000 values")
        values = [spec.start + i * spec.step for i in range(count)]
    else:
        values = [float(value) for value in spec]
    if not values:
        raise ValueError("enter at least one value")
    return sorted({round(float(value), 6) for value in values})


def make_grid(specs: dict, config: dict) -> dict[str, list[float]]:
    """Expand and validate the values to test for all five settings."""
    unknown = set(specs) - set(PARAMETERS)
    missing = set(PARAMETERS) - set(specs)
    if unknown or missing:
        raise ValueError(f"Give values for exactly these settings: {', '.join(PARAMETERS)}")
    grid = {}
    for name in PARAMETERS:
        try:
            grid[name] = expand_values(specs[name])
            for value in grid[name]:
                validate_analysis_config(config | {name: value})
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
    return grid


def load_config(project_dir) -> dict:
    """The project's settings, without creating a settings file in a folder that has none."""
    path = Path(project_dir) / workflow.CONFIG_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Is PROJECT_DIR a BarnesInsight project folder?")
    return workflow.load_project_config(Path(project_dir))


def current_settings(config: dict) -> dict[str, float]:
    """The project's own values of the five settings."""
    return {name: float(config[name]) for name in PARAMETERS}


def every_combination(grid: dict) -> pd.DataFrame:
    """All combinations of the values, one per row."""
    return pd.DataFrame(itertools.product(*(grid[name] for name in PARAMETERS)), columns=list(PARAMETERS))


def one_at_a_time(grid: dict, current: dict) -> pd.DataFrame:
    """Change one setting at a time and keep the others at their current values.

    ``Changed`` names the setting that varies. Its current value is always included.
    """
    rows = [
        {**current, name: value, "Changed": name}
        for name in PARAMETERS
        for value in sorted({*grid[name], round(current[name], 6)})
    ]
    return pd.DataFrame(rows, columns=[*PARAMETERS, "Changed"])


class ValueForm:
    """A form asking for a range and step, or a list of values, for each setting."""

    def __init__(self, specs: dict, config: dict):
        import ipywidgets as widgets

        self.config = config
        make_grid(specs, config)
        current = current_settings(config)
        self._rows, lines = {}, []
        for name in PARAMETERS:
            spec, values = specs[name], expand_values(specs[name])
            is_range = isinstance(spec, Range)
            step = spec.step if is_range else (values[1] - values[0] if len(values) > 1 else 1.0)
            small = widgets.Layout(width="125px")
            row = dict(
                mode=widgets.Dropdown(options=["Range and step", "List of values"],
                                      value="Range and step" if is_range else "List of values",
                                      layout=widgets.Layout(width="140px")),
                start=widgets.FloatText(spec.start if is_range else values[0], description="From",
                                        layout=small, style={"description_width": "40px"}),
                stop=widgets.FloatText(spec.stop if is_range else values[-1], description="to",
                                       layout=small, style={"description_width": "40px"}),
                step=widgets.FloatText(round(step, 6), description="step", layout=small,
                                       style={"description_width": "40px"}),
                text=widgets.Text(", ".join(f"{v:g}" for v in values), layout=widgets.Layout(width="381px"),
                                  placeholder="for example 0.2, 0.4, 0.8"),
                preview=widgets.HTML(),
            )
            self._rows[name] = row
            label = widgets.HTML(f"<b>{name}</b> ({UNITS[name]})<br>now {current[name]:g}",
                                 layout=widgets.Layout(width="225px"))
            lines.append(widgets.HBox([label, *row.values()], layout=widgets.Layout(align_items="center")))
            for key in ("mode", "start", "stop", "step", "text"):
                row[key].observe(self._refresh, names="value")
        self._total = widgets.HTML()
        self._box = widgets.VBox([*lines, self._total])
        self._refresh()

    def _spec(self, name):
        row = self._rows[name]
        if row["mode"].value == "Range and step":
            return Range(row["start"].value, row["stop"].value, row["step"].value)
        return [float(part) for part in row["text"].value.replace(";", ",").split(",") if part.strip()]

    @property
    def grid(self) -> dict[str, list[float]]:
        """The values now in the form. Raises ``ValueError`` if an entry cannot be used."""
        specs = {}
        for name in PARAMETERS:
            try:
                specs[name] = self._spec(name)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from None
        return make_grid(specs, self.config)

    def _refresh(self, _change=None):
        for name, row in self._rows.items():
            ranged = row["mode"].value == "Range and step"
            for key in ("start", "stop", "step"):
                row[key].layout.display = None if ranged else "none"
            row["text"].layout.display = "none" if ranged else None
            try:
                values = expand_values(self._spec(name))
                shown = [f"{value:g}" for value in values]
                shown = shown if len(shown) <= 9 else [*shown[:4], "…", *shown[-4:]]
                row["preview"].value = f"&nbsp;{len(values)} values: {', '.join(shown)}"
            except ValueError as exc:
                row["preview"].value = f"&nbsp;<b>Not usable:</b> {exc}"
        try:
            grid = self.grid
            total = np.prod([len(values) for values in grid.values()], dtype=np.int64)
            single = len(one_at_a_time(grid, current_settings(self.config)))
            self._total.value = (f"<b>One at a time: {single:,} runs per video. "
                                 f"Every combination: {total:,} runs per video.</b>")
        except ValueError as exc:
            self._total.value = f"<b>Fix before continuing:</b> {exc}"

    def _ipython_display_(self):
        from IPython.display import display

        display(self._box)


def ask_for_values(specs: dict, config: dict) -> ValueForm:
    """Show the form, filled in with *specs*. Read the answer later from ``.grid``."""
    return ValueForm(specs, config)


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

def _runs(flags) -> list[tuple[int, int]]:
    """Start and stop (exclusive) positions of each run of ones."""
    changes = np.diff(np.r_[0, np.asarray(flags, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist()))


@dataclass
class Trial:
    """One video's tracking and maze, ready to be scored with any of the five settings."""

    name: str
    start: int
    end: int
    escape_hole: int
    holes: int
    timing: object
    template: pd.DataFrame
    centroids: pd.DataFrame
    scoring: dict
    _cache: dict = field(default_factory=dict, repr=False)
    _visits: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.frames = np.arange(self.start, self.end + 1, dtype=np.int64)
        self.times = self.timing.seconds_at_frame(self.frames)
        self.end_times = bm._frame_end_times(self.frames, self.times, self.timing)
        merged = self._merged(current_settings(workflow.load_default_config()))
        rows = self.holes + 1  # The platform ('main_maze') comes last on every frame.
        self.tracked = merged["Frame"].to_numpy()[::rows] - self.start
        clusters = merged["Cluster"].to_numpy()
        if len(merged) != rows * len(self.tracked) or list(clusters[:self.holes]) != list(range(self.holes)):
            raise RuntimeError(f"{self.name}: unexpected layout of the maze table")
        self.angle, self.distance = (np.full((len(self.frames), self.holes), np.nan) for _ in range(2))
        for target, column in ((self.angle, "Body_angle"), (self.distance, "Anterior_dist")):
            target[self.tracked] = merged[column].to_numpy(dtype=float).reshape(-1, rows)[:, :self.holes]

    @property
    def seconds(self) -> float:
        return float(self.timing.elapsed(self.start, self.end))

    def _merged(self, settings) -> pd.DataFrame:
        return bm.merge_and_calculate_distances(
            maze_plane.expand_template(self.template, self.frames), self.centroids, self.start, self.end,
            hotspot_radius=settings["hotspot_radius"], critical_angle=settings["critical_angle"],
            smoothing_window_seconds=settings["smoothing_window_seconds"], timing=self.timing,
        )

    def _remember(self, kind, key, build):
        """Keep only the latest value of each kind: combinations are ordered to reuse it."""
        if kind not in self._cache or self._cache[kind][0] != key:
            self._cache[kind] = (key, build())
        return self._cache[kind][1]

    def _inside(self, hotspot):
        """Whether the anterior centroid lies in each hole's zone, on every tracked frame."""
        holes = self.template.iloc[:self.holes]
        geometry = holes.iloc[np.tile(np.arange(self.holes), len(self.tracked))]
        anterior = self.centroids.set_index("Frame")[["Anterior_X", "Anterior_Y"]]
        points = anterior.loc[self.frames[self.tracked]].to_numpy(dtype=float).repeat(self.holes, axis=0)
        return ellipse_contains(points, geometry, proportional_padding=hotspot).reshape(-1, self.holes)

    def _smoothed(self, hotspot, angle, window):
        """Each approached hole's smoothed trace over the whole trial."""
        near = self._remember("inside", hotspot, lambda: self._inside(hotspot))
        raw = near & (self.angle[self.tracked] < angle)
        traces = {}
        for hole in np.flatnonzero(raw.any(axis=0)).tolist():
            trace = np.zeros(len(self.frames), dtype=int)
            trace[self.tracked] = bm._centered_time_smooth(
                raw[:, hole].astype(np.int64), self.times[self.tracked], window,
            )
            traces[hole] = trace
        return traces

    def visits(self, settings) -> list[tuple[int, int, int]]:
        """``(hole, first position, position after the last)`` of each visit, in order."""
        hotspot, angle, window, max_gap, min_visit = (settings[name] for name in PARAMETERS)
        smoothed = self._remember(
            "smoothed", (hotspot, angle, window), lambda: self._smoothed(hotspot, angle, window))
        filled = self._remember("filled", (hotspot, angle, window, max_gap), lambda: {
            hole: bm._fill_short_gaps_seconds(trace, self.times, self.end_times, max_gap)
            for hole, trace in smoothed.items()})
        traces = {hole: bm._remove_short_events_seconds(trace, self.times, self.end_times, min_visit)
                  for hole, trace in filled.items()}
        traces = {hole: trace for hole, trace in traces.items() if trace.any()}
        # Different settings often give identical traces, so keep the visits found in each.
        key = (min_visit, *traces, hashlib.sha256(b"".join(map(np.ndarray.tobytes, traces.values()))).digest())
        if key not in self._visits:
            self._visits[key] = self._separate(traces, min_visit)
        return self._visits[key]

    def _separate(self, traces, min_visit):
        """Give each frame to one hole, as ``calculate_indices`` does, and list the visits."""
        if not traces:
            return []
        holes, values = np.array(list(traces)), np.column_stack(list(traces.values()))
        busy = np.flatnonzero(values.sum(axis=1) > 1)
        shared = values[busy].any(axis=0)  # The other holes never compete, so nothing changes for them.
        if len(busy):
            rivals = holes[shared]
            candidates = pd.DataFrame(values[:, shared], index=self.frames, columns=rivals)
            poses = pd.DataFrame({
                "Frame": self.frames[busy].repeat(len(rivals)), "Cluster_num": np.tile(rivals, len(busy)),
                "Body_angle": self.angle[np.ix_(busy, rivals)].ravel(),
                "Anterior_dist": self.distance[np.ix_(busy, rivals)].ravel(),
            })
            final, _ties = bm._resolve_hole_overlaps(candidates, poses)
            for hole in rivals:
                final[hole] = bm._remove_short_events_seconds(
                    final[hole].to_numpy(dtype=int), self.times, self.end_times, min_visit)
            values[:, shared] = bm._rejoin_split_visits(final, candidates).to_numpy()
        found = [(int(hole), *run) for hole, trace in zip(holes, values.T) for run in _runs(trace)]
        return sorted(found, key=lambda visit: visit[1])

    def score(self, settings) -> dict[str, float]:
        """The measures compared with the hand scores, unrounded."""
        visits = self.visits(settings)
        found = next((i for i, visit in enumerate(visits) if visit[0] == self.escape_hole), None)
        kinds = bm.classify_visits([hole for hole, _first, _stop in visits], self.escape_hole)
        errors = {name: kinds.count(name) for name in ERROR_COUNTS}
        length = {visit: float(self.end_times[visit[2] - 1] - self.times[visit[1]]) for visit in visits}
        at_escape = sum(value for visit, value in length.items() if visit[0] == self.escape_hole)
        steps = abs(visits[0][0] - self.escape_hole) % self.holes if visits else np.nan
        return errors | {
            "Total_errors": sum(errors.values()),
            "Time_to_find_escape_box": (
                np.nan if found is None
                else float(self.timing.elapsed(self.start, self.start + visits[found][1]))),
            "Time_interacting_with_escape_box": at_escape,
            "Time_interacting_with_non_escape_holes": sum(length.values()) - at_escape,
            "First_hole_angle_deviation": 360.0 / self.holes * min(steps, self.holes - steps),
        }

    def _compare(self, settings, indices) -> None:
        ours = self.score(settings)
        for name in MEASURES:
            if name == "Total_errors":
                continue
            limit = 0 if name in ERROR_COUNTS else 0.0051 if name.startswith("First") else 0.0501
            theirs = float(indices[name])
            same = np.isnan(ours[name]) if np.isnan(theirs) else abs(ours[name] - theirs) <= limit
            if not same:
                raise RuntimeError(
                    f"{self.name}: {name} is {ours[name]} here but {theirs} in BarnesInsight, with "
                    f"{settings}. Do not use these results; the toolkit may have changed."
                )

    def check(self, settings) -> None:
        """Raise ``RuntimeError`` unless the toolkit itself gives the same scores."""
        _table, indices = bm.calculate_indices(
            self._merged(settings), self.escape_hole, self.start, self.end, timing=self.timing,
            min_visit_seconds=settings["min_visit_seconds"], max_gap_seconds=settings["max_gap_seconds"],
            **self.scoring,
        )
        self._compare(settings, indices)


def _load_trial(project_dir: Path, row, config: dict) -> Trial:
    video = project_dir / row["video"]  # An absolute path stays as it is.
    tracking = workflow._resolve_dlc_path(
        video, config["DLC_suffix"], row.get("dlc_file") or None, folder=project_dir)
    coordinates = row["escape_box_coordinates"]
    captured = {}

    def capture(name):
        original = getattr(bm, name)

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            captured[name] = inspect.signature(original).bind(*args, **kwargs).arguments
            return original(*args, **kwargs)

        return mock.patch.object(bm, name, wrapper)

    with (tempfile.TemporaryDirectory() as folder,
          capture("merge_and_calculate_distances"), capture("calculate_indices")):
        *_tables, indices = workflow.recognize_maze_and_process(
            str(video), config,
            None if pd.isna(row["start_frame"]) else row["start_frame"],
            None if pd.isna(row["end_frame"]) else row["end_frame"],
            literal_eval(coordinates) if isinstance(coordinates, str) else coordinates,
            dlc_file=str(tracking),
            maze_file=str(workflow.project_maze_json(project_dir, video, adopt=False)),
            escaped=escaped_flag(row.get("escaped")), output_dir=folder, on_existing="overwrite",
        )
    tables, scoring = captured["merge_and_calculate_distances"], captured["calculate_indices"]
    geometry = tables["maze_df"]
    trial = Trial(
        name=video.stem, start=int(tables["start_frame"]), end=int(tables["end_frame"]),
        escape_hole=int(scoring["escape_box_cluster"]), holes=int(scoring["num_of_holes"]),
        timing=tables["timing"], centroids=tables["centroids_df"].reset_index(drop=True),
        template=geometry[geometry["Frame"] == geometry["Frame"].iloc[0]]
        .drop(columns="Frame").reset_index(drop=True),
        scoring={name: scoring[name] for name in ("fps", "num_of_holes", "max_trial_duration")},
    )
    trial._compare(current_settings(config), indices)
    return trial


def load_trials(project_dir, hand: pd.DataFrame, config: dict) -> list[Trial]:
    """Run the pipeline once for each hand-scored video and keep what the screen needs.

    Checks that the project's current settings give the same scores here as in
    the toolkit. Outputs go to a temporary folder that is deleted afterwards.
    """
    project_dir = Path(project_dir).resolve()
    videos = workflow.load_video_config(project_dir, write_back=False)
    videos.index = [Path(video).stem for video in videos["video"]]
    unknown = [name for name in hand.index if name not in videos.index]
    if unknown:
        raise ValueError(f"Hand-scored but not in this project's video_config.csv: {', '.join(unknown)}")
    trials, problems = [], []
    for name in tqdm(hand.index, desc="Preparing videos", unit="video"):
        try:
            trials.append(_load_trial(project_dir, videos.loc[name], config))
        except RuntimeError:
            raise
        except Exception as exc:
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
    if problems:
        raise ValueError("These videos cannot be scored yet. Fix them, or clear their row in the hand "
                         "scores:\n- " + "\n- ".join(problems))
    return trials


def trial_overview(trials: list[Trial], config: dict) -> pd.DataFrame:
    """Sizes that help to choose a range for ``hotspot_radius``."""
    rows = []
    for trial in trials:
        holes, platform = trial.template.iloc[:trial.holes], trial.template.iloc[-1]
        centers = holes[["Center_X", "Center_Y"]].to_numpy(dtype=float)
        apart = np.linalg.norm(centers - np.roll(centers, 1, axis=0), axis=1)
        radius = holes[["Ellipse_radius_1", "Ellipse_radius_2"]].to_numpy(dtype=float).max(axis=1)
        gap = apart - radius - np.roll(radius, 1)
        row = {
            "video": trial.name, "Trial (s)": round(trial.seconds, 1),
            "Frames per second": round((len(trial.frames) - 1) / trial.seconds, 1) if trial.seconds else np.nan,
            "Platform radius (px)": round(float(platform["Radius"]), 1),
            "Hole radius (px)": round(float(np.median(radius)), 1),
            "Zones of neighbors meet at hotspot (px)": round(float(np.median(gap)) / 2, 1),
        }
        if config.get("physical_maze_diameter"):
            row["1 px (cm)"] = round(config["physical_maze_diameter"] / (2 * float(platform["Radius"])), 4)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("video")
    radii = table["Platform radius (px)"]
    if radii.max() > 1.1 * radii.min():
        print(f"Note: the platform radius ranges from {radii.min():g} to {radii.max():g} px, so the same "
              "hotspot_radius is a different real distance in different videos.")
    return table


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

class Screen:
    """Scores of every tested combination on every video, compared with the hand scores.

    ``mismatch`` has one row per combination and one column per video. For each
    measure, the difference from the hand score is divided by how much the hand
    scores vary between videos (their standard deviation, or 1 if that is
    larger), and these are averaged with ``weights``. 0 is perfect agreement.
    """

    def __init__(self, trials, settings: pd.DataFrame, hand, current, *, weights=None):
        self.trials, self.settings, self.current = trials, settings.reset_index(drop=True), current
        self.names = [trial.name for trial in trials]
        self.hand = hand.loc[self.names]
        self.measures = [name for name in MEASURES if name in hand]
        weights = dict.fromkeys(self.measures, 1.0) | (weights or {})
        if set(weights) != set(self.measures) or min(weights.values()) < 0 or not sum(weights.values()):
            raise ValueError(f"weights must be 0 or more, for measures among: {', '.join(self.measures)}")
        self.weights = np.array([weights[name] for name in self.measures], dtype=float)

        combinations = self.settings[list(PARAMETERS)].to_dict("records")
        self.tool = np.empty((len(combinations), len(trials), len(self.measures)))
        with tqdm(total=len(combinations) * len(trials), desc="Scoring", unit="run") as progress:
            for v, trial in enumerate(trials):
                for c, combination in enumerate(combinations):
                    scores = trial.score(combination)
                    self.tool[c, v] = [scores[name] for name in self.measures]
                    if c % 25 == 24 or c + 1 == len(combinations):
                        progress.update(c % 25 + 1)
        now = np.array([[trial.score(current)[name] for name in self.measures] for trial in trials])
        self.now = self._never(now, np.isnan(now))
        self.tool = self._never(self.tool, np.isnan(self.tool))
        target = self.hand[self.measures].to_numpy(dtype=float)
        self.target = self._never(target, np.isinf(target))
        self.spread = np.maximum(np.nan_to_num(np.nanstd(self.target, axis=0)), 1.0)
        self.mismatch = self._mismatch(self.tool)
        self.mismatch_now = self._mismatch(self.now)

    def _never(self, values, missing):
        """Score 'never' as the largest possible value: the trial's length, or 180 degrees."""
        largest = np.array([[180.0 if name.startswith("First") else trial.seconds for name in self.measures]
                            for trial in self.trials])
        return np.where(missing, largest, values)

    def _mismatch(self, tool):
        off = np.abs(tool - self.target) / self.spread
        weights = np.where(np.isfinite(self.target), self.weights, 0.0)
        total = weights.sum(axis=1)
        return np.where(total > 0, np.nansum(off * weights, axis=-1) / np.where(total > 0, total, 1), np.nan)

    @functools.cached_property
    def _far_from_current(self):
        """How many tested values each combination lies from the current settings, in total."""
        steps = 0.0
        for name in PARAMETERS:
            values = np.array(sorted({*self.settings[name], self.current[name]}))
            steps = steps + np.abs(np.searchsorted(values, self.settings[name])
                                   - np.searchsorted(values, self.current[name]))
        return np.asarray(steps, dtype=float)

    def pick(self, videos=None) -> int:
        """The best combination on *videos* (all by default); ties go to the one nearest the current."""
        mismatch = self.mismatch if videos is None else self.mismatch[:, videos]
        return int(np.lexsort((self._far_from_current, np.round(np.nanmean(mismatch, axis=1), 9)))[0])

    @property
    def best(self) -> dict[str, float]:
        return {name: float(self.settings.loc[self.pick(), name]) for name in PARAMETERS}

    def check(self, settings=None) -> None:
        """Confirm with BarnesInsight's own scoring that *settings* (the best by default) score as here."""
        for trial in tqdm(self.trials, desc="Checking against BarnesInsight", unit="video"):
            trial.check(settings or self.best)

    def table(self) -> pd.DataFrame:
        """Every combination, best first, with its mean absolute difference for each measure."""
        result = self.settings.copy()
        result["Mismatch"] = np.nanmean(self.mismatch, axis=1)
        for m, name in enumerate(self.measures):
            off = np.abs(self.tool[..., m] - self.target[:, m])
            result[f"{name}: mean absolute difference"] = np.nanmean(off, axis=1)
        order = np.lexsort((self._far_from_current, np.round(result["Mismatch"], 9)))
        return result.iloc[order].reset_index(drop=True)

    def about_as_good(self) -> np.ndarray:
        """Combinations whose extra mismatch over the best is within one standard error across videos."""
        extra = self.mismatch - self.mismatch[self.pick()]
        count = np.isfinite(extra).sum(axis=1)
        error = (np.nanstd(extra, axis=1, ddof=1) / np.sqrt(count)) if len(self.trials) > 1 else 0.0
        return np.nanmean(extra, axis=1) <= error + 1e-9

    def summary(self) -> pd.DataFrame:
        """Current and best value of each setting, and how firmly these videos pin it down."""
        good, best, rows = self.settings[self.about_as_good()], self.best, []
        for name in PARAMETERS:
            tested, kept = np.unique(self.settings[name]), np.unique(good[name])
            if len(tested) == 1:
                note = "Only one value tested"
            elif len(kept) == len(tested):
                note = "Not pinned down: every tested value can do about as well"
            elif best[name] in (tested[0], tested[-1]):
                note = "Best value is at the edge of the tested range: consider widening it"
            else:
                note = ""
            rows.append({"Setting": name, "Current": self.current[name], "Best": best[name],
                         "Values that can do about as well": ", ".join(f"{value:g}" for value in kept),
                         "Note": note})
        return pd.DataFrame(rows).set_index("Setting")

    def leave_one_out(self) -> pd.DataFrame:
        """Pick settings without one animal, then test them on that animal's videos; repeat for all.

        This is the fair estimate of how well tuned settings do on new videos.
        """
        animals, rows = self.hand["animal"].to_numpy(), []
        if len(set(animals)) < 2:
            raise ValueError("Leaving one animal out needs hand scores from at least two animals")
        for animal in dict.fromkeys(animals):
            held_out = animals == animal
            chosen = self.pick(~held_out)
            for v in np.flatnonzero(held_out):
                rows.append({"video": self.names[v], "animal": animal,
                             "Current settings": self.mismatch_now[v],
                             "Tuned without this animal": self.mismatch[chosen, v],
                             **self.settings.loc[chosen, list(PARAMETERS)]})
        return pd.DataFrame(rows).set_index("video")

    def comparison(self) -> pd.DataFrame:
        """Hand, current and best scores of every video, with 'never' shown as text."""
        best, blocks = self.tool[self.pick()], {}
        for m, name in enumerate(self.measures):
            by_hand = self.hand[name].map(lambda value: "never" if np.isinf(value) else value)
            blocks |= {(name, "Hand"): by_hand.to_numpy(), (name, "Current"): self.now[:, m].round(1),
                       (name, "Best"): best[:, m].round(1)}
        blocks |= {("Mismatch", "Current"): self.mismatch_now.round(2),
                   ("Mismatch", "Best"): self.mismatch[self.pick()].round(2)}
        return pd.DataFrame(blocks, index=pd.Index(self.names, name="video"))

    def save(self, folder, name) -> None:
        """Save the ranked table and a record of what was tested."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(folder / f"{name}.csv", index=False)
        record = {
            "toolkit_version": get_toolkit_version(), "videos": self.names, "current_settings": self.current,
            "best_settings": self.best, "weights": dict(zip(self.measures, self.weights.tolist())),
            "values_tested": {key: np.unique(self.settings[key]).tolist() for key in PARAMETERS},
            "hand_scores": json.loads(self.hand.replace(np.inf, "never").to_json(orient="index")),
        }
        (folder / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def held_out_verdict(table: pd.DataFrame) -> str:
    """Say in words whether tuning helped on videos that were not used for it."""
    now, tuned = table["Current settings"], table["Tuned without this animal"]
    gain = (now - tuned).groupby(table["animal"]).mean()
    margin = student_t.ppf(0.975, len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
    text = (f"On videos left out of the tuning, the mismatch is {tuned.mean():.2f} with tuned settings and "
            f"{now.mean():.2f} with the current ones. It went down for {(gain > 0).sum()} of {len(gain)} animals. ")
    if gain.mean() > max(margin, 0):
        return text + "Tuning helped on videos it had not seen."
    if gain.mean() > 0:
        return text + "That gain is within the variation between animals, so it is not yet convincing."
    return text + "Tuning did not help on videos it had not seen: keep the current settings."


def yaml_lines(settings: dict) -> str:
    """The settings as lines for ``project_config.yaml``."""
    return "\n".join(f"{name}: {settings[name]:g}" for name in reversed(PARAMETERS))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _label(name):
    return f"{name} ({UNITS[name]})"


def _finish(figure, path):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return figure


def plot_one_at_a_time(screen: Screen, path=None):
    """Mismatch, and which way the error counts are off, as each setting changes alone."""
    counts = [name for name in ERROR_COUNTS if name in screen.measures] or (
        ["Total_errors"] if "Total_errors" in screen.measures else [])
    rows = 2 if counts else 1
    figure, axes = plt.subplots(rows, len(PARAMETERS), figsize=(16, 3.1 * rows + 0.6), sharey="row",
                                squeeze=False, layout="constrained")
    for column, name in enumerate(PARAMETERS):
        chosen = (screen.settings["Changed"] == name).to_numpy()
        x = screen.settings.loc[chosen, name].to_numpy()
        top = axes[0, column]
        top.plot(x, screen.mismatch[chosen], color="#c9c9c9", linewidth=0.8, zorder=1)
        top.plot(x, np.nanmean(screen.mismatch[chosen], axis=1), color=BLUE, linewidth=2, marker="o",
                 markersize=6, zorder=3)
        for row, m in ((1, screen.measures.index(count)) for count in counts):
            axes[row, column].plot(
                x, np.nanmean(screen.tool[chosen][..., m] - screen.target[:, m], axis=1), linewidth=2,
                marker="o", markersize=5, color=MEASURE_COLORS[screen.measures[m]],
                label=screen.measures[m].replace("_", " "))
        for ax in axes[:, column]:
            _style(ax)
            ax.axvline(screen.current[name], color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        axes[-1, column].set_xlabel(_label(name), color=INK, fontsize=10)
        if counts:
            axes[1, column].axhline(0, color=MUTED, linewidth=1)
    axes[0, 0].set_ylabel("Mismatch with hand scores", color=INK)
    axes[0, 0].set_ylim(bottom=0)
    if counts:
        axes[1, 0].set_ylabel("Errors: tool minus hand\n(mean per video)", color=INK)
        if len(counts) > 1:
            figure.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center",
                          ncols=len(counts), frameon=False)
    figure.suptitle("One setting changed at a time. Blue: mean of all videos; gray: each video; "
                    "dashed: current value", color=INK, fontsize=12)
    return _finish(figure, path)


def _lowest(screen, names):
    """The lowest mean mismatch at each value (or pair of values), over all other settings."""
    table = screen.settings[list(PARAMETERS)].assign(Mismatch=np.nanmean(screen.mismatch, axis=1))
    return table.groupby(names)["Mismatch"].min()


def plot_all_combinations(screen: Screen, path=None):
    """For each value: the lowest mismatch reachable, and the average over all other settings."""
    figure, axes = plt.subplots(1, len(PARAMETERS), figsize=(16, 3.7), sharey=True, layout="constrained")
    mean = np.nanmean(screen.mismatch, axis=1)
    for ax, name in zip(axes, PARAMETERS):
        average = pd.Series(mean).groupby(screen.settings[name]).mean()
        lowest = _lowest(screen, name)
        ax.plot(average.index, average, color=ORANGE, linewidth=2, marker="s", markersize=5,
                label="Average over the other settings")
        ax.plot(lowest.index, lowest, color=BLUE, linewidth=2, marker="o", markersize=6,
                label="Lowest reachable with the other settings")
        _style(ax)
        ax.axvline(screen.current[name], color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        ax.set_xlabel(_label(name), color=INK, fontsize=10)
    axes[0].set_ylabel("Mismatch with hand scores", color=INK)
    axes[0].set_ylim(bottom=0)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Every combination. A flat blue line means that the other settings can make up for "
                    "this one. Dashed: current value", color=INK, fontsize=12)
    return _finish(figure, path)


def plot_pairs(screen: Screen, path=None):
    """Lowest mismatch reachable for each pair of values, to show which settings trade off."""
    names = [name for name in PARAMETERS if screen.settings[name].nunique() > 1]
    if len(names) < 2:
        raise ValueError("At least two settings need more than one value")
    size, best = len(names) - 1, screen.best
    tables = {(row, column): _lowest(screen, [names[row + 1], names[column]]).unstack()
              for row in range(size) for column in range(row + 1)}
    low = min(table.to_numpy().min() for table in tables.values())
    high = max(max(table.to_numpy().max() for table in tables.values()), low + 1e-6)
    figure, axes = plt.subplots(size, size, figsize=(3.1 * size + 1.4, 2.7 * size + 0.6), squeeze=False,
                                layout="constrained")
    for (row, column), ax in np.ndenumerate(axes):
        if (row, column) not in tables:
            ax.set_visible(False)
            continue
        table, y, x = tables[row, column], names[row + 1], names[column]
        image = ax.imshow(table, origin="lower", aspect="auto", cmap=MISMATCH_CMAP, vmin=low, vmax=high)
        ax.set_xticks(range(table.shape[1]), [f"{value:g}" for value in table.columns])
        ax.set_yticks(range(table.shape[0]), [f"{value:g}" for value in table.index])
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            for i, label in enumerate(labels):
                label.set_visible(i % max(1, int(np.ceil(len(labels) / 8))) == 0)
        ax.set_xticks(np.arange(table.shape[1] - 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(table.shape[0] - 1) + 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", colors=MUTED, labelsize=8, length=0)
        ax.spines[:].set_visible(False)
        ax.plot(table.columns.get_loc(best[x]), table.index.get_loc(best[y]), marker="*", markersize=15,
                color="white", markeredgecolor=INK, markeredgewidth=1)
        if row == size - 1:
            ax.set_xlabel(_label(x), color=INK, fontsize=9)
        if column == 0:
            ax.set_ylabel(_label(y), color=INK, fontsize=9)
    bar = figure.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
    bar.set_label("Lowest mismatch reachable", color=INK)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    figure.suptitle("Pairs of settings (light is better, star: best combination).\n"
                    "A light diagonal band means that the two settings trade off", color=INK, fontsize=12)
    return _finish(figure, path)


def plot_agreement(screen: Screen, path=None):
    """Tool against hand for each measure, with the current and the best settings."""
    figure, axes = plt.subplots(1, len(screen.measures), figsize=(3.7 * len(screen.measures), 4.6),
                                squeeze=False, layout="constrained")
    best = screen.tool[screen.pick()]
    for m, (ax, name) in enumerate(zip(axes[0], screen.measures)):
        hand = screen.target[:, m]
        shown = np.isfinite(hand)
        top = 1.05 * max(1.0, hand[shown].max(), screen.now[shown, m].max(), best[shown, m].max())
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1, zorder=0)
        ax.scatter(hand[shown], screen.now[shown, m], s=70, facecolor="none", edgecolor=ORANGE,
                   linewidth=1.8, label="Current settings", zorder=2)
        ax.scatter(hand[shown], best[shown, m], s=34, color=BLUE, edgecolor="white", linewidth=0.8,
                   label="Best settings", zorder=3)
        _style(ax)
        ax.set(xlim=(-0.04 * top, top), ylim=(-0.04 * top, top), box_aspect=1)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5, integer=name in MEASURE_COLORS))
        ax.set_title(name.replace("_", " "), color=INK, fontsize=10)
        ax.set_xlabel("Hand score", color=INK)
    axes[0, 0].set_ylabel("BarnesInsight", color=INK)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Each point is a video; on the line, the tool and the hand score agree", color=INK, fontsize=12)
    return _finish(figure, path)
