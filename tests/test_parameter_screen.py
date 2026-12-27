"""The parameter screen scores videos as the analysis does and compares them with hand scores."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import barnes_maze as bm
import parameter_screen as ps
import workflow
from tests.helpers import synthetic_project

SETTINGS = {"hotspot_radius": 15.0, "critical_angle": 42.0, "smoothing_window_seconds": 0.0,
            "max_gap_seconds": 0.0, "min_visit_seconds": 0.1}


def write_walk(path, stops, frames=60, *, restless=False):
    """Tracking of a mouse that stays at each hole of *stops* in turn, facing outward.

    A *restless* mouse keeps leaving the hole and turning away for a few frames.
    """
    parts = workflow.DEFAULT_ANTERIOR + workflow.DEFAULT_POSTERIOR
    columns = pd.MultiIndex.from_product([["synthetic"], parts, ["x", "y", "likelihood"]],
                                         names=["scorer", "bodyparts", "coords"])
    corners = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    angle = corners[np.repeat(stops, int(np.ceil(frames / len(stops))))[:frames]]
    # Between two holes, the mouse turns through the middle for two frames.
    reach = np.where(np.r_[False, np.diff(angle) != 0] | np.r_[np.diff(angle) != 0, False], 250, 428)
    heading = angle
    if restless:
        rng = np.random.default_rng(0)
        reach = reach - np.repeat(rng.choice([0, 0, 25, 45, 120], frames), rng.integers(1, 5, frames))[:frames]
        heading = angle + np.repeat(rng.choice([0, 0, 0.5, -1.0, 2.0], frames), rng.integers(1, 5, frames))[:frames]
    values = np.empty((frames, len(columns)))
    for i, part in enumerate(parts):
        behind = 30 if part in workflow.DEFAULT_POSTERIOR else 0
        values[:, 3 * i] = 512 + reach * np.cos(angle) - behind * np.cos(heading)
        values[:, 3 * i + 1] = 512 + reach * np.sin(angle) - behind * np.sin(heading)
        values[:, 3 * i + 2] = 0.99
    pd.DataFrame(values, columns=columns).to_csv(path)


class ParameterScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.project = Path(directory.name).resolve()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            video, config = synthetic_project(cls.project)
        config.update(max_trial_duration=3, body_length_per_second_threshold=1000, **SETTINGS)
        workflow.save_project_config(cls.project, config)
        row = pd.read_csv(cls.project / workflow.VIDEO_CONFIG_FILE).iloc[0]
        rows = []
        # Hole 0 is the escape hole. The last mouse never finds it.
        walks = {"m1_a": [1, 2, 1, 1, 0], "m1_b": [3, 0, 2], "m2_a": [2, 3, 2, 3, 0], "m3_a": [4, 5],
                 "restless": [2, 3]}
        for name, stops in walks.items():
            shutil.copy(video, cls.project / f"{name}.avi")
            shutil.copy(cls.project / "trial_maze.json", cls.project / f"{name}_maze.json")
            write_walk(cls.project / f"{name}_DLC.csv", stops, restless=name == "restless")
            rows.append(row.to_dict() | {"video": f"{name}.avi", "dlc_file": f"{name}_DLC.csv", "start_frame": 0})
        pd.DataFrame(rows).to_csv(cls.project / workflow.VIDEO_CONFIG_FILE, index=False)
        cls.config = ps.load_config(cls.project)
        cls.current = ps.current_settings(cls.config)
        cls.hand = pd.DataFrame({
            "Reference_error": [2, 1, 2, 2], "Working_error": [1, 0, 2, 0], "Repetitive_error": [0.0] * 4,
            "Time_to_find_escape_box": [2.4, 1.0, 2.4, np.inf], "animal": ["m1", "m1", "m2", "m3"],
        }, index=["m1_a", "m1_b", "m2_a", "m3_a"])
        cls.before = {path: path.read_bytes() for path in cls.project.iterdir() if path.suffix != ".avi"}
        with redirect_stderr(io.StringIO()):
            cls.trials = ps.load_trials(cls.project, cls.hand, cls.config)
            [cls.restless] = ps.load_trials(
                cls.project, pd.DataFrame({"Reference_error": [0]}, index=["restless"]), cls.config)

    def screen(self, settings, **options):
        with redirect_stderr(io.StringIO()):
            return ps.Screen(self.trials, settings, self.hand, self.current, **options)

    def test_scores_are_those_of_the_analysis_and_the_project_is_untouched(self):
        self.assertEqual([trial.score(self.current)["Reference_error"] for trial in self.trials], [2, 1, 2, 2])
        self.assertEqual([trial.score(self.current)["Working_error"] for trial in self.trials], [1, 0, 2, 0])
        self.assertTrue(np.isnan(self.trials[3].score(self.current)["Time_to_find_escape_box"]))
        # Each setting on its own changes the restless mouse's scores, and stays equal to the analysis.
        values = {"hotspot_radius": [5, 30, 250, 420], "critical_angle": [10, 70, 180],
                  "smoothing_window_seconds": [0.15, 0.4], "max_gap_seconds": [0.1, 0.3],
                  "min_visit_seconds": [0, 0.3, 0.8]}
        for name, tested in values.items():
            seen = {str(self.restless.score(self.current))}
            for value in tested:
                settings = self.current | {name: float(value)}
                self.restless.check(settings)  # Raises unless calculate_indices agrees.
                seen.add(str(self.restless.score(settings)))
            self.assertGreater(len(seen), 1, name)
        rng = np.random.default_rng(3)
        for trial in [*self.trials, *[self.restless] * 10]:
            trial.check({name: float(rng.choice(tested)) for name, tested in values.items()})
        self.assertEqual(self.before, {path: path.read_bytes() for path in self.before})
        self.assertEqual(len(list(self.project.iterdir())), len(self.before) + 6)  # And the videos.

    def test_a_difference_from_the_analysis_is_reported(self):
        with patch.object(bm, "classify_visits", side_effect=lambda holes, _escape: ["Working_error"] * len(holes)), \
             patch.object(ps.Trial, "check", lambda trial, settings: trial._compare(settings, {
                 "Reference_error": 2, "Working_error": 1, "Repetitive_error": 0})), \
             self.assertRaisesRegex(RuntimeError, "Do not use these results"):
            self.trials[0].check(self.current)

    def test_best_settings_agree_with_the_hand_scores(self):
        grid = ps.make_grid({"hotspot_radius": [0.0, 15.0], "critical_angle": [42.0], "smoothing_window_seconds": [0.0],
                             "max_gap_seconds": [0.0], "min_visit_seconds": ps.Range(0.1, 0.9, 0.4)}, self.config)
        screen = self.screen(ps.every_combination(grid))
        self.assertEqual(len(screen.settings), 6)
        self.assertEqual(screen.best, SETTINGS)
        self.assertLess(screen.table().loc[0, "Mismatch"], screen.table().loc[5, "Mismatch"])
        # A mouse that never found the escape hole, in both scorings, is full agreement.
        self.assertEqual(screen.comparison().loc["m3_a", ("Mismatch", "Best")], 0)
        with redirect_stderr(io.StringIO()):
            screen.check()
        held_out = screen.leave_one_out()
        self.assertEqual(held_out["animal"].tolist(), ["m1", "m1", "m2", "m3"])
        self.assertIn("On videos left out of the tuning", ps.held_out_verdict(held_out))
        self.assertIn("min_visit_seconds: 0.1", ps.yaml_lines(screen.best))
        self.assertEqual(screen.summary().loc["critical_angle", "Note"], "Only one value tested")
        with tempfile.TemporaryDirectory() as folder:
            screen.save(folder, "all")
            for plot in (ps.plot_all_combinations, ps.plot_pairs, ps.plot_agreement):
                plot(screen, Path(folder) / f"{plot.__name__}.png")
            ps.plot_one_at_a_time(self.screen(ps.one_at_a_time(grid, self.current)), Path(folder) / "one.png")
            plt.close("all")
            self.assertEqual(json.loads((Path(folder) / "all.json").read_text(encoding="utf-8"))["best_settings"],
                             SETTINGS)
            self.assertEqual(len(list(Path(folder).glob("*.png"))), 4)

    def test_values_come_from_ranges_or_lists(self):
        self.assertEqual(ps.expand_values(ps.Range(0, 0.8, 0.2)), [0, 0.2, 0.4, 0.6, 0.8])
        self.assertEqual(ps.expand_values(ps.Range(0, 1, 0.3)), [0, 0.3, 0.6, 0.9])
        self.assertEqual(ps.expand_values([0.4, 0.2, 0.4]), [0.2, 0.4])
        with self.assertRaisesRegex(ValueError, "step above 0"):
            ps.expand_values(ps.Range(0, 1, 0))
        specs = {"smoothing_window_seconds": ps.Range(0, 0.8, 0.2), "min_visit_seconds": [0.2, 0.4],
                 "max_gap_seconds": [0.4], "critical_angle": ps.Range(25, 65, 10), "hotspot_radius": [5, 15]}
        form = ps.ask_for_values(specs, self.config)
        self.assertEqual(form.grid, ps.make_grid(specs, self.config))
        angle = form._rows["critical_angle"]
        angle["step"].value = 20
        self.assertEqual(form.grid["critical_angle"], [25, 45, 65])
        angle["mode"].value = "List of values"
        angle["text"].value = "30, 45; 60"
        self.assertEqual(form.grid["critical_angle"], [30, 45, 60])
        for text in ("30, abc", "", "200"):
            angle["text"].value = text
            with self.subTest(text=text), self.assertRaises(ValueError):
                form.grid

    def test_videos_that_cannot_be_scored_are_named(self):
        hand = self.hand.rename(index={"m1_a": "other"})
        with self.assertRaisesRegex(ValueError, "video_config.csv: other"):
            ps.load_trials(self.project, hand, self.config)


if __name__ == "__main__":
    unittest.main()
