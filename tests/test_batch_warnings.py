"""Missing videos and unmarked trials: warned about, recorded, and never stop a batch."""
import io
import json
import shutil
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import annotate_video
import reproducibility
import workflow
from quality_checks import AnalysisQualityWarning, MissingVideoWarning
from tests.helpers import synthetic_project


class BatchWarningTests(unittest.TestCase):
    """A project of three videos; the first one is missing from the disk."""

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.seed = Path(directory.name).resolve()
        synthetic_project(cls.seed)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        environment = patch.object(reproducibility, "collect_environment", return_value={})
        environment.start()
        self.addCleanup(environment.stop)
        shutil.copyfile(self.seed / workflow.CONFIG_FILE, self.root / workflow.CONFIG_FILE)
        for name in ("b", "c"):
            shutil.copyfile(self.seed / "trial.avi", self.root / f"{name}.avi")
            shutil.copyfile(self.seed / "trial_DLC.csv", self.root / f"{name}_DLC.csv")
            shutil.copyfile(self.seed / "trial_maze.json", self.root / f"{name}_maze.json")
        self.write_table()

    def write_table(self, bounds=((5, 59), (5, 59), (5, 59))):
        pd.DataFrame([
            dict(video=str(self.root / f"{name}.avi"), dlc_file=f"{name}_DLC.csv", start_frame=start, end_frame=end,
                 escape_box_coordinates="(942, 512)")
            for name, (start, end) in zip("abc", bounds)
        ]).to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)

    def call(self, function, **kwargs):
        """Run a batch step; return its warnings and its new run report."""
        before = set((self.root / "run_reports").glob("run_*.json"))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            function(str(self.root), on_existing="overwrite", **kwargs)
        report, = set((self.root / "run_reports").glob("run_*.json")) - before
        return caught, json.loads(report.read_text(encoding="utf-8"))

    def messages(self, caught, category):
        return [str(w.message) for w in caught if issubclass(w.category, category)]

    def assert_missing_first(self, caught, report):
        message, = self.messages(caught, MissingVideoWarning)
        self.assertIn(str(self.root / "a.avi"), message)
        self.assertNotIn("b.avi", message)
        self.assertEqual([row["status"] for row in report["videos"]], ["missing", "completed", "completed"])
        self.assertEqual(report["videos"][0]["note"], "Video file not found; skipped.")
        self.assertEqual(report["status"], "completed_with_skips")

    def test_missing_videos_are_skipped_by_scoring_and_review_videos(self):
        caught, report = self.call(workflow.run_project)
        self.assert_missing_first(caught, report)
        self.assertEqual(report["kind"], "analysis")
        self.assertEqual(pd.read_csv(self.root / "all_indices.csv")["file_name"].tolist(), ["b.avi", "c.avi"])
        self.assertEqual(self.messages(caught, AnalysisQualityWarning), [])

        def render(video, merged, output, **kwargs):
            Path(output).write_bytes(b"video")
            return output

        with patch.object(annotate_video, "annotate_video_with_csv", side_effect=render) as rendered:
            caught, report = self.call(workflow.annotate_processed_videos)
        self.assert_missing_first(caught, report)
        self.assertEqual(report["kind"], "annotation")
        self.assertEqual([Path(call.args[0]).name for call in rendered.call_args_list], ["b.avi", "c.avi"])
        self.assertEqual(report["videos"][1]["output"], str(self.root / "b_annotated.mp4"))
        self.assertTrue(report["run_options"]["show_live_indices"])

        # Unscored videos are noted too, and a rendering error still stops the batch.
        (self.root / "b_merged.csv").unlink()
        with patch.object(annotate_video, "annotate_video_with_csv", side_effect=OSError("disk full")), \
             self.assertRaisesRegex(OSError, "disk full"):
            self.call(workflow.annotate_processed_videos)
        latest = max((self.root / "run_reports").glob("run_*.json"), key=lambda path: path.name)
        report = json.loads(latest.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertEqual([row["status"] for row in report["videos"]], ["missing", "skipped", "failed"])
        self.assertIn("Merged CSV not found", report["videos"][1]["note"])

    def test_trials_without_a_marked_start_or_end_are_scored_with_a_warning(self):
        # A missing video needs no second warning, and one marked end is enough.
        self.write_table(bounds=((0, 0), (0, 0), (0, 59)))
        caught, report = self.call(workflow.run_project)
        message, = self.messages(caught, AnalysisQualityWarning)
        self.assertIn("for 1 video(s): b.avi.", message)
        self.assertIn("max_trial_duration (1.5 s)", message)
        self.assertEqual(report["videos"][1]["status"], "completed")
        notes = pd.read_csv(self.root / "all_indices.csv").set_index("file_name")["Notes"].fillna("")
        self.assertIn("No trial start or end was marked", notes["b.avi"])
        self.assertNotIn("No trial start or end was marked", notes["c.avi"])

        # Empty cells mean the same, also for a single video.
        config = workflow.load_project_config(self.root)
        with self.assertWarnsRegex(AnalysisQualityWarning, "b.avi: No trial start or end was marked"), \
             redirect_stdout(io.StringIO()):
            workflow.recognize_maze_and_process(
                self.root / "b.avi", config, None, None, (942, 512), dlc_file="b_DLC.csv", on_existing="overwrite")


if __name__ == "__main__":
    unittest.main()
