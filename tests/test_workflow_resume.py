"""Interrupted batches, saved selections, JSON detection resume, and recovery of legacy folders."""
import json
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import maze_registration_core as reg_core
import workflow
from workflow_results import read_indices
from workflow_state import existing_action, read_record
from quality_checks import MissingMouseCoordinatesWarning
from tests.helpers import synthetic_project, template_sections


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_three_choices_and_default_are_consistent(self):
        for reply, expected in (("Y", "overwrite"), ("", "skip"), ("n", "skip"), ("r", "resume")):
            with self.subTest(reply=reply), patch("builtins.input", return_value=reply) as ask:
                self.assertEqual(existing_action(True), expected)
                self.assertIn("[y/N/r]", ask.call_args.args[0])
        with patch("builtins.input", side_effect=["wrong", "r"]) as ask:
            self.assertEqual(existing_action(True), "resume")
            self.assertEqual(ask.call_count, 2)
        with self.assertRaises(ValueError):
            existing_action(False, "invalid")

    def test_init_resume_preserves_settings_and_selections_and_adds_new_videos(self):
        (self.root / "a.avi").touch()
        workflow.init_project(self.root)
        config = self.root / workflow.CONFIG_FILE
        original = config.read_bytes()
        table = pd.read_csv(self.root / workflow.VIDEO_CONFIG_FILE)
        table.loc[0, ["start_frame", "end_frame", "escape_box_coordinates"]] = [2, 9, "(2, 4)"]
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        (self.root / "b.mp4").touch()
        with patch("builtins.input", return_value="r") as ask:
            workflow.init_project(self.root)
        ask.assert_called_once()
        self.assertEqual(config.read_bytes(), original)
        saved = workflow.load_video_config(self.root)
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved.iloc[0].escape_box_coordinates, "(2, 4)")
        config.unlink()
        workflow.init_project(self.root, on_existing="resume")
        self.assertIn("#", config.read_text())
        self.assertEqual(len(workflow.load_video_config(self.root)), 2)

    def selection_table(self):
        for name in ("done.avi", "missing.avi", "invalid.avi"):
            (self.root / name).touch()
        table = pd.DataFrame(dict(video=["done.avi", "missing.avi", "invalid.avi"],
                                  start_frame=[2, 0, 9], end_frame=[10, 0, 2],
                                  escape_box_coordinates=["(2, 4)", "(0, 0)", "bad coordinates"]))
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        return table

    def test_declining_selection_stages_does_not_rewrite_config_or_open_windows(self):
        self.selection_table()
        path = self.root / workflow.VIDEO_CONFIG_FILE
        original = path.read_bytes(), path.stat().st_mtime_ns
        with patch("builtins.input", return_value=""), patch("widget.select_hole") as select, \
             patch("pyqt_player.mark_video_frames") as mark:
            workflow.select_escape_boxes(self.root)
            workflow.mark_start_end(self.root)
        select.assert_not_called()
        mark.assert_not_called()
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), original)
        self.assertFalse((self.root / workflow.CONFIG_FILE).exists())

    def test_resume_only_requests_missing_or_invalid_selections(self):
        self.selection_table()
        with patch("widget.select_hole", return_value=(8, 9)) as select, \
             patch("pyqt_player.mark_video_frames", return_value=(3, 12)) as mark:
            workflow.select_escape_boxes(self.root, on_existing="resume")
            workflow.mark_start_end(self.root, on_existing="resume")
        self.assertEqual(select.call_count, 2)
        self.assertEqual(mark.call_count, 2)
        saved = workflow.load_video_config(self.root)
        self.assertEqual(saved.iloc[0].escape_box_coordinates, "(2, 4)")
        self.assertEqual((saved.iloc[0].start_frame, saved.iloc[0].end_frame), (2, 10))
        self.assertEqual(saved.iloc[2].escape_box_coordinates, "(8, 9)")

    def test_batch_checkpoints_before_failure_and_resume_keeps_finished_video(self):
        video, config = synthetic_project(self.root)
        workflow.run_project(self.root)
        state = self.root / "trial_analysis_state.json"
        self.assertTrue(read_record(state)["complete"])
        indices_bytes = (self.root / "trial_indices.csv").read_bytes()
        table = workflow.load_video_config(self.root)
        row = table.iloc[0].copy()
        row.video = str(self.root / "second.avi")
        shutil.copyfile(video, row.video)
        shutil.copyfile(self.root / "trial_maze.json", self.root / "second_maze.json")
        table = pd.concat([table, row.to_frame().T], ignore_index=True)
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        with patch.object(workflow, "recognize_maze_and_process", side_effect=RuntimeError("interrupted")) as run:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                workflow.run_project(self.root, on_existing="resume", stop_on_error=True)
        self.assertEqual(Path(run.call_args.args[0]).name, "second.avi")
        saved = pd.read_csv(self.root / "all_indices.csv")
        self.assertEqual(saved.file_name.tolist(), ["trial.avi"])
        self.assertEqual((self.root / "trial_indices.csv").read_bytes(), indices_bytes)
        table.iloc[:1].to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        (self.root / "all_indices.csv").unlink()
        with patch.object(workflow, "load_video_timing", side_effect=AssertionError("no timestamp scan")), \
             patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("no detection")), \
             patch("builtins.input", return_value="r") as ask:
            workflow.run_project(self.root)
        ask.assert_called_once()
        self.assertTrue((self.root / "all_indices.csv").exists())
        # Direct resume also returns saved results without decoding the video.
        with patch.object(workflow, "load_video_timing", side_effect=AssertionError("no timestamp scan")):
            resumed = workflow.recognize_maze_and_process(video, config, 5, 59, (942, 512),
                dlc_file=str(self.root / "trial_DLC.csv"), on_existing="resume")
        self.assertIsNone(resumed[0])
        self.assertEqual(resumed[-1]["Experiment_end"], 35)
        (self.root / "trial_event_timeline.csv").unlink()
        with patch.object(workflow, "recognize_maze_and_process", side_effect=RuntimeError("retry missing timeline")):
            with self.assertRaisesRegex(RuntimeError, "retry missing"):
                workflow.run_project(self.root, on_existing="resume", stop_on_error=True)

    def test_failed_rerun_cannot_be_resumed_as_a_completed_run(self):
        video, config = synthetic_project(self.root)
        workflow.run_project(self.root)
        config["critical_angle"] += 1
        workflow.save_project_config(self.root, config)
        with patch.object(workflow.reg_core, "load_registration_json", side_effect=RuntimeError("maze load failed")):
            with self.assertRaisesRegex(RuntimeError, "maze load failed"):
                workflow.run_project(self.root, on_existing="resume", stop_on_error=True)
        self.assertFalse(read_record(self.root / "trial_analysis_state.json")["complete"])
        with warnings.catch_warnings(record=True) as caught:
            recovered = workflow.compile_indices_csv(self.root, on_existing="resume")
        self.assertTrue(recovered.empty)
        self.assertTrue(any("incomplete" in str(item.message) for item in caught))

    def test_legacy_outputs_are_validated_and_adopted_without_rerunning(self):
        video, _ = synthetic_project(self.root)
        workflow.run_project(self.root)
        (self.root / "trial_analysis_state.json").unlink()
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("no detection")):
            workflow.run_project(self.root, on_existing="resume")
        self.assertTrue(read_record(self.root / "trial_analysis_state.json")["complete"])

    def test_detect_mazes_resume_keeps_valid_json_retries_corrupt_and_respects_skip(self):
        video, _ = synthetic_project(self.root, fit_maze=False)
        second = self.root / "second.avi"
        shutil.copyfile(video, second)
        table = workflow.load_video_config(self.root)
        row2 = table.iloc[0].copy()
        row2.video = str(second)
        pd.concat([table, row2.to_frame().T], ignore_index=True).to_csv(
            self.root / workflow.VIDEO_CONFIG_FILE, index=False
        )

        first = workflow.detect_mazes(self.root)
        self.assertEqual(len(first), 2)
        self.assertEqual(first["reused"].tolist(), [False, False])
        self.assertTrue((self.root / "trial_maze.json").is_file())
        self.assertTrue((self.root / "second_maze.json").is_file())

        # Resume reuses both valid JSON files without invoking detection
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("should reuse")):
            resumed = workflow.detect_mazes(self.root, on_existing="resume")
        self.assertEqual(resumed["reused"].tolist(), [True, True])

        # Corrupt one JSON -> resume repairs only that video
        (self.root / "second_maze.json").write_text("{not valid json")
        with patch.object(workflow, "detect_maze_for_video", wraps=workflow.detect_maze_for_video) as detect_spy:
            repaired = workflow.detect_mazes(self.root, on_existing="resume")
        self.assertEqual([Path(c.args[0]).name for c in detect_spy.call_args_list], ["second.avi"])
        self.assertEqual(repaired["reused"].tolist(), [True, False])

        # Delete one JSON and choose skip -> neither video runs detection
        (self.root / "second_maze.json").unlink()
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("skip must not detect")):
            skipped = workflow.detect_mazes(self.root, on_existing="skip")
        self.assertEqual(skipped["status"].tolist()[1], "skipped")

    def test_editing_maze_json_invalidates_analysis_resume_without_redetecting(self):
        video, _ = synthetic_project(self.root)
        workflow.run_project(self.root)
        json_path = self.root / "trial_maze.json"
        self.assertTrue(json_path.is_file())

        # Unmodified JSON resumes cleanly without decoding or detection
        with patch.object(workflow, "load_video_timing", side_effect=AssertionError("no timestamp scan")), \
             patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("no detection")):
            workflow.run_project(self.root, on_existing="resume")

        before_cluster = read_record(self.root / "trial_analysis_state.json")["analysis_parameters"]["escape_box_cluster"]

        # Edit the saved JSON (simulating GUI refinement -> Save to Detections)
        loaded = reg_core.load_registration_json(json_path)
        new_ref = (loaded.template.reference_slot + 1) % loaded.template.num_holes
        shifted = reg_core.update_result_numbering(loaded, reference_slot=new_ref, numbering_direction="clockwise")
        reg_core.save_registration_json(json_path, shifted, video_path=video)

        # Resume must detect the JSON change and re-score using the edited JSON (no auto-detection)
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("must use edited JSON")), \
             patch.object(workflow, "recognize_maze_and_process", wraps=workflow.recognize_maze_and_process) as run_spy:
            workflow.run_project(self.root, on_existing="resume")
        self.assertEqual(run_spy.call_count, 1)
        state = read_record(self.root / "trial_analysis_state.json")
        self.assertTrue(state["complete"])
        self.assertEqual(
            state["analysis_parameters"]["escape_box_cluster"],
            (before_cluster - 1) % loaded.template.num_holes,
        )

    def test_run_project_uses_saved_maze_files_and_never_fits_them(self):
        video, config = synthetic_project(self.root, fit_maze=False)
        second = self.root / "second.avi"
        shutil.copyfile(video, second)
        table = workflow.load_video_config(self.root)
        row2 = table.iloc[0].copy()
        row2.video = str(second)
        pd.concat([table, row2.to_frame().T], ignore_index=True).to_csv(
            self.root / workflow.VIDEO_CONFIG_FILE, index=False
        )
        workflow.detect_maze_for_video(second, config)

        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("must not fit")), \
             patch("builtins.print") as printed:
            workflow.run_project(self.root)
        output = " ".join(str(call.args[0]) for call in printed.call_args_list if call.args)
        self.assertIn("1 video(s) have no maze file and will fail: trial.avi", output)
        self.assertFalse((self.root / "trial_maze.json").exists())
        rows = pd.read_csv(self.root / "all_indices.csv").set_index("file_name")
        self.assertIn("No maze file for trial.avi", rows.loc["trial.avi", "Notes"])
        self.assertEqual(rows.loc["second.avi", "Maze_registration_status"], "good")
        report = sorted((self.root / "run_reports").glob("run_*.json"))[-1]
        data = json.loads(report.read_text())
        self.assertEqual(data["status"], "completed_with_failures")
        self.assertEqual(data["videos"][0]["error"]["type"], "MissingMazeFileError")
        self.assertNotIn("use_existing_maze", data["run_options"])

        with self.assertRaises(workflow.MissingMazeFileError):
            workflow.run_project(self.root, on_existing="overwrite", stop_on_error=True)
        with self.assertRaisesRegex(workflow.MissingMazeFileError, "detect_mazes"):
            workflow.recognize_maze_and_process(
                str(video), config, 5, 59, (942, 512), dlc_file=str(self.root / "trial_DLC.csv"),
                on_existing="overwrite",
            )

    def test_unavailable_indices_are_written_as_nan(self):
        synthetic_project(self.root)
        table = workflow.load_video_config(self.root)
        # The opposite hole: the mouse runs to hole 0 and never reaches it.
        table.loc[0, "escape_box_coordinates"] = "(82, 512)"
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        workflow.run_project(self.root)
        written = pd.read_csv(self.root / "trial_indices.csv", keep_default_na=False)
        values = dict(zip(written.metric, written.value))
        self.assertEqual(values["Time_to_find_escape_box"], "NaN")
        self.assertEqual(values["First_hole_angle_deviation"], "180.0")
        self.assertEqual(values["Time_interacting_with_escape_box"], "0.0")
        self.assertGreater(float(values["Time_interacting_with_non_escape_holes"]), 0)
        self.assertTrue(np.isnan(read_indices(self.root / "trial_indices.csv")["Time_to_find_escape_box"]))
        summary = pd.read_csv(self.root / "all_indices.csv", keep_default_na=False).iloc[0]
        self.assertEqual(summary["Time_to_find_escape_box"], "NaN")
        # Rebuilding the summary from the per-video files keeps NaN.
        recovered = workflow.compile_indices_csv(self.root, on_existing="overwrite")
        self.assertTrue(np.isnan(recovered.loc[0, "Time_to_find_escape_box"]))
        self.assertEqual(
            pd.read_csv(self.root / "all_indices.csv", keep_default_na=False).loc[0, "Time_to_find_escape_box"],
            "NaN",
        )

    def test_escaped_column_is_optional_and_reaches_the_indices(self):
        _video, config = synthetic_project(self.root)
        config["max_trial_duration"] = 10  # the marked end (frame 59) lies within the cap
        workflow.save_project_config(self.root, config)
        workflow.run_project(self.root)
        self.assertNotIn("escaped", pd.read_csv(self.root / workflow.VIDEO_CONFIG_FILE).columns)
        self.assertTrue(np.isnan(read_indices(self.root / "trial_indices.csv")["Escaped"]))
        self.assertEqual(pd.read_csv(self.root / "all_indices.csv", keep_default_na=False)
                         .loc[0, "Escaped"], "NaN")

        table = pd.read_csv(self.root / workflow.VIDEO_CONFIG_FILE)
        for value, expected in (("False", "False"), ("yes", "True"), ("", "NaN")):
            with self.subTest(value=value):
                table["escaped"] = [value]
                table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
                # The flag is part of the resume signature, so a resumed run re-scores.
                workflow.run_project(self.root, on_existing="resume")
                rows = pd.read_csv(self.root / "trial_indices.csv", keep_default_na=False)
                self.assertEqual(rows.set_index("metric").loc["Escaped", "value"], expected)

        # With the trial capped before the marked entry, the capped time is censored.
        table["escaped"] = ["True"]
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        config["max_trial_duration"] = 1.5
        workflow.save_project_config(self.root, config)
        workflow.run_project(self.root, on_existing="resume")
        rows = pd.read_csv(self.root / "trial_indices.csv", keep_default_na=False).set_index("metric")
        self.assertEqual(rows.loc["Escaped", "value"], "False")
        self.assertIn("marked entry came after the cap", rows.loc["Notes", "value"])

        table["escaped"] = ["maybe"]
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        workflow.run_project(self.root, on_existing="resume")
        report = sorted((self.root / "run_reports").glob("run_*.json"))[-1]
        error = json.loads(report.read_text())["videos"][0]["error"]["message"]
        self.assertIn("column 'escaped'", error)

    def test_escaped_flag_accepts_spreadsheet_spellings(self):
        from project_config import escaped_flag
        for value in (True, np.True_, "True", "TRUE", "yes", "y", "1", 1, 1.0):
            self.assertIs(escaped_flag(value), True, value)
        for value in (False, np.False_, "False", "no", "N", "0", 0, 0.0):
            self.assertIs(escaped_flag(value), False, value)
        for value in (None, np.nan, float("nan"), "", "  ", "NaN", "n/a", "None"):
            self.assertIsNone(escaped_flag(value), value)
        with self.assertRaisesRegex(ValueError, "escaped"):
            escaped_flag("maybe")

    def test_mark_start_end_saves_the_escape_choice_only_when_given(self):
        self.selection_table()
        with patch("pyqt_player.mark_video_frames",
                   side_effect=[(3, 12, False), (4, 13, True), (5, 14)]) as mark:
            workflow.mark_start_end(self.root, on_existing="overwrite")
        self.assertEqual([c.kwargs["escaped"] for c in mark.call_args_list], [None] * 3)
        self.assertTrue(all(c.kwargs["return_escaped"] for c in mark.call_args_list))
        saved = pd.read_csv(self.root / workflow.VIDEO_CONFIG_FILE, keep_default_na=False)
        self.assertEqual(list(saved["escaped"].astype(str)), ["False", "True", ""])
        self.assertEqual(list(saved["end_frame"]), [12, 13, 14])

        # The saved answer pre-fills the checkbox the next time.
        with patch("pyqt_player.mark_video_frames", return_value=None) as mark:
            workflow.mark_start_end(self.root, on_existing="overwrite")
        self.assertEqual([c.kwargs["escaped"] for c in mark.call_args_list], [False, True, None])

    def test_reviewed_maze_json_is_kept_unless_replacement_is_requested(self):
        video, _ = synthetic_project(self.root, fit_maze=False)
        workflow.detect_mazes(self.root)
        json_path = self.root / "trial_maze.json"

        # An unreviewed JSON is re-detected, and the previous file is backed up.
        original = json_path.read_bytes()
        summary = workflow.detect_mazes(self.root, on_existing="overwrite")
        backup_dir = self.root / "run_reports" / "maze_backups"
        backups = sorted(backup_dir.glob("trial_maze.*.bak.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)
        self.assertEqual(summary.loc[0, "backup_path"], str(backups[0]))
        self.assertEqual(list(self.root.glob("*.bak.json")), [])
        self.assertFalse(summary.loc[0, "reused"])
        self.assertEqual(workflow.load_video_config(self.root).video.tolist(), [str(video)])

        # Saving in the GUI marks the file reviewed (and approved).
        loaded = reg_core.load_registration_json(json_path)
        loaded.registration_source = reg_core.with_user_review(
            loaded.registration_source, approved=True, quality=loaded.quality
        )
        reg_core.save_registration_json(json_path, loaded, video_path=video)
        reviewed = json_path.read_bytes()
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("keep reviewed JSON")):
            kept = workflow.detect_mazes(self.root, on_existing="overwrite")
            workflow.run_project(self.root)
        self.assertTrue(kept.loc[0, "reused"])
        self.assertTrue(kept.loc[0, "reviewed"])
        self.assertTrue(kept.loc[0, "approved"])
        self.assertEqual(json_path.read_bytes(), reviewed)
        row = pd.read_csv(self.root / "all_indices.csv").iloc[0]
        self.assertTrue(row["Maze_user_approved"])
        self.assertIn("Saved maze geometry used", row["Notes"])

        # Direct detection refuses before decoding rather than overwrite it.
        with patch.object(workflow.reg_core, "estimate_background_image", side_effect=AssertionError("no decoding")):
            with self.assertRaises(workflow.ReviewedMazeExistsError):
                workflow.detect_maze_for_video(video, workflow.load_project_config(self.root))
        self.assertEqual(json_path.read_bytes(), reviewed)

        # Explicit replacement re-detects and backs up the reviewed file.
        replaced = workflow.detect_mazes(self.root, on_existing="overwrite", replace_reviewed_maze=True)
        self.assertFalse(replaced.loc[0, "reused"])
        self.assertFalse(replaced.loc[0, "reviewed"])
        self.assertTrue(any(p.read_bytes() == reviewed for p in backup_dir.glob("trial_maze.*.bak.json")))
        self.assertEqual(list(self.root.glob("*.bak.json")), [])

    def two_videos(self, **settings):
        """trial.avi, tracked throughout, and lost.avi, without tracking for 0.7 s of its 1.55 s."""
        _, config = synthetic_project(self.root)
        table = pd.read_csv(self.root / workflow.VIDEO_CONFIG_FILE)
        for name in ("trial.avi", "trial_maze.json", "trial_DLC.csv"):
            shutil.copy(self.root / name, self.root / name.replace("trial", "lost"))
        poses = pd.read_csv(self.root / "lost_DLC.csv", header=[0, 1, 2], index_col=0)
        poses.loc[12:25, [c for c in poses.columns if c[2] == "likelihood"]] = 0
        poses.to_csv(self.root / "lost_DLC.csv")
        lost = table.assign(video=str(self.root / "lost.avi"), dlc_file=str(self.root / "lost_DLC.csv"))
        pd.concat([lost, table]).to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        workflow.save_project_config(self.root, config | settings)
        return config

    def rows(self, on_existing="resume"):
        workflow.run_project(self.root, on_existing=on_existing)
        return pd.read_csv(self.root / "all_indices.csv", index_col="file_name")

    def test_tracking_limits_refuse_a_trial_and_score_the_others(self):
        config = self.two_videos()
        with warnings.catch_warnings():
            warnings.simplefilter("error", MissingMouseCoordinatesWarning)
            rows = self.rows()  # No limits by default, and the gap is shorter than the 2 s for a warning.
        self.assertTrue(rows.Reference_error.notna().all())
        self.assertIn("17/31 frames", rows.loc["lost.avi", "Notes"])

        workflow.save_project_config(self.root, config | {"tracking_gap_warning_seconds": .5})
        with self.assertWarnsRegex(MissingMouseCoordinatesWarning, "longer than 0.5 seconds"):
            rows = self.rows()
        self.assertIn("unknown for longer than 0.5 seconds in 1 interval(s)", rows.loc["lost.avi", "Notes"])
        self.assertNotIn("unknown", rows.loc["trial.avi", "Notes"])
        self.assertTrue(rows.Reference_error.notna().all())

        for setting, value, reason in (("tracking_gap_rejection_seconds", .6, "missing for 0.70 s in frames 12–25"),
                                       ("max_missing_orientation", .4, "14 of 31 frames (45.2%)")):
            with self.subTest(setting=setting):
                workflow.save_project_config(self.root, config | {setting: value})
                rows = self.rows()
                self.assertIn("TrackingRejected", rows.loc["lost.avi", "Notes"])
                self.assertIn(reason, rows.loc["lost.avi", "Notes"])
                self.assertTrue(pd.isna(rows.loc["lost.avi", "Reference_error"]))
                self.assertTrue(pd.notna(rows.loc["trial.avi", "Reference_error"]))
                report = json.loads(max((self.root / "run_reports").glob("run_*.json")).read_text())
                self.assertEqual([video["status"] for video in report["videos"]], ["failed", "completed"])
                self.assertIn(reason, json.dumps(report["videos"][0]["error"], ensure_ascii=False))
                # Scores from before the limit stay on disk but are not pooled.
                self.assertTrue((self.root / "lost_indices.csv").exists())
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pooled = workflow.compile_indices_csv(self.root, output_path=self.root / "pooled.csv",
                                                          on_existing="overwrite")
                self.assertEqual(pooled.file_name.tolist(), ["trial.avi"])
        workflow.save_project_config(self.root, config | {"tracking_gap_rejection_seconds": .75,
                                                          "max_missing_orientation": .5})
        self.assertTrue(self.rows().Reference_error.notna().all())

    def test_tracking_settings_reach_the_scoring_of_a_project(self):
        import barnes_maze

        config = self.two_videos()
        chosen = {"centroid_reconstruction_seconds": .3, "tracking_gap_warning_seconds": 7,
                  "tracking_check_fraction": .8, "tracking_gap_rejection_seconds": 9, "max_missing_orientation": .9}
        workflow.save_project_config(self.root, config | chosen)
        with patch.object(barnes_maze, "dlc_to_centroids", wraps=barnes_maze.dlc_to_centroids) as centroids, \
             patch.object(barnes_maze, "calculate_indices", wraps=barnes_maze.calculate_indices) as indices, \
             patch.object(workflow, "reject_poor_tracking", wraps=workflow.reject_poor_tracking) as reject:
            self.rows()
        used = {name: centroids.call_args.kwargs[name] for name in list(chosen)[:3]}
        self.assertEqual(used, {name: chosen[name] for name in list(chosen)[:3]})
        self.assertEqual(indices.call_args.kwargs["tracking_check_fraction"], .8)
        self.assertEqual({name: value for name, value in reject.call_args.kwargs.items() if name != "timing"},
                         {"max_gap_seconds": 9, "max_missing_orientation": .9, "tracking_check_fraction": .8})

    def test_settings_in_the_display_section_do_not_change_the_scores(self):
        config = self.two_videos()
        before = self.rows("overwrite").drop(columns="Notes")
        changed = {"tracking_gap_warning_seconds": 0, "mouse_escaped_autocheck_fraction": .5,
                   "save_all_generated_dataframes": True, "annotation_colors": {"escape_hole": [0, 0, 255]}}
        reserved = {"escape_box_detection_mode", "escape_box_marker_names"}
        self.assertEqual({*changed, *reserved}, set(template_sections()["4. WARNINGS AND DISPLAY"]))
        workflow.save_project_config(self.root, config | changed)
        with self.assertWarns(MissingMouseCoordinatesWarning):
            after = self.rows("overwrite").drop(columns="Notes")
        pd.testing.assert_frame_equal(after, before)

    def test_settings_that_do_not_change_scores_do_not_rescore(self):
        _, config = synthetic_project(self.root)
        self.rows()
        for settings, rescored in (({"annotation_colors": {"escape_hole": [0, 0, 255]}}, False),
                                   ({"mouse_escaped_autocheck_fraction": .5}, False),
                                   ({"tracking_check_fraction": 1}, True),
                                   ({"centroid_reconstruction_seconds": 1}, True)):
            with self.subTest(settings=settings):
                workflow.save_project_config(self.root, config | settings)
                with patch.object(workflow, "recognize_maze_and_process",
                                  wraps=workflow.recognize_maze_and_process) as score:
                    self.rows()
                self.assertEqual(score.called, rescored)
                workflow.save_project_config(self.root, config)
                self.rows()

    def test_new_colors_render_the_review_video_again_and_unusable_ones_stop_first(self):
        (self.root / "trial.avi").touch()
        workflow.create_video_config(self.root)
        (self.root / "trial_merged.csv").write_text("geometry")

        def render(video, merged, output, **options):
            Path(output).write_bytes(b"review")
            return output

        with patch("annotate_video.annotate_video_with_csv", side_effect=render) as export:
            for color, calls in (([1, 2, 3], 1), ([1, 2, 3], 1), ([1, 2, 4], 2)):
                workflow.save_project_config(self.root, {"annotation_colors": {"active_hole": color}})
                workflow.annotate_processed_videos(self.root, show_live_indices=False, on_existing="resume")
                self.assertEqual(export.call_count, calls)
            self.assertEqual(export.call_args.kwargs["config"]["annotation_colors"]["active_hole"], [1, 2, 4])
            workflow.save_project_config(self.root, {"annotation_colors": {"active_hole": "green"}})
            with self.assertRaisesRegex(ValueError, "annotation_colors.active_hole"):
                workflow.annotate_processed_videos(self.root, show_live_indices=False, on_existing="resume")
            self.assertEqual(export.call_count, 2)

    def test_annotation_resume_uses_completion_and_retries_changed_inputs(self):
        (self.root / "trial.avi").touch()
        workflow.create_video_config(self.root)
        (self.root / "trial_merged.csv").write_text("Frame,Cluster\n0,main_maze\n")
        def annotate(*args, **kwargs):
            destination = self.root / "trial_annotated.mp4"
            destination.write_bytes(b"completed video")
            return str(destination)
        with patch("annotate_video.annotate_video_with_csv", side_effect=annotate) as render:
            workflow.annotate_processed_videos(self.root, show_live_indices=False)
            workflow.annotate_processed_videos(self.root, show_live_indices=False, on_existing="resume")
            self.assertEqual(render.call_count, 1)
            (self.root / "trial_merged.csv").write_text("changed inputs")
            workflow.annotate_processed_videos(self.root, show_live_indices=False, on_existing="resume")
            self.assertEqual(render.call_count, 2)
            workflow.annotate_processed_videos(self.root, show_live_indices=False, hardware=True,
                                               on_existing="resume")
            self.assertEqual(render.call_count, 3)
            self.assertTrue(render.call_args.kwargs["hardware"])

    def test_whimsical_resume_uses_timeline_even_when_scoreboard_is_hidden(self):
        (self.root / "trial.avi").touch()
        workflow.create_video_config(self.root)
        (self.root / "trial_merged.csv").write_text("geometry")
        timeline = self.root / "trial_event_timeline.csv"
        timeline.write_text("original")

        def render(video, merged, output, **options):
            Path(output).write_bytes(b"review")
            return output

        def resume(effects):
            workflow.annotate_processed_videos(
                self.root, show_live_indices=False, whimsical=effects, on_existing="resume",
            )

        with patch("annotate_video.annotate_video_with_csv", side_effect=render) as export:
            resume(False)
            resume(True)
            resume(True)
            self.assertEqual(export.call_count, 2)
            self.assertTrue(export.call_args.kwargs["whimsical"])
            self.assertFalse(export.call_args.kwargs["show_live_indices"])
            timeline.write_text("new scores")
            resume(True)
            self.assertEqual(export.call_count, 3)
            resume(False)
            timeline.write_text("another timeline change")
            resume(False)
            self.assertEqual(export.call_count, 4)

    def test_tracking_moves_respect_all_choices_and_failed_copies_preserve_inputs(self):
        videos, poses = self.root / "videos", self.root / "poses"
        videos.mkdir()
        poses.mkdir()
        for name in ("a", "b"):
            (videos / f"{name}.avi").touch()
            (poses / f"{name}_DLC.csv").write_text("new tracking")
        (videos / "a_DLC.csv").write_text("existing tracking")
        config = {"DLC_suffix": "_DLC"}
        with patch("builtins.input", return_value="") as ask:
            workflow.move_matching_dlc_files(videos, poses, config)
        ask.assert_called_once()
        self.assertTrue((poses / "b_DLC.csv").exists())
        workflow.move_matching_dlc_files(videos, poses, config, on_existing="resume")
        self.assertEqual((videos / "a_DLC.csv").read_text(), "existing tracking")
        self.assertFalse((poses / "b_DLC.csv").exists())
        def fail(source, temporary):
            Path(temporary).write_text("partial copy")
            raise OSError("copy failed")
        with patch.object(workflow.shutil, "copy2", side_effect=fail):
            with self.assertRaisesRegex(OSError, "copy failed"):
                workflow.move_matching_dlc_files(videos, poses, config, on_existing="overwrite")
        self.assertTrue((poses / "a_DLC.csv").exists())
        self.assertEqual((videos / "a_DLC.csv").read_text(), "existing tracking")
        workflow.move_matching_dlc_files(videos, poses, config, on_existing="overwrite")
        self.assertEqual((videos / "a_DLC.csv").read_text(), "new tracking")
        self.assertFalse((poses / "a_DLC.csv").exists())


class CompilationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def metrics(self, path, reference=2):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"metric": ["Reference_error", "Working_error", "Notes", "Time_to_find_escape_box"],
                      "value": [reference, 3, "n/a", "Hole not found"]}).to_csv(path, index=False)

    def test_recover_metrics_without_video_or_project_config_preserves_text(self):
        self.metrics(self.root / "trial.one_indices.csv")
        self.metrics(self.root / "trial.two_indices.csv", 4)
        result = workflow.compile_indices_csv(self.root)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.Reference_error.tolist(), [2, 4])
        self.assertTrue((result.Notes == "n/a").all())
        self.assertTrue((result.Time_to_find_escape_box == "Hole not found").all())
        self.assertEqual(result.file_name.tolist(), ["trial.one", "trial.two"])
        self.assertTrue((self.root / "all_indices.csv").exists())
        with patch("builtins.input", return_value="r") as ask:
            again = workflow.compile_indices_csv(self.root)
        ask.assert_called_once()
        self.assertEqual(len(again), 2)

    def test_configured_external_video_paths_and_unconfigured_results_are_included(self):
        outside = self.root / "other" / "trial.mp4"
        outside.parent.mkdir()
        outside.touch()
        project = self.root / "project"
        project.mkdir()
        pd.DataFrame({"file_name": [str(outside)]}).to_csv(project / "video_config.csv", index=False)
        self.metrics(outside.with_name("trial_indices.csv"))
        self.metrics(project / "orphan_indices.csv")
        result = workflow.compile_indices_csv(project)
        self.assertEqual(len(result), 2)
        self.assertIn(str(outside), result.video_path.tolist())
        self.assertIn("trial.mp4", result.file_name.tolist())

    def test_bad_or_duplicate_metric_files_warn_and_do_not_clobber_good_aggregate(self):
        existing = self.root / "all_indices.csv"
        existing.write_text("file_name,Reference_error\nold.avi,2\n")
        (self.root / "bad_indices.csv").write_text("metric,value\nError,1\nError,2\n")
        with self.assertWarnsRegex(UserWarning, "unique"):
            result = workflow.compile_indices_csv(self.root, on_existing="resume")
        self.assertTrue(result.empty)
        self.assertIn("old.avi", existing.read_text())
        with self.assertRaisesRegex(ValueError, "unique"):
            read_indices(self.root / "bad_indices.csv")

    def test_master_preserves_duplicate_basenames_and_source_summaries(self):
        originals = {}
        for folder, value in (("a", 1), ("b", 2)):
            project = self.root / folder
            self.metrics(project / "trial_indices.csv", value)
            (project / "trial.mp4").touch()
            workflow.compile_indices_csv(project)
            originals[project] = (project / "all_indices.csv").read_bytes()
        result = workflow.combine_all_indices_csv(self.root)
        self.assertEqual(result.file_name.tolist(), [str(self.root / "a/trial.mp4"), str(self.root / "b/trial.mp4")])
        self.assertEqual(result.video_name.tolist(), ["trial.mp4", "trial.mp4"])
        self.assertEqual(len(result.source_all_indices_csv.unique()), 2)
        self.assertTrue((self.root / "master_indices.csv").is_file())
        again = workflow.combine_all_indices_csv(self.root, on_existing="resume")
        self.assertEqual(len(again), 2)
        for project, before in originals.items():
            self.assertEqual((project / "all_indices.csv").read_bytes(), before)

    def test_master_resolves_old_summary_using_video_config_and_keeps_windows_paths(self):
        project = self.root / "project"
        project.mkdir()
        windows = r"C:\experiment\trial.avi"
        pd.DataFrame({"video": [windows]}).to_csv(project / "video_config.csv", index=False)
        pd.DataFrame({"file_name": ["trial.avi"], "Reference_error": [2]}).to_csv(project / "all_indices.csv", index=False)
        result = workflow.combine_all_indices_csv(self.root)
        self.assertEqual(result.iloc[0].file_name, windows)
        self.assertEqual(result.iloc[0].video_name, "trial.avi")

    def test_master_preserves_numeric_video_ids_when_videos_are_unavailable(self):
        self.metrics(self.root / "001_indices.csv")
        workflow.compile_indices_csv(self.root)
        master = workflow.combine_all_indices_csv(self.root)
        self.assertEqual(master.iloc[0].video_name, "001")
        self.assertEqual(master.iloc[0].file_name, str(self.root / "001"))

    def test_no_inputs_do_not_create_empty_results(self):
        self.assertTrue(workflow.compile_indices_csv(self.root).empty)
        self.assertTrue(workflow.combine_all_indices_csv(self.root).empty)
        self.assertFalse((self.root / "all_indices.csv").exists())
        self.assertFalse((self.root / "master_indices.csv").exists())

    def test_combined_outputs_cannot_overwrite_their_source_files(self):
        source = self.root / "trial_indices.csv"
        self.metrics(source)
        before = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "per-video"):
            workflow.compile_indices_csv(self.root, output_path=source, on_existing="overwrite")
        self.assertEqual(source.read_bytes(), before)
        workflow.compile_indices_csv(self.root)
        with self.assertRaisesRegex(ValueError, "distinct"):
            workflow.combine_all_indices_csv(self.root, output_path=self.root / "all_indices.csv",
                                             on_existing="overwrite")

    def test_compile_handles_windows_paths_and_m4v_videos(self):
        win_project = self.root / "win_project"
        win_project.mkdir()
        windows = r"C:\experiment\trial.avi"
        pd.DataFrame({"video": [windows]}).to_csv(win_project / "video_config.csv", index=False)
        self.metrics(win_project / "trial_indices.csv", 3)
        compiled_win = workflow.compile_indices_csv(win_project)
        self.assertEqual(compiled_win.loc[0, "file_name"], "trial.avi")
        self.assertEqual(compiled_win.loc[0, "video_path"], windows)

        m4v_project = self.root / "m4v_project"
        m4v_project.mkdir()
        (m4v_project / "clip.m4v").touch()
        self.metrics(m4v_project / "clip_indices.csv", 5)
        compiled_m4v = workflow.compile_indices_csv(m4v_project)
        self.assertEqual(compiled_m4v.loc[0, "file_name"], "clip.m4v")
        self.assertEqual(compiled_m4v.loc[0, "video_path"], str((m4v_project / "clip.m4v").resolve()))


if __name__ == "__main__":
    unittest.main()
