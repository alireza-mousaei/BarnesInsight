"""Outputs saved in the project folder, videos in several folders, and maze QC images at detection."""
import io
import json
import shutil
import tempfile
import threading
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import pandas as pd

import maze_qc
import maze_registration_core as reg_core
import workflow
from tests.helpers import synthetic_project


class ProjectFolderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        # One synthetic recording, copied into several folders under new names.
        self.seed = self.root / "seed"
        self.seed.mkdir()
        _video, self.config = synthetic_project(self.seed, fit_maze=False)
        self.config["DLC_suffix"] = "_DLC"

    def place(self, folder, name, *, dlc_folder=None):
        """Copy the seed video to ``folder/name.avi`` and its DLC file to *dlc_folder*."""
        folder.mkdir(parents=True, exist_ok=True)
        video = folder / f"{name}.avi"
        shutil.copyfile(self.seed / "trial.avi", video)
        if dlc_folder is not None:
            dlc_folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.seed / "trial_DLC.csv", dlc_folder / f"{name}_DLC.csv")
        return video

    def make_project(self, project, **kwargs):
        workflow.init_project(project, on_existing="overwrite", **kwargs)
        workflow.save_project_config(project, self.config)
        table = pd.read_csv(project / workflow.VIDEO_CONFIG_FILE)
        table["start_frame"], table["end_frame"] = 5, 59
        table["escape_box_coordinates"] = "(942, 512)"
        table.to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
        return table

    def files(self, folder):
        return sorted(p.name for p in folder.iterdir() if p.is_file())

    def test_videos_in_other_folders_keep_every_output_in_the_project(self):
        project = self.root / "project"
        first = self.place(self.root / "day1", "mouse_a", dlc_folder=self.root / "dlc" / "day1")
        second = self.place(self.root / "day2", "mouse_b", dlc_folder=self.root / "dlc" / "day2" / "run2")
        table = self.make_project(project, video_folders=[self.root / "day1", self.root / "day2"])
        self.assertEqual(sorted(Path(v).name for v in table.video), ["mouse_a.avi", "mouse_b.avi"])
        # Tracking files in subfolders are gathered into the project folder.
        moved = workflow.move_matching_dlc_files(project, self.root / "dlc", self.config, on_existing="overwrite")
        self.assertEqual(sorted(path.name for path in moved), ["mouse_a_DLC.csv", "mouse_b_DLC.csv"])

        workflow.detect_mazes(project)
        workflow.run_project(project)
        workflow.annotate_processed_videos(project, on_existing="overwrite")
        workflow.generate_trajectory_plots(project, dpi=72, on_existing="overwrite")

        for name in ("mouse_a", "mouse_b"):
            for suffix in ("_maze.json", "_merged.csv", "_indices.csv", "_event_timeline.csv",
                           "_analysis_state.json", "_annotated.mp4", "_trajectory.png"):
                self.assertTrue((project / f"{name}{suffix}").is_file(), name + suffix)
            self.assertTrue((project / "run_reports" / "maze_qc" / f"{name}_maze_qc.png").is_file())
        self.assertEqual(self.files(first.parent), ["mouse_a.avi"])
        self.assertEqual(self.files(second.parent), ["mouse_b.avi"])

        rows = pd.read_csv(project / "all_indices.csv").set_index("file_name")
        self.assertEqual(rows.loc["mouse_a.avi", "video_path"], str(first.resolve()))
        self.assertEqual(rows.loc["mouse_b.avi", "Maze_registration_status"], "good")
        compiled = workflow.compile_indices_csv(project, output_path=project / "again.csv",
                                                on_existing="overwrite")
        self.assertEqual(sorted(compiled.video_path), sorted([str(first.resolve()), str(second.resolve())]))

    def test_tracking_files_are_collected_from_subfolders(self):
        project = self.root / "project"
        for name in ("a", "b", "c", "d"):
            self.place(self.root / "videos", name)
        self.make_project(project, video_folders=self.root / "videos")
        dlc = self.root / "dlc"
        files = {
            "c_DLC.csv": dlc,                        # top level
            "a_DLC.csv": dlc / "x",
            "a_DLC.h5": dlc / "x",                   # DLC writes both
            "b_DLC.csv": dlc / "x" / "y",
            "b_DLC.h5": dlc / "x" / "y",
            "unrelated_DLC.csv": dlc / "x",          # no such video
            "a_filtered.csv": dlc / "x",             # wrong suffix
        }
        for name, folder in files.items():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(name)
        for folder in (dlc / "p", dlc / "q"):        # the same video twice
            folder.mkdir()
            (folder / "d_DLC.csv").write_text(str(folder))
            (folder / "d_DLC.h5").write_text(str(folder))

        moved = workflow.move_matching_dlc_files(project, dlc, self.config, recursive=False, on_existing="overwrite")
        self.assertEqual([path.name for path in moved], ["c_DLC.csv"])

        # Only CSV files are moved by default, never their H5 copies.
        with self.assertWarnsRegex(RuntimeWarning, "more than one matching tracking file") as caught:
            moved = workflow.move_matching_dlc_files(project, dlc, self.config, on_existing="overwrite")
        self.assertIn(str(dlc / "p" / "d_DLC.csv"), str(caught.warning))
        self.assertIn(str(dlc / "q" / "d_DLC.csv"), str(caught.warning))
        self.assertNotIn("d_DLC.h5", str(caught.warning))
        self.assertEqual(sorted(path.name for path in moved), ["a_DLC.csv", "b_DLC.csv"])
        self.assertEqual(sorted(p.name for p in project.glob("*_DLC.*")), ["a_DLC.csv", "b_DLC.csv", "c_DLC.csv"])
        for path in (dlc / "x" / "a_DLC.h5", dlc / "x" / "y" / "b_DLC.h5",
                     dlc / "x" / "unrelated_DLC.csv", dlc / "x" / "a_filtered.csv"):
            self.assertTrue(path.is_file(), path)
        self.assertTrue((dlc / "p" / "d_DLC.csv").is_file() and (dlc / "q" / "d_DLC.csv").is_file())

        # Searching a folder that contains the project leaves its files in place.
        with self.assertWarnsRegex(RuntimeWarning, "more than one matching tracking file"):
            moved = workflow.move_matching_dlc_files(project, self.root, self.config, on_existing="overwrite")
        self.assertEqual(moved, [])
        self.assertEqual((project / "a_DLC.csv").read_text(), "a_DLC.csv")

        with self.assertRaisesRegex(ValueError, "file_type must be one of csv, h5, slp, nwb, json, not 'both'"):
            workflow.move_matching_dlc_files(project, dlc, self.config, file_type="both")

    def test_h5_tracking_files_are_moved_on_request(self):
        project = self.root / "project"
        for name in ("a", "b", "c"):
            self.place(self.root / "videos", name)
        self.make_project(project, video_folders=self.root / "videos")
        dlc = self.root / "dlc"
        (dlc / "x").mkdir(parents=True)
        for name in ("a_DLC.csv", "a_DLC.h5", "b_DLC.hdf5", "c_DLC.csv"):
            (dlc / "x" / name).write_text(name)
        (dlc / "y").mkdir()
        (dlc / "y" / "c_DLC.h5").write_text("c")
        (project / "c_DLC.csv").write_text("existing")

        # .h5 and .hdf5 are both moved; a CSV already in the project folder is pointed out.
        with self.assertWarnsRegex(RuntimeWarning, r"will not be used:\n.*c_DLC.h5 \(c_DLC.csv is read\)") as caught:
            moved = workflow.move_matching_dlc_files(
                project, dlc, self.config, file_type=".H5", on_existing="overwrite")
        self.assertEqual(sorted(path.name for path in moved), ["a_DLC.h5", "b_DLC.hdf5", "c_DLC.h5"])
        self.assertIn(str(project / "c_DLC.h5"), str(caught.warning))
        self.assertNotIn("a_DLC.h5", str(caught.warning))
        self.assertTrue((dlc / "x" / "a_DLC.csv").is_file() and (dlc / "x" / "c_DLC.csv").is_file())
        self.assertFalse((project / "a_DLC.csv").exists())

        # Two H5 files for one video, even with different extensions, are left for the user.
        (dlc / "z").mkdir()
        (dlc / "z" / "a_DLC.hdf5").write_text("a")
        (dlc / "y" / "a_DLC.h5").write_text("a")
        (project / "a_DLC.h5").unlink()
        with self.assertWarnsRegex(RuntimeWarning, "more than one matching tracking file"):
            moved = workflow.move_matching_dlc_files(project, dlc, self.config, file_type="hdf5")
        self.assertEqual(moved, [])

    def test_dlc_files_are_expected_in_the_project_folder(self):
        project = self.root / "project"
        video = self.place(self.root / "videos", "mouse", dlc_folder=self.root / "videos")
        self.make_project(project, video_folders=self.root / "videos")
        workflow.detect_mazes(project)
        # A DLC file beside the video is not used.
        workflow.run_project(project)
        notes = pd.read_csv(project / "all_indices.csv").loc[0, "Notes"]
        self.assertIn("No tracking file for mouse.avi", notes)
        self.assertIn(str(project / "mouse_DLC.csv"), notes)
        self.assertFalse((project / "mouse_indices.csv").exists())
        # A relative dlc_file path is taken from the project folder.
        (project / "tracking").mkdir()
        shutil.move(self.root / "videos" / "mouse_DLC.csv", project / "tracking" / "pose.csv")
        table = pd.read_csv(project / workflow.VIDEO_CONFIG_FILE)
        table["dlc_file"] = "tracking/pose.csv"
        table.to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
        workflow.run_project(project, on_existing="overwrite")
        self.assertTrue((project / "mouse_indices.csv").is_file())
        report = json.loads(sorted((project / "run_reports").glob("run_*.json"))[-1].read_text(encoding="utf-8"))
        pose = report["videos"][0]["input_files"]["pose"]["path"]
        self.assertEqual(Path(pose), (project / "tracking" / "pose.csv").resolve())
        # Called on its own with output_dir, a relative path is taken from that folder too.
        self.assertEqual(
            workflow._resolve_dlc_path(video, "_DLC", "tracking/pose.csv", folder=project),
            (project / "tracking" / "pose.csv").resolve(),
        )
        self.assertEqual(workflow._resolve_dlc_path(video, "_DLC", None), video.parent / "mouse_DLC.csv")

    def test_video_names_must_be_unique_across_folders(self):
        project = self.root / "project"
        self.place(self.root / "day1", "mouse")
        self.place(self.root / "day2", "Mouse")
        with self.assertRaisesRegex(ValueError, "own file name.*mouse.avi.*Mouse.avi"):
            workflow.init_project(project, video_folders=[self.root / "day1", self.root / "day2"],
                                  on_existing="overwrite")
        with self.assertRaisesRegex(ValueError, "own file name"):
            workflow.init_project(project, video_folders=[self.root], recursive=True,
                                  on_existing="overwrite")
        # A hand-edited video_config.csv is checked the same way.
        pd.DataFrame(dict(video=[str(self.root / "day1" / "mouse.avi"), str(self.root / "day2" / "Mouse.avi")]
                          )).to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
        with self.assertRaisesRegex(ValueError, "own file name"):
            workflow.load_video_config(project, write_back=False)

    def test_subfolders_are_collected_on_request_and_review_videos_are_skipped(self):
        project = self.root / "project"
        self.place(project, "top")
        self.place(project / "cohort1", "deep")
        shutil.copyfile(project / "top.avi", project / "top_annotated.avi")
        table = self.make_project(project)
        self.assertEqual([Path(v).name for v in table.video], ["top.avi"])
        table = self.make_project(project, recursive=True)
        self.assertEqual(sorted(Path(v).name for v in table.video), ["deep.avi", "top.avi"])
        # A single folder can be given as a path, and resume adds new videos only.
        self.place(self.root / "later", "late")
        workflow.init_project(project, video_folders=self.root / "later", on_existing="resume")
        names = [Path(v).name for v in pd.read_csv(project / workflow.VIDEO_CONFIG_FILE).video]
        self.assertEqual(sorted(names), ["deep.avi", "late.avi", "top.avi"])

    def test_a_maze_file_beside_the_video_is_copied_into_the_project(self):
        project = self.root / "project"
        video = self.place(self.root / "day1", "mouse_a", dlc_folder=project)
        self.make_project(project, video_folders=[self.root / "day1"])
        legacy = reg_core.maze_json_path(video)
        workflow.detect_maze_for_video(video, self.config, output_path=legacy)
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("must not refit")):
            workflow.detect_mazes(project, on_existing="resume")
        self.assertEqual((project / "mouse_a_maze.json").read_bytes(), legacy.read_bytes())
        self.assertTrue(legacy.is_file())
        workflow.run_project(project)
        self.assertTrue((project / "mouse_a_indices.csv").is_file())


class DetectionQcTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.video, self.config = synthetic_project(self.root, fit_maze=False)
        second = self.root / "second.avi"
        shutil.copyfile(self.video, second)
        table = pd.read_csv(self.root / workflow.VIDEO_CONFIG_FILE)
        row = table.iloc[0].copy()
        row["video"], row["escape_box_coordinates"] = str(second), "(0, 0)"
        pd.concat([table, row.to_frame().T]).to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        self.qc = self.root / "run_reports" / "maze_qc"

    def test_parallel_workers_keep_project_order_and_report_one_progress_bar(self):
        # Force the second video to finish first. The failure and missing
        # video must each advance progress, without losing the other result.
        table = workflow.load_video_config(self.root, write_back=False)
        table.loc[2] = table.iloc[0].copy()
        table.loc[2, "video"] = str(self.root / "missing.avi")
        table.to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        both_running = threading.Barrier(2, timeout=5)
        second_saved = threading.Event()
        workers = set()
        result = reg_core.build_registration_from_homography(
            reg_core.params_to_homography([512, 512, 6, 6, 0, 0, 0, 0]),
            reg_core.MazeTemplateConfig(num_holes=6), image_size=(1024, 1024),
        )

        def detect(video, *args, **kwargs):
            workers.add(threading.get_ident())
            both_running.wait()
            if video == self.video:
                if not second_saved.wait(5):
                    raise AssertionError("Second video did not finish")
                raise ValueError("invalid frame")
            return result

        out, progress = io.StringIO(), io.StringIO()
        with patch.object(workflow, "detect_maze_for_video", side_effect=detect), \
             patch.object(workflow, "save_maze_qc", side_effect=lambda *a, **kw: second_saved.set()), \
             redirect_stdout(out), redirect_stderr(progress):
            summary = workflow.detect_mazes(self.root)
        self.assertEqual(len(workers), 2)
        self.assertEqual(summary.video.tolist(), table.video.tolist())
        self.assertEqual(summary.status.tolist(), ["error", result.quality.status, "missing"])
        self.assertIn("invalid frame", summary.error.iloc[0])
        self.assertIn("Detecting maze geometry", progress.getvalue())
        self.assertIn("3/3", progress.getvalue())
        self.assertEqual(progress.getvalue().count("\n"), 1)
        self.assertEqual(out.getvalue(), "")

    def test_invalid_maze_worker_count_is_rejected_before_processing(self):
        for workers in (0, -1, True, 1.5, "2"):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "max_workers"):
                workflow.detect_mazes(self.root, max_workers=workers)

    def test_each_fit_is_followed_by_its_qc_image(self):
        events = []
        fit, save = workflow.detect_maze_for_video, maze_qc.save_maze_qc_image

        def record_fit(video, *args, **kwargs):
            events.append(("fit", Path(video).name))
            return fit(video, *args, **kwargs)

        def record_save(path, video, result, **kwargs):
            events.append(("qc", Path(video).name, kwargs["image"] is not None,
                           kwargs["escape_hole"], kwargs["escape_click"]))
            return save(path, video, result, **kwargs)

        with patch.object(workflow, "detect_maze_for_video", side_effect=record_fit), \
             patch.object(maze_qc, "save_maze_qc_image", side_effect=record_save):
            workflow.detect_mazes(self.root, max_workers=1)
        # The image just fitted is reused; the escape hole is drawn once selected.
        self.assertEqual(events, [
            ("fit", "trial.avi"), ("qc", "trial.avi", True, 0, (942.0, 512.0)),
            ("fit", "second.avi"), ("qc", "second.avi", True, None, None),
        ])
        image = cv2.imread(str(self.qc / "trial_maze_qc.png"))
        self.assertEqual(image.shape[1], 1024)
        self.assertGreater(image.shape[0], 1024)  # header band above the frame

        # Rebuilding the image from the recorded frames gives the same picture.
        rebuilt = self.root / "rebuilt.png"
        maze_qc.save_maze_qc_image(rebuilt, self.video, reg_core.load_registration_json(
            self.root / "trial_maze.json"), escape_hole=0, escape_click=(942.0, 512.0))
        self.assertEqual(rebuilt.read_bytes(), (self.qc / "trial_maze_qc.png").read_bytes())

        # Resume keeps fits and their images, and only adds missing images.
        before = (self.qc / "trial_maze_qc.png").stat().st_mtime_ns
        (self.qc / "second_maze_qc.png").unlink()
        with patch.object(workflow, "detect_maze_for_video", side_effect=AssertionError("must not refit")):
            workflow.detect_mazes(self.root, on_existing="resume")
        self.assertEqual((self.qc / "trial_maze_qc.png").stat().st_mtime_ns, before)
        self.assertTrue((self.qc / "second_maze_qc.png").is_file())

        # Analysis makes no QC images and reports progress on one line.
        out, progress = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(progress):
            workflow.run_project(self.root)
        self.assertNotIn("Processing file:", out.getvalue())
        self.assertIn("Calculating indices", progress.getvalue())
        self.assertIn("2/2", progress.getvalue())
        self.assertEqual(progress.getvalue().count("\n"), 1)
        self.assertEqual(sorted(p.name for p in self.qc.iterdir()),
                         ["second_maze_qc.png", "trial_maze_qc.png"])
        self.assertEqual([p.name for p in (self.root / "run_reports").iterdir() if p.is_dir()], ["maze_qc"])

    def test_a_failed_qc_image_only_warns(self):
        with patch.object(maze_qc, "save_maze_qc_image", side_effect=OSError("disk full")), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = workflow.detect_mazes(self.root)
        self.assertTrue(any("disk full" in str(w.message) for w in caught))
        self.assertEqual(list(summary.status), ["good", "good"])
        self.assertTrue((self.root / "trial_maze.json").is_file())

    def test_save_maze_qc_can_redraw_a_saved_fit(self):
        workflow.detect_mazes(self.root)
        (self.qc / "trial_maze_qc.png").unlink()
        self.assertEqual(workflow.save_maze_qc(self.root, self.video), self.qc / "trial_maze_qc.png")
        self.assertTrue((self.qc / "trial_maze_qc.png").is_file())


if __name__ == "__main__":
    unittest.main()
