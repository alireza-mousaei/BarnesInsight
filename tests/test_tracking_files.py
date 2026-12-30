"""Tracking from other software is read with movement and scored like DeepLabCut's."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from functools import cache
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import h5py
import ndx_pose
import numpy as np
import pandas as pd
import pynwb
import sleap_io

import tracking_files
from tests.helpers import dlc_table, synthetic_project
from tracking_files import TrackingFileError, find_tracking_file, load_tracking_data, resolve_tracking_file
import workflow

PARTS = ["nose", "tail"]
VIDEO = sleap_io.Video(filename="trial.avi")
FRAMES = 6


@cache
def skeleton(*parts):
    """The skeleton of a SLEAP project, which all its instances share."""
    return sleap_io.Skeleton(list(parts), name="mouse")


def prediction(points, parts, track=None):
    """A SLEAP instance predicted at *points*: the x, y and score of each body part."""
    points = np.asarray(points, dtype=float)
    return sleap_io.PredictedInstance.from_numpy(
        points[:, :2], skeleton=skeleton(*parts), point_scores=points[:, 2], score=.9, track=track)


def mouse(x, score=.9, *, parts=PARTS, track=None):
    """A SLEAP instance predicted with every body part at *x*."""
    return prediction([(x, y, score) for y in range(len(parts))], parts, track)


def placed_by_hand(x):
    """A SLEAP instance that a person placed or corrected, which has no scores."""
    return sleap_io.Instance.from_numpy(np.array([(x, y) for y in range(len(PARTS))], dtype=float),
                                        skeleton=skeleton(*PARTS))


def save_sleap(path, frames, *, video=VIDEO, videos=(VIDEO,)):
    """Save {frame: [instances]} as a SLEAP project (.slp) or analysis file (.h5)."""
    frames = [sleap_io.LabeledFrame(video=video, frame_idx=i, instances=found) for i, found in frames.items()]
    used = [instance.skeleton for frame in frames for instance in frame.instances] or [skeleton(*PARTS)]
    labels = sleap_io.Labels(frames, videos=list(videos), skeletons=used[:1])
    (sleap_io.save_slp if path.suffix == ".slp" else sleap_io.save_analysis_h5)(labels, str(path))
    return path


def save_nwb(path, *animals, rate=20.):
    """Save one PoseEstimation object for each {body part: array of x, y, confidence}."""
    file = pynwb.NWBFile("test", "id", datetime(2026, 1, 1, tzinfo=timezone.utc))
    file.subject = pynwb.file.Subject(subject_id="mouse", species="Mus musculus")
    for i, animal in enumerate(animals):
        module = file.create_processing_module(name=f"behavior{i or ''}", description="pose")
        nodes = ndx_pose.Skeleton(name="skeleton", nodes=list(animal))
        module.add(ndx_pose.Skeletons(skeletons=[nodes]))
        module.add(ndx_pose.PoseEstimation(name="pose", skeleton=nodes, pose_estimation_series=[
            ndx_pose.PoseEstimationSeries(name=part, data=values[:, :2], confidence=values[:, 2], rate=rate,
                                          unit="pixels", reference_frame="(0, 0) is the top left corner")
            for part, values in animal.items()]))
    with pynwb.NWBHDF5IO(str(path), "w") as stream:
        stream.write(file)
    return path


def save_coco(path, frames, *, score=.99):
    """Save {frame: [points of one animal, ...]} as COCO keypoint results."""
    path.write_text(json.dumps([
        dict(image_id=frame, category_id=1, score=score, keypoints=[float(c) for x, y in points for c in (x, y, 2)])
        for frame, animals in frames.items() for points in animals
    ]), encoding="utf-8")
    return path


def synthetic_tracking(project):
    """The body parts of ``synthetic_project``, and each one's x, y and likelihood on every frame."""
    parts = workflow.DEFAULT_ANTERIOR + workflow.DEFAULT_POSTERIOR
    table = pd.read_csv(project / "trial_DLC.csv", header=[0, 1, 2], index_col=0)
    return parts, table.to_numpy().reshape(len(table), len(parts), 3)


class TrackingFileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def read(self, path, parts=PARTS, *, start=0, end=FRAMES - 1, total=FRAMES):
        """Return the table, how it was read, and the toolkit's warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            table, source = load_tracking_data(path, parts, start_frame=start, end_frame=end, total_frames=total)
        self.assertEqual(table.index.tolist(), list(range(total)))
        return table, source, [str(w.message) for w in caught if w.category is workflow.TrackingFileWarning]


class FormatTests(TrackingFileTests):
    def test_every_format_gives_the_scores_of_the_same_deeplabcut_file(self):
        project = self.root / "project"
        project.mkdir()
        video, config = synthetic_project(project)
        parts, values = synthetic_tracking(project)
        instances = {frame: [prediction(points, parts)] for frame, points in enumerate(values)}
        keypoints = [f"keypoint_{i}" for i in range(len(parts))]  # COCO results do not name body parts.
        files = [
            (save_sleap(project / "sleap.slp", instances), "SLEAP", {}),
            (save_sleap(project / "sleap.analysis.h5", instances), "SLEAP", {}),
            (save_nwb(project / "pose.nwb", {part: values[:, i] for i, part in enumerate(parts)}), "NWB", {}),
            (save_coco(project / "coco.json", {i: [points[:, :2]] for i, points in enumerate(values)}), "COCO",
             {"anterior_bodyparts": keypoints[:4], "posterior_bodyparts": keypoints[4:]}),
        ]

        def score(path, **settings):
            output = self.root / path.name
            output.mkdir()
            *_, indices = workflow.recognize_maze_and_process(
                str(video), config | settings, 5, 59, (942, 512), dlc_file=str(path), output_dir=output,
                maze_file=str(project / "trial_maze.json"), on_existing="overwrite")
            state = json.loads((output / "trial_analysis_state.json").read_text(encoding="utf-8"))
            return indices, pd.read_csv(output / "trial_merged.csv"), state["analysis_parameters"]["tracking"]

        indices, merged, source = score(project / "trial_DLC.csv")
        self.assertEqual(source, {"format": "DeepLabCut layout", "reader": "BarnesInsight"})
        for path, name, settings in files:
            with self.subTest(file=path.name):
                actual, table, source = score(path, **settings)
                self.assertEqual({k: str(v) for k, v in actual.items()}, {k: str(v) for k, v in indices.items()})
                pd.testing.assert_frame_equal(table, merged)
                self.assertEqual(source["format"], name)
                self.assertRegex(source["reader"], r"^movement \d")

    def test_missing_frames_keep_the_frame_numbers_of_the_video(self):
        expected = [np.nan, 11, np.nan, 13, 14, np.nan]
        frames = {1: [mouse(11)], 3: [mouse(13)], 4: [mouse(14)]}
        for name in ("a.slp", "a.h5"):
            table, _, messages = self.read(save_sleap(self.root / name, frames))
            np.testing.assert_array_equal(table["nose"], expected, err_msg=name)
            np.testing.assert_array_equal(table["tail.1"], np.where(np.isnan(expected), np.nan, 1), err_msg=name)
            self.assertEqual(messages, [])
        # COCO results can list the images in any order.
        points = {frame: [[(10 + frame, 0), (10 + frame, 1)]] for frame in (4, 1, 3)}
        table, _, _ = self.read(save_coco(self.root / "a.json", points), ["keypoint_0", "keypoint_1"])
        np.testing.assert_array_equal(table["keypoint_0"], expected)

    def test_confidence_above_one_is_capped_and_missing_confidence_is_reported(self):
        # SLEAP's scores can be slightly above 1, which the keypoint filter would reject.
        table, source, messages = self.read(save_sleap(
            self.root / "a.slp", {0: [mouse(1, score=1.03)], 1: [mouse(2, score=.4)], 2: [placed_by_hand(3)]}))
        np.testing.assert_allclose(table["nose.2"], [1, .4, 1, np.nan, np.nan, np.nan], rtol=1e-6)
        self.assertEqual((source["points_without_confidence"], messages), (2, []))

        _, _, messages = self.read(save_sleap(self.root / "b.slp", {0: [placed_by_hand(1)]}))
        self.assertRegex(" ".join(messages), "no confidence scores.*dlc_confidence_cutoff has no effect")
        with self.assertRaisesRegex(TrackingFileError, "between 0 and 1, but the highest is 85"):
            self.read(save_sleap(self.root / "c.slp", {0: [mouse(1, score=85)]}))

    def test_nwb_rows_must_be_video_frames(self):
        pose = np.column_stack([np.arange(FRAMES), np.ones(FRAMES), np.full(FRAMES, .8)]).astype(float)
        pose[2] = np.nan
        table, _, _ = self.read(save_nwb(self.root / "a.nwb", {"nose": pose, "tail": pose}))
        np.testing.assert_array_equal(table["nose"], [0, 1, np.nan, 3, 4, 5])

        # Some exports leave out a body part's missing frames, which would shift its later positions in time.
        shorter = np.delete(pose, 2, axis=0)
        for animals, reason in [
            ([{"nose": pose, "tail": shorter}], "one row per video frame.*nose: 6, tail: 5"),
            ([{"nose": shorter, "tail": shorter}], "one row per video frame"),
            ([{"nose": pose, "tail": pose}] * 2, "one PoseEstimation object.*holds 2"),
            ([], "one PoseEstimation object.*holds 0"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(TrackingFileError, reason):
                self.read(save_nwb(self.root / "b.nwb", *animals))

    def test_files_that_cannot_be_scored_are_refused_with_the_reason(self):
        other_video = sleap_io.Video(filename="other.avi")
        frames = {i: [mouse(i)] for i in range(FRAMES)}
        long = save_sleap(self.root / "long.slp", {**frames, 9: [mouse(9)]})
        ones = np.ones(FRAMES)
        anipose = {f"{part}_{column}": ones for part in PARTS for column in ("x", "y", "z", "score", "error", "ncams")}
        anipose |= {"fnum": range(FRAMES)} | {f"center_{i}": ones for i in range(3)}
        anipose |= {f"M_{i}{j}": ones for i in range(3) for j in range(3)}
        pd.DataFrame(anipose).to_csv(self.root / "3d.csv", index=False)
        boxes = pd.DataFrame({
            "filename": [f"{i}.png" for i in range(FRAMES)], "file_size": 1,
            "file_attributes": [json.dumps({"frame": i}) for i in range(FRAMES)], "region_count": 1, "region_id": 0,
            "region_shape_attributes": json.dumps({"name": "rect", "x": 1, "y": 1, "width": 5, "height": 5}),
            "region_attributes": json.dumps({"track": "1"}),
        })
        boxes.to_csv(self.root / "boxes.csv", index=False)
        (self.root / "sleap.csv").write_text("track,frame_idx,nose.x,nose.y,nose.score\n,0,1,2,0.9\n")
        (self.root / "damaged.slp").write_bytes(b"not a SLEAP file")
        (self.root / "notes.txt").write_text("notes")
        with h5py.File(self.root / "other.h5", "w") as file:
            file["data"] = ones
        for path, reason in [
            (save_sleap(self.root / "two.slp", frames, videos=(VIDEO, other_video)), "holds 2 videos"),
            (save_sleap(self.root / "empty.slp", {}), "no tracked body parts"),
            (long, "tracking for frame 9, but the video's frames are 0 to 5"),
            (save_sleap(self.root / "parts.slp", {0: [mouse(1, parts=["head", "tail"])]}),
             "no body part called nose. It has: head, tail"),
            (self.root / "3d.csv", "3D positions"),
            (self.root / "boxes.csv", "bounding boxes"),
            (self.root / "sleap.csv", "not a tracking CSV.*analysis .h5 or .slp file"),
            (self.root / "damaged.slp", "could not be read in the SLEAP format"),
            (self.root / "other.h5", "could not be read in the SLEAP format"),
            (save_sleap(self.root / "a.hdf5", frames), "Rename it to end in .h5"),
            (self.root / "notes.txt", "not a supported tracking file"),
        ]:
            with self.subTest(file=path.name), self.assertRaisesRegex(TrackingFileError, reason):
                self.read(path)


class SingleMouseTests(TrackingFileTests):
    def test_a_track_broken_into_pieces_is_one_mouse(self):
        first, second = sleap_io.Track("track_0"), sleap_io.Track("track_1")
        frames = {0: [mouse(1, track=first)], 1: [mouse(2, track=first)], 3: [mouse(4, track=second)]}
        for name in ("a.slp", "a.h5"):
            table, source, messages = self.read(save_sleap(self.root / name, frames))
            np.testing.assert_array_equal(table["nose"], [1, 2, np.nan, 4, np.nan, np.nan], err_msg=name)
            self.assertEqual(source["tracks"], ["track_0", "track_1"])
            self.assertRegex(" ".join(messages), "2 tracks.*read as one mouse: track_0, track_1")

    def test_two_animals_are_refused_only_during_the_trial(self):
        # For example, the experimenter's hand before the mouse is released.
        first, second = sleap_io.Track("mouse"), sleap_io.Track("hand")
        frames = {0: [mouse(1, track=first), mouse(50, track=second)]}
        frames |= {i: [mouse(i + 1, track=first)] for i in range(1, FRAMES)}
        for name in ("a.slp", "a.h5"):
            path = save_sleap(self.root / name, frames)
            with self.assertRaisesRegex(TrackingFileError, r"more than one detection on 1 frame\(s\).*frame 0"):
                self.read(path)
            table, source, messages = self.read(path, start=1)
            np.testing.assert_array_equal(table["nose"], [np.nan, 2, 3, 4, 5, 6], err_msg=name)
            self.assertEqual((source["tracks"], messages), (["mouse"], []))

    def test_sleap_instances_that_movement_leaves_out_are_noticed(self):
        # Without tracks, movement keeps only the last instance on each frame.
        with self.assertRaisesRegex(TrackingFileError, "more than one detection on 1 frame.*frame 1"):
            self.read(save_sleap(self.root / "a.slp", {0: [mouse(1)], 1: [mouse(2), mouse(50)]}))
        # A correction by hand replaces the prediction; it is not a second animal.
        table, _, messages = self.read(save_sleap(
            self.root / "b.slp", {0: [mouse(1)], 1: [mouse(7), placed_by_hand(2)]}))
        self.assertEqual((table["nose"].tolist()[:2], messages), ([1, 2], []))
        # With tracks, movement leaves out the instances that have none.
        track = sleap_io.Track("track_0")
        table, _, messages = self.read(save_sleap(
            self.root / "c.slp", {0: [mouse(1, track=track)], 1: [mouse(2)], 2: [mouse(3, track=track)]}))
        np.testing.assert_array_equal(table["nose"][:3], [1, np.nan, 3])
        self.assertRegex(" ".join(messages), r"1 frame\(s\) of the trial where the only instance has no track")


class ReaderChoiceTests(TrackingFileTests):
    def test_deeplabcut_files_do_not_need_movement(self):
        dlc_table(range(FRAMES)).to_csv(self.root / "a.csv")
        dlc_table(range(FRAMES)).to_hdf(self.root / "b.h5", key="df_with_missing")
        sleap = save_sleap(self.root / "c.slp", {0: [mouse(1)]})
        with patch.dict(sys.modules, {"movement": None}):
            for name in ("a.csv", "b.h5"):
                table, source, _ = self.read(self.root / name, ["front", "back"])
                self.assertEqual((table["front"].tolist(), source["reader"]), ([20] * FRAMES, "BarnesInsight"))
            with self.assertRaisesRegex(ImportError, "c.slp.*needs the movement package.*requirements.txt"):
                self.read(sleap)

    def test_movement_is_imported_only_when_needed_and_leaves_warnings_alone(self):
        dlc_table(range(FRAMES)).to_csv(self.root / "a.csv")
        save_sleap(self.root / "b.slp", {0: [mouse(1)]})
        script = """
import sys, warnings
from tracking_files import load_tracking_data
show, frames = warnings.showwarning, dict(start_frame=0, end_frame=5, total_frames=6)
load_tracking_data(sys.argv[1], ["front"], **frames)
assert "movement" not in sys.modules
load_tracking_data(sys.argv[2], ["nose"], **frames)
assert "movement" in sys.modules and warnings.showwarning is show
"""
        subprocess.run([sys.executable, "-c", script, str(self.root / "a.csv"), str(self.root / "b.slp")],
                       cwd=Path(tracking_files.__file__).parent, check=True, timeout=120)

    def test_files_are_found_by_name_with_any_supported_ending(self):
        self.assertEqual(find_tracking_file(self.root, "trial_DLC"), self.root / "trial_DLC.csv")
        for suffix in reversed(tracking_files.TRACKING_SUFFIXES):  # Each new file comes before the earlier ones.
            path = self.root / f"trial.v1_DLC{suffix}"
            path.write_text("")
            self.assertEqual(find_tracking_file(self.root, "trial.v1_DLC"), path)

    def test_a_sleap_h5_is_used_even_beside_a_csv(self):
        # Of DeepLabCut's CSV and H5 copies of the same tracking, the CSV is read.
        dlc_table(range(FRAMES)).to_csv(self.root / "a.csv")
        dlc_table(range(FRAMES)).to_hdf(self.root / "a.h5", key="df_with_missing")
        self.assertEqual(resolve_tracking_file(self.root / "a.h5"), self.root / "a.csv")
        sleap = save_sleap(self.root / "a.h5", {0: [mouse(1)]})
        self.assertEqual(resolve_tracking_file(sleap), sleap)
        self.assertEqual(self.read(sleap)[1]["format"], "SLEAP")

    def test_a_project_scores_sleap_files_found_by_name(self):
        project, tracking = self.root / "project", self.root / "tracking"
        project.mkdir()
        tracking.mkdir()
        _, config = synthetic_project(project)
        parts, values = synthetic_tracking(project)
        (project / "trial_DLC.csv").unlink()
        tracks = sleap_io.Track("track_0"), sleap_io.Track("track_1")
        save_sleap(tracking / "trial.predictions.slp", {
            frame: [prediction(points, parts, tracks[frame >= 30])] for frame, points in enumerate(values)})
        config["DLC_suffix"] = ".predictions"
        workflow.save_project_config(project, config)
        table = pd.read_csv(project / workflow.VIDEO_CONFIG_FILE)
        table["dlc_file"] = ""
        table.to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
        with redirect_stdout(io.StringIO()):
            moved = workflow.move_matching_dlc_files(project, tracking, config, file_type="slp")
            self.assertEqual(moved, [project / "trial.predictions.slp"])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                workflow.run_project(project)
        self.assertTrue(any(w.category is workflow.TrackingFileWarning for w in caught))
        row = pd.read_csv(project / "all_indices.csv").iloc[0]
        self.assertIn("read as one mouse: track_0, track_1", row["Notes"])
        self.assertTrue((project / "trial_indices.csv").is_file())
        report = json.loads(next((project / "run_reports").glob("run_*.json")).read_text(encoding="utf-8"))
        self.assertEqual(Path(report["videos"][0]["input_files"]["pose"]["path"]), project / "trial.predictions.slp")


if __name__ == "__main__":
    unittest.main()
