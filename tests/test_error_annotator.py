"""Counting errors by hand: the annotation window, its files and the project step."""
import io
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd
from PyQt6.QtCore import QEvent, QPoint, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

import barnes_maze as bm
import error_annotator as annotator
import hand_scores
import maze_registration_core as core
import workflow
from pyqt_player import QMediaPlayer, QUrl
from tests.helpers import wait_for_gui
from tests.test_video_orientation import picture, write_rotated_video

HOLES, SIZE, FPS = 12, (320, 240), 10


def fitted_maze(size=SIZE, *, approved=True):
    """A round overhead maze in the middle of the picture."""
    width, height = size
    radius = 0.47 * min(size)
    result = core.build_registration_from_homography(
        np.array([[radius, 0, width / 2], [0, radius, height / 2], [0, 0, 1.0]]),
        core.MazeTemplateConfig(num_holes=HOLES, ring_radius=0.85, hole_radius=0.06),
        image=np.full((height, width, 3), 200, np.uint8), image_size=size)
    result.registration_source.update(user_reviewed=approved, user_approved=approved)
    return result


def write_video(path, frames=40, size=SIZE):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable")
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), 40 + 4 * i, np.uint8))
    writer.release()
    return path


class AnswerPrompt:
    """Answer the next message boxes by pressing the button with each given text."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def __enter__(self):
        def answer(box):
            text = self.answers.pop(0)
            next(button for button in box.buttons() if button.text().replace("&", "") == text).click()
            return 0
        self._patch = patch.object(QMessageBox, "exec", answer)
        self._patch.start()
        return self

    def __exit__(self, *_exc):
        self._patch.stop()
        assert not self.answers, f"not asked: {self.answers}"


class ErrorNameTests(unittest.TestCase):
    def test_visits_are_named_as_first_later_or_immediate_returns(self):
        R, W, P = "Reference_error", "Working_error", "Repetitive_error"
        self.assertEqual(bm.classify_visits([3, 3, 5, 3, 3, 5], 9), [R, P, R, W, P, W])
        self.assertEqual(bm.classify_visits([3, 9, 3, 4, 9], 9), [R, None, None, None, None])
        self.assertEqual(bm.classify_visits([9, 9, 1], 9), [None, None, None])
        self.assertEqual(bm.classify_visits([], 9), [])


class AnnotatorTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def close(self, window):
        window._changed = False
        window.close()

    def open(self, video=None, maze=None, escape=0, **options):
        video = video or write_video(self.root / "trial.avi")
        options = {"start_frame": 5, "end_frame": 34, "frame_rate": FPS, "frame_rate_mode": "constant",
                   "max_trial_duration": 180} | options
        window = annotator.ErrorAnnotator(str(video), maze or fitted_maze(), escape, **options)
        self.addCleanup(self.close, window)
        window.show()
        return window

    @staticmethod
    def click(window, hole, *, offset=(0, 0)):
        position = window.canvas.to_widget(window.canvas.centers[hole])
        point = QPoint(round(position.x()) + offset[0], round(position.y()) + offset[1])
        QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=point)

    def mark(self, window, frame, hole):
        window._go_to(frame)
        self.click(window, hole)

    @staticmethod
    def named(window):
        return [(visit.frame, visit.hole, kind) for visit, kind in window.named_visits()]


class AnnotatorWindowTests(AnnotatorTestCase):
    def test_clicks_are_counted_with_the_rules_of_the_analysis(self):
        window = self.open()
        self.assertEqual(window.trial, (5, 34))
        self.assertEqual(window.current_frame(), 5)
        for frame, hole in [(6, 3), (8, 3), (10, 5), (12, 3), (20, 0), (25, 7)]:
            self.mark(window, frame, hole)
        self.assertEqual([kind for *_visit, kind in self.named(window)],
                         ["Reference_error", "Repetitive_error", "Reference_error", "Working_error",
                          "Escape_hole", "Not_counted"])
        self.assertEqual(window.scores(), {"Reference_error": 2, "Working_error": 1, "Repetitive_error": 1,
                                           "Time_to_find_escape_box": 1.5})
        self.assertEqual([label.text() for label in window.countLabels.values()], ["2", "1", "1"])
        self.assertIn("1.5 s", window.escapeLabel.text())

    def test_errors_are_renamed_when_visits_are_added_or_removed(self):
        window = self.open()
        self.mark(window, 20, 3)
        self.mark(window, 10, 3)  # Went back: the earlier visit is now the first one.
        self.assertEqual(self.named(window), [(10, 3, "Reference_error"), (20, 3, "Repetitive_error")])
        self.mark(window, 15, 4)
        self.assertEqual(self.named(window)[-1], (20, 3, "Working_error"))
        QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(self.named(window)[-1], (20, 3, "Repetitive_error"))
        window.visitTable.selectRow(0)
        QTest.keyClick(window, Qt.Key.Key_Delete)
        self.assertEqual(self.named(window), [(20, 3, "Reference_error")])

    def test_undoing_a_click_restores_the_picture_at_once(self):
        window = self.open()
        window._go_to(10)
        wait_for_gui(lambda: window._shown_frame == 10)

        def picture_now():
            return window.canvas.grab().toImage()

        for hole in (3, 0):  # Hole 0 is the escape hole.
            for remove in (window.undo, lambda: (window.visitTable.selectRow(0), window.delete_selected())):
                before = picture_now()
                self.click(window, hole)
                self.assertNotEqual(picture_now(), before)
                remove()
                self.assertEqual(picture_now(), before)

    def test_stray_clicks_are_not_counted(self):
        window = self.open()
        self.mark(window, 10, 3)
        self.click(window, 3)  # Same frame.
        window._go_to(11)  # The video moved on before the second half of a double click.
        position = window.canvas.to_widget(window.canvas.centers[3])
        left = Qt.MouseButton.LeftButton
        QApplication.sendEvent(window.canvas, QMouseEvent(
            QEvent.Type.MouseButtonDblClick, position, window.canvas.mapToGlobal(position), left, left,
            Qt.KeyboardModifier.NoModifier))
        self.assertIn("counted once", window.messageLabel.text())
        self.mark(window, 2, 4)  # Before the trial.
        self.mark(window, 36, 4)  # After it.
        window._go_to(12)
        center = window.canvas.picture_rect().center()  # The middle of the maze is far from every hole.
        QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=center.toPoint())
        self.assertEqual(self.named(window), [(10, 3, "Reference_error")])
        self.click(window, 4, offset=(6, 6))  # Near a hole is close enough.
        self.assertEqual(self.named(window)[-1], (12, 4, "Reference_error"))

    def test_hint_names_what_a_click_would_count_as(self):
        window = self.open()
        self.mark(window, 10, 3)
        window._go_to(14)
        self.assertIn("Repetitive", window._hint(3)[0])
        self.assertIn("Reference", window._hint(4)[0])
        self.assertIn("Escape hole", window._hint(0)[0])
        window._go_to(8)  # Before the visit was marked.
        self.assertIn("Reference", window._hint(3)[0])
        window._go_to(2)
        self.assertIn("outside the trial", window._hint(3)[0])

    def test_speed_and_the_end_of_the_trial(self):
        window = self.open()
        window.player.stop()
        window.player.setSource(QUrl())
        window.player = player = Mock()
        player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
        player.duration.return_value = 4000
        window.speedBox.setCurrentIndex(window.speedBox.findData(0.25))
        player.setPlaybackRate.assert_called_with(0.25)
        QTest.keyClick(window, Qt.Key.Key_Up)
        player.setPlaybackRate.assert_called_with(0.5)
        for _ in range(20):
            QTest.keyClick(window, Qt.Key.Key_Up)
        player.setPlaybackRate.assert_called_with(4.0)

        window._exit_frame_preview()
        for position, paused in ((3000, False), (3300, False), (3500, True)):
            player.pause.reset_mock()
            player.position.return_value = position
            window.update_slider(position)
            self.assertEqual(player.pause.called, paused, position)
        self.assertEqual(window.current_frame(), 34)
        self.assertIn("End of the marked trial", window.messageLabel.text())

    def test_maze_matches_the_upright_picture_of_rotated_videos(self):
        maze = fitted_maze((160, 96))
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                video = write_rotated_video(self.root / f"v{angle}.mp4", [picture()] * 30, angle, fps=FPS)
                window = self.open(video, maze, start_frame=0, end_frame=29)
                window.mazeBox.setChecked(False)

                def assert_upright():
                    image = window.canvas.grab().toImage()
                    ratio = image.devicePixelRatio()
                    for point, channel in (((24, 24), 0), ((136, 72), 2), ((136, 24), 1)):
                        position = window.canvas.to_widget(point)
                        color = image.pixelColor(round(position.x() * ratio), round(position.y() * ratio))
                        self.assertEqual(int(np.argmax(color.getRgb()[:3])), channel, point)

                wait_for_gui(lambda: window._shown_frame == 0)
                assert_upright()
                window.toggle_play()
                wait_for_gui(lambda: window.canvas._still_image is None and window.canvas._image() is not None)
                assert_upright()
                self.close(window)

    def test_closing_asks_about_unsaved_visits(self):
        save = Mock()
        window = self.open(save=save)
        window.reject()  # Nothing marked: no question.
        self.assertFalse(window.isVisible())

        window = self.open(save=save)
        self.mark(window, 10, 0)
        with AnswerPrompt("Cancel"):
            window.close()
        self.assertTrue(window.isVisible())
        with AnswerPrompt("Discard"):
            window.reject()
        self.assertFalse(window.isVisible())
        self.assertIsNone(window.result)
        save.assert_not_called()

        window = self.open(save=save)
        self.mark(window, 10, 0)
        with AnswerPrompt("Save"):
            window.abort_labeling()
        self.assertTrue(window.aborted)
        self.assertEqual(save.call_count, 1)

    def test_done_confirms_a_missing_escape_hole_and_survives_a_failed_save(self):
        save = Mock(side_effect=[PermissionError("the file is open"), None])
        window = self.open(save=save)
        self.mark(window, 10, 3)
        with AnswerPrompt("Keep annotating"):
            window.finish_and_close()
        self.assertTrue(window.isVisible())
        with AnswerPrompt("It never did: save"), patch.object(QMessageBox, "critical") as error:
            window.finish_and_close()
        self.assertIn("the file is open", error.call_args.args[2])
        self.assertTrue(window.isVisible())
        with AnswerPrompt("It never did: save"):
            window.finish_and_close()
        self.assertFalse(window.isVisible())
        self.assertEqual(window.result["Time_to_find_escape_box"], np.inf)

    def test_time_limit_and_recorded_frame_times_are_used(self):
        video = write_video(self.root / "trial.avi")
        window = self.open(video, max_trial_duration=1.0)
        self.assertEqual(window.trial, (5, 15))
        window = self.open(video, frame_rate=99, frame_rate_mode="variable")  # Read from the file, not 99.
        wait_for_gui(lambda: window._timing_ready and window.trial is not None)
        self.mark(window, 25, 0)
        self.assertAlmostEqual(window.scores()["Time_to_find_escape_box"], 2.0, places=3)


class HandScoreFileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "hand_scores.csv"

    def load(self, text):
        self.file.write_text(text, encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            return hand_scores.load_hand_scores(self.file)

    def test_saving_keeps_everything_else_in_the_file(self):
        self.file.write_text("\ufeffvideo;animal;Reference_error;notes;Total_errors\n"
                             "Maus ä.mp4;m1;3;pinched, tail;4\nB;m2;;;\n", encoding="utf-8")
        scores = {"Reference_error": 2, "Working_error": 1, "Repetitive_error": 0,
                  "Time_to_find_escape_box": 12.468}
        hand_scores.save_hand_score(self.file, "/videos/maus ä.mp4", scores)
        hand_scores.save_hand_score(self.file, "B.avi", scores | {"Time_to_find_escape_box": np.inf})
        hand_scores.save_hand_score(self.file, "/videos/C.mp4", scores)
        text = self.file.read_bytes().decode("utf-8").splitlines()
        self.assertEqual(text, [
            "\ufeffvideo;animal;Reference_error;notes;Total_errors;Working_error;Repetitive_error;"
            "Time_to_find_escape_box",
            "Maus ä.mp4;m1;2;pinched, tail;3;1;0;12,47", "B;m2;2;;;1;0;never", "C.mp4;;2;;;1;0;12,47"])
        self.assertEqual(hand_scores.scored_videos(self.file), {"maus ä", "b", "c"})
        with redirect_stdout(io.StringIO()):
            table = hand_scores.load_hand_scores(self.file)
        self.assertEqual(table["Time_to_find_escape_box"].tolist(), [12.47, np.inf, 12.47])
        self.assertEqual(table["animal"].tolist(), ["m1", "m2", "C"])

    def test_entries_that_cannot_be_read_are_reported(self):
        header = "video,Reference_error\n"
        for text, message in {
            header + "A,x\n": "not a number", header + "A,-1\n": "0 or more", header + "A,never\n": "write 0",
            header + "A,\n": "No hand scores", header + "A.mp4,1\nA.avi,2\n": "more than once",
            header + ",2\n": "no video name", "name,Reference_error\nA,1\n": "'video' column",
            "video,errors\nA,1\n": "at least one of these columns",
        }.items():
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                self.load(text)
        self.assertEqual(self.load(header + "A,0\nB,\n").index.tolist(), ["A"])


class ProjectStepTests(AnnotatorTestCase):
    def setUp(self):
        super().setUp()
        config = workflow.load_default_config()
        config.update(num_of_holes=HOLES, video_fps=FPS, frame_rate_mode="constant")
        workflow.save_project_config(self.root, config)
        maze = fitted_maze()
        click = annotator.MazeCanvas(maze, 0).centers[4] + 2
        rows = []
        for name in ("a", "b", "unmarked", "no_hole", "no_maze", "unapproved", "missing"):
            if name != "missing":
                write_video(self.root / f"{name}.avi")
            if name != "no_maze":
                core.save_registration_json(self.root / f"{name}_maze.json", maze)
            rows.append({"video": f"{name}.avi", "start_frame": 0 if name == "unmarked" else 5,
                         "end_frame": 0 if name == "unmarked" else 34, "dlc_file": "",
                         "escape_box_coordinates": "(0, 0)" if name == "no_hole" else str(tuple(click.tolist()))})
        pd.DataFrame(rows).to_csv(self.root / workflow.VIDEO_CONFIG_FILE, index=False)
        self.scores = self.root / "parameter_screen" / "hand_scores.csv"
        self.opened = []

    def run_step(self, on_existing=None, visits=((10, 1), (12, 1), (20, 4)), last=None):
        """Run the step, marking *visits* in each window and pressing Done (or calling *last*)."""
        refuse = core.check_registration_approved

        def check(result, *, label=""):
            if label.startswith("unapproved"):
                raise core.MazeRegistrationNotApproved("not approved")
            return refuse(result, label=label)

        def work(window):
            self.addCleanup(self.close, window)
            window.show()
            self.opened.append((Path(window.video_path).stem, window.escape_hole, self.named(window)))
            for frame, hole in visits:
                self.mark(window, frame, hole)
            (last or annotator.ErrorAnnotator.finish_and_close)(window)

        output = io.StringIO()
        with (patch.object(annotator.ErrorAnnotator, "exec", work), redirect_stdout(output),
              patch.object(core, "check_registration_approved", check)):
            self.assertEqual(workflow.annotate_errors(self.root, on_existing=on_existing), self.scores)
        return output.getvalue()

    def test_counts_are_saved_for_ready_videos_and_the_others_are_explained(self):
        output = self.run_step()
        self.assertEqual([(name, hole) for name, hole, _visits in self.opened], [("a", 4), ("b", 4)])
        for name, reason in (("unmarked", "mark_start_end"), ("no_hole", "select_escape_boxes"),
                             ("no_maze", "No maze file"), ("unapproved", "not approved"),
                             ("missing", "does not exist")):
            self.assertRegex(output, rf"Skipping {name}\.avi: .*{reason}")
        table = hand_scores.load_hand_scores(self.scores)
        self.assertEqual(table.drop(columns="animal").loc["b"].to_dict(), {
            "Reference_error": 1, "Working_error": 0, "Repetitive_error": 1, "Time_to_find_escape_box": 1.5})
        self.assertEqual(len(pd.read_csv(self.scores)), 7)  # Every video keeps its row.
        visits = pd.read_csv(hand_scores.visits_path(self.scores))
        self.assertEqual(visits["Counted_as"].tolist(), ["Reference_error", "Repetitive_error", "Escape_hole"] * 2)

    def test_resume_opens_only_unscored_videos(self):
        hand_scores.write_hand_score_template(self.root)
        hand_scores.save_hand_score(self.scores, "a.avi", {"Reference_error": 9})
        self.run_step("resume")
        self.assertEqual([name for name, *_rest in self.opened], ["b"])
        self.assertEqual(hand_scores.load_hand_scores(self.scores).loc["a", "Reference_error"], 9)
        self.run_step("skip")
        self.assertEqual(len(self.opened), 1)

    def test_overwrite_starts_clean_and_replaces_counts_only_when_saved(self):
        self.run_step()
        before = self.scores.read_bytes()
        visits_file = hand_scores.visits_path(self.scores)
        self.opened.clear()
        self.run_step("overwrite", visits=(), last=annotator.ErrorAnnotator.reject)
        self.assertEqual(self.opened, [("a", 4, []), ("b", 4, [])])
        self.assertEqual(self.scores.read_bytes(), before)  # Skipped videos keep their counts.
        self.assertEqual(len(pd.read_csv(visits_file)), 6)

        self.run_step("overwrite", visits=[(15, 2), (25, 4)], last=lambda window: (
            window.finish_and_close() if window.video_path.endswith("a.avi") else self.close(window)))
        table = hand_scores.load_hand_scores(self.scores)[["Reference_error", "Repetitive_error"]]
        self.assertEqual(table.to_numpy().tolist(), [[1, 0], [1, 1]])
        visits = pd.read_csv(visits_file)
        self.assertEqual(visits.loc[visits["video"] == "a.avi", "Frame"].tolist(), [15, 25])
        self.assertEqual(visits.loc[visits["video"] == "b.avi", "Frame"].tolist(), [10, 12, 20])

    def test_abort_stops_and_keeps_saved_videos(self):
        def finish_then_abort(window):
            if len(self.opened) == 1:
                window.finish_and_close()
            else:
                window._changed = False
                window.abort_labeling()
        self.assertIn("stopped", self.run_step(last=finish_then_abort))
        self.assertEqual(hand_scores.scored_videos(self.scores), {"a"})


if __name__ == "__main__":
    unittest.main()
