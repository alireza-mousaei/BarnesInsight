"""Requested RGB palette, persistent escape status, and stable score placement."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

import annotate_video
import annotate_video as annotation
from tests.helpers import geometry, render_annotation_frames, interaction_events, review_geometry
import barnes_maze as bm
from project_config import annotation_colors, load_default_config

ERROR_COLUMNS = list(annotation.ERROR_COLUMNS)
from video_timing import VideoTiming


class AnnotationPaletteTests(unittest.TestCase):
    def test_requested_rgb_colors_are_reversed_for_each_geometry_state(self):
        cases = [
            ({"Cluster": "main_maze"}, (0, 176, 200)),
            ({"Cluster": "main_maze", "Is_escape_box": 1, "Searched": 1,
              "Is_mouse_interacting": 1}, (0, 176, 200)),
            ({"Cluster": 0, "Is_escape_box": 1, "Searched": 0,
              "Is_mouse_interacting": 0}, (8, 103, 0)),
            ({"Cluster": 0, "Is_escape_box": 1, "Searched": 1,
              "Is_mouse_interacting": 1}, (20, 255, 0)),
            ({"Cluster": 0, "Is_escape_box": 1, "Searched": 1,
              "Is_mouse_interacting": 0}, (8, 103, 0)),
            ({"Cluster": 1, "Searched": 0, "Is_mouse_interacting": 0}, (226, 202, 0)),
            ({"Cluster": 1, "Searched": 1, "Is_mouse_interacting": 0}, (113, 113, 113)),
            ({"Cluster": 1, "Searched": 1, "Is_mouse_interacting": 1}, (20, 255, 0)),
            ({"Cluster": 1, "Searched": 0, "Is_mouse_interacting": 1}, (20, 255, 0)),
            ({"Cluster": 1}, (226, 202, 0)),
        ]
        for row, rgb in cases:
            with self.subTest(row=row):
                self.assertEqual(annotation._annotation_color(pd.Series(row)), rgb[::-1])
        self.assertEqual(annotation.DEFAULT_COLORS["anterior_centroid"], (0, 255, 198)[::-1])
        self.assertEqual(annotation.DEFAULT_COLORS["posterior_centroid"], (236, 0, 255)[::-1])

    def test_detection_and_processed_helpers_share_the_requested_palette(self):
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "geometry.csv"
            data = review_geometry([0])
            data.to_csv(csv, index=False)
            for helper in (annotation.annotate_video_with_csv, annotation.annotate_video_with_detections):
                with self.subTest(helper=helper.__name__), \
                     patch.object(annotation, "_annotate_video", return_value="output.mp4") as render:
                    helper("input.avi", str(csv))
                    color_fn = render.call_args.args[3]
                    self.assertEqual(color_fn(pd.Series({"Cluster": "main_maze"})), (200, 176, 0))
                    self.assertEqual(color_fn(pd.Series({"Cluster": 0})), (0, 202, 226))


class ColorSettingTests(unittest.TestCase):
    def test_project_colors_replace_the_defaults_everywhere_in_the_video(self):
        names = list(load_default_config()["annotation_colors"])
        chosen = {name: [10 + index, 60 + index, 200 + index] for index, name in enumerate(names)}
        data = review_geometry(range(4))
        data["Is_escape_box"] = (data.Cluster == 0).astype(int)
        data["Is_mouse_interacting"] = ((data.Frame == 1) & (data.Cluster == 1)
                                        | (data.Frame == 3) & (data.Cluster == 0)).astype(int)
        data["Searched"] = ((data.Frame >= 1) & (data.Cluster == 1)).astype(int)
        rim = data[data.Cluster == 0].assign(Cluster="main_maze", Center_X=500, Center_Y=300, Radius=40,
                                             Is_escape_box=0, Is_mouse_interacting=0, Searched=0)
        data = pd.concat([data, rim]).sort_values("Frame", kind="stable")
        timeline = pd.DataFrame({"Frame": range(4), **{name: [0, 1, 1, 1] for name in annotation.ERROR_COLUMNS}})
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "merged.csv"
            data.to_csv(csv, index=False)
            with patch.object(annotation, "_annotate_video", return_value="output.mp4") as render:
                annotation.annotate_video_with_csv("input.avi", str(csv), config={"annotation_colors": chosen})
        with patch.object(cv2, "putText", wraps=cv2.putText) as text:
            frames, _, _ = render_annotation_frames(
                data, timeline, frame_count=4, color_fn=render.call_args.args[3],
                config={"annotation_colors": chosen})
        written = {call.args[5][::-1] for call in text.call_args_list}
        self.assertLessEqual({tuple(chosen[name]) for name in names[7:]}, written)
        self.assertFalse(written & set(annotation_colors().values()))

        def drawn(frame):
            pixels = {tuple(int(v) for v in bgr[::-1]) for bgr in np.unique(frames[frame].reshape(-1, 3), axis=0)}
            return {name for name in names if tuple(chosen[name]) in pixels}

        always = {"maze_outline", "anterior_centroid", "posterior_centroid"}
        self.assertEqual(drawn(0) & {*names[:7]}, always | {"escape_hole", "unexplored_hole"})
        self.assertEqual(drawn(1) & {*names[:7]}, always | {"escape_hole", "active_hole"})
        self.assertEqual(drawn(2) & {*names[:7]}, always | {"escape_hole", "explored_hole"})
        self.assertEqual(drawn(3) & {*names[:7]}, always | {"active_hole", "explored_hole"})
        defaults = {tuple(value) for value in load_default_config()["annotation_colors"].values()}
        for frame in frames:
            pixels = {tuple(int(v) for v in bgr[::-1]) for bgr in np.unique(frame.reshape(-1, 3), axis=0)}
            self.assertFalse(pixels & defaults)
        with patch.object(cv2, "putText", wraps=cv2.putText) as text:
            annotation._draw_live_indices(np.zeros((480, 640, 3), np.uint8), [0, 0, 0], escape_found=True,
                                          colors=annotation.bgr_colors({"annotation_colors": chosen}))
        self.assertEqual([call.args[5][::-1] for call in text.call_args_list], [tuple(chosen[n]) for n in names[7:]])

    def test_colors_left_out_keep_their_defaults_and_unusable_ones_are_refused(self):
        defaults = annotation_colors()
        self.assertEqual(annotation_colors({"annotation_colors": None}), defaults)
        self.assertEqual(annotation_colors({"annotation_colors": {"escape_hole": [0, 0, 255]}}),
                         defaults | {"escape_hole": (0, 0, 255)})
        for value in (None, "#0000FF", [0, 0], [0, 0, 256], [0, 0, -1], [0, 0, 1.5], [True, 0, 0]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "annotation_colors.escape_hole"):
                annotation_colors({"annotation_colors": {"escape_hole": value}})
        with self.assertRaisesRegex(ValueError, "mapping"):
            annotation_colors({"annotation_colors": [1, 2, 3]})


class PreparedOverlayTests(unittest.TestCase):
    def test_fixed_geometry_is_drawn_once_and_recolored_on_visit_changes(self):
        data = review_geometry([2, 3, 5, 6, 7])
        data.loc[data.Cluster == 1, "Center_X"] = 40  # Overlapping outlines and labels.
        data["Ellipse_radius_1"] = 9
        data["Ellipse_radius_2"] = 6
        data["Ellipse_angle"] = 31
        data["Is_mouse_interacting"] = ((data.Frame == 5) & (data.Cluster == 0)).astype(int)
        data["Searched"] = ((data.Frame >= 5) & (data.Cluster == 0)).astype(int)
        data["Is_escape_box"] = (data.Cluster == 1).astype(int)
        expected = []
        for f in range(9):
            image = np.full((72, 96, 3), 80 + f, dtype=np.uint8)
            annotation._draw_geometry(image, data[data.Frame == f],
                                      annotation._annotation_color, annotation._cluster_label)
            expected.append(image)
        with patch.object(cv2, "ellipse", wraps=cv2.ellipse) as ellipse, \
             patch.object(cv2, "putText", wraps=cv2.putText) as text:
            annotation._label_pixels.cache_clear()
            draw = annotation._prepare_geometry(data, 96, 72, annotation._annotation_color,
                                                annotation._cluster_label, False)
            for f, reference in enumerate(expected):
                image = np.full_like(reference, 80 + f)
                draw(image, f)
                np.testing.assert_array_equal(image, reference)
            self.assertEqual(ellipse.call_count, 2)
            self.assertEqual(text.call_count, 2)

    def test_labels_are_solid_and_drawn_on_8_bit_images_only(self):
        # OpenCV 5 refuses any other image and smooths the edges of all text.
        put_text = cv2.putText

        def smooth_8_bit_text(image, text, origin, font, scale, color, thickness=1, *_):
            self.assertEqual(image.dtype, np.uint8)
            return put_text(image, text, origin, font, scale, color, thickness, cv2.LINE_AA)

        annotation._label_pixels.cache_clear()
        self.addCleanup(annotation._label_pixels.cache_clear)
        data = review_geometry(range(300)).drop(columns="Frame").assign(Frame=0)
        data["Cluster"] = range(len(data))  # More holes than an 8-bit image can number.
        data["Center_X"], data["Center_Y"] = 30 + 50 * (data.Cluster % 30), 30 + 40 * (data.Cluster // 30)
        with patch.object(cv2, "putText", side_effect=smooth_8_bit_text):
            direct, prepared = np.zeros((2, 860, 1560, 3), np.uint8)
            annotation._draw_geometry(direct, data, annotation._annotation_color, annotation._cluster_label)
            annotation._prepare_geometry(data, 1560, 860, annotation._annotation_color,
                                         annotation._cluster_label, False)(prepared, 0)
        np.testing.assert_array_equal(prepared, direct)
        colors = {tuple(int(part) for part in color) for color in np.unique(prepared.reshape(-1, 3), axis=0)}
        self.assertLessEqual(colors, {(0, 0, 0), *annotation.DEFAULT_COLORS.values()})

    def test_labels_may_reach_beyond_the_frame(self):
        for origin in ((-5, 8), (90, 5), (40, -200), (500, 40)):
            frame = np.zeros((40, 100, 3), np.uint8)
            annotation._draw_label(frame, "399", origin, (1, 2, 3))
            self.assertEqual(bool(frame.any()), origin[0] < 100 and origin[1] > 0)

    def test_varying_or_unordered_geometry_keeps_original_frame_positions(self):
        data = review_geometry([0, 1, 2])
        data.loc[data.Frame == 1, "Center_X"] += 24
        for table in (data, data.iloc[::-1], data.iloc[:-1]):
            draw = annotation._prepare_geometry(table, 120, 80, annotation._annotation_color,
                                                annotation._cluster_label, False)
            for f in range(3):
                frame = np.zeros((80, 120, 3), np.uint8)
                expected = frame.copy()
                annotation._draw_geometry(expected, table[table.Frame == f],
                                          annotation._annotation_color, annotation._cluster_label)
                draw(frame, f)
                np.testing.assert_array_equal(frame, expected)

    def test_centroids_use_first_finite_pair_independently_per_frame(self):
        data = review_geometry([3, 1])
        data.loc[0, "Anterior_Y"] = np.nan
        data.loc[1, "Anterior_X"] = 72.9
        data.loc[1, "Posterior_Y"] = 90
        data.loc[data.Frame == 1, "Posterior_X"] = np.inf
        self.assertEqual(annotation._centroids(data, "Anterior"), {1: (320, 180), 3: (72, 180)})
        self.assertEqual(annotation._centroids(data, "Posterior"), {3: (300, 200)})

    def test_registration_template_is_repeated_without_expanding_every_frame(self):
        template = review_geometry([0])
        draw = annotation._prepare_geometry(template, 120, 80, annotation._annotation_color,
                                            annotation._cluster_label, True)
        expected = np.zeros((80, 120, 3), np.uint8)
        annotation._draw_geometry(expected, template, annotation._annotation_color, annotation._cluster_label)
        for f in range(4):
            frame = np.zeros_like(expected)
            draw(frame, f)
            np.testing.assert_array_equal(frame, expected)


class EscapeStatusTests(unittest.TestCase):
    def test_escape_status_starts_at_first_cleaned_event_not_rejected_contacts(self):
        data = interaction_events([(3, 1, 1), (3, 5, 7)], frames=8)
        cleaned, _, _ = bm.calculate_indices(data.sample(frac=1, random_state=9), 3, 0, 7,
                                            fps=10, num_of_holes=4, min_visit_seconds=0.3,
                                            max_gap_seconds=0.0, return_event_timeline=True)
        self.assertEqual(annotation._escape_found_frame(cleaned), 5)
        no_escape = cleaned.copy()
        no_escape["Is_mouse_interacting"] = 0
        self.assertIsNone(annotation._escape_found_frame(no_escape))
        at_zero = pd.DataFrame([dict(Frame=0, Is_escape_box=1, Is_mouse_interacting=1)])
        self.assertEqual(annotation._escape_found_frame(at_zero), 0)
        self.assertIsNone(annotation._escape_found_frame(at_zero.drop(columns="Is_escape_box")))

    def render(self, with_scoreboard=True):
        data = review_geometry([0, 1, 2, 3, 4, 5, 7])  # Frame 6 has no geometry.
        escape = data.Cluster == 0
        data["Is_escape_box"] = escape.astype(int)
        data.loc[escape, "Searched"] = (data.loc[escape, "Frame"] >= 3).astype(int)
        data.loc[escape, "Is_mouse_interacting"] = (data.loc[escape, "Frame"] == 3).astype(int)
        other = ~escape
        data.loc[other, "Searched"] = (data.loc[other, "Frame"] >= 3).astype(int)
        data.loc[other, "Is_mouse_interacting"] = (data.loc[other, "Frame"] == 4).astype(int)
        timeline = pd.DataFrame({"Frame": range(8), **{name: [0] * 8 for name in annotation.ERROR_COLUMNS}})
        images, _, statuses = render_annotation_frames(
            data, timeline if with_scoreboard else None)
        return images, statuses

    def test_escape_message_persists_after_leaving_and_on_frames_without_geometry(self):
        _, statuses = self.render()
        self.assertEqual(statuses, [False] * 3 + [True] * 5)

    def test_rendered_holes_and_centroids_use_the_requested_colors(self):
        frames, _ = self.render()
        # Sample the right edge of each hole's outline, and centroid centers.
        for frame, expected in [(0, (0, 103, 8)), (3, (0, 255, 20)), (7, (0, 103, 8))]:
            np.testing.assert_array_equal(frames[frame][30, 38], expected)
        for frame, expected in [(0, (0, 202, 226)), (3, (113, 113, 113)),
                                (4, (0, 255, 20)), (7, (113, 113, 113))]:
            np.testing.assert_array_equal(frames[frame][30, 88], expected)
        np.testing.assert_array_equal(frames[3][180, 320], (198, 255, 0))
        np.testing.assert_array_equal(frames[3][200, 300], (255, 0, 236))

    def test_disabling_scoreboard_also_hides_escape_message(self):
        _, statuses = self.render(with_scoreboard=False)
        self.assertFalse(statuses)

    def test_message_is_below_counters_without_moving_the_existing_text(self):
        for height, width in ((1080, 1920), (480, 640), (64, 64)):
            with self.subTest(size=(width, height)):
                placements = []
                for found in (False, True):
                    frame = np.zeros((height, width, 3), np.uint8)
                    with patch.object(annotation.cv2, "putText", wraps=cv2.putText) as draw:
                        annotation._draw_live_indices(frame, [7, 4, 1], escape_found=found)
                    placements.append([(call.args[1], call.args[2]) for call in draw.call_args_list])
                self.assertEqual(placements[0], placements[1][:3])
                self.assertEqual(placements[1][-1][0], "Escape hole found!")
                self.assertGreater(placements[1][-1][1][1], placements[1][2][1][1])
                self.assertTrue(all(0 <= origin[1] < height for _, origin in placements[1]))


class ScoreboardTests(unittest.TestCase):
    def test_scoreboard_reuses_colored_text_until_counts_or_escape_change(self):
        annotation._scoreboard.cache_clear()
        frame = np.zeros((480, 640, 3), np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            annotation._draw_live_indices(frame, [1, 0, 0])
            other = np.zeros_like(frame)
            annotation._draw_live_indices(other, [1, 0, 0])
            np.testing.assert_array_equal(other, frame)
            self.assertEqual(draw.call_count, 3)
            annotation._draw_live_indices(frame, [1, 1, 1])
            self.assertEqual(draw.call_count, 6)
            annotation._draw_live_indices(frame, [1, 1, 1], escape_found=True)
            self.assertEqual(draw.call_count, 10)
            self.assertEqual([call.args[5] for call in draw.call_args_list[-4:]],
                             [(239, 249, 250), (111, 91, 255), (45, 160, 255), (202, 236, 89)])

    def render(self, data, timeline=None, frame_count=8, timing=None):
        images, counts, _ = render_annotation_frames(
            data, timeline, frame_count, timing, color_fn=lambda row: (0, 0, 255))
        return images, counts

    def test_scoreboard_updates_once_per_frame_including_frames_without_geometry(self):
        timeline = pd.DataFrame([[2, 1, 0, 0], [3, 1, 1, 1], [4, 2, 1, 1]],
                                columns=["Frame", *ERROR_COLUMNS])
        for timing in (VideoTiming(fps=20), VideoTiming(timestamps=[0, .1, .2, .4, .7, 1.3, 1.5, 2])):
            with self.subTest(variable=timing.timestamps is not None):
                images, counts = self.render(review_geometry([0, 1, 2, 3, 4, 5, 7]), timeline, timing=timing)
                self.assertEqual(counts, [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]] + [[2, 1, 1]] * 4)
                self.assertEqual(len(images), 8)
                # Text and its backing stay in the lower-left part of the frame.
                self.assertTrue(images[0][390:478, :200].any())
                self.assertFalse(images[0][390:478, 250:].any())

    def test_centroids_are_drawn_once_each_in_their_fixed_colors_after_all_holes(self):
        data = pd.concat([review_geometry([0]), review_geometry([0])], ignore_index=True)
        with patch.object(annotate_video.cv2, "circle", wraps=cv2.circle) as circle:
            images, counts = self.render(data, frame_count=1)
        dots = [call for call in circle.call_args_list if call.args[2] == 2 and call.args[4] == -1]
        self.assertEqual(len(dots), 2)
        self.assertEqual([call.args[3] for call in dots], [(198, 255, 0), (255, 0, 236)])
        np.testing.assert_array_equal(images[0][180, 320], [198, 255, 0])
        np.testing.assert_array_equal(images[0][200, 300], [255, 0, 236])
        self.assertFalse(counts)

    def test_missing_and_nonfinite_centroids_are_skipped(self):
        data = review_geometry([0])
        data["Anterior_X"] = np.inf
        data["Posterior_Y"] = np.nan
        with patch.object(annotate_video.cv2, "circle", wraps=cv2.circle) as circle:
            self.render(data, frame_count=1)
        self.assertFalse([call for call in circle.call_args_list if call.args[2] == 2 and call.args[4] == -1])

    def test_timeline_validation_rejects_ambiguous_or_invalid_counters(self):
        valid = pd.DataFrame([[2, 1, 0, 0], [3, 1, 1, 1]], columns=["Frame", *ERROR_COLUMNS])
        invalid_tables = [valid.drop(columns="Working_error"), valid.iloc[:0],
                          valid.assign(Frame=[2, 2]), valid.assign(Frame=[2, 4]),
                          valid.assign(Frame=[2.5, 3.5]), valid.assign(Reference_error=[1, 0]),
                          valid.assign(Working_error=[0, -1]), valid.assign(Repetitive_error=[0, np.nan])]
        for table in invalid_tables:
            with self.subTest(table=table), self.assertRaises(ValueError):
                annotate_video._prepare_event_timeline(table)

    def test_helper_flag_loads_timeline_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "trial.v1.avi"
            merged, timeline_path = video.with_name("trial.v1_merged.csv"), video.with_name("trial.v1_event_timeline.csv")
            review_geometry([0]).to_csv(merged, index=False)
            with patch.object(annotate_video, "_annotate_video", return_value="output.mp4") as render:
                annotate_video.annotate_video_with_csv(str(video), str(merged), show_live_indices=False)
                self.assertIsNone(render.call_args.kwargs["event_timeline"])
                with self.assertRaisesRegex(FileNotFoundError, "Rerun analysis"):
                    annotate_video.annotate_video_with_csv(str(video), str(merged), show_live_indices=True)
                table = pd.DataFrame([[0, 0, 0, 0]], columns=["Frame", *ERROR_COLUMNS])
                table.to_csv(timeline_path, index=False)
                annotate_video.annotate_video_with_csv(str(video), str(merged), show_live_indices=True)
                pd.testing.assert_frame_equal(render.call_args.kwargs["event_timeline"], table)

def _source(frame_count, frames=None):
    """Mocked decoder seams: (container, stream) and an iterator of decoded frames."""
    container, stream = Mock(), Mock(average_rate=30)
    frames = frames if frames is not None else [np.zeros((32, 32, 3), np.uint8)] * frame_count
    return (container, stream, 32, 32, 30, frame_count), iter([(f, i / 30) for i, f in enumerate(frames)]), container


class AnnotationFailureTests(unittest.TestCase):
    def test_failed_render_or_truncated_decode_preserves_previous_export(self):
        for mode in ("render", "short", "long", "dimensions"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "review.mp4"
                output.write_bytes(b"previous export")
                frame = np.zeros((32, 32, 3), np.uint8)
                count = 1 if mode == "short" else 3 if mode == "long" else 2
                frames = [frame[:16] if mode == "dimensions" else frame] * count
                loaded, decoded, container = _source(2, frames)
                writer = Mock()
                if mode == "render":
                    writer.write.side_effect = RuntimeError("encoder failed")
                data = geometry([[0, 10, 10, 3, 0]])
                with patch.object(annotation, "_load_video", return_value=loaded), \
                     patch.object(annotation, "decoded_frames", return_value=decoded), \
                     patch.object(annotation, "H264Writer", return_value=writer), \
                     patch.object(annotation, "load_video_timing", return_value=VideoTiming()):
                    with self.assertRaises((ValueError, RuntimeError)):
                        annotation._annotate_video("input.avi", data, str(output), lambda _: (0, 255, 0), lambda _: None, "")
                self.assertEqual(output.read_bytes(), b"previous export")
                self.assertEqual(list(Path(directory).iterdir()), [output])
                container.close.assert_called_once()
                writer.abort.assert_called_once()
                writer.close.assert_not_called()

    def test_cfr_geometry_beyond_video_is_rejected_before_opening_writer(self):
        loaded, decoded, container = _source(2)
        with patch.object(annotation, "_load_video", return_value=loaded), \
             patch.object(annotation, "H264Writer") as writer, \
             patch.object(annotation, "load_video_timing", return_value=VideoTiming()):
            with self.assertRaisesRegex(ValueError, "beyond"):
                annotation._annotate_video("input.avi", geometry([[2, 10, 10, 3, 0]]), "output.mp4", None, None, "")
            writer.assert_not_called()
        container.close.assert_called_once()

    def test_hard_link_to_input_cannot_be_used_as_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ("input.avi", "review.mp4"))
            source.write_bytes(b"source")
            os.link(source, output)
            loaded, decoded, container = _source(2)
            with patch.object(annotation, "_load_video", return_value=loaded), \
                 patch.object(annotation, "H264Writer") as writer, \
                 patch.object(annotation, "load_video_timing", return_value=VideoTiming()):
                with self.assertRaisesRegex(ValueError, "different"):
                    annotation._annotate_video(str(source), geometry([]), str(output), None, None, "")
                writer.assert_not_called()
            self.assertEqual(source.read_bytes(), b"source")


class AnnotationOutputTests(unittest.TestCase):
    def test_annotation_checks_writer_failure_protects_input_and_returns_output_path(self):
        data = geometry([[0, 10, 10, 3, 0]])

        def annotate(output, writer):
            loaded, decoded, _container = _source(1)
            with patch('annotate_video._load_video', return_value=loaded), \
                 patch('annotate_video.decoded_frames', return_value=decoded), \
                 patch('annotate_video.H264Writer', **writer) as create_writer, \
                 patch('output_files.os.replace'):
                result = annotate_video._annotate_video(
                    'input.avi', data, output, lambda row: (0, 255, 0), lambda row: None, '_test',
                    config={'frame_rate_mode': 'constant'},
                )
            return result, create_writer

        with self.assertRaisesRegex(ValueError, 'different from'):
            annotate('input.avi', {})
        with self.assertRaisesRegex(ValueError, 'Cannot create annotated video'):
            annotate('output.mp4', {'side_effect': OSError('no encoder')})
        writer = Mock()
        result, create_writer = annotate('output.mp4', {'return_value': writer})
        self.assertEqual(result, 'output.mp4')
        create_writer.assert_called_once()
        self.assertEqual(create_writer.call_args.kwargs, {'crf': annotation.ANNOTATION_CRF,
                                                          'preset': annotation.ANNOTATION_PRESET,
                                                          'hardware': False})
        writer.write.assert_called_once()
        writer.close.assert_called_once()

    def test_default_output_is_an_mp4_beside_the_video(self):
        self.assertEqual(annotation._prepare_output_path("/data/trial.avi", None, "_annotated"),
                         "/data/trial_annotated.mp4")


class RealEncodingTests(unittest.TestCase):
    def test_hardware_request_falls_back_to_libx264_if_nvenc_cannot_open(self):
        import av
        from video_encoding import H264Writer

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu.mp4"
            with patch.object(av, "CodecContext") as codec:
                codec.create.return_value.open.side_effect = OSError("NVENC unavailable")
                writer = H264Writer(path, 64, 48, 20, hardware=True)
                codec.create.assert_called_once_with("h264_nvenc", "w")
            self.assertIn("libx264", writer.label)
            writer.write(np.zeros((48, 64, 3), np.uint8), 0)
            writer.close()
            with av.open(str(path)) as output:
                self.assertEqual(len(list(output.decode(video=0))), 1)

    def test_h264_review_keeps_every_frame_and_variable_frame_timing(self):
        import av
        from video_encoding import H264Writer

        seconds = [0.0, 0.05, 0.2, 0.25, 0.5, 0.55]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "variable.mp4"
            writer = H264Writer(source, 63, 47, 20, crf=10)  # odd size is padded for 4:2:0
            for index, time in enumerate(seconds):
                image = np.full((47, 63, 3), 40 * index, np.uint8)
                writer.write(image, time)
            writer.close()
            data = geometry([[frame, 30, 22, 5, 0] for frame in range(len(seconds))])
            output = annotation._annotate_video(
                str(source), data, None, lambda _: (0, 255, 0), lambda _: None, "_annotated",
                config={"frame_rate_mode": "variable"},
            )
            self.assertTrue(output.endswith("variable_annotated.mp4"))
            with av.open(output) as container:
                stream = container.streams.video[0]
                self.assertEqual(stream.codec_context.name, "h264")
                self.assertEqual((stream.codec_context.width, stream.codec_context.height), (64, 48))
                times = [float(frame.pts * frame.time_base) for frame in container.decode(stream)]
            np.testing.assert_allclose(np.array(times) - times[0], seconds, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
