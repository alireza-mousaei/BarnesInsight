"""Perspective geometry, existing-pose reuse, Qt editing and video timing."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fractions import Fraction
import importlib.util
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

import barnes_perspective as perspective
from project_config import load_default_config


SOURCE_SIZE = (640, 480)
OUTPUT_SIZE = (512, 512)
CONTROLS = np.array([[310., 65.], [565., 240.], [325., 405.], [100., 250.]])
IDEAL = perspective.circle_points(4, OUTPUT_SIZE)
HAS_AV = importlib.util.find_spec("av") is not None


def matrix():
    return perspective.homography_from_points(CONTROLS, IDEAL)


def dlc_table(levels=3):
    prefixes = [("scorer", "snout"), ("other_scorer", "hip")] if levels == 3 else [
        ("scorer", "mouse1", "snout"), ("scorer", "mouse2", "hip")]
    columns = pd.MultiIndex.from_tuples([
        prefix + (coordinate,) for prefix in prefixes for coordinate in ("x", "y", "likelihood")
    ], names=["scorer", "bodyparts", "coords"] if levels == 3 else
        ["scorer", "individuals", "bodyparts", "coords"])
    return pd.DataFrame([
        [310., 65., .99, 325., 405., .3],
        [np.nan, 2., .01, 300., 240., .9],
    ], index=pd.Index([7, 9], name="frame"), columns=columns)


class GeometryTests(unittest.TestCase):
    def test_precomputed_remap_tables_preserve_identity_and_integer_translation(self):
        image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
        for transform in (np.eye(3), np.array([[1., 0., 3.], [0., 1., 2.], [0., 0., 1.]])):
            with self.subTest(matrix=transform):
                maps = perspective.build_remap_tables(transform, (32, 24))
                actual = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
                expected = cv2.warpPerspective(image, transform, (32, 24), flags=cv2.INTER_LINEAR)
                np.testing.assert_array_equal(actual, expected)

    def test_known_correspondences_and_inverse_mapping(self):
        transform = matrix()
        np.testing.assert_allclose(perspective.transform_points(CONTROLS, transform), IDEAL, atol=1e-4)
        points = np.random.default_rng(3).uniform([150, 120], [450, 350], (8, 3, 2))
        mapped = perspective.transform_points(points, transform)
        np.testing.assert_allclose(perspective.transform_points(mapped, np.linalg.inv(transform)), points)

    def test_circle_numbering_radius_and_rotation(self):
        points = perspective.circle_points(40, OUTPUT_SIZE, .38)
        np.testing.assert_allclose(points[[0, 10, 20, 30]], IDEAL)
        center = (np.array(OUTPUT_SIZE) - 1) / 2
        np.testing.assert_allclose(np.linalg.norm(points - center, axis=1), .38 * 511)
        reversed_points = perspective.circle_points(40, OUTPUT_SIZE, .38, reverse=True)
        np.testing.assert_allclose(reversed_points[10], points[30])
        rotated = perspective.circle_points(40, OUTPUT_SIZE, .38, rotation=90)
        np.testing.assert_allclose(rotated[0], points[10])

    def test_missing_coordinates_and_horizon_become_nan_pairs(self):
        self.assertTrue(np.isnan(perspective.transform_points([[np.nan, 1], [2, np.inf]], matrix())).all())
        horizon_transform = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -2]])
        self.assertTrue(np.isnan(perspective.transform_points([[2, 10]], horizon_transform)).all())
        self.assertEqual(perspective.transform_points(np.empty((0, 2)), matrix()).shape, (0, 2))

    def test_crossed_duplicate_concave_and_collinear_controls_are_rejected(self):
        for invalid in [
            [[0, 0], [1, 1], [1, 0], [0, 1]],
            np.zeros((4, 2)),
            [[0, 0], [10, 0], [2, 2], [0, 10]],
            [[0, 0], [1, 0], [2, 0], [3, 0]],
        ]:
            with self.subTest(points=invalid), self.assertRaises(ValueError):
                perspective.homography_from_points(invalid, IDEAL)


class DLCExportTests(unittest.TestCase):
    def test_suggested_name_uses_video_stem_and_default_suffix_in_selected_csv_directory(self):
        for suffix in ('_DLC', 'DLC_Resnet50_model', ''):
            with self.subTest(suffix=suffix), \
                 patch('project_config.load_default_config', return_value={'DLC_suffix': suffix}):
                output = perspective.default_dlc_output_path(
                    Path('/videos/trial.v1.mp4'), Path('/tracking/unrelated_name.csv'))
            self.assertEqual(output, Path('/tracking') / f'trial.v1_corrected{suffix}.csv')

    def test_invalid_default_suffix_does_not_suggest_a_path_in_another_directory(self):
        for suffix in (None, 9, '_DLC/out', '_DLC\\out', '\x00'):
            with self.subTest(suffix=suffix), \
                 patch('project_config.load_default_config', return_value={'DLC_suffix': suffix}), \
                 self.assertRaisesRegex(ValueError, 'DLC_suffix'):
                perspective.default_dlc_output_path('trial.mp4', 'original.csv')

    def test_single_multi_scorer_and_multi_animal_headers_retain_rows_and_likelihoods(self):
        for levels in (3, 4):
            with self.subTest(levels=levels), tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "original.csv"
                output = Path(directory) / "corrected.csv"
                original = dlc_table(levels)
                original.to_csv(source)
                perspective.transform_dlc_csv(source, output, matrix())
                actual = pd.read_csv(output, header=list(range(levels)), index_col=0)
                self.assertTrue(actual.index.equals(original.index))
                self.assertTrue(actual.columns.equals(original.columns))
                for prefix in dict.fromkeys(column[:-1] for column in original.columns):
                    with self.subTest(group=prefix):
                        pd.testing.assert_series_equal(actual[prefix + ("likelihood",)],
                                                       original[prefix + ("likelihood",)])
                        expected = perspective.transform_points(
                            original.loc[:, [prefix + ("x",), prefix + ("y",)]].to_numpy(), matrix())
                        np.testing.assert_allclose(actual.loc[:, [prefix + ("x",), prefix + ("y",)]],
                                                   expected, equal_nan=True)

    def test_cancellation_and_same_input_output_preserve_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "original.csv", Path(directory) / "corrected.csv"
            dlc_table().to_csv(source)
            original_bytes = source.read_bytes()
            output.write_text("previous export", encoding="utf-8")
            with self.assertRaises(InterruptedError):
                perspective.transform_dlc_csv(source, output, matrix(), cancelled=lambda: True)
            self.assertEqual(output.read_text(), "previous export")
            with self.assertRaises(ValueError):
                perspective.transform_dlc_csv(source, source, matrix())
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertFalse(list(Path(directory).glob(".*.partial*")))


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name)
        self.video = self.project / "maze.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, SOURCE_SIZE)
        if not writer.isOpened():
            self.skipTest("OpenCV's MJPG encoder is unavailable")
        image = np.full((SOURCE_SIZE[1], SOURCE_SIZE[0], 3), 180, dtype=np.uint8)
        for _ in range(10):
            writer.write(image)
        writer.release()
        self.window = perspective.PerspectiveEditor()
        self.addCleanup(self.window.close)
        self.window.show()
        self.window.open_video(self.video)
        self.window.output_width.setValue(OUTPUT_SIZE[0])
        self.window.output_height.setValue(OUTPUT_SIZE[1])
        self.window.source_points = CONTROLS.copy()
        self.window.sync_table()
        self.window.update_preview()
        self.app.processEvents()

    def write_next_video(self, name, size=SOURCE_SIZE):
        path = self.project / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, size)
        self.assertTrue(writer.isOpened())
        for _ in range(3):
            writer.write(np.full((size[1], size[0], 3), 90, np.uint8))
        writer.release()
        return path

    def test_maze_and_hole_outlines_are_two_screen_pixels_while_grid_stays_thin(self):
        self.window.circle_guide.setChecked(True)
        self.window.grid.setChecked(True)
        self.window.update_preview()
        for view in (self.window.original, self.window.preview):
            for scale in (.5, 2):
                view.scale(scale, scale)
                pens = [item.pen() for item in view.guides.childItems() if hasattr(item, 'pen')]
                for color in ('#56c9bc', '#56e3cf'):
                    outlines = [pen for pen in pens if pen.color().name() == color]
                    self.assertTrue(outlines)
                    for pen in outlines:
                        self.assertEqual(pen.widthF(), 2)
                        self.assertTrue(pen.isCosmetic())
                for pen in pens:
                    if pen.color().name() == '#667f99':
                        self.assertEqual(pen.widthF(), 1)
                        self.assertTrue(pen.isCosmetic())

    def test_center_drag_moves_all_points_at_zoom_and_updates_calibration(self):
        before = self.window.source_points.copy()
        destination = self.window.destination_points().copy()
        self.assertFalse(hasattr(self.window, 'selection_group'))
        view = self.window.original
        self.assertTrue(view.move_handle.isVisible())
        self.assertFalse(self.window.preview.move_handle.isVisible())
        view.scale(2, 2)
        view.centerOn(view.move_handle)
        self.app.processEvents()
        start = view.mapFromScene(view.move_handle.pos())
        end = start + QPoint(36, -24)
        delta = view.mapToScene(end) - view.mapToScene(start)
        scroll = (view.horizontalScrollBar().value(), view.verticalScrollBar().value())
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        self.assertIs(view.scene().mouseGrabberItem(), view.move_handle)
        QTest.mouseMove(view.viewport(), start + QPoint(18, -12))
        QTest.qWait(50)  # Keep the same drag alive through a live-preview refresh.
        QTest.mouseMove(view.viewport(), end)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
        expected = before + [delta.x(), delta.y()]
        np.testing.assert_allclose(self.window.source_points, expected)
        self.assertEqual((view.horizontalScrollBar().value(), view.verticalScrollBar().value()), scroll)
        for point, handle, spins in zip(expected, self.window.original.handles, self.window.xy_spins):
            np.testing.assert_allclose([handle.pos().x(), handle.pos().y()], point)
            np.testing.assert_allclose([spin.value() for spin in spins], point, atol=.05)
        self.window.update_preview()
        np.testing.assert_allclose(perspective.transform_points(expected, self.window.matrix), destination, atol=1e-4)
        correction = self.project / 'translated.json'
        perspective.write_json(correction, self.window.calibration())
        self.window.reset_points()
        self.window.load_calibration(correction)
        np.testing.assert_allclose(self.window.source_points, expected)

    def test_whole_selection_stops_at_every_edge_without_distorting_the_shape(self):
        before = self.window.source_points.copy()
        shape = before - before[0]
        for name, axis, expected in (('right', 0, SOURCE_SIZE[0] - 1), ('down', 1, SOURCE_SIZE[1] - 1),
                                      ('left', 0, 0), ('up', 1, 0)):
            position = self.window.original.move_handle.pos()
            if axis == 0:
                position.setX(10000 if name == 'right' else -10000)
            else:
                position.setY(10000 if name == 'down' else -10000)
            self.window.original.move_handle.setPos(position)
            points = self.window.source_points
            self.assertAlmostEqual(points[:, axis].max() if name in ('right', 'down') else points[:, axis].min(), expected)
            np.testing.assert_allclose(points - points[0], shape)
            self.assertTrue((points >= 0).all())
            self.assertTrue((points <= np.asarray(SOURCE_SIZE) - 1).all())
            self.window.update_preview()
            self.assertIsNotNone(self.window.matrix)
        stopped = self.window.source_points.copy()
        position = self.window.original.move_handle.pos()
        self.window.original.move_handle.setPos(position.x(), -10000)
        np.testing.assert_allclose(self.window.source_points, stopped)

    def test_whole_selection_also_works_in_free_mode_without_moving_destination_points(self):
        self.window.mode.setCurrentIndex(1)
        self.window.source_points = CONTROLS.copy()
        self.window.update_preview()
        destination = self.window.free_destination.copy()
        self.window.original.move_handle.setPos(self.window.original.move_handle.pos() + QPointF(3, 4))
        self.window.update_preview()
        np.testing.assert_allclose(self.window.source_points, CONTROLS + [3, 4])
        np.testing.assert_allclose(self.window.free_destination, destination)
        np.testing.assert_allclose(perspective.transform_points(self.window.source_points, self.window.matrix), destination, atol=1e-4)

    def test_whole_selection_controls_are_inactive_during_placement_and_export(self):
        before = self.window.source_points.copy()
        self.window.place_button.setChecked(True)
        self.assertFalse(self.window.original.move_handle.isVisible())
        self.window.translate_selection(3, 4)
        np.testing.assert_allclose(self.window.source_points, before)
        self.window.place_button.setChecked(False)
        self.assertTrue(self.window.original.move_handle.isVisible())
        self.window.job_active = True
        try:
            self.window.translate_selection(3, 4)
            np.testing.assert_allclose(self.window.source_points, before)
        finally:
            self.window.job_active = False

    def test_individual_point_edits_recenter_marker_without_moving_other_points(self):
        self.window.original.handles[0].setPos(*map(float, CONTROLS[0] + [8, 2]))
        self.window.update_preview()
        np.testing.assert_allclose(self.window.source_points[1:], CONTROLS[1:])
        center = self.window.original.move_handle.pos()
        np.testing.assert_allclose([center.x(), center.y()], self.window.source_points.mean(axis=0))

    def test_opening_same_size_video_preserves_all_current_correction_settings(self):
        self.window.hole_count.setValue(48)
        self.window.radius.setValue(32)
        self.window.rotation.setValue(17)
        self.window.reverse.setChecked(True)
        self.window.grid.setChecked(True)
        self.window.circle_guide.setChecked(False)
        self.window.crf_spin.setValue(22)
        self.window.interp_combo.setCurrentIndex(2)
        self.window.preset_combo.setCurrentText('slow')
        self.window.translate_selection(8, -3)
        self.window.read_frame(4)
        before = self.window.calibration()
        old_cap = self.window.cap
        self.window.frame_spin.setValue(6)  # Pending seek must not carry to the new video.
        self.window.place_button.setChecked(True)
        other = self.write_next_video('next.video.avi')
        self.window.open_video(other)
        after = self.window.calibration()
        for key in ('source_points', 'destination_points', 'H', 'H_inverse', 'mode', 'output_size',
                    'hole_count', 'hole_numbers', 'radius_fraction', 'rotation_degrees', 'reverse_hole_order'):
            self.assertEqual(after[key], before[key], key)
        self.assertTrue(self.window.grid.isChecked())
        self.assertFalse(self.window.circle_guide.isChecked())
        self.assertEqual(self.window.crf_spin.value(), 22)
        self.assertEqual(self.window.interp_combo.currentData(), cv2.INTER_LANCZOS4)
        self.assertEqual(self.window.preset_combo.currentText(), 'slow')
        self.assertFalse(old_cap.isOpened())
        self.assertEqual(self.window.path, other.resolve())
        self.assertEqual(self.window.frame_index, 0)
        self.assertEqual(self.window.frame_count, 3)
        self.assertFalse(self.window.seek_timer.isActive())
        self.assertFalse(self.window.place_button.isChecked())
        self.assertTrue(self.window.original.move_handle.isVisible())
        # Reset still explicitly discards the reused source selection.
        self.window.reset_points()
        np.testing.assert_allclose(self.window.source_points, perspective.circle_points(4, SOURCE_SIZE, .35))

    def test_new_resolutions_scale_source_points_and_preserve_free_destination_and_output(self):
        self.window.mode.setCurrentIndex(1)
        self.window.source_points = CONTROLS.copy()
        self.window.free_destination = np.array([[-20., -30.], [500., 0.], [530., 540.], [0., 510.]])
        self.window.update_preview()
        destination = self.window.free_destination.copy()
        output = self.window.output_size
        for name, size in (('large.avi', (1280, 960)), ('small.avi', (320, 240)), ('original.avi', SOURCE_SIZE)):
            with self.subTest(size=size):
                self.window.open_video(self.write_next_video(name, size))
                scale = (np.asarray(size) - 1) / (np.asarray(SOURCE_SIZE) - 1)
                np.testing.assert_allclose(self.window.source_points, CONTROLS * scale)
                np.testing.assert_allclose(self.window.free_destination, destination)
                self.assertEqual(self.window.output_size, output)
                self.assertFalse(self.window.hole_mode)
                np.testing.assert_allclose(perspective.transform_points(self.window.source_points, self.window.matrix), destination, atol=1e-4)

    def test_video_switch_keeps_coordinate_edits_before_preview_timer_fires(self):
        before = self.window.source_points.copy()
        self.window.xy_spins[0][0].setValue(before[0, 0] + 10)
        self.assertTrue(self.window.preview_timer.isActive())
        self.window.open_video(self.write_next_video('second.avi'))
        before[0, 0] += 10
        np.testing.assert_allclose(self.window.source_points, before)
        np.testing.assert_allclose(perspective.transform_points(before, self.window.matrix), self.window.destination_points(), atol=1e-4)

    def test_failed_video_open_preserves_the_current_video_and_correction(self):
        cap = Mock()
        cap.isOpened.return_value = False
        cap.read.return_value = False, None
        before = self.window.calibration()
        old_cap = self.window.cap
        with patch.object(perspective.cv2, 'VideoCapture', return_value=cap), self.assertRaises(ValueError):
            self.window.open_video('missing.avi')
        cap.release.assert_called_once()
        self.assertIs(self.window.cap, old_cap)
        self.assertTrue(old_cap.isOpened())
        after = self.window.calibration()
        self.assertEqual(after['source_points'], before['source_points'])
        self.assertEqual(after['H'], before['H'])
        self.assertEqual(after['video']['path'], before['video']['path'])

    def test_dlc_export_dialog_suggests_configured_name_and_allows_another_filename(self):
        source = str(self.project / 'arbitrary_tracking_name.csv')
        chosen = str(self.project / 'chosen_output.csv')
        with patch('project_config.load_default_config', return_value=load_default_config() | {'DLC_suffix': 'DLC_test'}), \
             patch.object(perspective.QFileDialog, 'getOpenFileName', return_value=(source, '')), \
             patch.object(perspective.QFileDialog, 'getSaveFileName', return_value=(chosen, '')) as save, \
             patch.object(self.window, 'start_job') as start:
            self.window.export_dlc_dialog()
        self.assertEqual(Path(save.call_args.args[2]), self.project / 'maze_correctedDLC_test.csv')
        function, arguments = start.call_args.args
        self.assertIs(function, perspective.transform_dlc_csv)
        self.assertEqual(arguments[:2], (source, chosen))
        np.testing.assert_allclose(arguments[2], self.window.matrix)

    def test_calibration_uses_the_toolkit_version_separately_from_the_schema_version(self):
        with patch('project_config.TOOLKIT_VERSION', '7.8.9'):
            data = self.window.calibration()
        self.assertEqual(data['toolkit_version'], '7.8.9')
        self.assertEqual(data['version'], 1)

    def test_video_export_dialog_passes_the_supplied_quality_interpolation_and_preset(self):
        self.window.crf_spin.setValue(19)
        self.window.interp_combo.setCurrentIndex(2)
        self.window.preset_combo.setCurrentText('slow')
        chosen = str(self.project / 'corrected.mp4')
        with patch.object(perspective.importlib.util, 'find_spec', return_value=Mock()), \
             patch.object(perspective.QFileDialog, 'getSaveFileName', return_value=(chosen, '')), \
             patch.object(self.window, 'start_job') as start:
            self.window.export_video_dialog()
        function, arguments = start.call_args.args
        self.assertIs(function, perspective.export_video)
        self.assertEqual(arguments[:2], (str(self.video.resolve()), chosen))
        self.assertEqual(arguments[-3:], (19, cv2.INTER_LANCZOS4, 'slow'))

    def test_four_click_placement_uses_original_pixel_coordinates(self):
        self.window.place_button.setChecked(True)
        for x, y in CONTROLS:
            point = self.window.original.mapFromScene(x, y)
            QTest.mouseClick(self.window.original.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()
        self.window.update_preview()
        self.assertIsNone(self.window.pick_index)
        self.assertFalse(self.window.original.pick_mode)
        np.testing.assert_allclose(self.window.source_points, CONTROLS, atol=3)

    def test_save_load_and_frame_navigation(self):
        correction = self.project / "correction.json"
        perspective.write_json(correction, self.window.calibration())
        self.window.reset_points()
        self.window.load_calibration(correction)
        np.testing.assert_allclose(self.window.matrix, matrix(), atol=1e-5)
        self.window.read_frame(5)
        self.assertEqual(self.window.frame_index, 5)
        self.window.next_frame()
        self.assertEqual(self.window.frame_index, 6)
        self.assertEqual(self.window.frame_spin.value(), 6)

    def test_free_destination_handles_and_invalid_calibration(self):
        self.window.mode.setCurrentIndex(1)
        self.window.preview.handles[0].setPos(-30, -20)
        self.window.update_preview()
        np.testing.assert_allclose(self.window.free_destination[0], [-30, -20])
        np.testing.assert_allclose(
            perspective.transform_points(self.window.source_points, self.window.matrix),
            self.window.free_destination, atol=1e-4)
        self.window.original.handles[0].setPos(*self.window.source_points[1])
        self.window.update_preview()
        self.assertIsNone(self.window.matrix)
        self.assertFalse(self.window.save_action.isEnabled())
        self.assertFalse(self.window.video_action.isEnabled())

    def test_downsampled_non_square_preview_retains_output_coordinate_alignment(self):
        self.window.output_width.setValue(4034)
        self.window.output_height.setValue(2046)
        self.window.update_preview()
        image = self.window.preview.image
        corner = image.mapToScene(image.boundingRect().bottomRight())
        self.assertAlmostEqual(corner.x(), 4034)
        self.assertAlmostEqual(corner.y(), 2046)

    def test_background_dlc_export_finishes_and_releases_worker(self):
        source, output = self.project / "dlc.csv", self.project / "corrected.csv"
        dlc_table().to_csv(source)
        with patch("barnes_perspective.QMessageBox.information") as complete, \
             patch.object(self.window, "error") as error:
            self.window.start_job(perspective.transform_dlc_csv, (source, output, matrix()))
            deadline = time.monotonic() + 10
            while self.window.job_active and time.monotonic() < deadline:
                self.app.processEvents()
                QTest.qWait(2)
            self.assertFalse(self.window.job_active)
            self.assertIsNone(self.window.worker)
            self.assertTrue(output.exists())
            complete.assert_called_once()
            error.assert_not_called()


@unittest.skipUnless(HAS_AV, "Optional PyAV dependency is not installed")
class VideoExportTests(unittest.TestCase):
    def test_encoder_configuration_prefers_nvenc_and_falls_back_to_cpu(self):
        import av
        for hardware in (True, False):
            for quality in (0, 14):
                with self.subTest(hardware=hardware, quality=quality):
                    probe = Mock()
                    if not hardware:
                        probe.open.side_effect = OSError('GPU unavailable')
                    codec = Mock()
                    codec.create.return_value = probe
                    outgoing = Mock()
                    with patch.object(av, 'CodecContext', codec):
                        stream, label = perspective._configure_video_stream(
                            outgoing, 64, 48, Fraction(20), Fraction(1, 1000), quality, 'fast')
                    expected = 'h264_nvenc' if hardware else 'libx264'
                    outgoing.add_stream.assert_called_once_with(expected, rate=Fraction(20))
                    self.assertIn(expected, label)
                    self.assertEqual(stream.time_base, Fraction(1, 1000))
                    self.assertEqual(stream.codec_context.max_b_frames, 0)
                    if hardware:
                        self.assertEqual(stream.options['preset'], 'p4')
                        if quality == 0:
                            self.assertEqual(stream.options['tune'], 'lossless')
                        else:
                            self.assertEqual(stream.options['cq'], str(quality))
                    else:
                        self.assertEqual(stream.options, {'crf': str(quality), 'preset': 'fast'})

    def write_video(self, path, timestamps):
        import av
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=30)
            stream.width, stream.height = SOURCE_SIZE
            stream.pix_fmt = "yuv420p"
            stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
            stream.codec_context.max_b_frames = 0
            for index, timestamp in enumerate(timestamps):
                array = np.full((SOURCE_SIZE[1], SOURCE_SIZE[0], 3), 30 + index * 10, np.uint8)
                frame = av.VideoFrame.from_ndarray(array, format="bgr24")
                frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
                frame.duration = 33
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def read_video(self, path):
        import av
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            frames = list(container.decode(stream))
            timestamps = [frame.pts * frame.time_base for frame in frames]
            relative = [timestamp - timestamps[0] for timestamp in timestamps]
            return frames, relative, stream.duration * stream.time_base

    def test_cfr_and_vfr_frame_order_count_timestamps_and_duration_are_preserved(self):
        for times in ([0, 33, 67, 100, 166, 200, 300, 333, 367, 450, 483, 550],
                      [5000 + index * 40 for index in range(12)]):
            with self.subTest(timestamps=times), tempfile.TemporaryDirectory() as directory:
                source, output = Path(directory) / "original.mp4", Path(directory) / "corrected.mp4"
                self.write_video(source, times)
                perspective.export_video(source, output, matrix(), OUTPUT_SIZE, SOURCE_SIZE)
                before, original_times, original_duration = self.read_video(source)
                after, corrected_times, corrected_duration = self.read_video(output)
                self.assertEqual(len(before), len(after))
                self.assertEqual(original_times, corrected_times)
                self.assertEqual(original_duration, corrected_duration)
                for original, corrected in zip(before, after):
                    self.assertEqual((corrected.width, corrected.height), OUTPUT_SIZE)
                    expected = cv2.warpPerspective(original.to_ndarray(format="bgr24"), matrix(), OUTPUT_SIZE)
                    actual = corrected.to_ndarray(format="bgr24")
                    np.testing.assert_allclose(actual[256, 256], expected[256, 256], atol=5)

    def test_cancellation_and_dimension_errors_do_not_replace_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "original.mp4", Path(directory) / "corrected.mp4"
            self.write_video(source, [0, 33, 67, 100])
            output.write_bytes(b"previous output")
            cancel = [False]
            def progress(*args):
                cancel[0] = True
            with self.assertRaises(InterruptedError):
                perspective.export_video(source, output, matrix(), OUTPUT_SIZE, SOURCE_SIZE,
                                         progress=progress, cancelled=lambda: cancel[0])
            self.assertEqual(output.read_bytes(), b"previous output")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                perspective.export_video(source, output, matrix(), OUTPUT_SIZE, (10, 10))
            self.assertEqual(output.read_bytes(), b"previous output")
            self.assertFalse(list(Path(directory).glob(".*.partial*")))


if __name__ == "__main__":
    unittest.main()
