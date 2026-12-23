"""Exact, coalesced background frame previews for the trial-marking player."""
from fractions import Fraction
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import frame_preview


def _frame_image(index, width=96, height=64):
    """A frame whose content identifies its index (moving bar over a gradient)."""
    image = np.tile(np.linspace(30, 200, width, dtype=np.uint8), (height, 1))
    image = np.dstack([image, np.roll(image, index, axis=1), np.full_like(image, (index * 37) % 255)])
    x = (index * 3) % (width - 8)
    image[:, x:x + 8] = 255
    return np.ascontiguousarray(image)


def _write_variable_rate_h264(path, count=150):
    """H.264 with B-frames, long GOPs and irregular frame times (like a dropped-frame camera)."""
    import av

    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.gop_size = 48
        stream.codec_context.max_b_frames = 2
        stream.options = {"crf": "10", "preset": "veryfast", "sc_threshold": "0"}
        milliseconds = 0
        for index in range(count):
            frame = av.VideoFrame.from_ndarray(_frame_image(index), format="rgb24")
            frame.pts = milliseconds
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
            milliseconds += 33 if index < 60 else 100  # 30 fps, then 10 fps.
        container.mux(stream.encode())


def _sequential_rgb(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


class _Collector:
    def __init__(self):
        self.items = []
        self.notes = []
        self.event = threading.Event()

    def deliver(self, requested, index, rgb, error):
        self.items.append((requested, index, rgb, error))
        self.event.set()

    def note(self, text):
        self.notes.append(text)

    def ask(self, worker, index, timeout=20):
        self.event.clear()
        count = len(self.items)
        worker.request(index)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.items) > count and self.items[-1][0] == index:
                return self.items[-1]
            self.event.wait(0.05)
            self.event.clear()
        raise AssertionError(f"frame {index} was not delivered")


class RealVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.video = Path(cls.directory.name) / "variable_bframes.mp4"
        _write_variable_rate_h264(cls.video)
        cls.truth = _sequential_rgb(cls.video)

    def worker(self, collector, **kwargs):
        worker = frame_preview.FramePreviewWorker(self.video, collector.deliver, collector.note, **kwargs)
        self.addCleanup(worker.stop)
        return worker

    def assert_shows(self, rgb, index):
        nearby = range(max(0, index - 3), min(len(self.truth), index + 4))
        errors = {i: float(np.abs(rgb.astype(int) - self.truth[i].astype(int)).mean()) for i in nearby}
        self.assertEqual(min(errors, key=errors.get), index, errors)
        other_min = min(err for i, err in errors.items() if i != index)
        self.assertLess(errors[index], 0.25 * other_min, errors)
        self.assertLess(errors[index], 3.0)

    def test_every_requested_frame_matches_sequential_decoding(self):
        collector = _Collector()
        worker = self.worker(collector)
        picks = [75, 74, 73, 47, 48, 49, 149, 0, 1, 96, 95, 120, 30, 140, 2, 61, 60, 59]
        for index in picks:
            requested, delivered, rgb, error = collector.ask(worker, index)
            self.assertEqual(error, "")
            self.assertEqual(delivered, index)
            self.assert_shows(rgb, index)
        self.assertEqual(worker.source_name, "pyav")
        self.assertEqual(worker.frame_count, len(self.truth))
        self.assertEqual(collector.notes, [])

    def test_stepping_back_after_a_seek_is_served_from_the_cache(self):
        collector = _Collector()
        worker = self.worker(collector)
        collector.ask(worker, 140)
        with patch.object(frame_preview.PyAVFrameSource, "decode",
                          side_effect=AssertionError("should be cached")):
            for index in range(139, 120, -1):
                _, delivered, rgb, error = collector.ask(worker, index)
                self.assertEqual((delivered, error), (index, ""))
                self.assert_shows(rgb, index)

    def test_a_request_past_the_end_shows_the_last_frame(self):
        collector = _Collector()
        worker = self.worker(collector)
        collector.ask(worker, 3)  # Wait for the index.
        requested, delivered, rgb, error = collector.ask(worker, 500)
        self.assertEqual((requested, delivered, error), (500, len(self.truth) - 1, ""))
        self.assert_shows(rgb, len(self.truth) - 1)

    def test_files_pyav_cannot_index_fall_back_to_opencv_with_a_note(self):
        collector = _Collector()
        with patch.object(frame_preview, "PyAVFrameSource", side_effect=ValueError("no packet times")):
            worker = self.worker(collector)
            _, delivered, rgb, error = collector.ask(worker, 5)
        self.assertEqual((delivered, error), (5, ""))
        self.assert_shows(rgb, 5)
        self.assertEqual(worker.source_name, "opencv")
        self.assertEqual(len(collector.notes), 1)
        self.assertIn("OpenCV", collector.notes[0])
        self.assertIn("no packet times", collector.notes[0])

    def test_unreadable_files_report_an_error_for_each_request(self):
        collector = _Collector()
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "broken.mp4"
            broken.write_bytes(b"not a video")
            worker = frame_preview.FramePreviewWorker(broken, collector.deliver, collector.note)
            try:
                for index in (0, 4):
                    _, _, rgb, error = collector.ask(worker, index)
                    self.assertIsNone(rgb)
                    self.assertIn("unavailable", error)
            finally:
                worker.stop()


class _SlowSource:
    name = "slow"
    frame_count = 1000

    def __init__(self):
        self.decoded = []

    def decode(self, target, keep, superseded, store):
        for _ in range(10):
            if superseded():
                raise frame_preview.Superseded()
            time.sleep(0.005)
        self.decoded.append(target)
        frame = np.full((2, 2, 3), target % 256, np.uint8)
        store(target, frame)
        return frame

    @staticmethod
    def to_rgb(frame):
        return frame

    @staticmethod
    def nbytes(frame):
        return frame.nbytes

    def close(self):
        pass


class CoalescingTests(unittest.TestCase):
    def test_rapid_requests_decode_only_the_newest_frame(self):
        source = _SlowSource()
        collector = _Collector()
        worker = frame_preview.FramePreviewWorker(
            "unused.mp4", collector.deliver, collector.note,
            source_factory=lambda path, cancelled: (source, ""),
        )
        self.addCleanup(worker.stop)
        for index in range(1, 41):
            worker.request(index)
            time.sleep(0.002)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (not collector.items or collector.items[-1][0] != 40):
            time.sleep(0.01)
        self.assertEqual(collector.items[-1][:2], (40, 40))
        self.assertEqual(int(collector.items[-1][2][0, 0, 0]), 40)
        # Superseded requests are dropped rather than queued behind each other.
        self.assertLess(len(source.decoded), 10)

    def test_stop_returns_promptly_while_a_frame_is_decoding(self):
        source = _SlowSource()
        collector = _Collector()
        worker = frame_preview.FramePreviewWorker(
            "unused.mp4", collector.deliver, collector.note,
            source_factory=lambda path, cancelled: (source, ""),
        )
        worker.request(7)
        started = time.monotonic()
        worker.stop()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertFalse(worker._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
