"""Exact, non-blocking frame previews for the trial-marking player.

Frame ``n`` is the n-th decoded frame in presentation order, the same
numbering the analysis uses. Previews are decoded on a background thread:
the player asks for a frame and keeps responding to clicks, and when several
requests arrive before a frame is ready only the newest is decoded.

PyAV is the primary decoder. A packet scan (no pixel decoding) lists every
frame's presentation timestamp and the keyframes, so any frame can be reached
by seeking to the keyframe before it and decoding forward until that exact
timestamp appears. OpenCV is used only when PyAV cannot index the file; its
frame-number seek converts through the average frame rate, which can show a
different frame on variable-rate or B-frame video, so callers are told.
"""
from collections import OrderedDict
from dataclasses import dataclass
import bisect
import math
import os
import threading

import cv2
import numpy as np

from video_orientation import clockwise_rotation, open_upright_capture, upright

CACHE_BUDGET_BYTES = 384 * 1024 * 1024
OPENCV_FALLBACK_NOTE = (
    "Frame previews use OpenCV seeking for this file, which can show a neighbouring "
    "frame on variable-rate or B-frame video. Check the frame before marking."
)


class Superseded(Exception):
    """A newer request arrived while this one was being decoded."""


@dataclass(frozen=True)
class FrameIndex:
    """Presentation timestamps (stream time base) and keyframes of a video stream."""

    pts: tuple
    keyframes: tuple  # (frame index, seek timestamp), ascending by frame index

    def __post_init__(self):
        object.__setattr__(self, "_position", {value: i for i, value in enumerate(self.pts)})
        object.__setattr__(self, "_key_indices", [index for index, _ in self.keyframes])

    @property
    def frame_count(self):
        return len(self.pts)

    def index_of(self, pts):
        return self._position.get(pts)

    def keyframe_at_or_before(self, index):
        """Position in ``keyframes`` of the last keyframe at or before ``index``."""
        position = bisect.bisect_right(self._key_indices, index) - 1
        return max(0, position)


def _strictly_increasing(values):
    return len(values) > 0 and all(b > a for a, b in zip(values, values[1:]))


def index_from_packets(container, stream):
    """Index a stream from its packets alone, or return None if they are unreliable.

    Mirrors the checks in ``video_timing._read_timestamps_pyav_demux``: any packet
    without a clean presentation time, or a count that disagrees with the header,
    means the decoder's output cannot be predicted from packets.
    """
    expected = stream.frames
    pts_values = []
    keys = []
    for packet in container.demux(stream):
        if packet.dts is None and packet.pts is None:
            continue  # Flush packet.
        if packet.pts is None or packet.is_corrupt or packet.is_discard or packet.pts < 0:
            return None
        pts_values.append(int(packet.pts))
        if packet.is_keyframe:
            # Seeking by decode time lands on this keyframe in containers whose
            # seek index is in decode order (MP4/MOV) and no later elsewhere.
            seek_ts = int(packet.dts) if packet.dts is not None else int(packet.pts)
            keys.append((int(packet.pts), seek_ts))
    if expected and expected > 0 and len(pts_values) != expected:
        return None
    ordered = sorted(pts_values)
    if not _strictly_increasing(ordered) or not keys:
        return None
    position = {value: i for i, value in enumerate(ordered)}
    keyframes = sorted((position[pts], seek_ts) for pts, seek_ts in keys)
    return FrameIndex(pts=tuple(ordered), keyframes=tuple(keyframes))


def index_from_decoding(container, stream, cancelled=None):
    """Index a stream by decoding every frame (slower, but follows the decoder exactly)."""
    stream.codec_context.options = {"skip_loop_filter": "all"}
    pts_values = []
    keys = []
    for frame in container.decode(stream):
        if cancelled is not None and cancelled():
            return None
        pts = frame.pts if frame.pts is not None else frame.best_effort_timestamp
        if pts is None:
            return None
        pts_values.append(int(pts))
        if frame.key_frame:
            keys.append((len(pts_values) - 1, int(pts)))
    if not _strictly_increasing(pts_values) or not keys:
        return None
    return FrameIndex(pts=tuple(pts_values), keyframes=tuple(keys))


class PyAVFrameSource:
    """Decode exact frames by presentation timestamp with keyframe seeks."""

    name = "pyav"

    def __init__(self, path, *, cancelled=None):
        import av

        self._av = av
        self.path = str(path)
        with av.open(self.path) as probe:
            if not probe.streams.video:
                raise ValueError(f"No video stream in {self.path}")
            context = probe.streams.video[0].codec_context
            self.frame_nbytes = int(context.width or 0) * int(context.height or 0) * 3 or None
            index = index_from_packets(probe, probe.streams.video[0])
        if index is None:
            with av.open(self.path) as probe:
                index = index_from_decoding(probe, probe.streams.video[0], cancelled)
        if index is None:
            raise ValueError("Frame timestamps could not be indexed")
        self.index = index
        self._rotation = clockwise_rotation(self.path)
        self._container = None
        self._stream = None
        self._frames = None
        self._last_index = None  # Last frame produced by the current decode iterator.
        self._valid_from = None  # Frames before this index on the iterator are unreliable.

    @property
    def frame_count(self):
        return self.index.frame_count

    def _open(self):
        self.close()
        self._container = self._av.open(self.path)
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"

    def _restart_at_keyframe(self, key_position):
        key_index, seek_ts = self.index.keyframes[key_position]
        if self._container is None or key_position == 0:
            self._open()  # Decoding from the start needs no seek.
        if key_position > 0:
            self._container.seek(seek_ts, stream=self._stream, backward=True, any_frame=False)
        self._frames = self._container.decode(self._stream)
        self._last_index = None
        self._valid_from = key_index

    def _next_frame(self):
        frame = next(self._frames)
        pts = frame.pts if frame.pts is not None else frame.best_effort_timestamp
        index = self.index.index_of(int(pts)) if pts is not None else None
        if index is None:
            raise ValueError(f"Decoded a frame with an unexpected timestamp ({pts}) in {self.path}")
        self._last_index = index
        return index, frame

    def decode(self, target, keep, superseded, store):
        """Decode up to ``target`` and return that frame.

        The ``keep`` frames ending at the target are passed to ``store`` as they
        are decoded, so stepping back is instant and an interrupted request still
        leaves useful frames behind. ``superseded()`` is polled between frames;
        decoding state is kept, so a later request continues from here.
        """
        key_position = self.index.keyframe_at_or_before(target)
        key_index = self.index.keyframes[key_position][0]
        resume = (
            self._frames is not None
            and self._last_index is not None
            and self._last_index < target
            and key_index <= self._last_index
        )
        if not resume:
            self._restart_at_keyframe(key_position)
        first_cached = target - keep + 1
        while True:
            if superseded():
                raise Superseded()
            try:
                index, frame = self._next_frame()
            except StopIteration:
                self._frames = None
                raise ValueError(f"Frame {target} is past the end of {self.path}") from None
            if index > target:
                # The seek landed after the target (seek indexes can be in decode
                # order); start again from an earlier keyframe.
                if key_position == 0:
                    raise ValueError(f"Frame {target} could not be decoded from {self.path}")
                key_position -= 1
                self._restart_at_keyframe(key_position)
                continue
            if index >= self._valid_from and index >= first_cached:
                store(index, frame)
            if index == target:
                return frame

    def to_rgb(self, frame):
        return upright(frame.to_ndarray(format="rgb24"), self._rotation)

    @staticmethod
    def nbytes(frame):
        return int(frame.width) * int(frame.height) * 3

    def close(self):
        self._frames = None
        self._last_index = None
        if self._container is not None:
            self._container.close()
            self._container = None
            self._stream = None


class OpenCVFrameSource:
    """Fallback decoder: sequential reads are exact, frame-number seeks may not be."""

    name = "opencv"
    _BACKWARD_PREFETCH = 15
    _MAX_FORWARD_GRAB = 16

    def __init__(self, path):
        self.path = str(path)
        self._cap = open_upright_capture(self.path)
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"Cannot open video: {self.path}")
        raw_count = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self._frame_count = (
            int(round(raw_count)) if raw_count is not None and math.isfinite(raw_count) and raw_count > 0 else None
        )
        width = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
        height = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
        self.frame_nbytes = int(width) * int(height) * 3 or None
        self._next_frame = 0

    @property
    def frame_count(self):
        return self._frame_count

    def _read(self, index, store, first_cached):
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            self._next_frame = None
            raise ValueError(f"Unable to decode frame {index} in {self.path}")
        self._next_frame = index + 1
        if index >= first_cached:
            store(index, bgr)
        return bgr

    def decode(self, target, keep, superseded, store):
        first_cached = target - keep + 1
        if self._next_frame is not None and self._next_frame <= target <= self._next_frame + self._MAX_FORWARD_GRAB:
            while self._next_frame < target:
                if superseded():
                    raise Superseded()
                if not self._cap.grab():
                    self._next_frame = None
                    raise ValueError(f"Unable to decode frame {target} in {self.path}")
                self._next_frame += 1
            return self._read(target, store, first_cached)
        start = max(0, target - self._BACKWARD_PREFETCH) if (
            self._next_frame is not None and target < self._next_frame
        ) else target
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frame = None
        for index in range(start, target + 1):
            if superseded():
                self._next_frame = None
                raise Superseded()
            frame = self._read(index, store, first_cached)
        return frame

    @staticmethod
    def to_rgb(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def nbytes(frame):
        return int(frame.nbytes)

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def open_frame_source(path, *, cancelled=None):
    """PyAV source when the file can be indexed; otherwise OpenCV with a note."""
    try:
        return PyAVFrameSource(path, cancelled=cancelled), ""
    except ImportError:
        reason = "PyAV is not installed"
    except Exception as exc:  # PyAV/FFmpeg raise a range of error types.
        reason = str(exc) or type(exc).__name__
    if cancelled is not None and cancelled():
        raise Superseded()
    return OpenCVFrameSource(path), f"{OPENCV_FALLBACK_NOTE} ({reason})"


class FramePreviewWorker:
    """Background decoder that serves the newest requested frame.

    ``deliver(requested, index, rgb, error)`` and ``note(text)`` are called on the
    worker thread; the player forwards them to the GUI thread with Qt signals.
    ``rgb`` is an RGB ``uint8`` array for frame ``index``. ``index`` differs from
    ``requested`` only when the request was past the last frame.
    """

    def __init__(self, path, deliver, note=None, *, cache_budget_bytes=CACHE_BUDGET_BYTES,
                 source_factory=open_frame_source):
        self.path = str(path)
        self._deliver = deliver
        self._note = note or (lambda _text: None)
        self._budget = int(cache_budget_bytes)
        self._source_factory = source_factory
        self._cond = threading.Condition()
        self._request = None
        self._stopped = False
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._frame_bytes = None
        self.frame_count = None
        self.source_name = None
        self._thread = threading.Thread(target=self._run, name="frame-preview", daemon=True)
        self._thread.start()

    # -- requests -----------------------------------------------------------------
    def request(self, index):
        with self._cond:
            self._request = int(index)
            self._cond.notify()

    def stop(self, timeout=2.0):
        with self._cond:
            self._stopped = True
            self._request = None
            self._cond.notify()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    def _superseded(self):
        return self._stopped or self._request is not None

    def _next_request(self):
        with self._cond:
            while self._request is None and not self._stopped:
                self._cond.wait()
            if self._stopped:
                return None
            target, self._request = self._request, None
            return target

    # -- cache --------------------------------------------------------------------
    def _keep_count(self):
        if not self._frame_bytes:
            return 1
        return max(1, min(120, self._budget // self._frame_bytes))

    def _put(self, index, frame, size):
        if index in self._cache:
            self._cache.move_to_end(index)
            return
        self._cache[index] = (frame, size)
        self._cache_bytes += size
        while len(self._cache) > 1 and self._cache_bytes > self._budget:
            _, (_, old_size) = self._cache.popitem(last=False)
            self._cache_bytes -= old_size

    # -- thread -------------------------------------------------------------------
    def _run(self):
        source = None
        try:
            try:
                source, note = self._source_factory(self.path, cancelled=lambda: self._stopped)
            except Superseded:
                return
            except Exception as exc:
                self._fail_all(f"Frame previews are unavailable: {exc}")
                return
            self.frame_count = source.frame_count
            self.source_name = source.name
            self._frame_bytes = getattr(source, "frame_nbytes", None)
            if note:
                self._note(note)
            while True:
                target = self._next_request()
                if target is None:
                    return
                requested = target
                if self.frame_count:
                    target = min(target, self.frame_count - 1)
                cached = self._cache.get(target)
                if cached is not None:
                    self._cache.move_to_end(target)
                    self._send(requested, target, source.to_rgb(cached[0]), "")
                    continue
                def store(index, frame):
                    size = source.nbytes(frame)
                    self._frame_bytes = self._frame_bytes or size
                    self._put(index, frame, size)

                try:
                    frame = source.decode(target, self._keep_count(), self._superseded, store)
                except Superseded:
                    continue
                except Exception as exc:
                    self._send(requested, target, None, str(exc) or type(exc).__name__)
                    continue
                self._send(requested, target, source.to_rgb(frame), "")
        finally:
            self._cache.clear()
            if source is not None:
                source.close()

    def _fail_all(self, message):
        while True:
            target = self._next_request()
            if target is None:
                return
            self._send(target, target, None, message)

    def _send(self, requested, index, rgb, error):
        if self._stopped:
            return
        try:
            self._deliver(requested, index, np.ascontiguousarray(rgb) if rgb is not None else None, error)
        except RuntimeError:
            pass  # The player was destroyed while this frame was decoding.


def can_preview(path):
    return bool(path) and os.path.isfile(str(path))
