"""H.264 MP4 writing through FFmpeg (PyAV), shared by the review-video exports.

libx264 runs with frame and slice threading on every available core. Frames
keep their source presentation times, so variable-rate recordings play back
with their recorded intervals.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from video_orientation import clockwise_rotation, upright, upright_size

NVENC_PRESET_MAP = {
    "ultrafast": "p1",
    "superfast": "p2",
    "veryfast": "p3",
    "fast": "p4",
    "medium": "p5",
    "slow": "p6",
}


def configure_h264_stream(outgoing, width, height, rate, time_base, crf, preset, *, hardware=True):
    """Add an H.264 stream: NVIDIA h264_nvenc when ``hardware`` and available, else libx264.

    libx264 uses automatic frame/slice threading across all cores.
    Returns ``(stream, label)``.
    """
    import av

    if hardware:
        nvenc_preset = NVENC_PRESET_MAP.get(preset, "p4")
        nvenc_options = (
            {"preset": nvenc_preset, "tune": "lossless"}
            if int(crf) == 0
            else {"preset": nvenc_preset, "rc": "vbr", "cq": str(int(crf)), "b": "0"}
        )
        try:
            probe = av.CodecContext.create("h264_nvenc", "w")
            probe.width, probe.height = width, height
            probe.pix_fmt = "yuv420p"
            probe.time_base = time_base
            probe.max_b_frames = 0
            probe.options = nvenc_options
            probe.open()
        except Exception:
            pass
        else:
            stream = outgoing.add_stream("h264_nvenc", rate=rate)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            stream.time_base = time_base
            stream.codec_context.time_base = time_base
            stream.codec_context.max_b_frames = 0
            stream.options = nvenc_options
            return stream, f"h264_nvenc ({nvenc_preset})"

    stream = outgoing.add_stream("libx264", rate=rate)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"
    stream.time_base = time_base
    stream.codec_context.time_base = time_base
    stream.codec_context.max_b_frames = 0
    stream.codec_context.thread_type = "AUTO"
    stream.codec_context.thread_count = 0
    stream.options = {"crf": str(int(crf)), "preset": preset}
    return stream, f"libx264 ({preset})"


class H264Writer:
    """Write BGR frames with multithreaded libx264 or optionally NVIDIA NVENC.

    ``write(image, seconds)`` takes each frame's presentation time relative to
    the first frame. Odd frame sizes are padded by one black pixel on the right
    or bottom, because 4:2:0 H.264 needs even dimensions.
    """

    def __init__(self, path, width, height, rate, *, crf=18, preset="veryfast",
                 time_base=Fraction(1, 90000), hardware=False):
        import av

        self.width, self.height = int(width), int(height)
        self.pad_x, self.pad_y = self.width % 2, self.height % 2
        self.time_base = Fraction(time_base)
        rate = Fraction(rate).limit_denominator(100000) if rate else Fraction(30)
        self._frame_seconds = 1 / rate
        self.container = av.open(
            str(Path(path)), mode="w", format="mp4", options={"movflags": "+faststart"}
        )
        try:
            self.stream, self.label = configure_h264_stream(
                self.container, self.width + self.pad_x, self.height + self.pad_y, rate,
                self.time_base, crf, preset, hardware=hardware,
            )
        except Exception:
            self.container.close()
            raise
        self._last_pts = None
        self.count = 0

    def write(self, image: np.ndarray, seconds) -> None:
        import av

        if image.shape[:2] != (self.height, self.width):
            raise ValueError("Frame dimensions differ from the output video")
        if self.pad_x or self.pad_y:
            image = cv2.copyMakeBorder(image, 0, self.pad_y, 0, self.pad_x, cv2.BORDER_CONSTANT, value=0)
        if seconds is None:
            seconds = (
                0 if self._last_pts is None
                else self._last_pts * self.time_base + self._frame_seconds
            )
        pts = round(Fraction(seconds) / self.time_base)
        if self._last_pts is not None and pts <= self._last_pts:
            # Keep presentation order strictly increasing for the muxer.
            pts = self._last_pts + max(1, round(self._frame_seconds / self.time_base))
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="bgr24")
        frame.pts, frame.time_base = pts, self.time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self._last_pts = pts
        self.count += 1

    def close(self) -> None:
        """Flush the encoder and finalize the file."""
        try:
            for packet in self.stream.encode(None):
                self.container.mux(packet)
        finally:
            self.container.close()

    def abort(self) -> None:
        """Close without flushing, after a failure."""
        self.container.close()


def open_video_frames(path):
    """Open a video for multithreaded decoding.

    Returns ``(container, stream, width, height, fps, frame_count)``. The size
    is that of the upright frame; ``fps`` and ``frame_count`` come from the
    stream header and may be 0 when unknown.
    """
    import av

    try:
        container = av.open(str(path))
    except (av.FFmpegError, OSError) as exc:
        raise FileNotFoundError(f"Cannot open video file: {path}") from exc
    if not container.streams.video:
        container.close()
        raise FileNotFoundError(f"No video stream in: {path}")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    ctx = stream.codec_context
    fps = float(stream.average_rate) if stream.average_rate else 0.0
    width, height = upright_size(int(ctx.width), int(ctx.height), clockwise_rotation(path))
    return container, stream, width, height, fps, int(stream.frames or 0)


def decoded_frames(container, stream, rotation=0):
    """Yield ``(bgr image, seconds since the first frame or None)`` in presentation order.

    Pass the video's ``video_orientation.clockwise_rotation`` to get upright images.
    """
    first = None
    for frame in container.decode(stream):
        seconds = None
        if frame.pts is not None and frame.time_base is not None:
            time = frame.pts * frame.time_base
            first = time if first is None else first
            seconds = time - first
        yield upright(frame.to_ndarray(format="bgr24"), rotation), seconds
