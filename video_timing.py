"""Conversions between decoded frame numbers and video presentation times.

Frame zero is the first decoded video frame. Variable-rate timestamps are read
in presentation order (never sorted or synthesized), then made relative to that
frame. Constant-rate projects retain their configured ``frame / video_fps`` clock.
"""
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import yaml

from output_files import atomic_output
from project_config import load_default_config, config_mapping, positive_float, validate_frame_rate_mode


TIMING_CACHE_VERSION = 1


class VideoTiming:
    def __init__(self, fps=30, timestamps=None, *, playback_offset=0.0):
        self.fps = positive_float(fps, "video_fps")
        self.playback_offset = float(playback_offset)
        if not math.isfinite(self.playback_offset):
            raise ValueError("Video playback offset must be finite")
        self.timestamps = None
        if timestamps is not None:
            values = np.array(timestamps, dtype=float, copy=True)
            if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
                    or np.any(np.diff(values) <= 0)):
                raise ValueError("Video frame timestamps must be finite and strictly increasing, "
                                 "with one timestamp per decoded frame")
            values -= values[0]
            values.setflags(write=False)
            self.timestamps = values

    @property
    def frame_count(self):
        return len(self.timestamps) if self.timestamps is not None else None

    def seconds_at_frame(self, frames):
        """Accept a frame number or an array of frame numbers; reject invalid IDs."""
        values = np.asarray(frames, dtype=float)
        if (not np.isfinite(values).all() or np.any(values < 0)
                or np.any(values != np.floor(values))):
            raise ValueError("Frame numbers must be nonnegative integers")
        if self.timestamps is None:
            result = values / self.fps
        else:
            if np.any(values >= self.frame_count):
                raise ValueError("Frame number exceeds the video's timestamp count")
            result = self.timestamps[values.astype(np.int64)]
        return float(result) if values.ndim == 0 else result

    def frame_at_seconds(self, seconds):
        """Frame displayed at this time: the last presentation time <= seconds."""
        seconds = float(seconds)
        if not math.isfinite(seconds):
            raise ValueError("Video position must be finite")
        if self.timestamps is None:
            return max(0, math.floor(seconds * self.fps))
        # Allow nanosecond-scale arithmetic error when subtracting the source's
        # timestamp origin; ffprobe's times are reported to microsecond precision.
        return max(0, min(self.frame_count - 1,
                          int(np.searchsorted(self.timestamps, seconds + 1e-9, side="right")) - 1))

    def milliseconds_at_frame(self, frame):
        """Qt seek position, accounting for video starting after other streams."""
        milliseconds = (self.seconds_at_frame(frame) + self.playback_offset) * 1000
        if self.timestamps is None:
            return math.ceil(milliseconds)
        # A seek on an exact boundary can display the previous frame in Qt.
        # Seek strictly inside the target frame at millisecond resolution.
        return max(0, math.floor(milliseconds) + 1)

    def elapsed(self, start, end):
        # Preserve the original constant-rate arithmetic and rounding.
        if self.timestamps is None:
            return (end - start) / self.fps
        return self.seconds_at_frame(end) - self.seconds_at_frame(start)

    def cap_end_frame(self, start, end, duration):
        if self.timestamps is None:
            return min(int(end), int(start) + math.floor(duration * self.fps))
        self.seconds_at_frame(end)  # Do not silently accept a mismatched frame table.
        limit = self.seconds_at_frame(start) + duration
        # Absorb only floating-point addition error at an exact frame boundary.
        return min(int(end), self.frame_at_seconds(np.nextafter(limit, np.inf)))


def _timing_cache_dir():
    override = os.environ.get("BARNESINSIGHT_TIMING_CACHE_DIR")
    if override:
        return Path(override)
    try:
        return Path.home() / ".cache" / "barnesinsight" / "timing"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / "barnesinsight_timing_cache"


def _timing_cache_file(path):
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
    return _timing_cache_dir() / f"{digest}.npz"


def _load_cached_timing(path, modified_ns, size):
    cache_file = _timing_cache_file(path)
    if not cache_file.is_file():
        return None
    try:
        with np.load(cache_file, allow_pickle=False) as cached:
            if (int(cached["version"]) != TIMING_CACHE_VERSION
                    or str(cached["path"].item()) != str(path)
                    or int(cached["mtime_ns"]) != int(modified_ns)
                    or int(cached["size"]) != int(size)):
                return None
            timestamps = np.asarray(cached["timestamps"], dtype=np.float64)
            playback_offset = float(cached["playback_offset"])
        return VideoTiming(timestamps=timestamps, playback_offset=playback_offset)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_cached_timing(path, modified_ns, size, timing):
    if timing.timestamps is None:
        return
    try:
        cache_file = _timing_cache_file(path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(cache_file) as temporary:
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    version=np.int64(TIMING_CACHE_VERSION),
                    path=np.asarray(str(path)),
                    mtime_ns=np.int64(modified_ns),
                    size=np.int64(size),
                    playback_offset=np.float64(timing.playback_offset),
                    timestamps=np.asarray(timing.timestamps, dtype=np.float64),
                )
    except OSError:
        pass


def clear_timing_cache(*, clear_disk=False):
    """Clear the in-memory timing cache and optionally remove cached disk entries."""
    _read_timestamps.cache_clear()
    if clear_disk:
        cache_dir = _timing_cache_dir()
        if cache_dir.is_dir():
            for entry in cache_dir.glob("*.npz"):
                entry.unlink(missing_ok=True)


def _read_timestamps_pyav_demux(path):
    """Fast packet-level timestamp scan via PyAV without decoding pixel data.

    Returns None when packets lack clean presentation timestamps or may be
    affected by discard flags / edit-list trimming, signalling fallback to
    frame-level decoding.
    """
    import av

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"Cannot read frame timestamps from {path}: no video stream")
        stream = container.streams.video[0]
        media_start = (container.start_time / av.time_base) if container.start_time is not None else None
        expected_frames = stream.frames
        timestamps = []
        for packet in container.demux(stream):
            if packet.dts is None and packet.pts is None:
                continue
            if (packet.pts is None or packet.time_base is None
                    or packet.is_corrupt or packet.is_discard or packet.pts < 0):
                return None
            timestamps.append(float(packet.pts * packet.time_base))
    if not timestamps:
        return None
    if expected_frames > 0 and len(timestamps) != expected_frames:
        return None
    # B-frame streams store packets in decode order; sort into presentation order.
    ordered = np.sort(np.asarray(timestamps, dtype=np.float64))
    if not np.isfinite(ordered).all() or (len(ordered) > 1 and np.any(np.diff(ordered) <= 0)):
        return None
    offset = float(ordered[0] - media_start) if media_start is not None else 0.0
    return VideoTiming(timestamps=ordered, playback_offset=offset)


def _read_timestamps_pyav_decode(path):
    """Decode-order fallback via PyAV with in-loop deblocking disabled for speed."""
    import av

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"Cannot read frame timestamps from {path}: no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.options = {"skip_loop_filter": "all"}
        media_start = (container.start_time / av.time_base) if container.start_time is not None else None
        timestamps = []
        for frame in container.decode(stream):
            ts = frame.best_effort_timestamp if frame.best_effort_timestamp is not None else frame.pts
            if ts is None or frame.time_base is None:
                raise ValueError(f"Cannot use variable frame rate for {path}: missing or invalid "
                                 "frame timestamps. No constant-rate fallback was applied.")
            timestamps.append(float(ts * frame.time_base))
    if not timestamps:
        raise ValueError(f"Cannot use variable frame rate for {path}: missing or invalid "
                         "frame timestamps. No constant-rate fallback was applied.")
    offset = float(timestamps[0] - media_start) if media_start is not None else 0.0
    return VideoTiming(timestamps=timestamps, playback_offset=offset)


def _read_timestamps_ffprobe(path):
    """Fallback timestamp reader via ffprobe using compact CSV output and fast decode."""
    command = [
        "ffprobe",
        "-v", "error",
        "-threads", "0",
        "-skip_loop_filter", "all",
        "-select_streams", "v:0",
        "-show_entries",
        "format=start_time:frame=best_effort_timestamp_time",
        "-of", "csv",
        path,
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Variable frame rate requires PyAV or ffprobe on PATH. "
                           "Install FFmpeg (for example: conda install -c conda-forge ffmpeg).") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Cannot read frame timestamps from {path}: {exc.stderr.strip()}") from exc
    try:
        timestamps = []
        media_start = None
        for raw_line in result.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",")
            kind = parts[0].strip()
            value = parts[1].strip() if len(parts) > 1 else ""
            if kind == "frame":
                if not value or value.upper() == "N/A":
                    raise ValueError("missing frame timestamp")
                timestamps.append(float(value))
            elif kind == "format" and value and value.upper() != "N/A":
                media_start = float(value)
        if not timestamps:
            raise ValueError("no frames reported")
        if media_start is None:
            media_start = timestamps[0]
        return VideoTiming(timestamps=timestamps, playback_offset=timestamps[0] - media_start)
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot use variable frame rate for {path}: missing or invalid "
                         "frame timestamps. No constant-rate fallback was applied.") from exc


@lru_cache(maxsize=128)
def _read_timestamps(path, modified_ns, size):
    # The stat values invalidate both memory and disk caches when the recording changes.
    cached = _load_cached_timing(path, modified_ns, size)
    if cached is not None:
        return cached
    timing = None
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        av_errors = tuple(
            err for err in (getattr(av, "FFmpegError", None), getattr(av, "AVError", None), OSError)
            if isinstance(err, type) and issubclass(err, BaseException)
        )
        try:
            timing = _read_timestamps_pyav_demux(path)
            if timing is None:
                timing = _read_timestamps_pyav_decode(path)
        except av_errors:
            timing = None
    if timing is None:
        timing = _read_timestamps_ffprobe(path)
    _save_cached_timing(path, modified_ns, size, timing)
    return timing


def load_video_timing(video_path, config=None):
    """Load the project's clock, looking beside the video if config is omitted."""
    settings = load_default_config()
    if config is None:
        config_path = Path(video_path).resolve().parent / "project_config.yaml"
        if config_path.exists():
            with config_path.open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream) or {}
            config = config_mapping(config)
    settings.update(config or {})
    mode = validate_frame_rate_mode(settings["frame_rate_mode"])
    if mode == "constant":
        return VideoTiming(fps=settings["video_fps"])
    path = Path(video_path).resolve()
    stat = path.stat()
    return _read_timestamps(str(path), stat.st_mtime_ns, stat.st_size)
