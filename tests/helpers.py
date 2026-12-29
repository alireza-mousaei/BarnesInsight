"""Synthetic input builders and rendering support; no tests are collected here."""
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

import workflow


def wait_for_gui(condition, timeout_ms=10000):
    """Process Qt events while an asynchronous condition becomes true."""
    import time
    from PyQt6.QtTest import QTest
    deadline = time.monotonic() + timeout_ms / 1000
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for the GUI")
        QTest.qWait(10)


def geometry(rows):
    return pd.DataFrame(rows, columns=["Frame", "Center_X", "Center_Y", "Radius", "Cluster"])


def interaction_table(flags, cluster=0):
    return pd.DataFrame({
        "Frame": np.arange(len(flags)), "Cluster": cluster,
        "Is_mouse_interacting": flags, "Anterior_X": np.arange(len(flags), dtype=float),
        "Anterior_Y": 1.0, "Posterior_X": np.arange(len(flags), dtype=float),
        "Posterior_Y": 0.0,
    })


def synthetic_project(project, *, fit_maze=True):
    """A six-hole video with a known trajectory, custom FPS, and a short trial cap.

    With ``fit_maze`` (default) the maze is also fitted and saved as
    ``trial_maze.json``, as ``workflow.run_project`` requires.
    """
    video = project / "trial.avi"
    frame = np.full((1024, 1024, 3), 240, np.uint8)
    cv2.circle(frame, (512, 512), 490, (0, 0, 0), 3)
    for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        center = tuple(np.rint([512 + 430 * np.cos(angle), 512 + 430 * np.sin(angle)]).astype(int))
        cv2.circle(frame, center, 18, (0, 0, 0), 2)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20, (1024, 1024))
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable")
    for _ in range(60):
        writer.write(frame)
    writer.release()
    parts = workflow.DEFAULT_ANTERIOR + workflow.DEFAULT_POSTERIOR
    columns = pd.MultiIndex.from_product([["synthetic"], parts, ["x", "y", "likelihood"]],
                                         names=["scorer", "bodyparts", "coords"])
    values = np.empty((60, len(columns)))
    xs = np.r_[np.linspace(530, 940, 31), np.full(29, 940)]
    for i, part in enumerate(parts):
        values[:, 3 * i] = xs - (30 if part in workflow.DEFAULT_POSTERIOR else 0)
        values[:, 3 * i + 1] = 512
        values[:, 3 * i + 2] = 0.99
    dlc = project / "trial_DLC.csv"
    pd.DataFrame(values, columns=columns).to_csv(dlc)
    config = workflow.load_default_config()
    config.update(num_of_holes=6, video_fps=20, max_trial_duration=1.5,
                  critical_angle=42, smoothing_window_seconds=0.15,
                  min_visit_seconds=0.2, max_gap_seconds=0.2,
                  maze_buffer_zone=.2, average_mouse_body_length=60,
                  body_length_per_second_threshold=8)
    workflow.save_project_config(project, config)
    pd.DataFrame([dict(video=str(video), dlc_file=str(dlc), start_frame=5,
                       end_frame=59, escape_box_coordinates="(942, 512)")]).to_csv(
        project / workflow.VIDEO_CONFIG_FILE, index=False)
    if fit_maze:
        workflow.detect_maze_for_video(video, config)
    return video, config


def detections(tracks, frames=None):
    columns = {}
    for part, values in tracks.items():
        values = np.asarray(values, dtype=float)
        for i, suffix in enumerate(("", ".1", ".2")):
            columns[part + suffix] = values[:, i]
    return pd.DataFrame(columns, index=frames).rename_axis("bodyparts")


def maze(frames, centers=0.0, radii=100.0):
    return pd.DataFrame({"Frame": frames, "Center_X": centers, "Center_Y": 0.0,
                         "Radius": radii, "Cluster": "main_maze"})


def dlc_table(frames=range(4)):
    columns = pd.MultiIndex.from_product([["tracker"], ["front", "back"], ["x", "y", "likelihood"]])
    return pd.DataFrame([[20, 10, .9, 15, 10, .8] for _ in frames], index=frames, columns=columns, dtype=float)


def interaction_events(events, frames=30):
    tables = []
    for hole in range(4):
        flags = np.zeros(frames, dtype=int)
        for cluster, start, end in events:
            if cluster == hole:
                flags[start:end + 1] = 1
        tables.append(interaction_table(flags, hole))
    tables.append(interaction_table([1] * frames, "main_maze"))
    return pd.concat(tables, ignore_index=True)


def template_sections():
    """The settings under each ===== heading of default_project_config.yaml."""
    import re
    import yaml
    from project_config import DEFAULT_CONFIG_PATH

    parts = re.split(r"^# =+\n# (\d\. .+)\n(?:# .+\n)+?# =+\n", DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), flags=re.M)
    return {title: list(yaml.safe_load(body)) for title, body in zip(parts[1::2], parts[2::2])}


def review_geometry(frames):
    rows = []
    for frame in frames:
        for hole in (0, 1):
            rows.append(dict(Frame=frame, Cluster=hole, Center_X=30 + 50 * hole,
                             Center_Y=30, Radius=8, Anterior_X=320., Anterior_Y=180.,
                             Posterior_X=300., Posterior_Y=200., Searched=hole,
                             Is_mouse_interacting=hole))
    return pd.DataFrame(rows)


def make_video(path, frames=8):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable")
    for _ in range(frames):
        writer.write(np.full((480, 640, 3), 220, np.uint8))
    writer.release()


def render_annotation_frames(data, timeline=None, frame_count=8, timing=None, color_fn=None, config=None):
    """Render through the real annotation loop while capturing frames and scores."""
    import annotate_video as annotation
    from video_timing import VideoTiming

    container, stream, writer = Mock(), Mock(average_rate=20), Mock()
    frames = [(np.zeros((480, 640, 3), np.uint8), index / 20) for index in range(frame_count)]
    images, counts, statuses = [], [], []
    writer.write.side_effect = lambda frame, seconds: images.append(frame.copy())
    draw = annotation._draw_live_indices

    def record(frame, values, escape_found=False, colors=annotation.DEFAULT_COLORS):
        counts.append(np.asarray(values).tolist())
        statuses.append(escape_found)
        draw(frame, values, escape_found=escape_found, colors=colors)

    with patch.object(annotation, '_load_video', return_value=(container, stream, 640, 480, 20, frame_count)), \
         patch.object(annotation, 'decoded_frames', return_value=iter(frames)), \
         patch.object(annotation, 'H264Writer', return_value=writer), \
         patch('output_files.os.replace'), \
         patch.object(annotation, 'load_video_timing', return_value=timing or VideoTiming(fps=20)), \
         patch.object(annotation, '_draw_live_indices', side_effect=record):
        annotation._annotate_video('input.avi', data, 'output.mp4',
                                   color_fn or annotation._annotation_color,
                                   lambda row: None, '_test', event_timeline=timeline, config=config)
    return images, counts, statuses
