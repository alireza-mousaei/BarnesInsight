"""Tests for 300 DPI matplotlib maze-outline and gradient trajectory figures."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import unittest.mock

import matplotlib
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from PIL import Image

import maze_registration_core as core
import trajectory_plot
import workflow


def _synthetic_merged_and_maze(
    *,
    num_holes: int = 20,
    n_frames: int = 60,
    escape_hole: int = 4,
    with_nan_gap: bool = False,
) -> tuple[pd.DataFrame, core.MazeRegistrationResult]:
    cfg = core.MazeTemplateConfig(num_holes=num_holes, ring_radius=0.88, hole_radius=0.048)
    h = np.array([[200.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    res = core.MazeRegistrationResult(
        template=cfg,
        homography_norm_to_image=h,
        homography_image_to_norm=np.linalg.inv(h),
        image_size=(640, 480),
    )
    geom_df = core.registration_to_dataframe(res, frame_count=n_frames)
    t = np.linspace(0.0, 1.0, n_frames)
    px = 320.0 + 140.0 * t * np.cos(2.0 * np.pi * t)
    py = 240.0 + 140.0 * t * np.sin(2.0 * np.pi * t)
    if with_nan_gap:
        px[20:25] = np.nan
        py[20:25] = np.nan
    traj = pd.DataFrame({
        "Frame": np.arange(n_frames),
        "Anterior_X": px + 2.0,
        "Anterior_Y": py - 1.0,
        "Posterior_X": px - 2.0,
        "Posterior_Y": py + 1.0,
    })
    merged = geom_df.merge(traj, on="Frame", how="left")
    merged["Is_escape_box"] = (merged["Cluster"].astype(str) == str(escape_hole)).astype(int)
    return merged, res


class TrajectoryPlotTests(unittest.TestCase):
    def test_rectified_viridis_trajectory_and_300dpi_png_export(self) -> None:
        merged, res = _synthetic_merged_and_maze(num_holes=20, n_frames=50, escape_hole=4)
        fig = trajectory_plot.create_trajectory_figure(
            merged,
            maze_result=res,
            physical_maze_diameter=120.0,
            cmap="viridis",
            fps=25.0,
            show_hole_numbers=True,
            title="Test Trial",
        )
        ax = fig.axes[0]
        # 1 outer platform + 20 holes
        self.assertEqual(len(ax.patches), 21)
        # Continuous gradient trajectory LineCollection using viridis
        lcs = [c for c in ax.collections if isinstance(c, LineCollection)]
        self.assertEqual(len(lcs), 1)
        self.assertEqual(len(lcs[0].get_segments()), 49)
        self.assertEqual(lcs[0].get_cmap().name, "viridis")
        # Colorbar axis explicitly marks Start and End
        self.assertEqual(len(fig.axes), 2)
        cbar_labels = [lbl.get_text() for lbl in fig.axes[1].get_yticklabels()]
        self.assertTrue(cbar_labels[0].startswith("Start"))
        self.assertTrue(cbar_labels[-1].startswith("End"))
        # Legend specifies Start, End, and Escape hole
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        self.assertEqual(legend_texts, ["Start", "End", "Escape hole (4)"])

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "trial_trajectory.png"
            saved = trajectory_plot.save_trajectory_figure(
                merged,
                out_png,
                maze_result=res,
                physical_maze_diameter=120.0,
                dpi=300,
                fps=25.0,
            )
            self.assertEqual(saved, out_png)
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as im:
                self.assertEqual(im.format, "PNG")
                dpi_x, dpi_y = im.info.get("dpi", (0, 0))
                self.assertAlmostEqual(dpi_x, 300.0, delta=1.0)
                self.assertAlmostEqual(dpi_y, 300.0, delta=1.0)
                self.assertGreater(im.size[0], 1200)
                self.assertGreater(im.size[1], 1200)

    def test_camera_space_fallback_nan_gaps_and_custom_start_end_colors(self) -> None:
        merged, _ = _synthetic_merged_and_maze(num_holes=12, n_frames=40, escape_hole=2, with_nan_gap=True)
        fig = trajectory_plot.create_trajectory_figure(
            merged,
            maze_result=None,
            rectify=False,
            point="anterior",
            cmap="viridis",
            start_color="#FF0000",
            end_color="#00AAFF",
        )
        ax = fig.axes[0]
        self.assertEqual(len(ax.patches), 13)  # 1 outer ellipse + 12 hole ellipses
        lcs = [c for c in ax.collections if isinstance(c, LineCollection)]
        self.assertEqual(len(lcs), 1)
        # 40 frames with frames 20..24 NaN -> 19 segments (0..19) + 14 segments (25..39) = 33
        self.assertEqual(len(lcs[0].get_segments()), 33)
        legend_handles = ax.get_legend().legend_handles
        self.assertEqual(
            matplotlib.colors.to_hex(legend_handles[0].get_markerfacecolor()),
            "#ff0000",
        )
        self.assertEqual(
            matplotlib.colors.to_hex(legend_handles[1].get_markerfacecolor()),
            "#00aaff",
        )

    def test_workflow_generate_trajectory_plots_batch_and_resume(self) -> None:
        merged, res = _synthetic_merged_and_maze(num_holes=20, n_frames=30, escape_hole=3)
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            workflow.save_project_config(project, {"num_of_holes": 20, "physical_maze_diameter": 122.0})
            video = project / "trial1.mp4"
            video.write_bytes(b"")
            pd.DataFrame([dict(
                video=str(video),
                start_frame=0,
                end_frame=29,
                escape_box_coordinates="(0, 0)",
                dlc_file="",
            )]).to_csv(project / workflow.VIDEO_CONFIG_FILE, index=False)
            merged.to_csv(project / "trial1_merged.csv", index=False)
            core.save_registration_json(project / "trial1_maze.json", res, video_path=video)

            outputs = workflow.generate_trajectory_plots(project, dpi=300, on_existing="overwrite")
            self.assertEqual(outputs, [project / "trial1_trajectory.png"])
            self.assertTrue(outputs[0].is_file())
            with Image.open(outputs[0]) as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300.0, delta=1.0)

            # Skip leaves existing outputs untouched and returns empty list.
            self.assertEqual(workflow.generate_trajectory_plots(project, on_existing="skip"), [])
            # Resume keeps existing figure.
            mtime_before = outputs[0].stat().st_mtime_ns
            resumed = workflow.generate_trajectory_plots(project, on_existing="resume")
            self.assertEqual(resumed, [project / "trial1_trajectory.png"])
            self.assertEqual(outputs[0].stat().st_mtime_ns, mtime_before)


    @staticmethod
    def _timeline(n_frames: int) -> pd.DataFrame:
        """Reference errors at frames 0 and 10, a working error at 20, a repetitive one at 30."""
        frames = np.arange(n_frames)
        return pd.DataFrame({
            "Frame": frames,
            "Reference_error": 1 + (frames >= 10),
            "Working_error": (frames >= 20).astype(int),
            "Repetitive_error": (frames >= 30).astype(int),
        })

    def test_error_events_are_read_from_the_cumulative_timeline(self) -> None:
        events = trajectory_plot.error_events_from_timeline(self._timeline(40))
        self.assertEqual(
            events, [(0, "reference"), (10, "reference"), (20, "working"), (30, "repetitive")]
        )
        self.assertEqual(trajectory_plot.error_events_from_timeline(self._timeline(40).iloc[:0]), [])
        with self.assertRaisesRegex(ValueError, "Working_error"):
            trajectory_plot.error_events_from_timeline(pd.DataFrame({"Frame": [0]}))

    def test_errors_are_marked_on_the_path_with_their_own_symbols(self) -> None:
        merged, res = _synthetic_merged_and_maze(num_holes=20, n_frames=40, escape_hole=4)
        timeline = self._timeline(40)
        fig = trajectory_plot.create_trajectory_figure(merged, maze_result=res, event_timeline=timeline)
        ax = fig.axes[0]
        by_face = {
            matplotlib.colors.to_hex(c.get_facecolor()[0]): c
            for c in ax.collections
            if not isinstance(c, LineCollection) and len(c.get_facecolor())
        }
        plotted = {
            kind: len(by_face[style["face"].lower()].get_offsets())
            for kind, style in trajectory_plot.ERROR_MARKERS.items()
        }
        self.assertEqual(plotted, {"reference": 2, "working": 1, "repetitive": 1})
        # Each marker sits on the trajectory at the frame its visit began.
        rectified = trajectory_plot.create_trajectory_figure(
            merged, maze_result=res, event_timeline=timeline.iloc[:0]
        )
        path = np.concatenate([seg for seg in [
            c for c in rectified.axes[0].collections if isinstance(c, LineCollection)
        ][0].get_segments()])
        repetitive = by_face[trajectory_plot.ERROR_MARKERS["repetitive"]["face"].lower()].get_offsets()
        self.assertLess(np.min(np.linalg.norm(path - np.asarray(repetitive)[0], axis=1)), 1e-9)
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        self.assertEqual(legend_texts[3:], [
            "Reference error", "Working error", "Repetitive error",
        ])

        hidden = trajectory_plot.create_trajectory_figure(
            merged, maze_result=res, event_timeline=timeline, show_errors=False
        )
        self.assertEqual(
            [t.get_text() for t in hidden.axes[0].get_legend().get_texts()],
            ["Start", "End", "Escape hole (4)"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            timeline_csv = Path(tmp) / "trial_event_timeline.csv"
            timeline.to_csv(timeline_csv, index=False)
            out_png = trajectory_plot.save_trajectory_figure(
                merged, Path(tmp) / "trial.png", maze_result=res, event_timeline=timeline_csv, dpi=72,
            )
            self.assertTrue(out_png.is_file())

    def test_workflow_plots_use_the_saved_event_timeline(self) -> None:
        merged, res = _synthetic_merged_and_maze(num_holes=20, n_frames=40, escape_hole=3)
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            workflow.save_project_config(project, {"num_of_holes": 20})
            video = project / "trial1.mp4"
            video.write_bytes(b"")
            pd.DataFrame([dict(video=str(video), start_frame=0, end_frame=39,
                               escape_box_coordinates="(0, 0)", dlc_file="")]).to_csv(
                project / workflow.VIDEO_CONFIG_FILE, index=False)
            merged.to_csv(project / "trial1_merged.csv", index=False)
            core.save_registration_json(project / "trial1_maze.json", res, video_path=video)
            timeline_csv = project / "trial1_event_timeline.csv"
            self._timeline(40).to_csv(timeline_csv, index=False)

            calls = []
            original = trajectory_plot.save_trajectory_figure

            def record(*args, **kwargs):
                calls.append(kwargs.get("event_timeline"))
                return original(*args, **kwargs)

            with unittest.mock.patch.object(trajectory_plot, "save_trajectory_figure", side_effect=record):
                workflow.generate_trajectory_plots(project, dpi=72, on_existing="overwrite")
                workflow.generate_trajectory_plots(
                    project, dpi=72, on_existing="overwrite", show_errors=False
                )
            self.assertEqual(calls, [timeline_csv, None])


if __name__ == "__main__":
    unittest.main()
