"""Maze geometry expansion, elliptical filtering and scoring helpers."""
import unittest
import warnings

import numpy as np
import pandas as pd

import barnes_maze as bm
import dlc_processing as dp
import maze_geometry as mg
import maze_plane
import maze_registration_core as reg_core
from project_config import load_default_config, trial_end_frame, validate_maze_config
from tests.helpers import detections, geometry, interaction_table
from video_timing import VideoTiming


def _oblique_registration(
    *,
    num_holes: int = 8,
    image_size: tuple[int, int] = (800, 600),
    center_xy: tuple[float, float] = (400.0, 300.0),
    radius_px: float = 200.0,
    tilt_deg: float = 35.0,
) -> reg_core.MazeRegistrationResult:
    cfg = reg_core.MazeTemplateConfig(num_holes=num_holes, ring_radius=0.88, hole_radius=0.045)
    tilt = np.deg2rad(tilt_deg)
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]],
        dtype=np.float64,
    )
    depth = 3.5
    cam = np.array(
        [[radius_px * depth, 0.0, center_xy[0]], [0.0, radius_px * depth, center_xy[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    h_mat = cam @ np.column_stack((rx[:, 0], rx[:, 1], np.array([0.0, 0.0, depth])))
    h_mat /= h_mat[2, 2]
    return reg_core.build_registration_from_homography(
        h_mat, cfg, image=None, image_size=image_size,
    )


class GeometryTests(unittest.TestCase):
    def test_escape_matching_infers_ids_above_39_and_accepts_csv_labels(self):
        data = geometry([[0, 0, 0, 5, "0"], [0, 100, 0, 5, "49"], [0, 100, 0, 100, "main_maze"]])
        self.assertEqual(bm.match_escape_box_to_cluster(data, (100, 0)), 49)
        self.assertEqual(bm.match_escape_box_to_cluster(data, (100, 0), num_of_holes=50), 49)
        with self.assertRaises(ValueError):
            bm.match_escape_box_to_cluster(data, (100, 0), num_of_holes=6)

    def test_registration_to_dataframe_expands_elliptical_geometry_and_validates(self):
        reg = _oblique_registration(num_holes=12, image_size=(800, 600), tilt_deg=35.0)
        df = reg_core.registration_to_dataframe(
            reg, frame_count=5, expected_holes=12, expected_size=(800, 600),
        )
        self.assertEqual(len(df), 5 * 13)
        self.assertEqual(
            list(df.columns),
            [
                "Frame", "Center_X", "Center_Y", "Radius", "Cluster",
                "Ellipse_radius_1", "Ellipse_radius_2", "Ellipse_angle",
            ],
        )
        for frame_idx, group in df.groupby("Frame"):
            self.assertEqual(group["Cluster"].tolist(), list(range(12)) + ["main_maze"])
            outer = group[group["Cluster"] == "main_maze"].iloc[0]
            self.assertGreater(outer["Ellipse_radius_1"], outer["Ellipse_radius_2"])
            self.assertAlmostEqual(
                outer["Radius"], 0.5 * (outer["Ellipse_radius_1"] + outer["Ellipse_radius_2"]), places=6
            )
            holes = group[group["Cluster"] != "main_maze"]
            self.assertTrue((holes["Ellipse_radius_1"] > holes["Ellipse_radius_2"]).all())

        # Custom frame subset preserves frame labels
        sub = reg_core.registration_to_dataframe(reg, frames=[10, 20, 35])
        self.assertEqual(sorted(sub["Frame"].unique().tolist()), [10, 20, 35])
        self.assertEqual(len(sub), 3 * 13)

        # Mismatched hole count or video dimensions fail clearly
        with self.assertRaisesRegex(ValueError, "num_of_holes"):
            reg_core.registration_to_dataframe(reg, frame_count=2, expected_holes=20)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            reg_core.registration_to_dataframe(reg, frame_count=2, expected_size=(640, 480))

    def test_oblique_elliptical_maze_and_hole_geometry_in_dlc_and_interaction_scoring(self):
        # Oblique main_maze ellipse: semi-major=140 along x (angle=0), semi-minor=80 along y, mean Radius=110.
        # Point (525, 300) is 125 px along major axis (inside 140, outside circular 110).
        # Point (400, 395) is 95 px along minor axis (outside 80, inside circular 110).
        maze_df = pd.DataFrame([
            {
                "Frame": 0, "Center_X": 400.0, "Center_Y": 300.0, "Radius": 110.0, "Cluster": "main_maze",
                "Ellipse_radius_1": 140.0, "Ellipse_radius_2": 80.0, "Ellipse_angle": 0.0,
            },
            {
                "Frame": 1, "Center_X": 400.0, "Center_Y": 300.0, "Radius": 110.0, "Cluster": "main_maze",
                "Ellipse_radius_1": 140.0, "Ellipse_radius_2": 80.0, "Ellipse_angle": 0.0,
            },
        ])
        dlc = detections(
            {
                "major_pt": [[525.0, 300.0, 0.95], [525.0, 300.0, 0.95]],
                "minor_pt": [[400.0, 395.0, 0.95], [400.0, 395.0, 0.95]],
            },
            frames=[0, 1],
        )
        filtered = dp.filter_dlc_detections(
            dlc, maze_df, maze_buffer_zone=0.0,
            timing=VideoTiming(fps=30.0), anatomical_coherence_body_lengths=None,
        )
        self.assertTrue(np.isfinite(filtered.loc[0, "major_pt"]))
        self.assertTrue(np.isnan(filtered.loc[0, "minor_pt"]))

        # Elliptical hole boundary with hotspot_radius=1.0:
        # Hole at (500, 300) with semi-major=20 along x, semi-minor=10 along y (mean Radius=15).
        hole_maze = pd.DataFrame([
            {
                "Frame": f, "Center_X": 500.0, "Center_Y": 300.0, "Radius": 15.0, "Cluster": 0,
                "Ellipse_radius_1": 20.0, "Ellipse_radius_2": 10.0, "Ellipse_angle": 0.0,
            }
            for f in (0, 1)
        ])
        # Frame 0: mouse at (517, 300) facing hole -> 17 px along major axis (inside 20, outside circular 15)
        # Frame 1: mouse at (500, 313) facing hole -> 13 px along minor axis (outside 10, inside circular 15)
        centroids = pd.DataFrame({
            "Frame": [0, 1],
            "Anterior_X": [517.0, 500.0],
            "Anterior_Y": [300.0, 313.0],
            "Posterior_X": [530.0, 500.0],
            "Posterior_Y": [300.0, 330.0],
        })
        merged = bm.merge_and_calculate_distances(
            hole_maze, centroids, 0, 1, hotspot_radius=1.0, critical_angle=45.0,
            smoothing_window_seconds=0.0, fps=30.0,
        )
        merged = merged.sort_values("Frame").reset_index(drop=True)
        self.assertEqual(merged.loc[0, "Is_mouse_interacting"], 1)
        self.assertEqual(merged.loc[1, "Is_mouse_interacting"], 0)

        # Direct ellipse_contains helper check with rotated 90 deg ellipse
        ell_df = pd.DataFrame([
            {"Center_X": 0.0, "Center_Y": 0.0, "Ellipse_radius_1": 20.0, "Ellipse_radius_2": 10.0, "Ellipse_angle": 90.0}
        ] * 3)
        pts = np.array([[0.0, 15.0], [15.0, 0.0], [0.0, 25.0]], dtype=float)
        inside = mg.ellipse_contains(pts, ell_df)
        self.assertEqual(inside.tolist(), [True, False, False])

        # Proportional hotspot expansion on a 2:1 foreshortened rotated (30 deg) ellipse:
        # semi-major a=20, semi-minor b=10, hotspot_radius=10 -> a'=30, b'=15 (NOT isotropic b+10=20!).
        ang = np.deg2rad(30.0)
        u_maj = np.array([np.cos(ang), np.sin(ang)])
        u_min = np.array([-np.sin(ang), np.cos(ang)])
        prop_df = pd.DataFrame([
            {"Center_X": 100.0, "Center_Y": 200.0, "Ellipse_radius_1": 20.0, "Ellipse_radius_2": 10.0, "Ellipse_angle": 30.0}
        ] * 4)
        center = np.array([100.0, 200.0])
        prop_pts = np.vstack([
            center + 29.0 * u_maj,  # inside major (<= 30)
            center + 31.0 * u_maj,  # outside major (> 30)
            center + 14.0 * u_min,  # inside proportional minor (<= 15)
            center + 17.0 * u_min,  # outside proportional minor (> 15, though < isotropic 20)
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            prop_inside = mg.ellipse_contains(prop_pts, prop_df, proportional_padding=10.0)
        self.assertEqual(prop_inside.tolist(), [True, False, True, False])

        # Degenerate zero-radius ellipse must not emit divide-by-zero RuntimeWarning
        zero_df = pd.DataFrame([
            {"Center_X": 0.0, "Center_Y": 0.0, "Ellipse_radius_1": 0.0, "Ellipse_radius_2": 0.0, "Ellipse_angle": 0.0}
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.assertEqual(mg.ellipse_contains(np.array([[0.0, 0.0]]), zero_df, proportional_padding=5.0).tolist(), [False])

        # Oblique foreshortening (2:1 compression along y): scoring in the maze plane
        # recovers the true body angle and uses one hotspot distance in every direction.
        h_n2i = np.array([[100.0, 0.0, 300.0], [0.0, 50.0, 200.0], [0.0, 0.0, 1.0]], dtype=float)
        reg = reg_core.build_registration_from_homography(
            h_n2i, reg_core.MazeTemplateConfig(num_holes=8, ring_radius=0.8, hole_radius=0.05),
            image=None, image_size=(600, 400),
        )
        plane = maze_plane.maze_plane_from_registration(reg)
        radius = plane.radius_px  # sqrt(100 * 50)
        self.assertAlmostEqual(radius, np.sqrt(5000.0))
        template = maze_plane.plane_geometry_template(reg, plane)
        holes = template.loc[template.Cluster != "main_maze"]
        np.testing.assert_allclose(holes[["Ellipse_radius_1", "Ellipse_radius_2"]], 0.05 * radius)
        # A hole at the maze center, 20 x 10 px in the image (0.2 maze radii in the plane).
        oblique_maze = pd.DataFrame([
            {
                "Frame": f, "Center_X": 300.0, "Center_Y": 200.0, "Radius": 15.0, "Cluster": 0,
                "Ellipse_radius_1": 20.0, "Ellipse_radius_2": 10.0, "Ellipse_angle": 0.0,
            }
            for f in (0, 1)
        ])
        plane_maze = oblique_maze.assign(
            Radius=0.2 * radius, Ellipse_radius_1=0.2 * radius, Ellipse_radius_2=0.2 * radius,
        )
        # Frame 0: posterior (300, 210) -> plane offset (0, 0.2R); anterior (310, 205) -> (0.1R, 0.1R).
        # Plane: to_hole = (0, -0.2), body = (0.1, -0.1) -> true angle 45 deg.
        # Raw foreshortened pixels: to_hole = (0, -10), body = (10, -5) -> 63.43 deg.
        # Frame 1: anterior (300, 219) is 0.38R = 26.9 plane px from the hole center,
        # outside its 0.2R + 10 = 24.1 px hotspot.
        oblique_pose = pd.DataFrame({
            "Frame": [0, 1],
            "Anterior_X": [310.0, 300.0],
            "Anterior_Y": [205.0, 219.0],
            "Posterior_X": [300.0, 300.0],
            "Posterior_Y": [210.0, 225.0],
        })
        plane_pose = oblique_pose.copy()
        for prefix in ("Anterior", "Posterior"):
            columns = [prefix + "_X", prefix + "_Y"]
            plane_pose[columns] = plane.to_plane(oblique_pose[columns].to_numpy())
        raw_merged = bm.merge_and_calculate_distances(
            oblique_maze, oblique_pose, 0, 1, hotspot_radius=10.0, critical_angle=55.0,
            smoothing_window_seconds=0.0, fps=30.0,
        ).sort_values("Frame").reset_index(drop=True)
        rect_merged = bm.merge_and_calculate_distances(
            plane_maze, plane_pose, 0, 1, hotspot_radius=10.0, critical_angle=55.0,
            smoothing_window_seconds=0.0, fps=30.0,
        ).sort_values("Frame").reset_index(drop=True)
        self.assertGreater(raw_merged.loc[0, "Body_angle"], 60.0)
        self.assertEqual(raw_merged.loc[0, "Is_mouse_interacting"], 0)
        self.assertAlmostEqual(rect_merged.loc[0, "Body_angle"], 45.0, places=6)
        self.assertEqual(rect_merged.loc[0, "Is_mouse_interacting"], 1)
        self.assertAlmostEqual(rect_merged.loc[1, "Anterior_dist"], 0.38 * radius, places=6)
        self.assertEqual(rect_merged.loc[1, "Is_mouse_interacting"], 0)

    def test_empty_hole_data_and_no_escape_events(self):
        data = interaction_table([0] * 20)
        _, indices = bm.calculate_indices(data, 1, 0, 19, num_of_holes=2)
        self.assertTrue(np.isnan(indices["Time_to_find_escape_box"]))
        data.Cluster = "main_maze"
        result, indices = bm.calculate_indices(data, -1, 0, 19)
        self.assertEqual(indices["Reference_error"], 0)
        self.assertEqual(result.Searched.sum(), 0)

    def test_invalid_timing_and_maze_registration_config_fail_early(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    trial_end_frame(0, 10, 30, value)
                with self.assertRaises(ValueError):
                    trial_end_frame(0, 10, value, 180)

        # Default maze registration config validates cleanly (including min_goodness_of_fit=90.0)
        base_cfg = load_default_config()
        self.assertEqual(base_cfg["maze_registration"]["min_goodness_of_fit"], 90.0)
        validate_maze_config(base_cfg)

        for ok_gof in (0.0, 80.5, 95.0, 100.0, None):
            cfg_ok = load_default_config()
            cfg_ok["maze_registration"]["min_goodness_of_fit"] = ok_gof
            validate_maze_config(cfg_ok)

        bad_cases = [
            ("num_of_holes", 2.5),
            ("num_of_holes", 0),
        ]
        for key, bad_val in bad_cases:
            cfg = load_default_config()
            cfg[key] = bad_val
            with self.subTest(key=key, bad_val=bad_val), self.assertRaises(ValueError):
                validate_maze_config(cfg)

        bad_reg_cases = [
            ("ring_radius", 1.2),
            ("hole_radius", 0.0),
            ("sensitivity", -0.5),
            ("background_samples", 2),
            ("background_method", "mode"),
            ("background_method", 123),
            ("use_background", "yes"),
            ("numbering_direction", "diagonal"),
            ("optimize_template_radii", 1),
            ("estimate_ring_radius", "true"),
            ("refine_local", "no"),
            ("min_goodness_of_fit", -0.1),
            ("min_goodness_of_fit", 100.5),
            ("min_goodness_of_fit", float("nan")),
            ("min_goodness_of_fit", True),
            ("auto_fit_target", 101),
            ("auto_fit_target", True),
            ("hole_offset_tolerance", 0),
            ("hole_offset_tolerance", float("nan")),
            ("min_matching_holes_ratio", 60),
            ("min_matching_holes_ratio", -0.1),
        ]
        for key, bad_val in bad_reg_cases:
            cfg = load_default_config()
            cfg["maze_registration"][key] = bad_val
            with self.subTest(reg_key=key, bad_val=bad_val), self.assertRaises(ValueError):
                validate_maze_config(cfg)

    def test_config_validation_and_registration_engine_accept_the_same_template(self):
        # Values the old config check accepted but the engine rejected, and edge values.
        cases = [
            (40, 0.12, 0.045), (40, 0.995, 0.004), (40, 0.88, 0.35), (40, 0.95, 0.2),
            (3, 0.88, 0.045), (401, 0.88, 0.045),
            (4, 0.15, 0.005), (400, 0.99, 0.09), (40, 0.88, 0.30 - 0.1),
        ]
        for holes, ring, hole in cases:
            cfg = load_default_config()
            cfg["num_of_holes"] = holes
            cfg["maze_registration"].update(ring_radius=ring, hole_radius=hole)
            with self.subTest(holes=holes, ring=ring, hole=hole):
                try:
                    validate_maze_config(cfg)
                    config_ok = True
                except ValueError:
                    config_ok = False
                try:
                    reg_core.MazeTemplateConfig(num_holes=holes, ring_radius=ring, hole_radius=hole)
                    engine_ok = True
                except ValueError:
                    engine_ok = False
                self.assertEqual(config_ok, engine_ok)


class GeometryEdgeTests(unittest.TestCase):
    def test_empty_merge_and_undefined_orientation_are_safe_and_do_not_mutate_inputs(self):
        centroids = pd.DataFrame(columns=["Frame", "Anterior_X", "Anterior_Y", "Posterior_X", "Posterior_Y"])
        result = bm.merge_and_calculate_distances(geometry([]), centroids, 0, 1)
        self.assertTrue(result.empty)
        self.assertIn("Body_angle", result)
        data = pd.DataFrame([[0, 0.0, 0.0, 0.0, 0.0]], columns=centroids.columns)
        original = data.copy(deep=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = bm.merge_and_calculate_distances(geometry([[0, 0, 0, 1, 0]]), data, 0, 0)
        self.assertTrue(result.Body_angle.isna().all())
        self.assertEqual(result.Is_mouse_interacting.sum(), 0)
        pd.testing.assert_frame_equal(data, original)

    def test_interaction_smoothing_is_chronological_for_unsorted_inputs(self):
        centroids = pd.DataFrame({
            "Frame": [0, 1, 2],
            "Anterior_X": [0, 0, 10],
            "Anterior_Y": [100, 100, 0],
            "Posterior_X": [0, 0, 9],
            "Posterior_Y": [99, 99, 0],
        })
        rows = geometry([[i, 10, 0, 1, 0] for i in [2, 0, 1]])
        result = bm.merge_and_calculate_distances(rows, centroids, 0, 2, smoothing_window_seconds=0.2, fps=10)
        self.assertEqual(result.sort_values("Frame").Is_mouse_interacting.tolist(), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
