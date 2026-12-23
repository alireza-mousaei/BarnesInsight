"""Maze-plane rectification used for scoring downstream of registration."""
import unittest

import numpy as np
import pandas as pd

import maze_plane
import maze_registration_core as reg_core


def _registration(h, num_holes=12, local=None, size=(1280, 720)):
    cfg = reg_core.MazeTemplateConfig(num_holes=num_holes, ring_radius=0.86, hole_radius=0.05)
    return reg_core.build_registration_from_homography(
        h, cfg, image=None, image_size=size, local_corrections=local or {},
    )


def _similarity(scale=300.0, angle_deg=17.0, center=(640.0, 360.0)):
    a = np.deg2rad(angle_deg)
    return np.array([
        [scale * np.cos(a), -scale * np.sin(a), center[0]],
        [scale * np.sin(a), scale * np.cos(a), center[1]],
        [0.0, 0.0, 1.0],
    ])


def _oblique():
    # Perspective tilt along y on top of a rotated similarity.
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0006, 1.0]]) @ _similarity()


class MazePlaneTests(unittest.TestCase):
    def test_overhead_similarity_gives_image_coordinates(self):
        plane = maze_plane.maze_plane_from_registration(_registration(_similarity()))
        np.testing.assert_allclose(plane.image_to_plane / plane.image_to_plane[2, 2], np.eye(3), atol=1e-9)
        self.assertAlmostEqual(plane.radius_px, 300.0)
        points = np.array([[640.0, 360.0], [100.0, 50.0], [900.0, 700.0]])
        np.testing.assert_allclose(plane.to_plane(points), points, atol=1e-7)

    def test_oblique_view_has_uniform_hole_spacing_and_circular_holes(self):
        reg = _registration(_oblique())
        plane = maze_plane.maze_plane_from_registration(reg)
        template = maze_plane.plane_geometry_template(reg, plane)
        holes = template.loc[template.Cluster != "main_maze"]
        centers = holes[["Center_X", "Center_Y"]].to_numpy(dtype=float)
        spacing = np.linalg.norm(centers - np.roll(centers, 1, axis=0), axis=1)
        self.assertLess(spacing.max() - spacing.min(), 1e-6)
        np.testing.assert_allclose(holes.Ellipse_radius_1, holes.Ellipse_radius_2)
        main = template.loc[template.Cluster == "main_maze"].iloc[0]
        np.testing.assert_allclose(np.linalg.norm(centers - main[["Center_X", "Center_Y"]].to_numpy(float), axis=1),
                                   0.86 * plane.radius_px)
        # The same holes are visibly unevenly spaced in the image.
        image = reg_core.registration_to_dataframe(reg, frames=[0])
        image_centers = image.loc[image.Cluster != "main_maze", ["Center_X", "Center_Y"]].to_numpy(dtype=float)
        image_spacing = np.linalg.norm(image_centers - np.roll(image_centers, 1, axis=0), axis=1)
        self.assertGreater(image_spacing.max() / image_spacing.min(), 1.3)

    def test_round_trip_and_horizon(self):
        plane = maze_plane.maze_plane_from_registration(_registration(_oblique()))
        points = np.array([[640.0, 360.0], [700.0, 500.0], [100.0, 100.0], [np.nan, 1.0]])
        back = plane.to_image(plane.to_plane(points))
        np.testing.assert_allclose(back[:3], points[:3], atol=1e-8)
        self.assertTrue(np.isnan(back[3]).all())
        # A point on the far side of the camera horizon (homogeneous w = -1) has no
        # maze-plane position.
        h = plane.image_to_plane
        on_far_side = -(h[2, 2] + 1.0) / (h[2, 0] ** 2 + h[2, 1] ** 2) * h[2, :2]
        self.assertTrue(np.isnan(plane.to_plane(on_far_side[None, :])).all())

    def test_locally_refined_hole_ellipse_maps_exactly(self):
        h = _oblique()
        cfg = reg_core.MazeTemplateConfig(num_holes=12, ring_radius=0.86, hole_radius=0.05)
        slot = reg_core.hole_id_to_slot(3, cfg)
        corr = reg_core.LocalHoleCorrection(
            slot_index=slot, dx=2.0, dy=-1.0, semi_major=19.0, semi_minor=12.0,
            major_axis_angle_deg=35.0, source="manual_local",
        )
        reg = _registration(h, local={slot: corr})
        plane = maze_plane.maze_plane_from_registration(reg)
        row = maze_plane.plane_geometry_template(reg, plane).set_index("Cluster").loc[3]
        image_hole = reg_core.compute_projected_geometry(cfg, h, {slot: corr})["holes"][3]
        mapped = plane.to_plane(np.asarray(image_hole["contour"], dtype=float))
        # Every mapped contour point lies on the fitted plane ellipse.
        angle = np.deg2rad(row.Ellipse_angle)
        delta = mapped - [row.Center_X, row.Center_Y]
        x = delta[:, 0] * np.cos(angle) + delta[:, 1] * np.sin(angle)
        y = -delta[:, 0] * np.sin(angle) + delta[:, 1] * np.cos(angle)
        np.testing.assert_allclose((x / row.Ellipse_radius_1) ** 2 + (y / row.Ellipse_radius_2) ** 2, 1.0, atol=1e-3)

    def test_scored_tables_map_back_to_image_positions(self):
        reg = _registration(_oblique())
        plane = maze_plane.maze_plane_from_registration(reg)
        image = reg_core.registration_to_dataframe(reg, frames=[0, 1])
        plane_table = maze_plane.plane_maze_dataframe(reg, plane, [0, 1])
        pose_image = np.array([[650.0, 380.0], [660.0, 395.0]])
        pose_plane = plane.to_plane(pose_image)
        scored = plane_table.assign(
            Anterior_X=pose_plane[0, 0], Anterior_Y=pose_plane[0, 1],
            Posterior_X=pose_plane[1, 0], Posterior_Y=pose_plane[1, 1], Body_angle=12.0,
        )
        back = maze_plane.table_to_image(scored, image.loc[image.Frame == 0], plane)
        pd.testing.assert_frame_equal(
            back[["Frame", "Center_X", "Center_Y", "Radius", "Ellipse_radius_1"]].reset_index(drop=True),
            image[["Frame", "Center_X", "Center_Y", "Radius", "Ellipse_radius_1"]].reset_index(drop=True),
        )
        np.testing.assert_allclose(back[["Anterior_X", "Anterior_Y"]].iloc[0], pose_image[0])
        self.assertTrue((back.Body_angle == 12.0).all())
        centroids = pd.DataFrame({"Frame": [0], "Anterior_X": [pose_plane[0, 0]], "Anterior_Y": [pose_plane[0, 1]],
                                  "Posterior_X": [pose_plane[1, 0]], "Posterior_Y": [pose_plane[1, 1]]})
        exported = maze_plane.centroids_for_export(centroids, plane)
        np.testing.assert_allclose(exported[["Posterior_X", "Posterior_Y"]].iloc[0], pose_image[1])
        np.testing.assert_allclose(exported[["Posterior_plane_X", "Posterior_plane_Y"]].iloc[0], pose_plane[1])

    def test_keypoints_are_rectified_and_likelihoods_kept(self):
        plane = maze_plane.maze_plane_from_registration(_registration(_oblique()))
        dlc = pd.DataFrame({"nose": [650.0], "nose.1": [380.0], "nose.2": [0.9]}, index=[4])
        rectified = maze_plane.rectify_keypoints(dlc, plane)
        np.testing.assert_allclose(rectified[["nose", "nose.1"]].iloc[0], plane.to_plane([[650.0, 380.0]])[0])
        self.assertEqual(rectified["nose.2"].iloc[0], 0.9)
        self.assertEqual(list(rectified.index), [4])


if __name__ == "__main__":
    unittest.main()
