"""Tests for geometric Barnes maze registration (headless core + PyQt6 GUI)."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt" and os.environ.get("QT_QPA_PLATFORM") == "offscreen":
    _win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if _win_fonts.is_dir():
        os.environ.setdefault("QT_QPA_FONTDIR", str(_win_fonts))

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

import maze_registration as gui
import maze_registration_core as core
from project_config import load_default_config
from tests.helpers import make_video, wait_for_gui


def press(box: QMessageBox, label: str) -> None:
    """Click a message box button by its text."""
    next(b for b in box.buttons() if b.text().replace("&", "") == label).click()


def asks_to_save_edits(box: QMessageBox) -> bool:
    """Whether *box* is the unsaved-edits prompt. Qt gives message boxes no title on macOS."""
    return box.text().startswith("Save your maze edits before ")


def mark_as_passing(win: gui.MazeRegistrationWindow, accepted: bool = True) -> None:
    """Make the active maze look scored, so tests of saving need no real maze in the video."""
    win.result.quality.accepted = accepted
    win.result.quality.notes = []


def _make_homography(
    img_size: tuple[int, int] = (720, 540),
    center_xy: tuple[float, float] = (360.0, 270.0),
    radius_px: float = 200.0,
    tilt_deg: float = 0.0,
    tilt_az_deg: float = 0.0,
    yaw_deg: float = 0.0,
    perspective_depth: float = 3.6,
) -> np.ndarray:
    """Construct a physically exact projective camera homography mapping unit disk -> image."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    yaw = np.deg2rad(yaw_deg)
    az = np.deg2rad(tilt_az_deg)
    tilt = np.deg2rad(tilt_deg)

    rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ra = np.array(
        [[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]],
        dtype=np.float64,
    )
    rot_3d = ra @ rx @ ra.T @ rz

    # Map local planar unit-disk points (X, Y, 0) via 3D pose with camera at distance perspective_depth
    r1 = rot_3d[:, 0]
    r2 = rot_3d[:, 1]
    t = np.array([0.0, 0.0, float(perspective_depth)], dtype=np.float64)
    cam_mat = np.array(
        [
            [radius_px * perspective_depth, 0.0, cx],
            [0.0, radius_px * perspective_depth, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h_mat = cam_mat @ np.column_stack((r1, r2, t))
    return h_mat / h_mat[2, 2]


def _render_synthetic_maze(
    img_size: tuple[int, int],
    h_mat: np.ndarray,
    cfg: core.MazeTemplateConfig,
    *,
    missing_slots: set[int] | None = None,
    distractors: list[tuple[float, float, float]] | None = None,
    occlude_rim_wedge_deg: tuple[float, float] | None = None,
    low_contrast: bool = False,
    gradient_strength: float = 0.0,
    hollow_rim_holes: bool = False,
    displace_slot: tuple[int, float, float] | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Render a realistic synthetic Barnes maze image from ground-truth homography."""
    w, h = img_size
    rng = np.random.default_rng(seed)

    # Render in clean high-res canonical top-down disk canvas then warp with perspective H
    can_size = 1000
    can_cx = 500.0
    can_r = 400.0
    t_can = np.array([[can_r, 0.0, can_cx], [0.0, can_r, can_cx], [0.0, 0.0, 1.0]], dtype=np.float64)

    bg_val = 48.0 if low_contrast else 34.0
    disk_val = 165.0 if low_contrast else 212.0
    hole_val = 96.0 if low_contrast else 28.0

    canvas = np.full((can_size, can_size), disk_val, dtype=np.uint8)
    mask_disk = np.zeros((can_size, can_size), dtype=np.uint8)
    cv2.circle(mask_disk, (int(can_cx), int(can_cx)), int(round(can_r)), 255, -1, cv2.LINE_AA)

    slots = core.slot_normalized_centers(cfg)
    missing = missing_slots or set()
    r_hole_can = cfg.hole_radius * can_r
    for idx, (nx, ny) in enumerate(slots):
        if idx in missing:
            continue
        hx = can_cx + nx * can_r
        hy = can_cx + ny * can_r
        if displace_slot is not None and displace_slot[0] == idx:
            hx += displace_slot[1] * r_hole_can
            hy += displace_slot[2] * r_hole_can
        if hollow_rim_holes:
            cv2.circle(canvas, (int(round(hx)), int(round(hy))), max(3, int(round(r_hole_can))), int(disk_val - 22), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(hx)), int(round(hy))), max(3, int(round(r_hole_can))), int(hole_val), 3, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (int(round(hx)), int(round(hy))), max(3, int(round(r_hole_can))), int(hole_val), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(hx)), int(round(hy))), max(3, int(round(r_hole_can))), int(max(10, hole_val - 12)), 2, cv2.LINE_AA)

    # Outer rim shading
    cv2.circle(canvas, (int(can_cx), int(can_cx)), int(round(can_r)), int(disk_val - 25), 3, cv2.LINE_AA)

    warp_m = h_mat @ np.linalg.inv(t_can)
    warped_disk = cv2.warpPerspective(canvas, warp_m, (w, h), flags=cv2.INTER_LINEAR, borderValue=int(bg_val))
    warped_mask = cv2.warpPerspective(mask_disk, warp_m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    floor = np.full((h, w), bg_val, dtype=np.float32)
    img = np.where(warped_mask > 127, warped_disk.astype(np.float32), floor)

    if occlude_rim_wedge_deg is not None:
        a0, a1 = np.deg2rad(occlude_rim_wedge_deg[0]), np.deg2rad(occlude_rim_wedge_deg[1])
        # Push slightly outside rim so rim and nearby edge are dark-occluded
        outer_pts = np.array([[1.12 * np.cos(a), 1.12 * np.sin(a)] for a in np.linspace(a1, a0, 24)])
        poly_norm = np.vstack([
            np.array([[0.74 * np.cos(a), 0.74 * np.sin(a)] for a in np.linspace(a0, a1, 24)]),
            outer_pts,
        ])
        poly_img = core.project_homography_points(poly_norm, h_mat)
        cv2.fillPoly(img, [np.round(poly_img).astype(np.int32)], float(bg_val))

    if distractors:
        for dx, dy, dr in distractors:
            cv2.circle(img, (int(round(dx)), int(round(dy))), int(round(dr)), float(hole_val), -1, cv2.LINE_AA)

    if gradient_strength > 0.0:
        gx = np.linspace(1.0 - 0.5 * gradient_strength, 1.0 + 0.5 * gradient_strength, w, dtype=np.float32)[None, :]
        gy = np.linspace(0.90, 1.12, h, dtype=np.float32)[:, None]
        img = img * (0.5 * (gx + gy))

    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    img += rng.normal(0.0, 2.2, size=img.shape).astype(np.float32)
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _unit_circle(count: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def _hole_error_metrics(
    result: core.MazeRegistrationResult,
    h_gt: np.ndarray,
    gt_cfg: core.MazeTemplateConfig,
) -> tuple[float, float, float, float]:
    """Compare fitted physical holes & boundary against GT (invariant to C_N symmetry)."""
    proj_fit = core.compute_projected_geometry(
        result.template, result.homography_norm_to_image, result.local_corrections
    )
    proj_gt = core.compute_projected_geometry(gt_cfg, h_gt, None)
    fit_pts = np.array([h["center"] for h in proj_fit["holes"]], dtype=np.float64)
    gt_pts = np.array([h["center"] for h in proj_gt["holes"]], dtype=np.float64)
    gt_r = np.maximum(2.0, np.array([h["mean_radius"] for h in proj_gt["holes"]], dtype=np.float64))

    cost = np.linalg.norm(fit_pts[:, None, :] - gt_pts[None, :, :], axis=2)
    r_ind, c_ind = linear_sum_assignment(cost)
    errs_px = cost[r_ind, c_ind]
    errs_r = errs_px / gt_r[c_ind]

    # Dense rim comparison: the 96-point display contour spaces its vertices
    # several pixels apart, which alone produced up to ~0.6 hole radii of error.
    fit_b = core.project_homography_points(_unit_circle(1024), result.homography_norm_to_image)
    gt_b = core.project_homography_points(_unit_circle(16384), h_gt)
    b_dists = cKDTree(gt_b).query(fit_b)[0]
    boundary_err_r = float(np.median(b_dists) / float(np.median(gt_r)))

    return float(np.median(errs_r)), float(np.max(errs_r)), float(np.median(errs_px)), boundary_err_r


class MazeRegistrationCoreTests(unittest.TestCase):
    """Tests for geometry, registration accuracy, background estimation, and serialization."""

    def test_core_has_no_pyqt_dependency(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "maze_registration_core.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        self.assertFalse(any(name.startswith("PyQt") or name == "barnes_perspective" for name in imported))

    def test_homography_bijection_and_horizon_validation(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045)
        h_gt = _make_homography(tilt_deg=44.0, tilt_az_deg=25.0, yaw_deg=17.0, center_xy=(350, 265), radius_px=195)
        pvec = core.homography_to_params(h_gt)
        h_round = core.params_to_homography(pvec)

        test_pts = core.normalized_hole_centers(cfg)
        p_orig = core.project_homography_points(test_pts, h_gt)
        p_round = core.project_homography_points(test_pts, h_round)
        np.testing.assert_allclose(p_round, p_orig, atol=1e-5)

        valid, err = core.validate_disk_homography(h_round)
        self.assertTrue(valid, err)

        # Horizon crossing disk must be rejected
        h_bad = np.array([[200.0, 0.0, 320.0], [0.0, 200.0, 240.0], [1.2, 0.0, 1.0]], dtype=np.float64)
        valid_bad, _ = core.validate_disk_homography(h_bad)
        self.assertFalse(valid_bad)

        # Cardinal handles round-trip cleanly
        handles = core.cardinal_handles_from_homography(h_round, cfg)
        h_from_handles = core.homography_from_cardinal_handles(handles, cfg)
        np.testing.assert_allclose(
            core.project_homography_points(test_pts, h_from_handles), p_orig, atol=1e-3,
        )

        # Rotate / scale / translate preserves validity
        h_mod = core.rotate_scale_homography(h_round, delta_angle_deg=9.0, scale_factor=1.05, translation_xy=(12.0, -7.0))
        valid_mod, _ = core.validate_disk_homography(h_mod)
        self.assertTrue(valid_mod)

    def test_synthetic_perspective_accuracy_matrix(self) -> None:
        cases = [
            (
                "overhead",
                (720, 540),
                core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045),
                _make_homography((720, 540), (360, 270), 210, tilt_deg=0.0, yaw_deg=11.0),
                {},
                core.RegistrationOptions(),
                0.05,
            ),
            (
                "moderate_30deg",
                (720, 540),
                core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045),
                _make_homography((720, 540), (345, 275), 200, tilt_deg=30.0, tilt_az_deg=20.0, yaw_deg=23.0),
                {},
                core.RegistrationOptions(),
                0.05,
            ),
            (
                "severe_52deg",
                (720, 540),
                core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045),
                _make_homography((720, 540), (360, 265), 205, tilt_deg=52.0, tilt_az_deg=-15.0, yaw_deg=8.0),
                {},
                core.RegistrationOptions(),
                0.06,
            ),
            (
                "holes_20_offcenter_small",
                (800, 600),
                core.MazeTemplateConfig(num_holes=20, ring_radius=0.84, hole_radius=0.055),
                _make_homography((800, 600), (455, 285), 165, tilt_deg=34.0, tilt_az_deg=38.0, yaw_deg=-14.0),
                {},
                core.RegistrationOptions(),
                0.05,
            ),
            (
                "holes_12_tilted",
                (720, 540),
                core.MazeTemplateConfig(num_holes=12, ring_radius=0.82, hole_radius=0.070),
                _make_homography((720, 540), (350, 275), 190, tilt_deg=26.0, tilt_az_deg=-30.0, yaw_deg=19.0),
                {},
                core.RegistrationOptions(),
                0.05,
            ),
            (
                "gradient_lowcontrast_rimmed",
                (720, 540),
                core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045),
                _make_homography((720, 540), (365, 265), 198, tilt_deg=22.0, tilt_az_deg=12.0, yaw_deg=-18.0),
                {"low_contrast": True, "gradient_strength": 0.90, "hollow_rim_holes": True},
                core.RegistrationOptions(sensitivity=1.35),
                0.07,
            ),
        ]

        for name, img_size, cfg, h_gt, render_kw, opts, max_med_r in cases:
            with self.subTest(case=name):
                img = _render_synthetic_maze(img_size, h_gt, cfg, **render_kw)
                res = core.auto_register_maze(img, cfg, opts)
                self.assertIsNotNone(res.quality)
                self.assertTrue(res.quality.accepted, f"{name} rejected: {res.quality.notes}")
                med_r, _max_r, _med_px, boundary_err_r = _hole_error_metrics(res, h_gt, cfg)
                self.assertLess(
                    med_r,
                    max_med_r,
                    f"{name}: median normalized hole error {med_r:.3f} >= {max_med_r:.3f}",
                )
                self.assertLess(
                    boundary_err_r,
                    0.12,
                    f"{name}: median boundary error {boundary_err_r:.3f} >= 0.12",
                )

    def test_missing_holes_spurious_distractors_and_rim_occlusion(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045)
        h_gt = _make_homography((720, 540), (360, 270), 205, tilt_deg=25.0, tilt_az_deg=10.0, yaw_deg=15.0)
        missing = {0, 1, 2, 3, 4, 15, 16, 17, 29, 30}
        distractors = [
            (95.0, 95.0, 9.0),
            (640.0, 90.0, 8.0),
            (110.0, 460.0, 10.0),
            (620.0, 455.0, 9.0),
            (475.0, 270.0, 9.0),  # inside annulus r ~ 0.56 R (spurious blob)
            (240.0, 295.0, 9.0),  # inside annulus r ~ 0.60 R (spurious blob)
            (360.0, 165.0, 8.0),  # inside annulus r ~ 0.52 R (spurious blob)
        ]
        img = _render_synthetic_maze(
            (720, 540),
            h_gt,
            cfg,
            missing_slots=missing,
            distractors=distractors,
            occlude_rim_wedge_deg=(190.0, 280.0),
        )
        # Under the default min_goodness_of_fit=90.0, 25% missing holes + 25% rim occlusion
        # still aligns accurately to ground truth while flagging below_threshold_needs_review.
        messages = []
        res = core.auto_register_maze(
            img, cfg, core.RegistrationOptions(sensitivity=1.1), progress=lambda _pct, text: messages.append(text),
        )
        # The search aims for 95 although a score of 90 is enough to be accepted.
        self.assertTrue(any("< 95.0;" in text for text in messages), messages)
        # A lower target ends the search as soon as it is met, but never below the threshold.
        for target, threshold, searches in ((50.0, 50.0, False), (50.0, 93.0, True)):
            texts = []
            core.auto_register_maze(
                img, cfg, core.RegistrationOptions(
                    sensitivity=1.1, auto_fit_target=target, min_goodness_of_fit=threshold),
                progress=lambda _pct, text: texts.append(text),
            )
            self.assertEqual(any(f"< {threshold};" in text for text in texts), searches, texts)
        self.assertEqual(res.options.min_goodness_of_fit, 90.0)
        self.assertIsNotNone(res.quality)
        self.assertFalse(res.quality.accepted)
        self.assertEqual(res.quality.status, "below_threshold_needs_review")
        med_r, _, _, _ = _hole_error_metrics(res, h_gt, cfg)
        # With a quarter of the rim and holes hidden the engine reaches about 0.13
        # hole radii (about 1 px), so this case is held to 0.18 rather than a fifth
        # of the old 0.45. Such fits are below threshold and go to human review.
        self.assertLess(med_r, 0.18)
        # Missing/occluded holes and external distractors should be flagged in quality metrics
        self.assertGreaterEqual(len(res.quality.weak_hole_ids), 6)
        self.assertGreaterEqual(res.quality.unmatched_candidate_count, 1)

        # Lowering the configurable threshold lets the score pass, but with fewer than
        # 60% of the template holes matching a detected hole the fit still needs review.
        rep_relaxed, _ = core.evaluate_registration_quality(
            img,
            res.template,
            res.homography_norm_to_image,
            candidates=res.candidates,
            sensitivity=1.1,
            min_goodness_of_fit=60.0,
        )
        self.assertGreaterEqual(rep_relaxed.heuristic_score, 60.0)
        self.assertLess(rep_relaxed.matched_candidate_count, core.DEFAULT_MIN_MATCHING_HOLES_RATIO * cfg.num_holes)
        self.assertFalse(rep_relaxed.accepted)
        self.assertEqual(rep_relaxed.status, "below_threshold_needs_review")
        self.assertTrue(any("match a detected hole" in note for note in rep_relaxed.notes), rep_relaxed.notes)
        # Unless the project accepts fewer matches.
        lenient = core.build_registration_from_homography(
            res.homography_norm_to_image, res.template, image=img, candidates=res.candidates,
            options=core.RegistrationOptions(sensitivity=1.1, min_goodness_of_fit=60.0, min_matching_holes_ratio=0.3),
        )
        self.assertTrue(lenient.quality.accepted, lenient.quality.notes)

    def test_adaptive_escalation_recovers_with_distracting_outer_rings_and_threshold_roundtrip(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045)
        h_gt = _make_homography((960, 720), (490, 365), 220, tilt_deg=32.0, tilt_az_deg=15.0, yaw_deg=10.0)
        img = _render_synthetic_maze((960, 720), h_gt, cfg)
        # Add multiple high-contrast concentric outer table/curtain rings that compete in Stage A
        t_ang = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
        for mult, col, thickness in ((1.14, (235, 235, 235), 6), (1.28, (25, 25, 25), 5), (1.36, (220, 220, 220), 6)):
            ring_pts = core.project_homography_points(
                mult * np.column_stack((np.cos(t_ang), np.sin(t_ang))), h_gt,
            )
            cv2.polylines(img, [np.round(ring_pts).astype(np.int32)], True, col, thickness, cv2.LINE_AA)

        opts = core.RegistrationOptions(min_goodness_of_fit=95.0)
        res = core.auto_register_maze(img, cfg, opts)
        self.assertIsNotNone(res.quality)
        self.assertTrue(res.quality.accepted, f"Distractor-ring maze rejected: {res.quality.notes}")
        self.assertGreaterEqual(res.quality.heuristic_score, 95.0)
        med_r, _, _, _ = _hole_error_metrics(res, h_gt, cfg)
        self.assertLess(med_r, 0.05)

        # Verify custom min_goodness_of_fit roundtrips through project config and JSON
        _tmpl, parsed_opts, _use_bg, _bg_n = core.registration_settings_from_project_config(
            {"num_of_holes": 40, "maze_registration": {"min_goodness_of_fit": 97.5}}
        )
        self.assertAlmostEqual(parsed_opts.min_goodness_of_fit, 97.5, places=6)
        self.assertTrue(parsed_opts.estimate_ring_radius)
        _tmpl, fixed_opts, _use_bg, _bg_n = core.registration_settings_from_project_config(
            {"num_of_holes": 40, "maze_registration": {"estimate_ring_radius": False}}
        )
        self.assertFalse(fixed_opts.estimate_ring_radius)

        with tempfile.TemporaryDirectory() as tmp:
            custom = core.build_registration_from_homography(
                res.homography_norm_to_image,
                res.template,
                image=img,
                candidates=res.candidates,
                options=core.RegistrationOptions(min_goodness_of_fit=96.5),
            )
            jpath = Path(tmp) / "custom_gof.json"
            core.save_registration_json(jpath, custom)
            loaded = core.load_registration_json(jpath)
            self.assertAlmostEqual(loaded.options.min_goodness_of_fit, 96.5, places=6)

    def test_rotational_symmetry_and_numbering_preserve_geometry(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((720, 540), (360, 270), 200, tilt_deg=20.0, yaw_deg=5.0)
        img = _render_synthetic_maze((720, 540), h_gt, cfg)
        res = core.auto_register_maze(img, cfg)

        shifted = core.update_result_numbering(
            res, reference_slot=5, numbering_direction="counterclockwise", image=img,
        )
        np.testing.assert_allclose(shifted.homography_norm_to_image, res.homography_norm_to_image, atol=1e-12)
        proj = core.compute_projected_geometry(shifted.template, shifted.homography_norm_to_image)
        self.assertEqual(proj["holes"][0]["slot_index"], 5)
        self.assertEqual(proj["holes"][1]["slot_index"], 4)

        cw = core.update_result_numbering(shifted, reference_slot=5, numbering_direction="clockwise", image=img)
        proj_cw = core.compute_projected_geometry(cw.template, cw.homography_norm_to_image)
        self.assertEqual(proj_cw["holes"][0]["slot_index"], 5)
        self.assertEqual(proj_cw["holes"][1]["slot_index"], 6)

    def test_stage_d_local_refinement_preserves_global_homography(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((720, 540), (360, 270), 205, tilt_deg=20.0, yaw_deg=0.0)
        target_slot = 7
        img = _render_synthetic_maze((720, 540), h_gt, cfg, displace_slot=(target_slot, 0.35, 0.25))

        res = core.auto_register_maze(img, cfg, core.RegistrationOptions(refine_local=False))
        target_hid = core.slot_to_hole_id(target_slot, res.template)

        proj_before = core.compute_projected_geometry(res.template, res.homography_norm_to_image, res.local_corrections)
        c_before = np.array(proj_before["holes"][target_hid]["center"])

        # True displaced center in normalized coords -> image coords
        norm_slots = core.slot_normalized_centers(res.template)
        true_disp_norm = norm_slots[target_slot] + np.array([0.35, 0.25]) * res.template.hole_radius
        c_true = core.project_homography_points(true_disp_norm[None, :], h_gt)[0]

        refined = core.refine_holes_locally(img, res, hole_ids=[target_hid], max_offset_ratio=0.75)
        np.testing.assert_allclose(refined.homography_norm_to_image, res.homography_norm_to_image, atol=1e-12)
        self.assertIn(target_slot, refined.local_corrections)
        self.assertEqual(refined.local_corrections[target_slot].source, "auto_local")

        proj_after = core.compute_projected_geometry(
            refined.template, refined.homography_norm_to_image, refined.local_corrections,
        )
        c_after = np.array(proj_after["holes"][target_hid]["center"])
        self.assertLess(np.linalg.norm(c_after - c_true), np.linalg.norm(c_before - c_true))

    def test_blank_image_is_rejected_by_quality_control(self) -> None:
        rng = np.random.default_rng(7)
        blank = np.clip(110 + rng.normal(0.0, 3.0, (480, 640)), 0, 255).astype(np.uint8)
        blank_bgr = cv2.cvtColor(blank, cv2.COLOR_GRAY2BGR)
        res = core.auto_register_maze(blank_bgr, core.MazeTemplateConfig(num_holes=40))
        self.assertIsNotNone(res.quality)
        self.assertFalse(res.quality.accepted)
        self.assertEqual(res.quality.status, "poor")
        self.assertLess(res.quality.supported_hole_fraction, 0.25)

    def test_background_estimation_fallback_and_cancel(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((640, 480), (320, 240), 180, tilt_deg=18.0, yaw_deg=12.0)
        clean_maze = _render_synthetic_maze((640, 480), h_gt, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "mouse_walk.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 15.0, (640, 480))
            try:
                for f_idx in range(30):
                    frame = clean_maze.copy()
                    # Moving dark mouse oval sweeping across perimeter
                    ang = 2.0 * np.pi * f_idx / 30.0
                    mx = int(round(320 + 135 * np.cos(ang)))
                    my = int(round(240 + 115 * np.sin(ang)))
                    cv2.circle(frame, (mx, my), 18, (12, 12, 12), -1)
                    writer.write(frame)
            finally:
                writer.release()

            bg, sampled = core.estimate_background_image(vid_path, num_samples=11)
            self.assertEqual(bg.shape, clean_maze.shape)
            self.assertEqual(len(sampled), 11)
            self.assertEqual(sampled[0], 0)
            self.assertEqual(sampled[-1], 29)
            diff_median = float(np.median(np.abs(bg.astype(np.int16) - clean_maze.astype(np.int16))))
            self.assertLess(diff_median, 3.0)

            # Force unreliable seeking fallback (cap.set returns False)
            orig_cap_cls = cv2.VideoCapture

            class UnseekableCap:
                def __init__(self, path: str) -> None:
                    self._inner = orig_cap_cls(path)

                def isOpened(self) -> bool:
                    return self._inner.isOpened()

                def get(self, prop: int) -> float:
                    return self._inner.get(prop)

                def set(self, prop: int, val: float) -> bool:
                    return False

                def read(self):
                    return self._inner.read()

                def grab(self) -> bool:
                    return self._inner.grab()

                def retrieve(self):
                    return self._inner.retrieve()

                def release(self) -> None:
                    self._inner.release()

            with mock.patch("maze_registration_core.cv2.VideoCapture", side_effect=UnseekableCap):
                bg_fb, sampled_fb = core.estimate_background_image(vid_path, num_samples=9)
            self.assertEqual(len(sampled_fb), 9)
            self.assertLess(
                float(np.median(np.abs(bg_fb.astype(np.int16) - clean_maze.astype(np.int16)))),
                3.5,
            )

            # Cancellation must abort cleanly with InterruptedError
            calls = 0

            def cancel_after_two() -> bool:
                nonlocal calls
                calls += 1
                return calls > 2

            with self.assertRaises(InterruptedError):
                core.estimate_background_image(vid_path, num_samples=15, cancelled=cancel_after_two)

            # Temporal mean background mode must also work cleanly and validate method names.
            bg_mean, sampled_mean = core.estimate_background_image(vid_path, num_samples=11, method="mean")
            self.assertEqual(bg_mean.shape, clean_maze.shape)
            self.assertEqual(len(sampled_mean), 11)
            self.assertLess(
                float(np.median(np.abs(bg_mean.astype(np.int16) - clean_maze.astype(np.int16)))),
                4.0,
            )
            with self.assertRaises(ValueError):
                core.estimate_background_image(vid_path, num_samples=11, method="invalid")

            # Headless detect_maze_for_video uses multi-frame background by default,
            # supports background_method="mean", and still uses background when frame_count==0.
            import workflow
            res_mean = workflow.detect_maze_for_video(
                vid_path,
                config={"num_of_holes": 20, "maze_registration": {"ring_radius": 0.87, "hole_radius": 0.048}},
                save=False,
                background_method="mean",
                background_samples=9,
            )
            self.assertEqual(res_mean.registration_source["source_mode"], "background")
            self.assertEqual(res_mean.registration_source["background_method"], "mean")
            self.assertEqual(len(res_mean.registration_source["sampled_frames"]), 9)

            with mock.patch("workflow._read_video_metadata", return_value=((640, 480), 30.0, 0)):
                res_unknown_fc = workflow.detect_maze_for_video(
                    vid_path,
                    config={"num_of_holes": 20, "maze_registration": {"ring_radius": 0.87, "hole_radius": 0.048}},
                    save=False,
                    background_method="mean",
                    background_samples=7,
                )
            self.assertEqual(res_unknown_fc.registration_source["source_mode"], "background")
            self.assertEqual(res_unknown_fc.registration_source["background_method"], "mean")
            self.assertGreaterEqual(len(res_unknown_fc.registration_source["sampled_frames"]), 3)

            with self.assertRaises(ValueError):
                workflow.detect_maze_for_video(vid_path, save=False, background_method="bogus")
            with self.assertRaises(ValueError):
                workflow.detect_maze_for_video(vid_path, save=False, background_samples=2)
            with self.assertRaises(ValueError):
                workflow.detect_maze_for_video(vid_path, save=False, use_background="yes")  # type: ignore[arg-type]

    def test_detect_hole_candidates_handles_hough_edge_rounding(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045)
        gray = np.full((480, 640), 200, dtype=np.uint8)
        ell = (320.0, 240.0, 180.0, 180.0, 0.0)
        # Edge-case Hough detections whose float coords are < 512 but round to 512.
        edge_hough = np.array([[[511.6, 256.0, 10.0], [256.0, 511.8, 10.0], [511.9, 511.9, 10.0]]], dtype=np.float32)
        with mock.patch("maze_registration_core.cv2.HoughCircles", return_value=edge_hough):
            cands = core.detect_hole_candidates(gray, ell, cfg)
        self.assertEqual(cands.ndim, 2)
        self.assertEqual(cands.shape[1], 4)

    def test_json_roundtrip_and_annotated_exports(self) -> None:
        cfg = core.MazeTemplateConfig(
            num_holes=20, ring_radius=0.86, hole_radius=0.05, reference_slot=3, numbering_direction="counterclockwise",
        )
        h_gt = _make_homography((640, 480), (320, 240), 175, tilt_deg=24.0, yaw_deg=15.0)
        img = _render_synthetic_maze((640, 480), h_gt, cfg)
        res = core.auto_register_maze(img, cfg)
        res = core.refine_holes_locally(img, res, hole_ids=[0, 2])

        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "maze_reg.json"
            core.save_registration_json(json_path, res, video_path=Path(tmp) / "trial.mp4", fps=30.0)
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema"], core.REGISTRATION_SCHEMA)
            self.assertIn("measured_metrics", raw["quality"])
            self.assertIn("heuristic_assessment", raw["quality"])

            loaded = core.load_registration_json(json_path)
            np.testing.assert_allclose(loaded.homography_norm_to_image, res.homography_norm_to_image, atol=1e-7)
            np.testing.assert_allclose(loaded.homography_image_to_norm, res.homography_image_to_norm, atol=1e-7)
            self.assertEqual(loaded.template.reference_slot, res.template.reference_slot)
            self.assertEqual(loaded.template.numbering_direction, res.template.numbering_direction)
            self.assertEqual(set(loaded.local_corrections.keys()), set(res.local_corrections.keys()))

            for mode in ("camera", "overhead", "diagnostic"):
                out_png = Path(tmp) / f"preview_{mode}.png"
                core.save_annotated_image(out_png, img, result=loaded, view_mode=mode)
                loaded_png = cv2.imread(str(out_png))
                self.assertIsNotNone(loaded_png)
                self.assertGreater(loaded_png.shape[0], 0)

    def test_nonzero_phase_radians_preserved_during_refinement(self) -> None:
        cfg = core.MazeTemplateConfig(
            num_holes=20, ring_radius=0.86, hole_radius=0.05, phase_radians=0.35,
        )
        h_gt = _make_homography((640, 480), (320, 240), 175, tilt_deg=22.0, yaw_deg=0.0)
        img = _render_synthetic_maze((640, 480), h_gt, cfg)
        h_pert = core.rotate_scale_homography(h_gt, delta_angle_deg=2.5, scale_factor=1.02, translation_xy=(4.0, -3.0))

        refined = core.auto_register_maze(img, cfg, initial_homography=h_pert)
        self.assertAlmostEqual(refined.template.phase_radians, 0.35, places=6)
        med_r, _, _, _ = _hole_error_metrics(refined, h_gt, cfg)
        self.assertLess(med_r, 0.05)

    def test_ring_start_fits_holes_when_rim_and_rotation_are_wrong(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((720, 540), (360, 270), 200, tilt_deg=38.0, tilt_az_deg=35.0, yaw_deg=12.0)
        slots = core.slot_normalized_centers(cfg)
        gt = core.project_homography_points(slots, h_gt)
        hole_px = float(np.median([h["mean_radius"] for h in core.compute_projected_geometry(cfg, h_gt)["holes"]]))
        gt_phi = float(core.homography_to_params(h_gt)[7])
        stray = gt[6] + 0.5 * (gt[7] - gt[6])
        cx, cy, a, b, ang = core._extract_outer_ellipse(h_gt)
        # A rim fitted to a lower, wider edge (like the bottom of the platform's side wall).
        wrong_rim = (cx, cy + 0.06 * b, 1.08 * a, 1.08 * b, ang)

        for missing, distractors in ((set(), None), ({2, 3, 11}, [(stray[0], stray[1], 9.0)])):
            with self.subTest(missing=sorted(missing), stray=distractors is not None):
                img = _render_synthetic_maze((720, 540), h_gt, cfg, missing_slots=missing, distractors=distractors)
                cands = core.detect_hole_candidates(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), wrong_rim, cfg)
                h_ring = core._ring_start_homography(wrong_rim, cands, cfg, reference_phi=gt_phi)
                self.assertIsNotNone(h_ring)
                err = np.linalg.norm(core.project_homography_points(slots, h_ring) - gt, axis=1) / hole_px
                # Same numbering as the truth, every hole within a tenth of its radius.
                self.assertLess(float(np.max(err)), 0.1)

        # The numbering follows reference_phi: one hole spacing later renumbers by one.
        img = _render_synthetic_maze((720, 540), h_gt, cfg)
        cands = core.detect_hole_candidates(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), wrong_rim, cfg)
        h_next = core._ring_start_homography(wrong_rim, cands, cfg, reference_phi=gt_phi + 2.0 * np.pi / 20)
        moved = np.linalg.norm(core.project_homography_points(slots, h_next) - np.roll(gt, -1, axis=0), axis=1)
        self.assertLess(float(np.max(moved)) / hole_px, 0.1)

        # Too few points near any ring give no start.
        self.assertIsNone(core._ring_start_homography(wrong_rim, cands[:4], cfg, reference_phi=0.0))

    def test_hole_ring_refit_reads_ring_radius_from_the_rim(self) -> None:
        drawn = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        configured = dataclasses.replace(drawn, ring_radius=0.88)
        h_gt = _make_homography((720, 540), (360, 270), 200, tilt_deg=30.0, tilt_az_deg=25.0, yaw_deg=8.0)
        img = _render_synthetic_maze((720, 540), h_gt, drawn)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gt_holes = core.project_homography_points(core.slot_normalized_centers(drawn), h_gt)
        gt_rim = core.project_homography_points(_unit_circle(720), h_gt)
        hole_px = float(np.median([h["mean_radius"] for h in core.compute_projected_geometry(drawn, h_gt)["holes"]]))
        cands = core.detect_hole_candidates(gray, core._extract_outer_ellipse(h_gt), configured)

        # Start from the rim fitted exactly with the configured ring: every hole is then
        # about 0.4 hole radii inside the drawn one.
        h_e, cfg_e = core._hole_ring_refit(gray, h_gt, configured, cands, estimate_ring=True)
        self.assertAlmostEqual(cfg_e.ring_radius, 0.86, delta=0.003)
        holes = core.project_homography_points(core.slot_normalized_centers(cfg_e), h_e)
        self.assertLess(float(np.max(np.linalg.norm(holes - gt_holes, axis=1))) / hole_px, 0.1)
        rim = core.project_homography_points(_unit_circle(720), h_e)
        self.assertLess(float(np.median(np.linalg.norm(rim - gt_rim, axis=1))), 0.5)

        # Without estimation the ring radius stays as configured and only the holes are refit.
        h_k, cfg_k = core._hole_ring_refit(gray, h_gt, configured, cands, estimate_ring=False)
        self.assertEqual(cfg_k.ring_radius, 0.88)
        holes_k = core.project_homography_points(core.slot_normalized_centers(cfg_k), h_k)
        self.assertLess(float(np.max(np.linalg.norm(holes_k - gt_holes, axis=1))) / hole_px, 0.1)

        # A rim hidden on most rays (floor colour painted over 300 degrees of it) keeps the
        # configured ring radius instead of reading one from too little rim.
        ang = np.deg2rad(np.linspace(0.0, 300.0, 120))
        band = np.vstack([np.column_stack((0.95 * np.cos(ang), 0.95 * np.sin(ang))),
                          np.column_stack((1.15 * np.cos(ang[::-1]), 1.15 * np.sin(ang[::-1])))])
        hidden = gray.copy()
        cv2.fillPoly(hidden, [np.round(core.project_homography_points(band, h_gt)).astype(np.int32)], 34)
        h_h, cfg_h = core._hole_ring_refit(hidden, h_gt, configured, cands, estimate_ring=True)
        self.assertEqual(cfg_h.ring_radius, 0.88)

        # Too few holes agreeing on one fit gives no refit.
        self.assertIsNone(core._hole_ring_refit(gray, h_gt, configured, cands[:8], estimate_ring=True))

    def test_auto_fit_reads_ring_radius_unless_disabled(self) -> None:
        drawn = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        configured = dataclasses.replace(drawn, ring_radius=0.88)
        h_gt = _make_homography((720, 540), (360, 270), 200, tilt_deg=28.0, tilt_az_deg=-40.0, yaw_deg=20.0)
        img = _render_synthetic_maze((720, 540), h_gt, drawn)

        res = core.auto_register_maze(img, configured)
        self.assertAlmostEqual(res.template.ring_radius, 0.86, delta=0.004)
        _med_r, max_r, _med_px, boundary_r = _hole_error_metrics(res, h_gt, drawn)
        self.assertLess(max_r, 0.12)
        self.assertLess(boundary_r, 0.05)
        self.assertTrue(res.quality.accepted)
        self.assertTrue(any("was read from this image; configured 0.880" in n for n in res.quality.notes))

        fixed = core.auto_register_maze(img, configured, core.RegistrationOptions(estimate_ring_radius=False))
        self.assertEqual(fixed.template.ring_radius, 0.88)
        self.assertFalse(any("was read from this image" in n for n in fixed.quality.notes))

        with tempfile.TemporaryDirectory() as tmp:
            for result in (res, fixed):
                path = Path(tmp) / "maze.json"
                core.save_registration_json(path, result)
                loaded = core.load_registration_json(path)
                self.assertEqual(loaded.options.estimate_ring_radius, result.options.estimate_ring_radius)
                self.assertAlmostEqual(loaded.template.ring_radius, result.template.ring_radius, places=9)

        with self.assertRaises(ValueError):
            core.RegistrationOptions(estimate_ring_radius="yes")

    def test_label_ring_by_order_counts_gaps(self) -> None:
        step = 2.0 * np.pi / 10
        # Holes 0-9 with 3 and 7 missing, a stray point beside hole 5, small angle noise.
        theta = np.array([0, 1, 2, 4, 5, 5.35, 6, 8, 9], dtype=float) * step + 0.05 * np.sin(np.arange(9))
        labels = core._label_ring_by_order(theta - np.pi, 10)
        self.assertEqual(list(labels), [0, 1, 2, 4, 5, 5, 6, 8, 9])
        self.assertIsNone(core._label_ring_by_order(np.linspace(0, 0.5, 8), 10))

    def test_hole_offset_above_limit_needs_review_even_with_passing_score(self) -> None:
        drawn = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((640, 480), (320, 240), 190, tilt_deg=15.0, yaw_deg=5.0)
        img = _render_synthetic_maze((640, 480), h_gt, drawn)
        cands = core.detect_hole_candidates(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), core._extract_outer_ellipse(h_gt), drawn
        )
        # The rim fits exactly and every hole is found, but the template's ring is
        # 0.3 hole radii inside the drawn one, so each fitted hole sits beside its hole.
        offset = dataclasses.replace(drawn, ring_radius=0.86 - 0.3 * 0.05)
        q, _ = core.evaluate_registration_quality(img, offset, h_gt, candidates=cands)
        self.assertGreaterEqual(q.heuristic_score, 95.0)
        self.assertGreater(q.hole_center_normalized_error, core.DEFAULT_HOLE_OFFSET_TOLERANCE)
        self.assertEqual(q.status, "below_threshold_needs_review")
        self.assertFalse(q.accepted)
        self.assertTrue(any("limit for automatic acceptance" in note for note in q.notes))

        near = dataclasses.replace(drawn, ring_radius=0.86 - 0.05 * 0.05)
        q_near, _ = core.evaluate_registration_quality(img, near, h_gt, candidates=cands)
        self.assertLessEqual(q_near.hole_center_normalized_error, core.DEFAULT_HOLE_OFFSET_TOLERANCE)
        self.assertEqual(q_near.status, "good")
        self.assertTrue(q_near.accepted)

    def test_review_settings_come_from_the_project_and_are_saved_with_the_fit(self) -> None:
        chosen = {"auto_fit_target": 97.0, "hole_offset_tolerance": 0.35, "min_matching_holes_ratio": 0.8}

        def values(options):
            return {name: getattr(options, name) for name in chosen}

        def options(settings):
            return core.registration_settings_from_project_config(
                {"num_of_holes": 20, "maze_registration": settings})[1]

        defaults = {"auto_fit_target": 95.0, "hole_offset_tolerance": 0.2, "min_matching_holes_ratio": 0.6}
        self.assertEqual({name: load_default_config()["maze_registration"][name] for name in chosen}, defaults)
        self.assertEqual(values(options({})), defaults)
        self.assertEqual(values(options(dict.fromkeys(chosen))), defaults)
        self.assertEqual(values(options(chosen)), chosen)

        # The holes sit 0.3 hole radii beside the detected ones.
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((720, 540), (360, 270), 200)
        img = _render_synthetic_maze((720, 540), h_gt, cfg)
        centers = core.project_homography_points(core.normalized_hole_centers(cfg), h_gt)
        cands = np.column_stack((centers + [3.0, 0.0], np.full(20, 10.0), np.ones(20)))
        fits = {tolerance: core.build_registration_from_homography(
            h_gt, cfg, image=img, candidates=cands,
            options=core.RegistrationOptions(min_goodness_of_fit=50, hole_offset_tolerance=tolerance),
        ) for tolerance in (0.2, 0.35)}
        self.assertAlmostEqual(fits[0.2].quality.hole_center_normalized_error, 0.3, delta=0.02)
        self.assertFalse(fits[0.2].quality.accepted)
        self.assertTrue(any("above the 0.2 limit" in note for note in fits[0.2].quality.notes))
        self.assertTrue(fits[0.35].quality.accepted, fits[0.35].quality.notes)
        # Renumbering keeps the fit's own limits.
        self.assertTrue(core.update_result_numbering(fits[0.35], reference_slot=3, image=img).quality.accepted)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit_maze.json"
            core.save_registration_json(path, core.build_registration_from_homography(
                h_gt, cfg, image_size=(720, 540), options=options(chosen)))
            self.assertEqual(values(core.load_registration_json(path).options), chosen)
            data = json.loads(path.read_text())
            for name in chosen:  # As saved before these settings existed.
                del data["algorithm_parameters"][name]
            path.write_text(json.dumps(data))
            self.assertEqual(values(core.load_registration_json(path).options), defaults)

    def test_fit_status_rules(self) -> None:
        base = dict(
            poor=False, heuristic_score=98.0, min_goodness_of_fit=95.0, hole_offset_norm=0.1, hole_offset_px=2.0,
            matched_count=40, num_holes=40, supported_fraction=1.0, boundary_coverage=0.9,
        )
        self.assertEqual(core._fit_status(**base), ("good", True, []))
        self.assertEqual(core._fit_status(**{**base, "poor": True})[:2], ("poor", False))
        status, accepted, notes = core._fit_status(**{**base, "heuristic_score": 90.0})
        self.assertEqual((status, accepted), ("below_threshold_needs_review", False))
        self.assertIn("below configured threshold", notes[0])
        status, accepted, notes = core._fit_status(**{**base, "hole_offset_norm": 0.3})
        self.assertEqual((status, accepted), ("below_threshold_needs_review", False))
        self.assertIn("limit for automatic acceptance", notes[0])

        # A 40-hole template on a 20-hole maze: every real hole matches, half the template doesn't.
        status, accepted, notes = core._fit_status(**{**base, "matched_count": 20})
        self.assertEqual((status, accepted), ("below_threshold_needs_review", False))
        self.assertIn("Only 20 of the 40 template holes match a detected hole", notes[0])
        self.assertIn("num_of_holes", notes[0])
        # Down to 60% matched is still accepted, and no detected holes skips the check.
        self.assertEqual(core._fit_status(**{**base, "matched_count": 24})[:2], ("good", True))
        self.assertEqual(core._fit_status(**{**base, "matched_count": 23})[:2], ("below_threshold_needs_review", False))
        self.assertEqual(core._fit_status(**{**base, "matched_count": None})[:2], ("good", True))
        self.assertEqual(
            core._fit_status(**{**base, "matched_count": 30, "supported_fraction": 0.6})[:2],
            ("acceptable_needs_review", True),
        )

    def test_evaluate_registration_quality_accepts_sensitivity_and_cached_fields(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((640, 480), (320, 240), 175, tilt_deg=20.0, yaw_deg=5.0)
        img = _render_synthetic_maze((640, 480), h_gt, cfg)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fields = core._build_registration_fields(gray, cfg, core.RegistrationOptions(sensitivity=1.2))
        q1, _ = core.evaluate_registration_quality(img, cfg, h_gt, sensitivity=1.2)
        q2, _ = core.evaluate_registration_quality(img, cfg, h_gt, fields=fields, sensitivity=1.2)
        self.assertTrue(q1.accepted)
        self.assertAlmostEqual(q1.heuristic_score, q2.heuristic_score, places=6)

    def test_stage_d_predicts_obscured_holes_across_the_numbering_seam(self) -> None:
        # Render oblique circles with barrel distortion. The global fit knows the
        # ring, but one homography cannot explain all the centres or rim shapes.
        cfg = core.MazeTemplateConfig(num_holes=24, ring_radius=0.84, hole_radius=0.052,
                                      reference_slot=5, numbering_direction="counterclockwise")
        size = (1200, 900)
        camera = _make_homography(size, (624, 463.5), 369, tilt_deg=38, yaw_deg=17)

        def distort(points):
            xy = core.project_homography_points(points, camera)
            delta = xy - [564, 432]
            return xy - 0.1 * delta * (delta ** 2).sum(axis=-1, keepdims=True) / 387 ** 2

        slots = core.slot_normalized_centers(cfg)
        centers = distort(slots)
        h, _ = cv2.findHomography(slots, centers)
        truth = distort(slots[:, None, :] + cfg.hole_radius * _unit_circle(128))
        img = np.full(size[::-1], 220, dtype=np.uint8)
        for i, contour in enumerate(truth):
            if i != 19:  # Entirely hidden
                cv2.fillConvexPoly(img, np.rint(256 * contour).astype(np.int32), 25, cv2.LINE_AA, shift=8)
        for i in (0, 7, 13):  # A dark foreground object covers part of the opening
            center = tuple(np.rint(centers[i] - [30, 4]).astype(int))
            cv2.ellipse(img, center, (35, 17), 12, 0, 360, 63, -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (5, 5), 0.8)
        # Include a candidate even under the obstruction. It must not turn
        # an inferred position into a measured one for the quality score.
        candidates = np.column_stack((centers, np.ones((cfg.num_holes, 2))))
        result = core.build_registration_from_homography(h, cfg, image_size=size, candidates=candidates)
        fit = core.refine_holes_locally(img, result)
        np.testing.assert_array_equal(fit.homography_norm_to_image, result.homography_norm_to_image)
        self.assertEqual(result.local_corrections, {})
        proj = core.compute_projected_geometry(cfg, h, fit.local_corrections)
        hidden = {0, 7, 13}
        # No fitted radius to reject at slot 19, so it keeps the global projection.
        self.assertNotIn(19, fit.local_corrections)
        inferred = {slot for slot, c in fit.local_corrections.items() if c.source == "inferred_local"}
        self.assertEqual(inferred, hidden)
        self.assertTrue(any("inferred" in note for note in fit.quality.notes))
        self.assertEqual(fit.quality.supported_hole_count, cfg.num_holes - len(hidden))
        self.assertEqual(fit.quality.matched_candidate_count, cfg.num_holes - len(hidden))
        for slot in hidden:
            hid = core.slot_to_hole_id(slot, cfg)
            self.assertIn(hid, fit.quality.weak_hole_ids)
            actual = proj["holes"][hid]
            # Compare to the original dense outline, independent of ellipse angle conventions.
            distances = cKDTree(truth[slot]).query(actual["contour"])[0]
            self.assertLess(np.median(distances), 1.3)
            err = np.linalg.norm(actual["center"] - centers[slot])
            self.assertLess(err, np.linalg.norm(proj["global_holes"][hid]["center"] - centers[slot]))

        with tempfile.TemporaryDirectory() as tmp:
            path = core.save_registration_json(Path(tmp) / "occluded.json", fit)
            fit = core.load_registration_json(path)
            self.assertEqual(fit.local_corrections[0].source, "inferred_local")
        renumbered = core.update_result_numbering(fit, reference_slot=0, numbering_direction="clockwise")
        self.assertEqual(set(renumbered.quality.weak_hole_ids), hidden)
        self.assertFalse(any(slot in hidden for slot, _ in renumbered.matched_hole_candidate_pairs))

    def test_stage_d_stretched_opening_next_to_a_hidden_hole(self) -> None:
        # A stationary animal extends the dark opening towards the next slot,
        # where there is no usable rim. The clear pair spans the numbering seam.
        cfg = core.MazeTemplateConfig(num_holes=40, ring_radius=0.88, hole_radius=0.045,
                                      reference_slot=7, numbering_direction="counterclockwise")
        size = (1100, 900)
        h = _make_homography(size, (550, 450), 410, tilt_deg=26, yaw_deg=10)
        result = core.build_registration_from_homography(h, cfg, image_size=size)
        img = np.full(size[::-1], 220, dtype=np.uint8)
        for slot, center in enumerate(core.slot_normalized_centers(cfg)):
            if slot == 1:
                continue
            axes = [0.72, 1.44] if slot == 0 else [0.84, 0.91]
            offset = [0, 0.42] if slot == 0 else [0.08, 0]
            ring = center + cfg.hole_radius * (offset + axes * _unit_circle(96))
            xy = core.project_homography_points(ring, h)
            cv2.fillConvexPoly(img, np.rint(256 * xy).astype(np.int32), 25, cv2.LINE_AA, shift=8)
        img = cv2.GaussianBlur(img, (5, 5), 0.8)

        hid = core.slot_to_hole_id(0, cfg)
        raw = core.refine_holes_locally(img, result, hole_ids=[hid]).local_corrections[0]
        self.assertEqual(raw.source, "auto_local")
        self.assertGreater(raw.semi_major / raw.semi_minor, 1.7)
        fit = core.refine_holes_locally(img, result)
        self.assertNotIn(1, fit.local_corrections)
        inferred = {i for i, c in fit.local_corrections.items() if c.source == "inferred_local"}
        self.assertEqual(inferred, {0})
        self.assertIn(hid, fit.quality.weak_hole_ids)
        self.assertTrue(any("outlier" in note for note in fit.quality.notes))
        holes = core.compute_projected_geometry(cfg, h, fit.local_corrections)["holes"]
        residuals = {hole["slot_index"]: core._hole_residual(hole, fit) for hole in holes}
        np.testing.assert_allclose(residuals[0], (residuals[38] + residuals[39]) / 2, atol=1e-4)
        np.testing.assert_allclose(residuals[0][:2], [0.08, 0], atol=0.03)

    def test_stage_d_keeps_independent_rim_choices_under_perspective(self) -> None:
        # Same physical hole size, but the stronger intensity step varies by slot.
        cfg = core.MazeTemplateConfig(num_holes=12, ring_radius=0.82, hole_radius=0.065)
        size = (1024, 800)
        h = _make_homography(size, (512, 400), 330, tilt_deg=32, yaw_deg=17)
        slots = core.slot_normalized_centers(cfg)
        result = core.build_registration_from_homography(h, cfg, image_size=size)
        img = np.full(size[::-1], 220, dtype=np.uint8)
        for i, center in enumerate(slots):
            for scale, shade in ((1.13, 70 if i % 3 == 0 else 175), (0.87, 25)):
                ring = center + scale * cfg.hole_radius * _unit_circle(96)
                xy = core.project_homography_points(ring, h)
                cv2.fillConvexPoly(img, np.rint(256 * xy).astype(np.int32), shade, cv2.LINE_AA, shift=8)
        img = cv2.GaussianBlur(img, (5, 5), 0.8)
        fit = core.refine_holes_locally(img, result)
        # Subset passes give the independent per-hole fits without the outlier check.
        independent = core.refine_holes_locally(img, result, hole_ids=range(6))
        independent = core.refine_holes_locally(img, independent, hole_ids=range(6, 12))
        self.assertEqual(fit.local_corrections, independent.local_corrections)
        self.assertEqual(len(fit.local_corrections), 12)
        scales = [c.radius_scale for c in fit.local_corrections.values()]
        self.assertLess(min(scales), 0.95)
        self.assertGreater(max(scales), 1.05)

    def test_stage_d_does_not_propagate_estimates_or_overwrite_manual_fits(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=16, ring_radius=0.84, hole_radius=0.055)
        size = (720, 540)
        h = _make_homography(size, (360, 270), 210, tilt_deg=15)
        gap = {14, 15, 0, 1}
        # A displaced centre by itself is not a radius outlier.
        img = _render_synthetic_maze(size, h, cfg, missing_slots=gap, displace_slot=(9, 0.52, 0.0))
        manual = core.LocalHoleCorrection(slot_index=5, dx=1, dy=-1, source="manual_local")
        old = core.LocalHoleCorrection(slot_index=0, dx=3, dy=-3, source="auto_local")
        result = core.build_registration_from_homography(
            h, cfg, image_size=size, local_corrections={5: manual, 0: old},
        )
        fit = core.refine_holes_locally(img, result)
        self.assertEqual(fit.local_corrections[5], manual)
        self.assertEqual(fit.local_corrections[9].source, "auto_local")
        self.assertGreater(abs(fit.local_corrections[9].dx), 3.0)
        self.assertTrue(gap.isdisjoint(fit.local_corrections))
        self.assertEqual(result.local_corrections[0], old)
        targeted = core.refine_holes_locally(img, fit, hole_ids=[2])
        for slot, corr in fit.local_corrections.items():
            if slot != 2:
                self.assertEqual(targeted.local_corrections[slot], corr)

        # Two visible flanking holes alone cannot establish a reliable consensus.
        sparse = _render_synthetic_maze(size, h, cfg, missing_slots=set(range(16)) - {1, 3, 4, 7, 9})
        sparse_fit = core.refine_holes_locally(sparse, fit)
        self.assertNotIn(2, sparse_fit.local_corrections)
        self.assertFalse(any(c.source == "inferred_local" for c in sparse_fit.local_corrections.values()))

    def test_radius_replacement_requires_two_agreeing_measured_neighbours(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=16, ring_radius=0.84, hole_radius=0.055)
        h = _make_homography(tilt_deg=28)
        result = core.build_registration_from_homography(h, cfg, image_size=(720, 540))
        holes = core.compute_projected_geometry(cfg, h)["global_holes"]
        measured = {
            i: core.LocalHoleCorrection(slot_index=i, radius_scale=0.92, source="auto_local")
            for i in range(cfg.num_holes)
        }
        measured[0] = dataclasses.replace(measured[0], radius_scale=1.36)
        for case in ("agree", "adjacent outlier", "missing", "disagree", "estimate", "manual"):
            with self.subTest(case=case):
                fits = measured.copy()
                if case == "missing":
                    fits.pop(15)
                elif case == "adjacent outlier":
                    fits[15] = dataclasses.replace(fits[15], radius_scale=0.52)
                elif case == "disagree":
                    fits[15] = dataclasses.replace(fits[15], radius_scale=1.12)
                elif case == "estimate":
                    fits[15] = dataclasses.replace(fits[15], source="inferred_local")
                elif case == "manual":
                    fits[0] = dataclasses.replace(fits[0], source="manual_local")
                original = fits.copy()
                core._replace_radius_outliers(result, holes, fits, max_ratio=0.65)
                if case == "agree":
                    self.assertEqual(fits[0].source, "inferred_local")
                    self.assertAlmostEqual(fits[0].radius_scale, 0.92, delta=0.002)
                else:
                    self.assertEqual(fits, original)

    def test_stretch_check_requires_two_consistent_direct_measurements(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=16, ring_radius=0.84, hole_radius=0.055)
        h = _make_homography()
        result = core.build_registration_from_homography(h, cfg, image_size=(720, 540))
        holes = core.compute_projected_geometry(cfg, h)["global_holes"]
        measured = {i: core.LocalHoleCorrection(slot_index=i, source="auto_local") for i in range(15)}
        # Neither radius alone differs by a factor of 1.5, but the aspect ratio
        # is almost twice the ring median. Slot 15 has no measurement.
        r = holes[0]["mean_radius"]
        measured[0] = dataclasses.replace(measured[0], semi_major=1.4 * r, semi_minor=0.75 * r,
                                          major_axis_angle_deg=25.0)
        for case in ("agree", "both sides", "missing", "disagree", "inferred", "manual", "round"):
            with self.subTest(case=case):
                fits = measured.copy()
                if case == "both sides":
                    fits[15] = core.LocalHoleCorrection(slot_index=15, source="auto_local")
                elif case == "missing":
                    fits.pop(2)
                elif case == "disagree":
                    fits[2] = dataclasses.replace(fits[2], radius_scale=1.2)
                elif case in ("inferred", "manual"):
                    fits[2] = dataclasses.replace(fits[2], source=case + "_local")
                elif case == "round":
                    fits[0] = dataclasses.replace(fits[0], semi_minor=1.4 * r)
                original = fits.copy()
                core._replace_radius_outliers(result, holes, fits, max_ratio=0.65)
                changed = {i for i in fits if fits[i] != original[i]}
                if case in ("agree", "both sides"):
                    self.assertEqual(changed, {0})
                    self.assertEqual(fits[0].source, "inferred_local")
                    self.assertAlmostEqual(fits[0].radius_scale, 1.0, delta=0.002)
                else:
                    self.assertEqual(fits, original)

    def test_stage_d_fits_local_ellipses_for_lens_distorted_holes_and_roundtrips_json(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=16, ring_radius=0.84, hole_radius=0.055)
        h_gt = _make_homography((720, 540), (360, 270), 210, tilt_deg=0.0, yaw_deg=0.0)
        # Render overhead circular maze, leaving slot 3 missing (to draw an elliptical lens-distorted hole)
        # and slot 10 missing (to verify occluded holes stay on the global model).
        img = _render_synthetic_maze((720, 540), h_gt, cfg, missing_slots={3, 10})
        slots = core.slot_normalized_centers(cfg)
        c3 = core.project_homography_points(slots[3:4], h_gt)[0]
        r_nom = 210.0 * cfg.hole_radius  # ~11.55 px
        # cv2.ellipse draws at integer centre and axes, so those are the truth.
        # Its filled shape covers pixel centres out to the axis length, which puts
        # the visible edge half a pixel further out.
        true_cx, true_cy = float(round(c3[0] + 2.5)), float(round(c3[1] - 1.5))
        drawn_a, drawn_b, true_ang = int(round(1.36 * r_nom)), int(round(0.76 * r_nom)), 35.0
        true_a, true_b = drawn_a + 0.5, drawn_b + 0.5
        cv2.ellipse(
            img,
            (int(true_cx), int(true_cy)),
            (drawn_a, drawn_b),
            true_ang,
            0.0,
            360.0,
            (28, 28, 28),
            -1,
            cv2.LINE_AA,
        )

        # Stage C global fit uses circular template (refine_local=False)
        res_global = core.auto_register_maze(img, cfg, core.RegistrationOptions(refine_local=False))
        self.assertTrue(res_global.quality is not None and res_global.quality.accepted)
        self.assertEqual(res_global.local_corrections, {})

        proj_g = core.compute_projected_geometry(res_global.template, res_global.homography_norm_to_image)
        hid3 = core.slot_to_hole_id(3, res_global.template)
        hid10 = core.slot_to_hole_id(10, res_global.template)
        h3_before = proj_g["holes"][hid3]
        # Before local ellipse refinement, the overhead global hole is nearly circular
        self.assertLess(h3_before["semi_major"] / h3_before["semi_minor"], 1.15)

        # Stage D local ellipse refinement recovers the elliptical shape of hole 3 while leaving occluded hole 10 untouched
        res_ell = core.refine_holes_locally(img, res_global)
        np.testing.assert_allclose(res_ell.homography_norm_to_image, res_global.homography_norm_to_image, atol=1e-12)
        self.assertIn(3, res_ell.local_corrections)
        self.assertNotIn(10, res_ell.local_corrections)

        corr3 = res_ell.local_corrections[3]
        self.assertIsNotNone(corr3.semi_major)
        self.assertIsNotNone(corr3.semi_minor)
        self.assertIsNotNone(corr3.major_axis_angle_deg)

        proj_e = core.compute_projected_geometry(
            res_ell.template, res_ell.homography_norm_to_image, res_ell.local_corrections,
        )
        h3_after = proj_e["holes"][hid3]
        self.assertAlmostEqual(h3_after["center"][0], true_cx, delta=0.4)
        self.assertAlmostEqual(h3_after["center"][1], true_cy, delta=0.4)
        self.assertAlmostEqual(h3_after["semi_major"], true_a, delta=0.44)
        self.assertAlmostEqual(h3_after["semi_minor"], true_b, delta=0.44)
        ang_diff = abs((h3_after["major_axis_angle_deg"] - true_ang + 90.0) % 180.0 - 90.0)
        self.assertLess(ang_diff, 2.4)

        # JSON roundtrip and registration_to_dataframe preserve exact locally fitted ellipse geometry
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "ell_local.json"
            core.save_registration_json(jpath, res_ell)
            reloaded = core.load_registration_json(jpath)
            self.assertAlmostEqual(reloaded.local_corrections[3].semi_major, corr3.semi_major, places=6)
            self.assertAlmostEqual(reloaded.local_corrections[3].semi_minor, corr3.semi_minor, places=6)
            self.assertAlmostEqual(
                reloaded.local_corrections[3].major_axis_angle_deg, corr3.major_axis_angle_deg, places=6
            )
            df = core.registration_to_dataframe(reloaded, frame_count=2)
            row3 = df[(df["Frame"] == 0) & (df["Cluster"] == hid3)].iloc[0]
            self.assertAlmostEqual(row3["Ellipse_radius_1"], h3_after["semi_major"], places=6)
            self.assertAlmostEqual(row3["Ellipse_radius_2"], h3_after["semi_minor"], places=6)
            self.assertAlmostEqual(row3["Ellipse_angle"], h3_after["major_axis_angle_deg"], places=6)
            # Occluded hole 10 stays equal to its global projection
            row10 = df[(df["Frame"] == 0) & (df["Cluster"] == hid10)].iloc[0]
            h10_glob = proj_g["holes"][hid10]
            self.assertAlmostEqual(row10["Center_X"], h10_glob["center"][0], places=6)

        # Overhead projected geometry must update locally refined holes (not stay circular)
        over_glob = core.compute_overhead_projected_geometry(res_global, output_size=(800, 800))
        over_ell = core.compute_overhead_projected_geometry(res_ell, output_size=(800, 800))
        o3_glob = over_glob["holes"][hid3]
        o3_ell = over_ell["holes"][hid3]
        self.assertGreater(
            np.linalg.norm(np.array(o3_ell["center"]) - np.array(o3_glob["center"])),
            2.0,
        )
        self.assertGreater(o3_ell["semi_major"] / o3_ell["semi_minor"], 1.35)
        self.assertEqual(o3_ell["local_offset"]["source"], "auto_local")

        # Click-hint single-hole refinement must snap a globally shifted edge hole onto the true rim
        h_sh = core.rotate_scale_homography(res_global.homography_norm_to_image, translation_xy=(-4.5, 0.0))
        res_sh = core.build_registration_from_homography(h_sh, res_global.template, image=img)
        res_hint = core.refine_holes_locally(
            img,
            res_sh,
            hole_ids=[hid3],
            target_hints={hid3: (float(true_cx), float(true_cy))},
        )
        self.assertIn(3, res_hint.local_corrections)
        self.assertEqual(res_hint.local_corrections[3].source, "manual_local")
        proj_hint = core.compute_projected_geometry(
            res_hint.template, res_hint.homography_norm_to_image, res_hint.local_corrections,
        )
        self.assertLess(
            np.linalg.norm(np.array(proj_hint["holes"][hid3]["center"]) - np.array([true_cx, true_cy])),
            0.5,
        )


class MazeRegistrationGuiTests(unittest.TestCase):
    """Headless PyQt6 workflow tests for MazeRegistrationWindow."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])
        if os.name == "nt" and cls._app.platformName() == "offscreen":
            from PyQt6.QtGui import QFont, QFontDatabase

            families = set(QFontDatabase.families())
            for family in ("Segoe UI", "Arial"):
                if family in families:
                    QFont.insertSubstitutions("Sans Serif", [family])
                    font = cls._app.font()
                    if font.family() == "Sans Serif":
                        font.setFamily(family)
                        cls._app.setFont(font)
                    break

    def setUp(self) -> None:
        # A real prompt would wait for a person. Tests that do not expect one
        # discard their edits on closing, and any other prompt fails them.
        unexpected = []

        def answer(box):
            if asks_to_save_edits(box):
                press(box, "Discard")
            else:
                unexpected.append(box.text())

        patcher = mock.patch.object(QMessageBox, "exec", new=answer)
        patcher.start()
        self.addCleanup(lambda: self.assertEqual(unexpected, []))
        self.addCleanup(patcher.stop)

    def test_empty_startup_hides_handles(self) -> None:
        win = gui.MazeRegistrationWindow()
        try:
            self.assertIsNone(win.result)
            self.assertIs(win.focusWidget(), win.btn_open)
            self.assertTrue(all(not h.isVisible() for h in win.camera_view.handles))
            self.assertTrue(all(not h.isVisible() for h in win.overhead_view.handles))
            self.assertFalse(win.camera_view.move_handle.isVisible())
            self.assertFalse(win.overhead_view.move_handle.isVisible())
        finally:
            win.close()

    def test_startup_fits_both_views_and_preserves_manual_zoom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "startup.avi"
            make_video(video, frames=2)
            win = gui.MazeRegistrationWindow(video_paths=[video])
            try:
                win.show()
                win.resize(1800, 1000)  # The launchers resize after show().
                QApplication.processEvents()
                views = (win.camera_view, win.overhead_view)
                for view in views:
                    width, height = view.canvas_size
                    viewport = view.viewport()
                    full_scale = min(viewport.width() / width, viewport.height() / height)
                    scale = view.transform().m11()
                    self.assertGreater(scale, 0.75 * full_scale)
                    self.assertLessEqual(scale, full_scale)
                    view.scale(1.5, 1.5)

                zooms = [view.transform().m11() for view in views]
                win.step_frame(1)
                win.hide()
                win.show()
                QApplication.processEvents()
                self.assertEqual([view.transform().m11() for view in views], zooms)
            finally:
                win.close()

    def test_sidebar_has_no_scrollbars_at_default_window_size(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((640, 480), (320, 240), 175, tilt_deg=20.0, yaw_deg=5.0)
        clean_maze = _render_synthetic_maze((640, 480), h_gt, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "layout_check.avi"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 480))
            try:
                writer.write(clean_maze)
            finally:
                writer.release()

            win = gui.MazeRegistrationWindow(video_path=vid_path)
            try:
                win.show()
                QApplication.processEvents()
                self.assertFalse(win.sidebar_scroll.horizontalScrollBar().isVisible())
                self.assertFalse(win.sidebar_scroll.verticalScrollBar().isVisible())

                # Populate QC summary with full multi-line diagnostics HTML and verify still no scrollbars
                win.result = core.build_registration_from_homography(
                    h_gt, cfg, image=clean_maze, image_size=(640, 480),
                )
                win._update_quality_panel()
                QApplication.processEvents()
                self.assertFalse(win.sidebar_scroll.horizontalScrollBar().isVisible())
                self.assertFalse(win.sidebar_scroll.verticalScrollBar().isVisible())
            finally:
                win.close()

    def test_expanded_sidebar_fits_after_batch_startup_and_resize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            videos = [Path(tmp) / name for name in ("first.avi", "second.avi")]
            for video in videos:
                make_video(video, frames=2)
            win = gui.MazeRegistrationWindow(video_paths=videos)
            try:
                win.show()
                QApplication.processEvents()
                self.assertIs(win.focusWidget(), win.btn_auto_fit)
                self.assertFalse(win.video_number.hasSelectedText())

                # Exercise a long session label and the widest optional controls.
                win.lbl_batch_total.setText("of 1867")
                win.btn_toggle_exports.click()
                win.btn_toggle_advanced.click()
                sidebar = win.sidebar_scroll
                for width, height in ((1467, 900), (1024, 720), (1920, 1080)):
                    with self.subTest(width=width):
                        win.resize(width, height)
                        QApplication.processEvents()
                        self.assertLessEqual(win.width(), width)
                        self.assertLess(win.btn_help.geometry().right(), win.width())
                        # A hidden scrollbar can still have unreachable content.
                        self.assertEqual(sidebar.horizontalScrollBar().maximum(), 0)
                        self.assertLessEqual(sidebar.widget().width(), sidebar.viewport().width())
                self.assertGreater(win.btn_pick_local_hole.mapTo(sidebar.widget(), QPointF()).x(),
                                   win.btn_save_overhead_png.mapTo(sidebar.widget(), QPointF()).x())
            finally:
                win.close()

    def test_batch_navigation_auto_loads_preserves_edits_and_saves_to_detections(self) -> None:
        import workflow

        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h1 = _make_homography((640, 480), (320, 240), 175, tilt_deg=20.0, yaw_deg=5.0)
        h2 = _make_homography((640, 480), (310, 245), 170, tilt_deg=28.0, yaw_deg=-10.0)
        img1 = _render_synthetic_maze((640, 480), h1, cfg)
        img2 = _render_synthetic_maze((640, 480), h2, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            v1 = project / "trial_a.avi"
            v2 = project / "trial_b.avi"
            for vp, frame in ((v1, img1), (v2, img2)):
                writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 480))
                try:
                    for _ in range(3):
                        writer.write(frame)
                finally:
                    writer.release()
            workflow.save_project_config(
                project,
                {"num_of_holes": 20, "maze_registration": {"ring_radius": 0.86, "hole_radius": 0.05}},
            )

            win = gui.MazeRegistrationWindow(project_path=project)
            try:
                self.assertEqual(len(win.video_batch), 2)
                self.assertEqual((win.video_number.text(), win.lbl_batch_total.text()), ("1", "of 2"))
                self.assertFalse(win.btn_prev_video.isEnabled())
                self.assertTrue(win.btn_next_video.isEnabled())
                self.assertEqual(win.lbl_detection_state.text(), "Unfitted")
                self.assertEqual(win.spin_num_holes.value(), 20)

                # Fit first video and save to detections
                win.run_auto_fit(show_progress=False)
                wait_for_gui(lambda: win._active_worker is None and win.auto_result is not None, timeout_ms=15000)
                self.assertEqual(win.lbl_detection_state.text(), "Unsaved")

                saved_p = win.save_to_detections()
                self.assertEqual(saved_p, core.maze_json_path(v1))
                self.assertTrue(saved_p.is_file())
                self.assertEqual(win.lbl_detection_state.text(), "Saved")
                self.assertIn(str(saved_p.resolve()), win.saved_detection_paths)
                # Each save in a project also updates the fit's QC image.
                self.assertTrue((project / "run_reports" / "maze_qc" / "trial_a_maze_qc.png").is_file())

                # Step to video 2, make an unsaved manual adjustment
                self.assertTrue(win.next_video())
                self.assertEqual((win.video_number.text(), win.lbl_batch_total.text()), ("2", "of 2"))
                self.assertTrue(win.btn_prev_video.isEnabled())
                self.assertFalse(win.btn_next_video.isEnabled())
                self.assertEqual(win.lbl_detection_state.text(), "Unfitted")

                win.adjust_geometry(delta_angle_deg=6.0)
                v2_modified_h = win.result.homography_norm_to_image.copy()
                self.assertEqual(win.lbl_detection_state.text(), "Unsaved")

                # Navigate back to video 1 and return to video 2 -> edits persist in memory
                self.assertTrue(win.prev_video())
                self.assertEqual((win.video_number.text(), win.lbl_batch_total.text()), ("1", "of 2"))
                self.assertEqual(win.lbl_detection_state.text(), "Saved")

                self.assertTrue(win.next_video())
                self.assertEqual((win.video_number.text(), win.lbl_batch_total.text()), ("2", "of 2"))
                self.assertEqual(win.lbl_detection_state.text(), "Unsaved")
                np.testing.assert_allclose(win.result.homography_norm_to_image, v2_modified_h, atol=1e-9)
            finally:
                win.close()

            # Reopening the batch auto-loads trial_a_maze.json as Saved
            win2 = gui.MazeRegistrationWindow(video_paths=[v1, v2])
            try:
                self.assertEqual((win2.video_number.text(), win2.lbl_batch_total.text()), ("1", "of 2"))
                self.assertEqual(win2.lbl_detection_state.text(), "Saved")
                self.assertNotEqual(win2.result.registration_source.get("method"), "unfitted_template")
                self.assertTrue(win2.next_video())
                self.assertEqual(win2.lbl_detection_state.text(), "Unfitted")
            finally:
                win2.close()

    def test_save_button_keeps_review_responsive_and_new_edits_unsaved(self) -> None:
        import workflow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            videos = [root / name for name in ("first.avi", "next.avi")]
            for path in videos:
                make_video(path, frames=3)
            win = gui.MazeRegistrationWindow(video_paths=videos, project_path=root)
            started, release = threading.Event(), threading.Event()
            write = core.save_registration_json
            threads = []

            def slow_write(*args, **kwargs):
                threads.append(threading.get_ident())
                started.set()
                if not release.wait(5):
                    raise RuntimeError("The GUI did not return from the save click")
                return write(*args, **kwargs)

            def qc(project, video, result, *, image):
                threads.append(threading.get_ident())
                return workflow.maze_qc_image_path(project, video)

            try:
                win._mark_dirty()
                mark_as_passing(win)
                original = win.result.homography_norm_to_image.copy()
                with mock.patch.object(core, "save_registration_json", side_effect=slow_write), \
                     mock.patch.object(workflow, "save_maze_qc", side_effect=qc), \
                     mock.patch.object(QMessageBox, "warning") as warning:
                    win.btn_save_detections.click()
                    wait_for_gui(started.is_set)
                    self.assertFalse(win.btn_save_detections.isEnabled())
                    self.assertFalse(win.btn_save_all_detections.isEnabled())
                    self.assertFalse(win.close())
                    win.adjust_geometry(translation_xy=(3, 0))
                    changed = win.result.homography_norm_to_image.copy()
                    self.assertTrue(win.next_video())
                    release.set()
                    wait_for_gui(lambda: win._save_worker is None)
                    warning.assert_not_called()
                self.assertEqual(len(threads), 2)
                self.assertNotIn(threading.get_ident(), threads)
                self.assertEqual(win.video_path, videos[1])
                self.assertEqual(win.lbl_detection_state.text(), "Unfitted")
                self.assertFalse(core.maze_json_path(videos[1]).exists())
                saved = core.load_registration_json(core.maze_json_path(videos[0]))
                np.testing.assert_allclose(saved.homography_norm_to_image, original)
                self.assertTrue(core.is_user_approved(saved))
                self.assertTrue(win.prev_video())
                self.assertEqual(win.lbl_detection_state.text(), "Unsaved")
                self.assertFalse(core.is_user_approved(win.result))
                np.testing.assert_allclose(win.result.homography_norm_to_image, changed)
            finally:
                release.set()
                wait_for_gui(lambda: win._save_worker is None)
                win.close()

    def test_save_all_writes_only_unsaved_session_entries_and_their_own_qc(self) -> None:
        import workflow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            project = root / "project"
            project.mkdir()
            videos = [root / f"trial_{i}.avi" for i in range(5)]
            for i, path in enumerate(videos):
                make_video(path, frames=i + 2)
            win = gui.MazeRegistrationWindow(video_paths=videos, project_path=project)
            try:
                self.assertFalse(win.btn_save_all_detections.isEnabled())
                win._mark_dirty()
                mark_as_passing(win)
                win.go_to_video(1)
                mark_as_passing(win)
                existing = win.save_to_detections()
                before = existing.read_bytes()
                win.go_to_video(2)  # visited but unfitted
                win.go_to_video(3)  # video 4 remains unvisited
                win.adjust_geometry(translation_xy=(2, 1))
                win._flush_pending_quality()
                mark_as_passing(win)
                win.step_frame(1)
                active = win.result
                self.assertEqual(win.lbl_session_saves.text(), "2 unsaved")
                with mock.patch.object(workflow, "save_maze_qc", wraps=workflow.save_maze_qc) as qc:
                    win.btn_save_all_detections.click()
                    wait_for_gui(lambda: win._save_worker is None)
                self.assertEqual([call.args[1] for call in qc.call_args_list], [videos[0], videos[3]])
                self.assertEqual(win.batch_index, 3)
                self.assertIs(win.result, active)
                self.assertEqual(win.current_frame_index, 1)
                self.assertEqual(win.lbl_detection_state.text(), "Saved")
                self.assertFalse(win.btn_save_all_detections.isEnabled())
                self.assertEqual(existing.read_bytes(), before)
                self.assertEqual(len(win.saved_detection_paths), 3)
                for i, video in enumerate(videos):
                    dest = workflow.project_maze_json(project, video, adopt=False)
                    self.assertFalse(core.maze_json_path(video).exists())
                    if i in (2, 4):
                        self.assertFalse(dest.exists())
                        continue
                    data = json.loads(dest.read_text())["video"]
                    self.assertEqual(data["path"], str(video))
                    self.assertEqual(data["frame_count_reported"], i + 2)
                    self.assertTrue(workflow.maze_qc_image_path(project, video).is_file())
                win.go_to_video(0)
                self.assertEqual(win.lbl_detection_state.text(), "Saved")
            finally:
                wait_for_gui(lambda: win._save_worker is None)
                win.close()

    def test_save_all_keeps_skips_and_failures_dirty_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            videos = [root / f"trial_{i}.avi" for i in range(4)]
            for video in videos:
                make_video(video, frames=2)
            win = gui.MazeRegistrationWindow(video_paths=videos)
            write = core.save_registration_json

            def fail_one(path, *args, **kwargs):
                if path == core.maze_json_path(videos[1]):
                    raise OSError("disk full")
                return write(path, *args, **kwargs)

            try:
                for i in range(4):
                    win.go_to_video(i)
                    win._mark_dirty()
                    mark_as_passing(win, i in (1, 3))
                decisions = iter(["Cancel", "Save Without Approval"])
                prompts = []

                def decide(box):
                    prompts.append(box.informativeText())
                    label = next(decisions)
                    next(b for b in box.buttons() if b.text().replace("&", "") == label).click()

                with mock.patch.object(QMessageBox, "exec", new=decide), \
                     mock.patch.object(QMessageBox, "warning") as warning, \
                     mock.patch.object(core, "save_registration_json", side_effect=fail_one):
                    win.save_all_detections()
                    wait_for_gui(lambda: win._save_worker is None)
                self.assertEqual(prompts, [str(videos[0]), str(videos[2])])
                self.assertIn("disk full", warning.call_args.args[-1])
                for i in (0, 1):
                    self.assertFalse(core.maze_json_path(videos[i]).exists())
                    self.assertTrue(win._batch_states[i]["dirty"])
                    self.assertFalse(core.is_user_approved(win._batch_states[i]["result"]))
                self.assertEqual(win.lbl_session_saves.text(), "2 unsaved")
                self.assertTrue(win.btn_save_all_detections.isEnabled())
                saved = [core.load_registration_json(core.maze_json_path(v)) for v in videos[2:]]
                self.assertFalse(core.is_user_approved(saved[0]))
                self.assertTrue(core.is_user_approved(saved[1]))
                self.assertEqual(len(win.saved_detection_paths), 2)
            finally:
                wait_for_gui(lambda: win._save_worker is None)
                win.close()

    def test_save_all_reports_duplicate_destinations_and_qc_warnings(self) -> None:
        import workflow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            videos = [root / "a" / "trial.avi", root / "b" / "trial.avi", root / "other.avi"]
            for path in videos:
                path.parent.mkdir(exist_ok=True)
                make_video(path, frames=2)
            win = gui.MazeRegistrationWindow(video_paths=videos, project_path=root)
            try:
                for i in range(len(videos)):
                    win.go_to_video(i)
                    win._mark_dirty()
                    mark_as_passing(win)
                with mock.patch.object(workflow, "save_maze_qc", return_value=None), \
                     mock.patch.object(QMessageBox, "warning") as warning:
                    win.save_all_detections()
                    wait_for_gui(lambda: win._save_worker is None)
                message = warning.call_args.args[-1]
                self.assertIn("Multiple videos", message)
                self.assertIn("QC image unavailable", message)
                self.assertFalse((root / "trial_maze.json").exists())
                self.assertTrue((root / "other_maze.json").is_file())
                self.assertEqual(win.lbl_session_saves.text(), "2 unsaved")
                self.assertFalse(win._dirty)
            finally:
                wait_for_gui(lambda: win._save_worker is None)
                win.close()

    def test_project_window_keeps_maze_files_in_the_project_for_external_videos(self) -> None:
        import workflow

        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h = _make_homography((640, 480), (320, 240), 175, tilt_deg=20.0, yaw_deg=5.0)
        frame = _render_synthetic_maze((640, 480), h, cfg)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            videos, project = base / "videos", base / "project"
            videos.mkdir()
            paths = [videos / "trial_a.avi", videos / "trial_b.avi"]
            for vp in paths:
                writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 480))
                try:
                    for _ in range(3):
                        writer.write(frame)
                finally:
                    writer.release()
            workflow.init_project(project, video_folders=[videos], on_existing="overwrite")
            workflow.save_project_config(
                project,
                {"num_of_holes": 20, "maze_registration": {"ring_radius": 0.86, "hole_radius": 0.05}},
            )
            # trial_b has a maze file beside the video, as older versions saved it.
            legacy = core.maze_json_path(paths[1])
            workflow.detect_maze_for_video(
                paths[1], workflow.load_project_config(project), output_path=legacy,
            )

            win = gui.MazeRegistrationWindow(project_path=project)
            try:
                win.run_auto_fit(show_progress=False)
                wait_for_gui(lambda: win._active_worker is None and win.auto_result is not None, timeout_ms=15000)
                saved = win.save_to_detections()
                self.assertEqual(saved, project / "trial_a_maze.json")
                self.assertFalse(core.maze_json_path(paths[0]).exists())
                self.assertTrue((project / "run_reports" / "maze_qc" / "trial_a_maze_qc.png").is_file())

                self.assertTrue(win.next_video())
                self.assertEqual(win.lbl_detection_state.text(), "Saved")
                self.assertEqual((project / "trial_b_maze.json").read_bytes(), legacy.read_bytes())
            finally:
                win.close()

    def test_saving_a_maze_that_was_never_fitted_asks_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            video = root / "trial.avi"
            make_video(video, frames=3)
            win = gui.MazeRegistrationWindow(video_path=video)
            dest = core.maze_json_path(video)
            prompts = []

            def answer(label):
                def decide(box):
                    prompts.append(box.text())
                    press(box, label)
                return mock.patch.object(QMessageBox, "exec", new=decide)

            try:
                self.assertFalse(core.is_scored(win.result.quality))
                self.assertEqual(win.lbl_status_badge.text(), "Unfitted")
                with answer("Cancel"):
                    win.btn_save_detections.click()
                self.assertFalse(dest.exists())
                self.assertIn("Low fit score: ", prompts[0])
                self.assertIn("The threshold is 90.", prompts[0])
                self.assertIn("The maze has not been fitted.", prompts[0])
                self.assertIn("not error-free", prompts[0])
                with answer("Save Without Approval"):
                    self.assertEqual(win.save_to_detections(), dest)
                self.assertFalse(core.is_user_approved(core.load_registration_json(dest)))
                with answer("Approve for Analysis"):
                    win.save_to_detections()
                saved = core.load_registration_json(dest)
                self.assertEqual(len(prompts), 3)
                self.assertFalse(saved.quality.accepted)
                self.assertTrue(core.is_user_approved(saved))
                # An approved fit is used as it is, whatever its score.
                core.check_registration_approved(saved)
            finally:
                win.close()

    def test_approval_prompt_names_the_failed_check(self) -> None:
        win = gui.MazeRegistrationWindow()
        try:
            cfg = core.MazeTemplateConfig(num_holes=20)
            result = core.build_registration_from_homography(
                _make_homography(), cfg, image_size=(720, 540), registration_source={"method": "auto"},
            )
            quality = result.quality
            prompts = []

            def decide(box):
                prompts.append(box.text().split("\n")[0])
                press(box, "Cancel")

            with mock.patch.object(QMessageBox, "exec", new=decide):
                self.assertTrue(quality.accepted)
                self.assertIsNone(win._approval_decision(result))  # geometry alone is not a fit
                quality.notes, quality.accepted = [], False
                quality.status, quality.heuristic_score = "below_threshold_needs_review", 83.2
                win._approval_decision(result)
                quality.heuristic_score, quality.hole_center_normalized_error = 97.0, 0.4
                win._approval_decision(result)
                result.options.hole_offset_tolerance = 0.45  # Now only the matched holes can be the reason.
                win._approval_decision(result)
                quality.accepted, quality.heuristic_score = True, 90.0
                self.assertTrue(win._approval_decision(result))
            self.assertEqual(prompts, [
                "This maze was not compared with the video, so it has no fit score.",
                "Low fit score: 83.2 out of 100. The threshold is 90.",
                "Fit score 97.0 out of 100, but a check failed: Holes Offset.",
                "Fit score 97.0 out of 100, but a check failed: Holes Unmatched.",
            ])
        finally:
            win.close()

    def test_window_fits_with_the_projects_review_settings(self) -> None:
        config = load_default_config()
        config["num_of_holes"] = 20
        config["maze_registration"].update(
            auto_fit_target=92.0, hole_offset_tolerance=0.3, min_matching_holes_ratio=0.7)
        for given, expected in ((config, (92.0, 0.3, 0.7)), (None, (95.0, 0.2, 0.6))):
            win = gui.MazeRegistrationWindow(config=given)
            try:
                options = win._current_options()
                self.assertEqual(
                    (options.auto_fit_target, options.hole_offset_tolerance, options.min_matching_holes_ratio),
                    expected)
                # Editing a fit saved with other limits applies the project's.
                win.result = core.build_registration_from_homography(
                    _make_homography(), core.MazeTemplateConfig(num_holes=20), image_size=(720, 540),
                    options=core.RegistrationOptions(hole_offset_tolerance=0.5))
                win.clear_local_corrections()
                self.assertEqual(win.result.options.hole_offset_tolerance, expected[1])
            finally:
                win.close()

    def test_closing_asks_to_save_or_discard_unsaved_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            videos = [root / f"trial_{i}.avi" for i in range(3)]
            for video in videos:
                make_video(video, frames=2)
            prompts = []

            def answer(label):
                def decide(box):
                    self.assertEqual(box.text(), "Save your maze edits before closing?")
                    prompts.append(box.informativeText())
                    press(box, label)
                return mock.patch.object(QMessageBox, "exec", new=decide)

            def edited_window():
                win = gui.MazeRegistrationWindow(video_paths=videos)
                closed = []
                win.closed.connect(lambda: closed.append(True))
                for i in (0, 2):
                    win.go_to_video(i)
                    win.adjust_geometry(translation_xy=(4, 0))
                    win._flush_pending_quality()
                    mark_as_passing(win)
                return win, closed

            files = [core.maze_json_path(v) for v in videos]
            win, closed = edited_window()
            with answer("Cancel"):
                self.assertFalse(win.close())
            self.assertIn("trial_0.avi\ntrial_2.avi", prompts[0])
            self.assertIsNotNone(win.cap)
            self.assertEqual(win.lbl_session_saves.text(), "2 unsaved")
            with answer("Discard"):
                self.assertTrue(win.close())
            self.assertEqual((closed, [f.exists() for f in files]), ([True], [False] * 3))

            win, closed = edited_window()
            with answer("Save"):
                self.assertFalse(win.close())  # Closes by itself once saved.
                wait_for_gui(lambda: closed)
            self.assertEqual([f.exists() for f in files], [True, False, True])
            self.assertEqual(sorted(win.saved_detection_paths), [str(files[0]), str(files[2])])
            self.assertEqual(len(prompts), 3)

            # Nothing to save: no prompt.
            win = gui.MazeRegistrationWindow(video_paths=videos)
            with answer("Cancel"):
                self.assertTrue(win.close())
            self.assertEqual(len(prompts), 3)

    def test_closing_keeps_the_window_open_when_an_edit_was_not_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            videos = [root / "a.avi", root / "b.avi"]
            for video in videos:
                make_video(video, frames=2)
            win = gui.MazeRegistrationWindow(video_paths=videos)
            closed = []
            win.closed.connect(lambda: closed.append(True))
            try:
                for i, passes in enumerate((True, False)):
                    win.go_to_video(i)
                    win._mark_dirty()
                    mark_as_passing(win, passes)

                def decide(box):  # Save, then skip the fit with a low score.
                    press(box, "Save" if asks_to_save_edits(box) else "Cancel")

                with mock.patch.object(QMessageBox, "exec", new=decide):
                    self.assertFalse(win.close())
                    wait_for_gui(lambda: win._save_worker is None)
                    self.assertFalse(closed)
                    self.assertEqual(win.lbl_session_saves.text(), "1 unsaved")
                    self.assertFalse(win.close())  # Only the skipped fit is left.
                    self.assertIsNone(win._after_save)
                    self.assertFalse(closed)
                with mock.patch.object(core, "save_registration_json", side_effect=OSError("disk full")), \
                     mock.patch.object(QMessageBox, "warning") as warning, \
                     mock.patch.object(QMessageBox, "exec", new=lambda box: press(
                         box, "Save" if asks_to_save_edits(box) else "Approve for Analysis")):
                    self.assertFalse(win.close())
                    wait_for_gui(lambda: win._save_worker is None)
                    self.assertIn("disk full", warning.call_args.args[-1])
                self.assertFalse(closed)
                self.assertTrue(win._dirty)
            finally:
                win.close()
            self.assertEqual(closed, [True])

    def test_opening_other_videos_asks_about_unsaved_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            first, second = root / "first.avi", root / "second.avi"
            for video in (first, second):
                make_video(video, frames=2)
            win = gui.MazeRegistrationWindow(video_path=first)
            try:
                win._mark_dirty()
                mark_as_passing(win)
                with mock.patch.object(QMessageBox, "exec", new=lambda box: press(box, "Cancel")):
                    win.open_video(second)
                self.assertEqual(win.video_path, first)
                self.assertTrue(win._dirty)
                with mock.patch.object(QMessageBox, "exec", new=lambda box: press(box, "Save")):
                    win.open_video(second)
                    wait_for_gui(lambda: win.video_path == second)
                self.assertTrue(core.maze_json_path(first).is_file())
                self.assertFalse(win._dirty)
                win._mark_dirty()
                win.open_video(first)  # Discards.
                self.assertEqual(win.video_path, first)
                self.assertFalse(core.maze_json_path(second).exists())
            finally:
                win.close()

    def test_closing_with_only_a_maze_file_open_saves_through_the_file_dialog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "trial_maze.json"
            result = core.build_registration_from_homography(
                _make_homography(), core.MazeTemplateConfig(num_holes=20), image_size=(720, 540),
            )
            core.save_registration_json(path, result)
            win = gui.MazeRegistrationWindow(registration_path=path)
            win.adjust_geometry(translation_xy=(5, 0))
            before = path.read_bytes()

            def decide(box):
                press(box, "Save" if asks_to_save_edits(box) else "Approve for Analysis")

            with mock.patch.object(QMessageBox, "exec", new=decide), \
                 mock.patch.object(gui.QFileDialog, "getSaveFileName", return_value=("", "")):
                self.assertFalse(win.close())  # No file chosen.
            with mock.patch.object(QMessageBox, "exec", new=decide), \
                 mock.patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                self.assertTrue(win.close())
            self.assertNotEqual(path.read_bytes(), before)

    def test_video_number_waits_for_enter_or_click_away(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"trial_{i:02d}.avi" for i in range(12)]
            for path in paths:
                make_video(path, frames=3)
            win = gui.MazeRegistrationWindow(video_paths=paths)
            try:
                win.show()
                win.activateWindow()
                wait_for_gui(win.isActiveWindow)
                win.go_to_video(4)
                win._mark_dirty()
                edit = win.video_number
                QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
                QTest.keyClicks(edit, "1")
                self.assertEqual(win.batch_index, 4)
                win._update_batch_ui()
                QTest.keyClicks(edit, "2")
                self.assertEqual(win.batch_index, 4)
                QTest.keyClick(edit, Qt.Key.Key_Return)
                self.assertEqual(win.batch_index, 11)
                self.assertEqual(edit.text(), "12")
                self.assertFalse(win.btn_next_video.isEnabled())

                QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
                QTest.keyClicks(edit, "5")
                self.assertEqual(win.batch_index, 11)
                QTest.mouseClick(win.lbl_batch_total, Qt.MouseButton.LeftButton)
                self.assertEqual(win.batch_index, 4)
                self.assertTrue(win._dirty)
                for invalid in ("0", "13", "abc", ""):
                    QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
                    QTest.keyClick(edit, Qt.Key.Key_Backspace)
                    QTest.keyClicks(edit, invalid)
                    QTest.keyClick(edit, Qt.Key.Key_Return)
                    self.assertEqual(win.batch_index, 4)
                    self.assertEqual(edit.text(), "5")
            finally:
                win.close()

    def test_page_keys_change_videos_and_arrow_keys_step_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("a.avi", "b.avi")]
            for path in paths:
                make_video(path, frames=3)
            win = gui.MazeRegistrationWindow(video_paths=paths)
            try:
                win.show()
                win.activateWindow()
                wait_for_gui(win.isActiveWindow)
                win._mark_dirty()
                QTest.keyClick(win, Qt.Key.Key_Right)
                self.assertEqual((win.batch_index, win.current_frame_index), (0, 1))
                QTest.keyClick(win, Qt.Key.Key_Left)
                self.assertEqual((win.batch_index, win.current_frame_index), (0, 0))
                QTest.keyClick(win, Qt.Key.Key_PageDown)
                self.assertEqual((win.batch_index, win.current_frame_index), (1, 0))
                QTest.keyClick(win, Qt.Key.Key_Right)
                self.assertEqual((win.batch_index, win.current_frame_index), (1, 1))
                QTest.keyClick(win, Qt.Key.Key_PageUp)
                self.assertEqual(win.batch_index, 0)
                self.assertTrue(win._dirty)
            finally:
                win.close()

    def test_sequential_frame_stepping_decodes_distinct_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "ramp.avi"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
            expected_means = []
            try:
                for idx in range(5):
                    val = 30 * (idx + 1)
                    frame = np.full((120, 160, 3), val, dtype=np.uint8)
                    expected_means.append(float(val))
                    writer.write(frame)
            finally:
                writer.release()

            win = gui.MazeRegistrationWindow(video_path=vid_path)
            try:
                self.assertAlmostEqual(float(win.current_frame.mean()), expected_means[0], delta=4.0)
                for idx in range(1, 5):
                    win.step_frame(1)
                    self.assertEqual(win.current_frame_index, idx)
                    self.assertAlmostEqual(float(win.current_frame.mean()), expected_means[idx], delta=4.0)
            finally:
                win.close()

    def test_pick_mode_hides_move_handle_and_restores_after_pick(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "pick.avi"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (320, 240))
            try:
                writer.write(np.full((240, 320, 3), 180, dtype=np.uint8))
            finally:
                writer.release()

            win = gui.MazeRegistrationWindow(video_path=vid_path)
            try:
                self.assertTrue(win.camera_view.move_handle.isVisible())
                win.btn_pick_ref_hole.setChecked(True)
                QApplication.processEvents()
                self.assertFalse(win.camera_view.move_handle.isVisible())
                win._refresh_views()
                self.assertFalse(win.camera_view.move_handle.isVisible())

                win.btn_pick_ref_hole.setChecked(False)
                QApplication.processEvents()
                self.assertTrue(win.camera_view.move_handle.isVisible())
            finally:
                win.close()

    def test_choose_and_export_video_passes_source_video_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "src_640x480.avi"
            out_path = Path(tmp) / "src_640x480_overhead.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 480))
            try:
                writer.write(np.full((480, 640, 3), 180, dtype=np.uint8))
            finally:
                writer.release()

            win = gui.MazeRegistrationWindow(video_path=vid_path)
            try:
                with mock.patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(out_path), "")), \
                     mock.patch.object(gui.QMessageBox, "information") as mock_info, \
                     mock.patch.object(gui.bp, "export_video", return_value="Saved overhead video") as mock_exp:
                    win.choose_and_export_video()
                    wait_for_gui(lambda: win._active_worker is None, timeout_ms=10000)
                mock_exp.assert_called_once()
                self.assertEqual(mock_exp.call_args.args[3], (800, 800))
                self.assertEqual(mock_exp.call_args.args[4], (640, 480))
                mock_info.assert_called_once()
            finally:
                win.close()

    def test_gui_end_to_end_workflow(self) -> None:
        cfg = core.MazeTemplateConfig(num_holes=20, ring_radius=0.86, hole_radius=0.05)
        h_gt = _make_homography((640, 480), (320, 240), 175, tilt_deg=25.0, tilt_az_deg=15.0, yaw_deg=10.0)
        clean_maze = _render_synthetic_maze((640, 480), h_gt, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "maze_oblique.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 15.0, (640, 480))
            try:
                for idx in range(8):
                    writer.write(clean_maze)
            finally:
                writer.release()

            win = gui.MazeRegistrationWindow(video_path=vid_path)
            try:
                self.assertEqual(win.video_size, (640, 480))
                self.assertIsNotNone(win.result)
                self.assertEqual(win.result.registration_source.get("method"), "unfitted_template")

                # Unfitted template must be circular (not collapsed to a line) and overhead handles hidden
                unfitted_proj = core.compute_projected_geometry(
                    win.result.template, win.result.homography_norm_to_image
                )
                outer_unfit = unfitted_proj["outer_boundary"]
                self.assertAlmostEqual(outer_unfit["semi_major"], 240.0, delta=2.0)
                self.assertAlmostEqual(outer_unfit["semi_minor"], 240.0, delta=2.0)
                self.assertTrue(all(not h.isVisible() for h in win.overhead_view.handles))

                # Dragging unfitted handles and + MoveHandle must work immediately
                old_center = np.array(unfitted_proj["projected_center"], dtype=np.float64)
                win.camera_view.translated.emit(12.0, -8.0)
                QApplication.processEvents()
                shifted_proj = core.compute_projected_geometry(
                    win.result.template, win.result.homography_norm_to_image
                )
                np.testing.assert_allclose(
                    shifted_proj["projected_center"], old_center + np.array([12.0, -8.0]), atol=1.0,
                )

                # Seek frame and verify navigation updates current frame index
                self.assertTrue(win.seek_frame(3))
                self.assertEqual(win.current_frame_index, 3)

                # Set expected hole count and run Auto Fit Maze off the UI thread
                self.assertAlmostEqual(win.spin_min_gof.value(), 90.0, places=1)
                self.assertAlmostEqual(win._current_options().min_goodness_of_fit, 90.0, places=1)
                win.spin_num_holes.setValue(20)
                win.spin_ring_radius.setValue(0.86)
                win.spin_hole_radius.setValue(0.05)
                win.run_auto_fit(show_progress=False)
                wait_for_gui(lambda: win._active_worker is None and win.auto_result is not None, timeout_ms=15000)

                self.assertIsNotNone(win.result)
                self.assertIsNotNone(win.result.quality)
                self.assertTrue(win.result.quality.accepted)
                self.assertTrue(all(not h.isVisible() for h in win.overhead_view.handles))
                med_r, _, _, _ = _hole_error_metrics(win.result, h_gt, cfg)
                self.assertLess(med_r, 0.056, f"GUI auto fit median hole error {med_r:.4f}")

                # Overlay toggles and view mode switching (including diagnostic and overhead)
                win.overlay_checks["axes_grid"].setChecked(True)
                win.slider_opacity.setValue(60)
                for mode_val in ("overhead", "diagnostic", "camera", "split"):
                    idx = win.combo_view_mode.findData(mode_val)
                    self.assertGreaterEqual(idx, 0)
                    win.combo_view_mode.setCurrentIndex(idx)
                    QApplication.processEvents()

                # Hole pick mode for reference Hole 0
                win.btn_pick_ref_hole.setChecked(True)
                win._on_canvas_hole_clicked(4, 0.0, 0.0)
                self.assertFalse(win.btn_pick_ref_hole.isChecked())
                proj_after_pick = core.compute_projected_geometry(
                    win.result.template, win.result.homography_norm_to_image
                )
                self.assertEqual(proj_after_pick["holes"][0]["slot_index"], core.hole_id_to_slot(4, win.auto_result.template))

                # Click Hole to Refit fits a single hole ellipse with click hint and updates Overhead view
                win.btn_pick_local_hole.setChecked(True)
                self.assertTrue(all(not h.isVisible() for h in win.camera_view.handles))
                h0_c = proj_after_pick["holes"][0]["center"]
                win._on_canvas_hole_clicked(0, float(h0_c[0]), float(h0_c[1]))
                QApplication.processEvents()
                slot0 = core.hole_id_to_slot(0, win.result.template)
                self.assertIn(slot0, win.result.local_corrections)
                self.assertEqual(win.result.local_corrections[slot0].source, "manual_local")
                win._exit_pick_modes()
                self.assertFalse(win.btn_pick_local_hole.isChecked())
                self.assertTrue(all(h.isVisible() for h in win.camera_view.handles))

                # Manual adjustment (rotate + handle move + + translation)
                win.adjust_geometry(delta_angle_deg=3.0)
                self.assertTrue(win.result.registration_source.get("manually_adjusted"))

                first_handle = win.camera_view.handles[0]
                old_pos = first_handle.pos()
                first_handle.setPos(QPointF(old_pos.x() + 4.0, old_pos.y() - 3.0))
                QApplication.processEvents()

                # Refine from manual perturbation and verify recovery back near GT
                win.run_refine_from_current(show_progress=False)
                wait_for_gui(lambda: win._active_worker is None, timeout_ms=15000)
                med_r_refined, _, _, _ = _hole_error_metrics(win.result, h_gt, cfg)
                self.assertLess(med_r_refined, 0.056, f"GUI refit median hole error {med_r_refined:.4f}")

                # Reset to auto fit & Reset Template
                win.adjust_geometry(delta_angle_deg=15.0)
                win.reset_to_auto_fit()
                np.testing.assert_allclose(
                    win.result.homography_norm_to_image,
                    win.auto_result.homography_norm_to_image,
                    atol=1e-9,
                )

                # Save & reload JSON + check safety refusal against overwriting source video
                json_out = Path(tmp) / "gui_saved.json"
                self.assertTrue(win.result.quality.accepted)
                self.assertIsNotNone(win.save_registration(json_out))  # accepted: no prompt
                self.assertTrue(json_out.exists())
                self.assertIn("(Manual, Approved)" if win.result.registration_source.get("manually_adjusted")
                              else "(Approved)", win.lbl_status_badge.text())
                self.assertIn("#1967a6", win.lbl_status_badge.styleSheet())
                saved_src = json.loads(json_out.read_text())["registration_source"]
                self.assertTrue(saved_src["user_reviewed"])
                self.assertTrue(saved_src["user_approved"])
                self.assertEqual(saved_src["approved_status"], win.result.quality.status)

                # Any edit clears approval; a below-threshold fit asks before approval.
                win.adjust_geometry(delta_angle_deg=1.0)
                self.assertFalse(core.is_user_approved(win.result))
                self.assertIn("(Manual)", win.lbl_status_badge.text())
                self.assertNotIn("#1967a6", win.lbl_status_badge.styleSheet())
                with mock.patch.object(win, "_approval_decision", return_value=None):
                    self.assertIsNone(win.save_registration(json_out, overwrite=True))
                self.assertTrue(json.loads(json_out.read_text())["registration_source"]["user_approved"])
                with mock.patch.object(win, "_approval_decision", return_value=False):
                    self.assertIsNotNone(win.save_registration(json_out, overwrite=True))
                saved_src = json.loads(json_out.read_text())["registration_source"]
                self.assertTrue(saved_src["user_reviewed"])
                self.assertNotIn("user_approved", saved_src)
                win.result.quality.accepted = False
                for label, approved in (("Approve for Analysis", True), ("Save Without Approval", False),
                                        ("Cancel", None)):
                    def click(box, label=label):
                        next(b for b in box.buttons() if b.text().replace("&", "") == label).click()
                    with mock.patch.object(gui.QMessageBox, "exec", new=click):
                        self.assertIs(win._approval_decision(), approved)
                win.result.quality.accepted = True
                self.assertIs(win._approval_decision(), True)
                with mock.patch.object(QMessageBox, "critical") as mock_crit:
                    self.assertIsNone(win.save_registration(vid_path, overwrite=True))
                    mock_crit.assert_called_once()

                png_out = Path(tmp) / "gui_preview.png"
                self.assertIsNotNone(win.save_annotated_preview(png_out, view_mode="camera"))
                self.assertTrue(png_out.exists())

                win.reset_to_unfitted_template()
                self.assertEqual(win.result.registration_source.get("method"), "unfitted_template")
                loaded = win.load_registration(json_out)
                np.testing.assert_allclose(
                    loaded.homography_norm_to_image, win.auto_result.homography_norm_to_image, atol=1e-6,
                )
            finally:
                win.close()

    def test_template_max_sum_live_quality_batch_sync_and_dlc_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp).resolve() / "trial.avi"
            make_video(vid_path, frames=2)
            h5_path = Path(tmp).resolve() / "trial_DLC.h5"
            out_csv = Path(tmp).resolve() / "trial_overhead.csv"
            h5_path.write_bytes(b"placeholder")
            win = gui.MazeRegistrationWindow(video_paths=[vid_path])
            try:
                win.spin_ring_radius.setValue(0.99)
                win.spin_hole_radius.setValue(0.09)
                tmpl = win._current_template_config()
                self.assertAlmostEqual(tmpl.ring_radius, 0.99, places=6)
                self.assertAlmostEqual(tmpl.hole_radius, 0.09, places=6)

                win._mark_dirty()
                before_state = dict(win._batch_states[win.batch_index])
                win.result = core.build_registration_from_homography(
                    win.result.homography_norm_to_image,
                    win.result.template,
                    image=None,
                    image_size=win.result.image_size,
                    registration_source=win.result.registration_source,
                )
                win._save_current_batch_state()
                win._recompute_live_quality()
                after_state = win._batch_states[win.batch_index]
                self.assertIs(after_state["result"], win.result)
                self.assertTrue(after_state["dirty"])
                self.assertEqual(after_state["revision"], before_state["revision"])

                with mock.patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(h5_path), "")) as mock_open, \
                     mock.patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(out_csv), "")), \
                     mock.patch.object(gui.QMessageBox, "information"), \
                     mock.patch.object(gui.bp, "transform_dlc_csv", return_value="Transformed") as mock_xform:
                    win.choose_and_transform_dlc()
                    wait_for_gui(lambda: win._active_worker is None, timeout_ms=10000)
                self.assertEqual(mock_open.call_args.args[3], gui.DLC_FILTER)
                self.assertIn("*.h5", gui.DLC_FILTER)
                self.assertIn("*.hdf5", gui.DLC_FILTER)
                mock_xform.assert_called_once()
                self.assertEqual(mock_xform.call_args.args[0], h5_path)
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
