"""Opt-in effects follow scored visits and the source presentation clock."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np
import pandas as pd

import annotate_video as annotation
from annotation_effects import VisitEffects
from tests.helpers import review_geometry
from video_encoding import H264Writer

ERROR_COLORS = tuple(annotation.DEFAULT_COLORS[name.lower()] for name in annotation.ERROR_COLUMNS)


def timeline(rows):
    return pd.DataFrame(rows, columns=("Frame", *annotation.ERROR_COLUMNS))


class VisitEffectsTests(unittest.TestCase):
    def test_one_marker_per_visit_and_a_single_escape_burst(self):
        events = timeline([(0, 1, 0, 0), (1, 1, 0, 0), (2, 1, 1, 0), (3, 1, 1, 1),
                           (4, 1, 1, 1), (5, 1, 1, 1), (6, 1, 1, 1)])
        data = review_geometry(range(7))
        data["Is_escape_box"] = ((data.Frame >= 4) & (data.Cluster == 1)).astype(int)
        original = events.copy()
        effects = VisitEffects(data, events, annotation._escape_found_frame(data),
                               {f: (100 + f, 50) for f in range(7)}, {}, ERROR_COLORS)
        image = np.zeros((120, 240, 3), np.uint8)
        with patch("annotation_effects._popup") as pop, patch("annotation_effects._party") as party:
            for f in range(7):
                effects.draw(image, f, f / 20)
        first = [call.args for call in pop.call_args_list if call.args[3] == 0]
        self.assertEqual([args[4] for args in first], list(ERROR_COLORS))
        self.assertEqual([tuple(args[1]) for args in first], [(100, 50), (102, 50), (103, 50)])
        self.assertEqual([tuple(c.args[1]) for c in party.call_args_list], [(104, 50)] * 3)
        self.assertEqual(sum(c.args[3] == 0 for c in party.call_args_list), 1)
        pd.testing.assert_frame_equal(events, original)

    def test_missing_pose_uses_visited_hole_and_expires_in_elapsed_seconds(self):
        data = review_geometry([1])
        events = timeline([(1, 1, 0, 0)])
        effects = VisitEffects(data, events, None, {}, {}, ERROR_COLORS)
        image = np.zeros((240, 320, 3), np.uint8)
        with patch("annotation_effects._popup") as pop, patch("annotation_effects._party") as party:
            for i, seconds in enumerate((0, .1, 1.2, 1.4, 2)):
                effects.draw(image, i, seconds)
            self.assertEqual(pop.call_count, 2)
            self.assertEqual(tuple(pop.call_args.args[1]), (80, 30))
            self.assertAlmostEqual(pop.call_args.args[3], 1.1)
            party.assert_not_called()

    def test_floating_score_size_at_1080p(self):
        events = timeline([(0, 1, 0, 0), (1, 1, 0, 0)])
        effects = VisitEffects(review_geometry([0, 1]), events, None,
                               {0: (960, 540)}, {}, ERROR_COLORS)
        image = np.zeros((1080, 1920, 3), np.uint8)
        effects.draw(image, 0, 0)
        image.fill(0)
        effects.draw(image, 1, .8)  # Full size, after the sparkles and before the fade.
        y, x = np.nonzero(image.any(axis=2))
        self.assertAlmostEqual(np.ptp(x) + 1, 74, delta=4)
        self.assertAlmostEqual(np.ptp(y) + 1, 53, delta=4)

    def test_effects_at_frame_edges_are_visible_repeatable_and_bounded(self):
        for anchor in ((0, 0), (319, 0), (0, 179), (319, 179)):
            with self.subTest(anchor=anchor):
                samples = []
                for _ in range(2):
                    events = timeline([(0, 1, 0, 0), (1, 1, 0, 0)])
                    effects = VisitEffects(review_geometry([0, 1]), events, 1,
                                           {0: anchor, 1: anchor}, {}, ERROR_COLORS)
                    for f, t in enumerate((0, 1.5, 2., 3.2, 4.)):
                        frame = np.zeros((180, 320, 3), np.uint8)
                        effects.draw(frame, f, t)
                        self.assertEqual(frame.any(), t < 4)
                        samples.append(frame)
                np.testing.assert_array_equal(samples[:5], samples[5:])

    def test_csv_effects_need_timeline_even_if_scoreboard_hidden(self):
        with tempfile.TemporaryDirectory() as root:
            csv = Path(root) / "merged.csv"
            review_geometry([0]).to_csv(csv, index=False)
            with self.assertRaisesRegex(FileNotFoundError, "Rerun analysis"):
                annotation.annotate_video_with_csv(str(Path(root) / "trial.mp4"), csv, whimsical=True)

    def test_variable_rate_export_without_scoreboard_and_default_off(self):
        times = [0, .05, .25, 1.35, 1.5, 1.9, 3.7]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "trial.mp4"
            writer = H264Writer(source, 640, 360, 20)
            for t in times:
                writer.write(np.full((360, 640, 3), 160, np.uint8), t)
            writer.close()
            data = review_geometry(range(len(times)))
            data["Is_escape_box"] = ((data.Cluster == 1) & (data.Frame >= 4)).astype(int)
            csv = root / "trial_merged.csv"
            data.to_csv(csv, index=False)
            timeline([(f, int(f >= 1), 0, 0) for f in range(len(times))]).to_csv(
                root / "trial_event_timeline.csv", index=False)
            outputs = []
            with patch.object(annotation, "_draw_live_indices") as board:
                for name, options in (("regular", {}), ("effects", {"whimsical": True})):
                    output = annotation.annotate_video_with_csv(
                        str(source), csv, str(root / (name + ".mp4")), show_live_indices=False, **options)
                    with av.open(output) as video:
                        frames = list(video.decode(video=0))
                        np.testing.assert_allclose([float(f.pts * f.time_base) for f in frames], times, atol=1e-5)
                        outputs.append(np.array([f.to_ndarray(format="bgr24") for f in frames], dtype=float))
                board.assert_not_called()
            # H.264 quantization can change a few pixels after an effect ends.
            diff = np.abs(outputs[0] - outputs[1])
            changed = (diff > 60).any(axis=3).sum(axis=(1, 2))
            self.assertEqual((changed > 50).tolist(), [False, True, True, False, True, True, False])


if __name__ == "__main__":
    unittest.main()
