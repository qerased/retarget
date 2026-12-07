"""Synthetic checks for the separate, constant-height alignment step."""
import unittest

import numpy as np

from experiments.grounding import ground_motion


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.names = ["Hips", "LeftFoot", "RightToes"]
        self.source = np.tile([[0., 1., 0.], [-.2, 0., 0.], [.2, 0., 0.]], (6, 1, 1))

    def run_alignment(self, source=None, target=None, **kwargs):
        return ground_motion(
            self.source if source is None else source,
            self.source + [0., .4, 0.] if target is None else target,
            kwargs.pop("source_names", self.names), kwargs.pop("target_names", self.names),
            kwargs.pop("fps", 30.), kwargs.pop("source_height", 2.), **kwargs)

    def test_stationary_offset_and_diagnostics(self):
        corrected, info = self.run_alignment()
        np.testing.assert_allclose(corrected, self.source, atol=1e-14)
        self.assertEqual(info["status"], "aligned")
        self.assertEqual(info["contact_count"], 12)
        self.assertAlmostEqual(info["delta_y"], -.4)
        self.assertAlmostEqual(info["raw_ground_clearance"]["median"], .4)
        self.assertAlmostEqual(info["corrected_ground_clearance"]["median"], 0.)
        self.assertAlmostEqual(info["foot_speed_max_change"], 0.)

    def test_fast_feet_no_contacts_including_boundaries(self):
        source = self.source.copy()
        source[:, :, 0] += np.arange(6)[:, None]  # 30 units/s, including endpoints
        target = source + [0., .4, 0.]
        corrected, info = self.run_alignment(source, target)
        np.testing.assert_array_equal(corrected, target)
        self.assertEqual(info["status"], "no_reliable_contacts")
        self.assertEqual(info["contact_count"], 0)
        self.assertEqual(info["delta_y"], 0.)
        self.assertIsNone(info["raw_ground_clearance"])

    def test_constant_translation_preserves_geometry_velocity_and_flight(self):
        source_before = self.source.copy()
        target = self.source + [0., .4, 0.]
        target[:, :, 1] += np.array([0., 0., .1, .2, .1, 0.])[:, None]
        target[:, 2, 0] += np.linspace(0., .1, 6)
        target_before = target.copy()
        corrected, info = self.run_alignment(target=target)
        expected = np.zeros_like(target)
        expected[:, :, 1] = info["delta_y"]
        np.testing.assert_allclose(corrected - target, expected, atol=1e-14)
        # All directed inter-joint vectors, hence lengths and positional orientations.
        np.testing.assert_allclose(corrected[:, :, None] - corrected[:, None, :],
                                   target[:, :, None] - target[:, None, :], atol=1e-14)
        np.testing.assert_allclose(np.diff(corrected, axis=0), np.diff(target, axis=0), atol=1e-14)
        np.testing.assert_array_equal(self.source, source_before)
        np.testing.assert_array_equal(target, target_before)
        self.assertLess(info["foot_speed_max_change"], 1e-12)

    def test_exact_name_matching_and_reordered_target(self):
        target = (self.source + [0., .4, 0.])[:, [2, 0, 1]]
        corrected, info = self.run_alignment(target=target,
                                            target_names=["RightToes", "Hips", "LeftFoot"])
        np.testing.assert_allclose(corrected, self.source[:, [2, 0, 1]], atol=1e-14)
        self.assertEqual(info["matched_foot_names"], ["LeftFoot", "RightToes"])
        corrected, info = self.run_alignment(target_names=["Hips", "leftfoot", "RightToe"])
        self.assertEqual(info["status"], "no_matching_feet")
        np.testing.assert_array_equal(corrected, self.source + [0., .4, 0.])

    def test_ground_is_pooled_source_percentile(self):
        source = self.source.copy()
        source[:, 1, 1] = np.arange(6) * .001
        source[:, 2, 1] = .02
        _, info = self.run_alignment(source=source)
        self.assertAlmostEqual(info["ground_y"], np.percentile(source[:, 1:, 1], 5))

    def test_only_source_contacts_contribute_and_use_median(self):
        source = self.source.copy()
        source[:, 2, 1] = 1.  # stationary, but above contact threshold
        target = source.copy()
        target[:, 1, 1] = [.4, .4, .4, .4, .4, 9.]
        target[:, 2, 1] = 20.
        corrected, info = self.run_alignment(source, target)
        self.assertEqual(info["contact_count"], 6)
        self.assertAlmostEqual(info["delta_y"], -.4)
        self.assertAlmostEqual(corrected[-1, 1, 1], 8.6)  # outlier is not foot-locked
        self.assertAlmostEqual(corrected[0, 2, 1], 19.6)

    def test_two_frames_and_no_source_feet(self):
        corrected, info = self.run_alignment(self.source[:2], self.source[:2] + [0., .4, 0.])
        np.testing.assert_allclose(corrected, self.source[:2], atol=1e-14)
        self.assertEqual(info["contact_count"], 4)
        _, info = self.run_alignment(source_names=["Hips", "Hand", "Head"])
        self.assertEqual(info["status"], "no_matching_feet")
        self.assertIsNone(info["ground_y"])

    def test_single_frame_does_not_invent_zero_speed(self):
        target = self.source[:1] + [0., .4, 0.]
        corrected, info = self.run_alignment(self.source[:1], target)
        np.testing.assert_array_equal(corrected, target)
        self.assertEqual(info["status"], "insufficient_frames")

    def test_invalid_inputs(self):
        bad = self.source.copy()
        bad[0, 0, 0] = np.nan
        for kwargs in [dict(source=bad), dict(target=bad), dict(source=self.source[:, :, :2]),
                       dict(target=self.source[:-1]), dict(source=self.source[:0], target=self.source[:0]),
                       dict(source_names=["Hips"]), dict(target_names=["Hips", "Foot", "Foot"]),
                       dict(fps=0), dict(fps=np.inf), dict(source_height=-1), dict(source_height=np.nan)]:
            with self.subTest(kwargs=list(kwargs)):
                with self.assertRaises(ValueError):
                    self.run_alignment(**kwargs)


if __name__ == "__main__":
    unittest.main()
