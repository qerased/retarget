import json
import unittest

import numpy as np

from experiments.dog_contact_metrics import PAW_NAMES, contact_diagnostics


class DogContactMetricsTests(unittest.TestCase):
    def setUp(self):
        self.source = np.zeros((5, 4, 3))
        self.names = list(PAW_NAMES)

    def call(self, source=None, target=None, **kwargs):
        return contact_diagnostics(
            self.source if source is None else source,
            self.source if target is None else target,
            kwargs.get("source_names", self.names), kwargs.get("target_names", self.names),
            kwargs.get("dt", .1), kwargs.get("scale", 2.))

    def test_stationary_contacts_and_json(self):
        result = self.call()
        self.assertEqual(result["contact_count_total"], 20)
        self.assertEqual(result["contact_count_per_foot"], dict.fromkeys(self.names, 5))
        self.assertEqual(result["target_horizontal_speed_on_source_contacts"]["mean_percent_scale_per_s"], 0.)
        self.assertEqual(result["penetration"]["max_depth"], 0.)
        json.dumps(result, allow_nan=False)

    def test_known_sliding_and_no_mutation(self):
        target = self.source.copy()
        target[:, :, 0] = np.arange(5)[:, None] * .03
        target[:, :, 2] = np.arange(5)[:, None] * .04
        target[:, :, 1] = np.arange(5)[:, None] * 5.  # vertical speed is excluded
        before = target.copy()
        result = self.call(target=target)
        stats = result["target_horizontal_speed_on_source_contacts"]
        self.assertAlmostEqual(stats["mean_percent_scale_per_s"], 25.)
        self.assertAlmostEqual(stats["p95_percent_scale_per_s"], 25.)
        np.testing.assert_array_equal(target, before)
        np.testing.assert_array_equal(self.source, np.zeros_like(self.source))

    def test_penetration_all_samples_even_without_source_support(self):
        target = self.source.copy()
        target[:, :, 1] = [0., -.005, -.02, .1]
        source = self.source.copy()
        source[:, :, 0] = np.arange(5)[:, None]  # 10 units/s -> no support
        result = self.call(source=source, target=target)
        self.assertEqual(result["contact_count_total"], 0)
        stats = result["target_horizontal_speed_on_source_contacts"]
        self.assertIsNone(stats["mean_percent_scale_per_s"])
        self.assertIsNone(stats["p95_percent_scale_per_s"])
        p = result["penetration"]
        self.assertAlmostEqual(p["max_depth"], .02)
        self.assertAlmostEqual(p["mean_positive_depth"], .0125)
        self.assertAlmostEqual(p["mean_clipped_depth_all_samples"], .00625)
        self.assertEqual(p["fraction_below_tolerance"], .25)
        json.dumps(result, allow_nan=False)

    def test_name_correspondence_helpers_and_height_gate(self):
        source = self.source.copy()
        source[:, 3, 1] = .1  # above .03*2, despite zero speed
        target = np.concatenate((source[:, [3, 1, 0, 2]], np.ones((5, 1, 3))), axis=1)
        result = self.call(source=source, target=target,
                           target_names=[self.names[i] for i in [3, 1, 0, 2]] + ["Helper"])
        self.assertEqual(result["contact_count_per_foot"]["RightFoot"], 0)
        self.assertEqual(result["contact_count_total"], 15)
        self.assertIsNone(result["target_horizontal_speed_per_foot"]["RightFoot"]["mean_percent_scale_per_s"])

    def test_ground_pooling_and_two_frame_gradient(self):
        source = self.source[:2].copy()
        source[:, :, 1] = [[0, .01, .02, .03], [.001, .011, .021, .031]]
        result = self.call(source=source, target=source)
        self.assertAlmostEqual(result["ground_y"], np.percentile(source[:, :, 1], 5))
        self.assertEqual(result["contact_count_total"], 8)

    def test_reject_invalid(self):
        bad = self.source.copy()
        bad[0, 0, 0] = np.nan
        cases = [dict(source=bad), dict(target=bad), dict(source=self.source[:1], target=self.source[:1]),
                 dict(target=self.source[:-1]), dict(source=self.source[:, :, :2]),
                 dict(source_names=["Paw"]*4), dict(target_names=["A", "B", "C", "D"]),
                 dict(target_names=self.names[:3]), dict(dt=0), dict(dt=np.inf),
                 dict(scale=-1), dict(scale=np.nan), dict(dt=True), dict(scale=[1])]
        for kwargs in cases:
            with self.subTest(kwargs=list(kwargs)), self.assertRaises(ValueError):
                self.call(**kwargs)


if __name__ == "__main__":
    unittest.main()
