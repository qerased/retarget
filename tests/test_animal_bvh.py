"""Tiny non-human BVHs; independent bvhio FK and rotation-order oracles."""
import tempfile
import unittest
from pathlib import Path

import bvhio
import numpy as np

from experiments.animal_bvh import load_animal_bvh


def fixture(order="ZXY", nonroot=False, scale=False):
    channels = " ".join(axis + "rotation" for axis in order)
    extra = " Xposition" if nonroot else (" Xscale" if scale else "")
    rows = []
    for i in range(3):
        rows.append(" ".join(map(str, [1+i, 2, 3, 10+i*5, 20, 30,
                                       15, 25, 35] + ([i] if nonroot else [1] if scale else []) + [0, 0, 0])))
    return f"""HIERARCHY
ROOT BeastRoot
{{
 OFFSET 10 20 30
 CHANNELS 6 Xposition Yposition Zposition {channels}
 JOINT ForePaw
 {{
  OFFSET 0 -2 1
  CHANNELS {4 if extra else 3} {channels}{extra}
  JOINT ClawTip
  {{
   OFFSET 0 -1 0
   CHANNELS 3 {channels}
   End Site
   {{
    OFFSET 0 -0.5 0
   }}
  }}
 }}
}}
MOTION
Frames: 3
Frame Time: 0.02
""" + "\n".join(rows) + "\n"


class AnimalBvhTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "animal.bvh"

    def write(self, text):
        self.path.write_text(text)
        return self.path

    def test_orders_all_joints_normalization_and_independent_fk(self):
        for order in ("XYZ", "ZXY", "ZYX", "YXZ", "YZX", "XZY"):
            with self.subTest(order=order):
                self.write(fixture(order))
                anim, names, dt, audit = load_animal_bvh(self.path)
                self.assertEqual(names, ["BeastRoot", "ForePaw", "ClawTip"])
                np.testing.assert_array_equal(anim.parents, [-1, 0, 1])
                self.assertEqual(dt, .02)
                self.assertAlmostEqual(np.ptp(anim.rest_pose, axis=0).max(), 1.)
                hierarchy = bvhio.readAsHierarchy(str(self.path))
                expected = []
                for frame in range(3):
                    hierarchy.loadPose(frame)
                    expected.append([list(j.PositionWorld) for j, _, _ in hierarchy.layout()])
                np.testing.assert_allclose(anim.positions, np.array(expected)*audit["scale"], atol=2e-5)
                # Direct intrinsic rotation-order oracle, independent of bvhio Euler conversion.
                matrices = []
                for axis, degrees in zip(order, (10, 20, 30)):
                    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
                    matrices.append({"X": [[1,0,0],[0,c,-s],[0,s,c]],
                                     "Y": [[c,0,s],[0,1,0],[-s,0,c]],
                                     "Z": [[c,-s,0],[s,c,0],[0,0,1]]}[axis])
                expected_rotation = np.array(matrices[0]) @ matrices[1] @ matrices[2]
                np.testing.assert_allclose(anim.rotations.transforms()[0, 0], expected_rotation, atol=2e-6)

    def test_raw_root_offset_not_double_added_and_bounded_slice(self):
        self.write(fixture())
        full, _, _, _ = load_animal_bvh(self.path, normalize=False)
        np.testing.assert_allclose(full.positions[:, 0], [[1,2,3], [2,2,3], [3,2,3]], atol=2e-6)
        np.testing.assert_array_equal(full.offsets[0], [0,0,0])
        part, _, _, audit = load_animal_bvh(self.path, start=1, frames=1, normalize=False)
        np.testing.assert_allclose(part.positions, full.positions[1:2], atol=2e-6)
        self.assertEqual(audit["start"], 1)
        self.assertEqual(audit["frames"], 1)

    def test_root_without_translation_channels_uses_offset(self):
        text = fixture().replace("CHANNELS 6 Xposition Yposition Zposition", "CHANNELS 3")
        head, motion = text.split("Frame Time: 0.02\n")
        text = head + "Frame Time: 0.02\n" + "\n".join(" ".join(line.split()[3:]) for line in motion.splitlines()) + "\n"
        self.write(text)
        anim, _, _, _ = load_animal_bvh(self.path, normalize=False)
        np.testing.assert_allclose(anim.positions[:, 0], np.tile([10,20,30], (3,1)), atol=2e-6)

    def test_animated_nonroot_translation_and_scale_rejected(self):
        for text in (fixture(nonroot=True), fixture(scale=True)):
            with self.subTest(text=text[:50]):
                self.write(text)
                with self.assertRaises(ValueError):
                    load_animal_bvh(self.path, frames=1)

    def test_constant_nonroot_translation_is_baked(self):
        head, motion = fixture(nonroot=True).split("Frame Time: 0.02\n")
        rows = [line.split() for line in motion.splitlines()]
        for row in rows:
            row[9] = "3"
        self.write(head + "Frame Time: 0.02\n" + "\n".join(" ".join(row) for row in rows) + "\n")
        anim, _, _, audit = load_animal_bvh(self.path, normalize=False)
        np.testing.assert_array_equal(anim.offsets[1], [3, -2, 1])
        self.assertEqual(audit["constant_translation_baked"], ["ForePaw"])

    def test_invalid_bounds_and_nonfinite(self):
        self.write(fixture())
        for kwargs in ({"start": -1}, {"start": 3}, {"frames": 0}, {"frames": 4}, {"start": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_animal_bvh(self.path, **kwargs)
        self.write(fixture().replace("1 2 3 10", "nan 2 3 10"))
        with self.assertRaises(ValueError):
            load_animal_bvh(self.path)


if __name__ == "__main__":
    unittest.main()
