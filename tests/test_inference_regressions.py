"""Checkpoint-compatible inference regressions. Run with unittest discovery."""
import unittest
import numpy as np
import torch
from retarget.utils.Quaternions import Quaternions, rotmat_2_quat, d6_2_rotmat, quat_2_d6
from retarget.utils.AnimationStructure import detect_contacts
from retarget.utils.Animation import Animation, fk_for_batch
from retarget.tokenizer import Tokenizer

class InferenceRegressions(unittest.TestCase):
    def test_matrix_quaternion_ties_and_random_rotations(self):
        from scipy.spatial.transform import Rotation
        random = Rotation.random(1000, random_state=42).as_matrix()
        ties = Rotation.from_euler('z', [-90, 90, 180], degrees=True).as_matrix()
        exact = np.array([[[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]])
        matrices = np.concatenate([exact, ties, random])
        actual = Quaternions(rotmat_2_quat(matrices)).transforms()
        np.testing.assert_allclose(actual, matrices, atol=1e-7)

    def test_legacy_6d_convention_is_checkpoint_contract(self):
        from scipy.spatial.transform import Rotation
        q = Rotation.random(32, random_state=5).as_quat()[:, [3,0,1,2]]
        matrices = Quaternions(q).transforms()
        decoded = d6_2_rotmat(torch.tensor(quat_2_d6(q))).numpy()
        np.testing.assert_allclose(decoded, matrices.transpose(0,2,1), atol=1e-7)

    def test_numpy_contacts_short_clip_does_not_mutate_input(self):
        for frames in (1, 3, 10, 12):
            pose = np.ones((frames, 2, 3))
            original = pose.copy()
            contacts = detect_contacts(pose)
            self.assertEqual(contacts.shape, (frames, 2))
            np.testing.assert_array_equal(pose, original)

    def test_bundled_checkpoint_loads_strictly(self):
        from retarget.pipeline import load_pretrained_model
        model, _ = load_pretrained_model('good-wave-692')
        self.assertEqual(model.encoder.linear.out_features, 128)

    def test_static_target_has_source_frame_count(self):
        from retarget.model import TransformerAutoEncoder
        from retarget.pipeline import _retarget_animation_with_model
        def animation(frames):
            return Animation(Quaternions.id((frames, 2)), np.zeros((frames,2,3)),
                             Quaternions.id(2).qs, np.array([[0.,0.,0.],[1.,0.,0.]]), np.array([-1,0]))
        model = TransformerAutoEncoder.build_from_config().eval()
        tok = Tokenizer(model.feature_list)
        target = animation(1)
        result = _retarget_animation_with_model(model, tok, animation(12), target)
        self.assertEqual(len(result), 12)
        self.assertEqual(len(target), 1)
        for target_frames in (7, 12):
            other = _retarget_animation_with_model(model, tok, animation(12), animation(target_frames))
            np.testing.assert_allclose(other.positions, result.positions, atol=1e-6)

    def test_bvh_export_preserves_fk_for_all_euler_orders(self):
        import tempfile
        from pathlib import Path
        from scipy.spatial.transform import Rotation
        import bvhio
        from retarget.utils.BVH import save
        qs = Rotation.from_euler('XYZ', [[20.,40.,70.],[10.,-35.,5.]], degrees=True).as_quat()[:,[3,0,1,2]]
        anim = Animation(Quaternions(qs[None]), np.ones((1,2,3))*2,
                         Quaternions.id(2).qs, np.array([[0.,4.,0.],[1.,0.,0.]]), np.array([-1,0]))
        with tempfile.TemporaryDirectory() as tmp:
            for order in ('xyz','xzy','yxz','yzx','zxy','zyx'):
                path = Path(tmp)/'test.bvh'
                save(str(path), anim, names=['Hips','Spine'], frametime=1/30, order=order)
                root = bvhio.readAsHierarchy(str(path))
                root.loadPose(0, recursive=True)
                actual = np.array([list(j.PositionWorld) for j,_,_ in root.layout()])
                np.testing.assert_allclose(actual, anim.positions[0], atol=2e-6)

    def test_preprocessing_corrects_final_frame_of_constant_clip(self):
        import tempfile
        from pathlib import Path
        import bvhio
        from scripts.fix_bandai_namco import modifyFile
        # Complete 22-joint hierarchy consumed by the author-specific adapter.
        lines = ['HIERARCHY']
        for i in range(22):
            name = 'Hips' if i == 1 else 'joint_' + str(i)
            lines += [('ROOT ' if i == 0 else 'JOINT ') + name, '{', 'OFFSET 0 1 0',
                      'CHANNELS ' + ('6 Xposition Yposition Zposition ' if i == 0 else '3 ') +
                      'Zrotation Xrotation Yrotation']
        lines += ['End Site', '{', 'OFFSET 0 1 0', '}'] + ['}'] * 22
        lines += ['MOTION', 'Frames: 3', 'Frame Time: 0.033333333333']
        lines += [' '.join(['0'] * 69)] * 3
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'raw.bvh', Path(tmp)/'prepared.bvh'
            src.write_text('\n'.join(lines)+'\n')
            modifyFile(str(src), str(dst))
            root = bvhio.readAsHierarchy(str(dst))
            root.loadPose(0, recursive=True)
            expected = np.array([list(j.RotationWorld) for j,_,_ in root.layout()])
            root.loadPose(2, recursive=True)
            actual = np.array([list(j.RotationWorld) for j,_,_ in root.layout()])
            # q and -q represent the same rotation.
            np.testing.assert_allclose(np.abs((actual*expected).sum(axis=-1)), 1., atol=2e-6)

    def test_dummy_root_detach_preserves_every_frame(self):
        import tempfile
        from pathlib import Path
        import bvhio
        from scripts.fix_bandai_namco import detach_preserving_world_frames
        text = """HIERARCHY
ROOT dummy
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Hips
 {
  OFFSET 0 1 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT Spine
  {
   OFFSET 0 1 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 0 1 0
   }
  }
 }
}
MOTION
Frames: 3
Frame Time: 0.033333333333
0 0 0 0 0 0 0 0 0 0 0 0
1 2 3 90 0 0 0 45 0 0 0 0
4 5 6 -30 20 60 0 0 25 0 10 0
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'dummy.bvh'; path.write_text(text)
            root = bvhio.readAsHierarchy(str(path))
            expected = []
            expected_rotations = []
            for frame in range(3):
                root.loadPose(frame, recursive=True)
                expected.append(np.array([list(j.PositionWorld) for j,_,_ in root.Children[0].layout()]))
                expected_rotations.append(np.array([list(j.RotationWorld) for j,_,_ in root.Children[0].layout()]))
            detached = detach_preserving_world_frames(root)
            for frame in range(3):
                detached.loadPose(frame, recursive=True)
                actual = np.array([list(j.PositionWorld) for j,_,_ in detached.layout()])
                np.testing.assert_allclose(actual, expected[frame], atol=2e-6)
                rotations = np.array([list(j.RotationWorld) for j,_,_ in detached.layout()])
                np.testing.assert_allclose(np.abs((rotations*expected_rotations[frame]).sum(axis=-1)), 1., atol=2e-6)

    def assert_decode_matches_training_fk(self, device):
        frames = 12
        anim = Animation(Quaternions.id((frames, 2)), np.zeros((frames,2,3)),
                         Quaternions.id(2).qs, np.array([[0.,0.,0.],[1.,0.,0.]]), np.array([-1,0]))
        tok = Tokenizer(['d6','position','position_prev','velocity','root_trajectory'])
        tok.to(device)
        encoded = tok.encode(anim)
        d6 = torch.tensor([[[0.,-1.,0.,1.,0.,0.],[1.,0.,0.,0.,1.,0.]]]).repeat(frames,1,1)
        root = torch.ones((frames,1,3))
        fk,_ = fk_for_batch(encoded.batch.clone().cpu(), d6, quater=False, device='cpu', rotations_fmt='d6')
        expected = (fk - fk[:,:1] + root).numpy()
        result = tok.decode(encoded.batch, d6.to(device), root.to(device), encoded.rest_pose)
        np.testing.assert_allclose(result.positions, expected, atol=1e-6)
        self.assertEqual(encoded.batch.x.device.type, device)

    def test_cpu_decode_matches_training_fk(self):
        self.assert_decode_matches_training_fk('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_decode_matches_training_fk(self):
        self.assert_decode_matches_training_fk('cuda')

if __name__ == '__main__':
    torch.set_num_threads(8)
    unittest.main()
