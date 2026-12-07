"""Rotation targets must describe the same motion as position targets."""
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch_geometric.data import Batch
from retarget.augment import RestPoseAugmentor
from retarget.utils.Animation import Animation, fk_for_batch
from retarget.utils.Quaternions import Quaternions, d6_2_rotmat

class TrainingGeometry(unittest.TestCase):
    def graph(self, identity=False):
        q = Quaternions.id((12,4)) if identity else Quaternions(
            Rotation.random(48, random_state=17).as_quat()[:,[3,0,1,2]].reshape(12,4,4))
        return Animation(q, np.zeros((12,4,3)), Quaternions.id(4).qs,
                         np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
                         np.array([-1,0,0,1])).as_graph()[0]

    def assert_target_fk(self, item, rotations):
        aug=RestPoseAugmentor()
        aug.random_rotation_generator=lambda shape: rotations.clone()
        out=aug.augment_data(item)
        fk,_=fk_for_batch(Batch.from_data_list([out]),out.d6[None],
                          quater=False,device='cpu',rotations_fmt='d6')
        fk=fk-fk[:,:1]
        torch.testing.assert_close(out.position,item.position)
        torch.testing.assert_close(fk[0],out.position,atol=2e-6,rtol=2e-6)
        physical = torch.tensor(Quaternions(item.rotation.numpy()).transforms(), dtype=torch.float32)
        expected = torch.empty_like(physical)
        expected[0] = physical[0] @ rotations[0].T
        for j in range(1, len(item.parents)):
            expected[j] = rotations[item.parents[j]] @ physical[j] @ rotations[j].T
        torch.testing.assert_close(d6_2_rotmat(out.d6), expected, atol=2e-6, rtol=2e-6)
        return out

    def test_identity_gauge_preserves_physical_rotation(self):
        item=self.graph()
        out=self.assert_target_fk(item,torch.eye(3).repeat(4,1,1))
        torch.testing.assert_close(d6_2_rotmat(out.d6),
                                   torch.tensor(Quaternions(item.rotation.numpy()).transforms(),dtype=torch.float32))

    def test_nonidentity_gauge_preserves_motion(self):
        gauge=torch.eye(3).repeat(4,1,1)
        gauge[0]=torch.tensor(Rotation.from_euler('z',45,degrees=True).as_matrix(),dtype=torch.float32)
        self.assert_target_fk(self.graph(identity=True),gauge)
        gauge=torch.tensor(Rotation.random(4,random_state=11).as_matrix(),dtype=torch.float32)
        self.assert_target_fk(self.graph(),gauge)

if __name__=='__main__':
    torch.set_num_threads(8)
    unittest.main()
