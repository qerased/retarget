import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch_geometric.data import Batch
from retarget.utils.Animation import Animation,fk_for_batch
from retarget.utils.Quaternions import Quaternions,d6_2_rotmat
from experiments.gauge_view import gauge_view

class GaugeViewTest(unittest.TestCase):
 def check(self,device):
  q=Rotation.random(12,random_state=8).as_quat()[:,[3,0,1,2]].reshape(3,4,4)
  parents=np.array([-1,0,0,1]);a=Animation(Quaternions(q),np.zeros((3,4,3)),Quaternions.id(4).qs,np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),parents)
  b=Batch.from_data_list(a.as_graph()).to(device);original=b.x.clone()
  A=torch.tensor(Rotation.random(4,random_state=11).as_matrix(),dtype=torch.float32,device=device)
  v=gauge_view(b,parents,A);target=b.clone();target.offsets=v.offsets;target.pos=v.pos
  fk,_=fk_for_batch(target,v.target_d6,quater=False,device=device,rotations_fmt='d6')
  torch.testing.assert_close(fk-fk[:,:1],torch.tensor(a.positions,dtype=torch.float32,device=device),atol=2e-6,rtol=2e-6)
  torch.testing.assert_close(d6_2_rotmat(v.x[:,:6]).transpose(-1,-2),d6_2_rotmat(v.target_d6).reshape(-1,3,3),atol=2e-6,rtol=2e-6)
  torch.testing.assert_close(b.x,original)
  target.x=v.x;back=gauge_view(target,parents,A.transpose(-1,-2))
  torch.testing.assert_close(back.x,b.x,atol=2e-6,rtol=2e-6);torch.testing.assert_close(back.offsets,b.offsets,atol=2e-6,rtol=2e-6)
  torch.testing.assert_close(back.pos,b.pos,atol=2e-6,rtol=2e-6)
 def test_leaf_rotation_target_is_not_observable_from_rest_positions(self):
  a=Animation(Quaternions.id((2,2)),np.zeros((2,2,3)),Quaternions.id(2).qs,np.array([[0.,0.,0.],[1.,0.,0.]]),np.array([-1,0]))
  b=Batch.from_data_list(a.as_graph());identity=torch.eye(3).repeat(2,1,1);rotated=identity.clone()
  rotated[1]=torch.tensor(Rotation.from_euler('z',20,degrees=True).as_matrix(),dtype=torch.float32)
  first=gauge_view(b,a.parents,identity);second=gauge_view(b,a.parents,rotated)
  torch.testing.assert_close(first.pos,second.pos);torch.testing.assert_close(first.offsets,second.offsets)
  r1=d6_2_rotmat(first.target_d6)[0,1];r2=d6_2_rotmat(second.target_d6)[0,1]
  angle=torch.acos(((torch.trace(r1.T@r2)-1)/2).clamp(-1,1))
  self.assertAlmostEqual(float(angle),np.deg2rad(20),places=5)

 def test_cpu(self):self.check('cpu')
 @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
 def test_cuda(self):self.check('cuda')

if __name__=='__main__':unittest.main()
