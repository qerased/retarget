import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from retarget.utils.Animation import Animation
from retarget.utils.Quaternions import Quaternions
from experiments.rig_variants import gauge_animation,insert_helper,scale_offsets

class RigVariantsTests(unittest.TestCase):
 def setUp(self):
  self.names=['Hips','Spine','Spine1','Paw','Tail']
  q=Rotation.random(20,random_state=51).as_quat()[:,[3,0,1,2]].reshape(4,5,4)
  pos=np.zeros((4,5,3));pos[:,0]=np.arange(12).reshape(4,3)/10
  self.a=Animation(Quaternions(q),pos,Quaternions.id(5).qs,np.array([[0,0,0],[.1,0,0],[.2,.1,0],[0,-.2,0],[0,0,-.3]]),np.array([-1,0,1,2,0]))
 def test_gauge_exact_and_inverse(self):
  axes=np.random.default_rng(42).normal(size=(5,3));axes/=np.linalg.norm(axes,axis=1,keepdims=True)
  for deg in [0,5,15,30]:
   g=gauge_animation(self.a,axes,deg);np.testing.assert_allclose(g.positions,self.a.positions,atol=1e-12)
   back=gauge_animation(g,axes,-deg);np.testing.assert_allclose(back.offsets,self.a.offsets,atol=1e-12);np.testing.assert_allclose(back.rotations.transforms(),self.a.rotations.transforms(),atol=1e-12)
 def test_both_helper_types_preserve_original_world_motion(self):
  for kind in ['root','spine']:
   a,n,mapping=insert_helper(self.a,self.names,kind);np.testing.assert_allclose(a.positions[:,mapping],self.a.positions,atol=1e-12)
   self.assertEqual(len(n),6);self.assertEqual([n[i] for i in mapping],self.names)
   self.assertTrue(all(p<i for i,p in enumerate(a.parents)))
   helper=next(i for i,s in enumerate(n) if s.startswith('__fixed'))
   np.testing.assert_allclose(a.rotations.transforms()[:,helper],np.tile(np.eye(3),(4,1,1)),atol=1e-12)
 def test_scaling_only_selected_offsets_and_no_renormalization(self):
  before=self.a.offsets.copy();a=scale_offsets(self.a,self.names,['Paw'],1.2)
  expected=before.copy();expected[3]*=1.2;np.testing.assert_allclose(a.offsets,expected)
  np.testing.assert_allclose(self.a.offsets,before);np.testing.assert_allclose(a.positions[:,0],self.a.positions[:,0]);np.testing.assert_allclose(a.rotations.transforms(),self.a.rotations.transforms(),atol=1e-12)

if __name__=='__main__':unittest.main()
