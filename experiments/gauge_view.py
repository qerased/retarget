"""Model-facing views of a rig under a change of joint coordinate frames.

Gauge rotations preserve bone lengths, topology and world motion. They do NOT
simulate new species or changed bone lengths. Inputs/outputs retain checkpoint
row-input / column-output conventions; original Batch metadata is not mutated.
"""
from typing import NamedTuple
import torch
from retarget.utils.Quaternions import d6_2_rotmat

class GaugeView(NamedTuple):
    x: torch.Tensor
    pos: torch.Tensor
    offsets: torch.Tensor
    target_d6: torch.Tensor

def gauge_view(batch, parents, gauge):
    parents=torch.as_tensor(parents,dtype=torch.long,device=batch.x.device)
    j=len(parents);n=batch.x.shape[0]
    if n%j or gauge.shape!=(j,3,3) or int(parents[0])!=-1:
        raise ValueError('Uniform root-first rig and one proper rotation per joint required')
    b=n//j
    physical=d6_2_rotmat(batch.x[:,:6]).transpose(-1,-2).reshape(b,j,3,3)
    parent_frames=gauge[parents.clamp(min=0)].clone();parent_frames[0]=torch.eye(3,device=gauge.device,dtype=gauge.dtype)
    rotations=parent_frames[None]@physical@gauge.transpose(-1,-2)[None]
    offsets=(parent_frames[None]@batch.offsets.reshape(b,j,3,1)).squeeze(-1)
    positions=[torch.zeros_like(offsets[:,0])]
    for i in range(1,j):
        parent=int(parents[i])
        if not 0<=parent<i:raise ValueError('Parents must precede children')
        positions.append(positions[parent]+offsets[:,i])
    x=batch.x.clone();x[:,:6]=rotations[...,:2,:].reshape(n,6)
    target=rotations.transpose(-1,-2)[...,:2,:].reshape(b,j,6)
    return GaugeView(x,torch.stack(positions,dim=1).reshape(n,3),offsets.reshape(n,3),target)
