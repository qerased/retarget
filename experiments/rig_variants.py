"""Controlled morphology and FK-preserving representation changes, no learning."""
import numpy as np
from scipy.spatial.transform import Rotation
from retarget.utils.Animation import Animation
from retarget.utils.Quaternions import Quaternions

def make_animation(a, offsets, parents, matrices):
    q=Rotation.from_matrix(np.asarray(matrices).reshape(-1,3,3)).as_quat()[:,[3,0,1,2]].reshape(len(a),len(parents),4)
    positions=np.zeros((len(a),len(parents),3));positions[:,0]=a.positions[:,0]
    return Animation(Quaternions(q),positions,Quaternions.id(len(parents)).qs,np.asarray(offsets),np.asarray(parents,dtype=int))

def gauge_animation(a,axes,degrees):
    """Change joint frames; physical world positions must remain identical."""
    axes=np.asarray(axes,dtype=float)
    if axes.shape!=(len(a.parents),3) or not np.isfinite(axes).all() or not np.isfinite(degrees):raise ValueError('Invalid gauge')
    if not np.allclose(np.linalg.norm(axes,axis=1),1):raise ValueError('Gauge axes must be unit vectors')
    A=Rotation.from_rotvec(axes*np.deg2rad(degrees)).as_matrix()
    AP=A[np.maximum(a.parents,0)].copy();AP[0]=np.eye(3)
    matrices=AP[None]@a.rotations.transforms()@np.swapaxes(A,-1,-2)[None]
    offsets=(AP@a.offsets[...,None]).squeeze(-1)
    return make_animation(a,offsets,a.parents,matrices)

def insert_helper(a,names,kind):
    """Insert a prescribed identity helper; return animation/names/original-index map.

    This is exact only for the prescribed helper transform. The unconstrained
    decoder can predict nonidentity helper rotations: no DOF mask is supplied.
    """
    j=len(names)
    if len(set(names))!=j:raise ValueError('Unique names required')
    helper='__fixed_root_helper__' if kind=='root' else '__fixed_spine_helper__'
    if helper in names:raise ValueError('Helper name collision')
    if kind=='root':
        mapping=np.arange(j)+1;parents=np.r_[-1,0,a.parents[1:]+1];offsets=np.vstack([np.zeros(3),a.offsets]);offsets[1]=0
        matrices=np.concatenate([np.broadcast_to(np.eye(3),(len(a),1,3,3)),a.rotations.transforms()],axis=1)
        new_names=[helper]+list(names)
    elif kind=='spine':
        child=names.index('Spine1');parent=int(a.parents[child])
        if parent<0 or np.linalg.norm(a.offsets[child])<=0:raise ValueError('Need a nonzero nonroot Spine1 edge')
        mapping=np.arange(j)+(np.arange(j)>=child);helper_index=child
        offsets=np.insert(a.offsets,helper_index,a.offsets[child]/2,axis=0);offsets[mapping[child]]=a.offsets[child]/2
        parents=np.empty(j+1,dtype=int);parents[helper_index]=mapping[parent]
        for old in range(j):parents[mapping[old]]=helper_index if old==child else (-1 if a.parents[old]<0 else mapping[a.parents[old]])
        matrices=np.insert(a.rotations.transforms(),helper_index,np.eye(3),axis=1)
        new_names=list(names);new_names.insert(helper_index,helper)
    else:raise ValueError('kind must be root or spine')
    result=make_animation(a,offsets,parents,matrices)
    return result,new_names,mapping

def scale_offsets(a,names,selected,factor):
    if not np.isfinite(factor) or factor<=0:raise ValueError('Positive factor required')
    offsets=a.offsets.copy()
    for name in selected:
        idx=names.index(name)
        if idx==0:raise ValueError('Cannot scale root')
        offsets[idx]*=factor
    return make_animation(a,offsets,a.parents,a.rotations.transforms())
