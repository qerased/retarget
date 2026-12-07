"""Generic BVH adapter: no human-name filtering, axis inference or grounding.

Uses bvhio 1.5.4 channel semantics: a translation channel REPLACES the matching
OFFSET component; components without a channel retain OFFSET. Root translation
is thus already resolved by bvhio, is folded into trajectory, and is not added
twice. Constant non-root translations are baked into offsets; animated ones
are rejected across the whole clip, even when requesting a short slice.

Normalization divides every length/translation by the largest XYZ extent of
the zero-local-rotation rest pose of named joints (End Sites excluded). It does
not alter axes, rotations, timing, ground height or initial XZ position. A global
orientation change, if needed, must be an explicit separate operation.
"""
from pathlib import Path
import numbers

import bvhio
import numpy as np


def load_animal_bvh(path, start=0, frames=None, normalize=True):
    """Return ``(Animation, names, dt, audit)`` for a contiguous frame slice.

    ``start`` is zero-based; ``frames=None`` selects the remainder. Bounds must
    fit the file exactly (no silent truncation). One-frame clips are supported.
    bvhio parses the full file; slicing bounds the returned motion and FK audit,
    not parser memory. All joint names are retained in parent-first DFS order.
    Audit includes a bvhio-hierarchy FK comparison in output coordinates.
    """
    if isinstance(start, bool) or not isinstance(start, numbers.Integral) or start < 0:
        raise ValueError("start must be a nonnegative integer")
    if frames is not None and (isinstance(frames, bool) or not isinstance(frames, numbers.Integral) or frames < 1):
        raise ValueError("frames must be a positive integer or None")
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be boolean")
    path = Path(path)
    # Validate channels before bvhio, which silently ignores unknown channels.
    # Validate rows before parsing, since its EOF reader can loop on truncation.
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines or lines[0] != "HIERARCHY" or "MOTION" not in lines:
        raise ValueError("Expected BVH HIERARCHY and MOTION sections")
    motion = lines.index("MOTION")
    header = lines[:motion]
    if header.count("{") != header.count("}"):
        raise ValueError("Unbalanced BVH hierarchy")
    allowed = {axis + kind for axis in "XYZ" for kind in ("position", "rotation")}
    channel_count = 0
    for line in header:
        tokens = line.split()
        if tokens[0] == "CHANNELS":
            channels = tokens[2:]
            if (len(tokens) < 2 or int(tokens[1]) != len(channels)
                    or len(channels) != len(set(channels)) or not set(channels) <= allowed):
                raise ValueError("Unsupported/duplicate BVH channels (scale is not supported)")
            channel_count += len(channels)
        elif tokens[0] == "OFFSET":
            if len(tokens) != 4 or not np.isfinite(np.array(tokens[1:], dtype=float)).all():
                raise ValueError("Offsets must be finite XYZ vectors")
    try:
        count_line, time_line = lines[motion+1:motion+3]
        if not count_line.startswith("Frames:") or not time_line.startswith("Frame Time:"):
            raise ValueError("Invalid motion header")
        count = int(count_line.split(":", 1)[1])
        dt = float(time_line.split(":", 1)[1])
        rows = lines[motion+3:]
        if count < 1 or len(rows) != count or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid frame count or frame time")
        for row in rows:
            values = np.array(row.split(), dtype=float)
            if len(values) != channel_count or not np.isfinite(values).all():
                raise ValueError("Invalid motion row length or nonfinite values")
    except (ValueError, IndexError) as exc:
        raise ValueError("Invalid BVH motion data") from exc
    end = count if frames is None else start + frames
    if start >= count or end > count:
        raise ValueError("Requested frame slice exceeds BVH frame count")
    parsed = bvhio.readAsBvh(str(path))
    joints, parents = [], []
    def visit(joint, parent):
        index = len(joints)
        joints.append(joint)
        parents.append(parent)
        for child in joint.Children:
            visit(child, index)
    visit(parsed.Root, -1)
    names = [joint.Name for joint in joints]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate joint names are ambiguous")
    offsets = np.array([list(joint.Offset) for joint in joints], dtype=float)
    rotations = np.empty((end-start, len(joints), 4), dtype=float)
    root_positions = None
    baked = []
    for j, joint in enumerate(joints):
        positions = np.array([list(key.Position) for key in joint.Keyframes], dtype=float)
        if len(positions) != count:
            raise ValueError("Joint frame count mismatch")
        if any(not np.allclose(list(key.Scale), [1,1,1], atol=1e-7, rtol=0) for key in joint.Keyframes):
            raise ValueError("Joint scaling is unsupported")
        if j == 0:
            root_positions = positions[start:end].copy()
            offsets[0] = 0.  # Animation FK receives world root trajectory separately.
        else:
            if not np.allclose(positions, positions[:1], atol=1e-7, rtol=0):
                raise ValueError(f"Animated non-root translation: {joint.Name}")
            offsets[j] = positions[0]
            if any(channel.endswith("position") for channel in joint.Channels):
                baked.append(joint.Name)
        for t, key in enumerate(joint.Keyframes[start:end]):
            q = key.Rotation
            rotations[t,j] = [q.w, q.x, q.y, q.z]
    rest = np.zeros_like(offsets)
    for j in range(1, len(joints)):
        rest[j] = rest[parents[j]] + offsets[j]
    extent = float(np.ptp(rest, axis=0).max())
    if normalize and extent <= 0:
        raise ValueError("Cannot normalize a zero-extent skeleton")
    scale = 1. / extent if normalize else 1.
    from retarget.utils.Animation import Animation
    from retarget.utils.Quaternions import Quaternions
    positions = np.zeros((end-start, len(joints), 3))
    positions[:,0] = root_positions * scale
    anim = Animation(Quaternions(rotations), positions, Quaternions.id(len(joints)).qs,
                     offsets * scale, np.array(parents), ground_feet=False)
    # bvhio hierarchy computes FK in its own bone-oriented coordinate frames.
    hierarchy = bvhio.convertBvhToHierarchy(parsed.Root)
    layout = hierarchy.layout()
    reference = []
    for frame in range(start, end):
        hierarchy.loadPose(frame, recursive=True)
        reference.append([list(joint.PositionWorld) for joint, _, _ in layout])
    reference = np.asarray(reference) * scale
    error = float(np.max(np.abs(anim.positions-reference)))
    if not np.isfinite(anim.positions).all() or not np.allclose(anim.positions, reference, atol=2e-5, rtol=2e-5):
        raise ValueError(f"bvhio FK parity check failed (max error {error})")
    audit = {"parser": "bvhio", "source": str(path), "total_frames": count,
             "start": int(start), "frames": int(end-start), "joint_count": len(joints),
             "scale": scale, "raw_rest_extent_max": extent, "normalized": bool(normalize),
             "fk_max_abs_error": error, "constant_translation_baked": baked,
             "root_offset_raw": list(map(float, parsed.Root.Offset)),
             "root_translation_convention": "bvhio resolved channel components; root offset zero in Animation",
             "axes": "unchanged; assumes Y-up", "xz_centered": False,
             "end_sites": "excluded", "quaternion_order": "wxyz",
             "normalization": "1/max(ptp(rest_named_joints, axis=0)); uniform XYZ",
             "contacts": "Animation heuristic only; not animal contact ground truth"}
    return anim, names, dt, audit
