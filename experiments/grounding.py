"""Optional human-only height alignment, separate from raw neural predictions.

This is NOT IK or foot locking. Coordinates must share units, world frame and
Y-up convention; frames must be synchronized at the same constant fps. H is the
positive source rest height in those units. Foot selection is case-sensitive:
source names containing ``Foot`` or ``Toes``; correspondence requires an exact
target name match. This naming heuristic is explicitly human-only.

Ground is the linear 5th percentile of the flattened (time, source-foot-joint)
Y array, including source feet absent from the target. Each frame/joint pair
gets equal weight. Contacts require (source_y - ground) <= .03 H and source
3D speed <= .2 H/s. Speeds use np.gradient with dt=1/fps, central differences
inside and first-order one-sided differences at both boundaries. A single
frame cannot establish speed and therefore cannot establish a contact.

The median of (ground - target_y) over matched source-contact pairs supplies
ONE constant vertical translation for the entire target. It preserves bone
vectors, rotations (which are not inputs here), velocities and differences
between flight heights, up to floating-point rounding. Contact detection is a
heuristic: flat stationary ground and usable source foot trajectories are
assumed. This alignment neither repairs sliding nor proves physical contact.
"""
import numpy as np


def _positions(value, label):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError("positions must be real numeric values")
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite real (T, J, 3) array") from exc
    if (array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1
            or not np.isfinite(array).all()):
        raise ValueError(f"{label} must be a nonempty finite (T, J, 3) array")
    return array


def _names(value, joint_count, label):
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of unique joint names")
    try:
        names = list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of unique joint names") from exc
    if (len(names) != joint_count or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"{label} must contain one unique nonempty string per joint")
    return names


def _positive_scalar(value, label):
    if np.ndim(value) != 0 or isinstance(value, (str, bytes, bool, complex)):
        raise ValueError(f"{label} must be a positive finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a positive finite scalar") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite scalar")
    return result


def _clearance(values):
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "min": float(np.min(values)), "max": float(np.max(values)),
            "mean_abs": float(np.mean(np.abs(values)))}


def ground_motion(source_positions, target_positions, source_names, target_names,
                  fps, source_height):
    """Return (new float64 target positions, JSON-compatible diagnostics).

    Neither input is mutated. Clearance statistics are signed Y distances from
    estimated ground, pooled over the SAME matched source-contact pairs before
    and after correction. Contact count counts frame/joint pairs, not frames.
    ``foot_speed_max_change`` compares all matched target feet at all frames;
    it is None when speed cannot be evaluated. Missing contact statistics are
    None, not zero. No reliable contacts means an unchanged copy and delta=0.
    """
    source = _positions(source_positions, "source_positions")
    target = _positions(target_positions, "target_positions")
    if source.shape[0] != target.shape[0]:
        raise ValueError("source and target must have the same number of frames")
    source_names = _names(source_names, source.shape[1], "source_names")
    target_names = _names(target_names, target.shape[1], "target_names")
    fps = _positive_scalar(fps, "fps")
    height = _positive_scalar(source_height, "source_height")
    feet = [i for i, name in enumerate(source_names) if "Foot" in name or "Toes" in name]
    target_lookup = {name: i for i, name in enumerate(target_names)}
    matched = [i for i in feet if source_names[i] in target_lookup]
    target_feet = [target_lookup[source_names[i]] for i in matched]
    corrected = target.copy()
    ground = float(np.percentile(source[:, feet, 1], 5, method="linear")) if feet else None
    info = {
        "status": "no_matching_feet", "delta_y": 0., "ground_y": ground,
        "contact_count": 0, "matched_foot_names": [source_names[i] for i in matched],
        "raw_ground_clearance": None, "corrected_ground_clearance": None,
        "foot_speed_max_change": None,
        "contact_height_threshold": .03 * height, "contact_speed_threshold": .2 * height,
        "assumptions": ["Human Foot/Toes names, exact cross-skeleton matches",
                        "Shared units and Y-up world frame; synchronized frames",
                        "Flat stationary ground estimated from all source foot heights",
                        "Heuristic source contacts; constant height alignment only, not IK or foot locking"],
        "ground_reduction": "linear percentile 5 over flattened time x all source Foot/Toes joints",
    }
    if not matched:
        return corrected, info
    if len(source) < 2:
        info["status"] = "insufficient_frames"
        return corrected, info
    source_speed = np.linalg.norm(np.gradient(source[:, matched], 1. / fps, axis=0), axis=-1)
    contacts = ((source[:, matched, 1] - ground <= .03 * height)
                & (source_speed <= .2 * height))
    info["contact_count"] = int(contacts.sum())
    info["foot_speed_max_change"] = 0.
    if not contacts.any():
        info["status"] = "no_reliable_contacts"
        return corrected, info
    raw_clearance = (target[:, target_feet, 1] - ground)[contacts]
    delta = float(np.median(-raw_clearance))
    corrected[:, :, 1] += delta
    raw_speed = np.linalg.norm(np.gradient(target[:, target_feet], 1. / fps, axis=0), axis=-1)
    new_speed = np.linalg.norm(np.gradient(corrected[:, target_feet], 1. / fps, axis=0), axis=-1)
    info.update(status="aligned", delta_y=delta,
                raw_ground_clearance=_clearance(raw_clearance),
                corrected_ground_clearance=_clearance((corrected[:, target_feet, 1] - ground)[contacts]),
                foot_speed_max_change=float(np.max(np.abs(new_speed - raw_speed))))
    return corrected, info
