"""Dog21 paw diagnostics; geometric proxies, not contact or naturalness truth.

Both motions must share a Y-up world frame, length units, frame times and floor.
Only the four explicitly named paws below participate, even with helper joints.
Ground is the linear 5th percentile over ALL source time/paw Y samples flattened
together. Source support uses height above that ground <= .03*scale and 3D speed
<= .2*scale/second. np.gradient uses central interior differences and first-order
one-sided endpoint differences with spacing dt (seconds).

Target horizontal speed is evaluated on those same source-support samples.
Penetration uses all target time/paw samples, regardless of inferred support.
No input is modified and no alignment, IK or foot locking is performed.
"""
import numpy as np

PAW_NAMES = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")


def _paws(world, names, label):
    raw = np.asarray(world)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{label} must contain real numeric positions")
    world = np.asarray(raw, dtype=np.float64)
    if (world.ndim != 3 or world.shape[0] < 2 or world.shape[2] != 3
            or not np.isfinite(world).all()):
        raise ValueError(f"{label} must be finite (T,J,3) with T>=2")
    if isinstance(names, (str, bytes)):
        raise ValueError(f"{label} names must be a sequence")
    try:
        names = list(names)
    except TypeError as exc:
        raise ValueError(f"{label} names must be a sequence") from exc
    if (len(names) != world.shape[1] or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"{label} requires one unique nonempty name per joint")
    missing = [name for name in PAW_NAMES if name not in names]
    if missing:
        raise ValueError(f"{label} is missing dog21 paws: {missing}")
    return world[:, [names.index(name) for name in PAW_NAMES], :]


def _positive(value, label):
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a positive finite real scalar")
    result = float(raw)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite real scalar")
    return result


def _speed_stats(values):
    return {"mean_percent_scale_per_s": float(np.mean(values)) if values.size else None,
            "p95_percent_scale_per_s": float(np.percentile(values, 95, method="linear")) if values.size else None}


def contact_diagnostics(source_world, target_world, source_names, target_names, dt, scale):
    """Return a JSON-compatible dict; counts are frame/paw pairs, not frames.

    ``scale`` is a positive reference LENGTH in the same units as positions,
    not a normalization multiplier. Speed values are 100*speed/scale (%scale/s).
    Depths and ground are in input length units. ``mean_positive_depth`` averages
    strictly penetrating samples only (0 if none); ``mean_clipped_depth_all_samples``
    averages max(ground-target_y,0) over ALL time/paw samples. The penetration
    fraction uses the strict condition target_y < ground-.005*scale. Speed stats
    are None when there is no corresponding source support; penetration remains
    measurable in that case. Neither support nor floor estimates are ground truth.
    """
    source = _paws(source_world, source_names, "source")
    target = _paws(target_world, target_names, "target")
    if len(source) != len(target):
        raise ValueError("Source and target must have equal frame counts")
    dt = _positive(dt, "dt")
    scale = _positive(scale, "scale")
    ground = float(np.percentile(source[:, :, 1], 5, method="linear"))
    source_speed = np.linalg.norm(np.gradient(source, dt, axis=0), axis=-1)
    support = ((source[:, :, 1] - ground <= .03*scale) & (source_speed <= .2*scale))
    target_speed = np.linalg.norm(np.gradient(target[:, :, [0, 2]], dt, axis=0), axis=-1)
    target_speed = target_speed / scale * 100.
    depth = np.maximum(ground-target[:, :, 1], 0.)
    positive = depth[depth > 0]
    count = int(support.sum())
    return {
        "status": "source_support_found" if count else "no_source_support",
        "paw_names": list(PAW_NAMES), "frames": len(source), "dt": dt, "scale": scale,
        "ground_y": ground,
        "ground_reduction": "linear percentile 5 over flattened source time x four paw Y values",
        "thresholds": {"source_support_height": .03*scale,
                       "source_support_speed": .2*scale, "penetration_tolerance": .005*scale},
        "contact_count_total": count,
        "contact_count_per_foot": {name: int(support[:, j].sum()) for j, name in enumerate(PAW_NAMES)},
        "target_horizontal_speed_on_source_contacts": _speed_stats(target_speed[support]),
        "target_horizontal_speed_per_foot": {
            name: _speed_stats(target_speed[:, j][support[:, j]]) for j, name in enumerate(PAW_NAMES)},
        "penetration": {"max_depth": float(depth.max()),
                        "mean_positive_depth": float(positive.mean()) if positive.size else 0.,
                        "mean_clipped_depth_all_samples": float(depth.mean()),
                        "fraction_below_tolerance": float(np.mean(target[:, :, 1] < ground-.005*scale))},
        "units": {"ground_and_depth_and_height_and_scale": "input length units",
                  "dt": "seconds", "source_support_speed_threshold": "input length units/second",
                  "target_horizontal_speed": "%scale/second", "fraction": "0..1",
                  "contact_counts": "frame/paw pairs"},
        "assumptions": ["Exact four dog21 paw names; no generic human-foot heuristic",
                        "Shared Y-up world frame, floor and length units; synchronized frames",
                        "Support is a source-derived geometric proxy, not ground-truth contact",
                        "These diagnostics do not establish naturalness or physical plausibility"],
    }
