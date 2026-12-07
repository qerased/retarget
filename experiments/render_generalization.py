"""Render motion.npz in a result directory; output frames play at input fps / 2.

Usage: python experiments/render_generalization.py RESULT_DIRECTORY
Only NumPy and Matplotlib are required. config.json/report.json are not required.
Coordinates are Y-up, with joint zero the root. No motion is smoothed or aligned
individually: all panels follow the SOURCE root in XZ with one fixed scale.
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection


COLORS = ("#55c7ef", "#76df9b", "#ffbd69")
LABELS = ("SOURCE", "RECONSTRUCTION", "RETARGET")
CAPTION = "HELD-OUT from our fine-tuning; pretraining overlap unknown"


def load_motion(directory):
    """Validate numeric arrays without loading pickled objects."""
    keys = ("source", "reconstruction", "retargeted", "target_rest",
            "source_parents", "target_parents", "fps")
    with np.load(directory / "motion.npz", allow_pickle=False) as archive:
        missing = set(keys) - set(archive.files)
        if missing:
            raise ValueError(f"motion.npz missing keys: {sorted(missing)}")
        data = {key: archive[key].copy() for key in keys}
    fps = data["fps"]
    if fps.size != 1 or not np.isfinite(fps).all() or float(fps.item()) <= 0:
        raise ValueError("fps must be one finite positive number")
    data["fps"] = float(fps.item())
    for key in keys[:4]:
        a = np.asarray(data[key], dtype=float)
        if key == "target_rest" and a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or a.shape[-1] != 3 or not all(a.shape):
            raise ValueError(f"{key} must have shape (frames, joints, 3)")
        if not np.isfinite(a).all():
            raise ValueError(f"{key} contains nonfinite coordinates")
        data[key] = a
    frames, joints, _ = data["source"].shape
    if data["reconstruction"].shape != data["source"].shape:
        raise ValueError("reconstruction must match source shape")
    target_joints = data["retargeted"].shape[1]
    if data["retargeted"].shape[0] != frames:
        raise ValueError("retargeted must have the same frame count as source")
    if data["target_rest"].shape not in ((1, target_joints, 3), (frames, target_joints, 3)):
        raise ValueError("target_rest must have one or source-count frames and target joints")
    for key, count in (("source_parents", joints), ("target_parents", target_joints)):
        parents = data[key]
        if parents.shape != (count,) or not np.issubdtype(parents.dtype, np.integer):
            raise ValueError(f"{key} must be an integer vector of length {count}")
        if parents[0] != -1 or np.any(parents[1:] < 0) or np.any(parents >= count):
            raise ValueError(f"{key} must have a single root at index zero")
        for joint in range(1, count):
            seen = set()
            while joint != 0:
                if joint in seen:
                    raise ValueError(f"{key} contains a cycle")
                seen.add(joint)
                joint = int(parents[joint])
    return data


def render(directory):
    data = load_motion(directory)
    source = data["source"]
    fps = data["fps"]
    sequences = [data[key] for key in ("source", "reconstruction", "retargeted")]
    time = np.arange(len(source)) / fps
    # Absolute trajectories are deliberately plotted before any display transforms.
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for component, ax in enumerate(axes):
        for seq, color, label, style in zip(sequences, COLORS, LABELS, ("-", "--", ":")):
            ax.plot(time, seq[:, 0, component], color=color, linestyle=style, label=label)
        ax.set_ylabel(f"{'XYZ'[component]} (model units)")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Absolute root trajectories — no alignment\n" + CAPTION)
    fig.savefig(directory / "trajectory.png", dpi=160)
    plt.close(fig)

    floor = float(np.percentile(source[:, :, 1].min(axis=1), 5))
    translation = source[:, 0:1, :].copy()
    translation[:, :, 1] = floor
    displayed = [seq - translation for seq in sequences]
    # Only actual motions determine the shared bounds. The validated static
    # target_rest is retained in data but is not displayed or camera-transformed.
    points = np.concatenate([seq.reshape(-1, 3) for seq in displayed])
    span = max(float(np.ptp(points, axis=0).max()), .01)
    radius = max(float(np.abs(points[:, [0, 2]]).max()) + .05 * span, .1 * span)
    low = min(0., float(points[:, 1].min())) - .05 * span
    high = max(0., float(points[:, 1].max())) + .05 * span
    frames_dir = directory / "frames"
    frames_dir.mkdir(exist_ok=True)
    # Prevent stale numbered frames from a previous, longer render entering videos.
    for path in frames_dir.glob("*.png"):
        if path.stem.isdigit():
            path.unlink()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#101727")
    fig.text(.04, .94, "LEARNABLE FLATTENING · GENERALIZATION", color="white", fontsize=20)
    fig.text(.04, .89, CAPTION, color="#b4c3d6", fontsize=12)
    artists = []
    for panel, (title, color) in enumerate(zip(LABELS, COLORS)):
        ax = fig.add_axes([.02 + panel * .325, .21, .31, .62], projection="3d", facecolor="#101727")
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=(low, high))
        ax.set_box_aspect((2 * radius, 2 * radius, high - low))
        ax.view_init(elev=15, azim=-65)
        ax.set_axis_off()
        ax.set_title(title, color=color, fontsize=12)
        for value in np.linspace(-radius, radius, 7):
            ax.plot([-radius, radius], [value, value], [0, 0], color="#31415a", lw=.6)
            ax.plot([value, value], [-radius, radius], [0, 0], color="#31415a", lw=.6)
        parents = data["target_parents" if panel == 2 else "source_parents"]
        edges = np.array([(int(p), i) for i, p in enumerate(parents) if p >= 0], dtype=int).reshape(-1, 2)
        line = Line3DCollection([], colors=color, linewidths=3)
        ghost = Line3DCollection([], colors="#a1adc3", linewidths=1, alpha=.3)
        ax.add_collection3d(line, autolim=False)
        ax.add_collection3d(ghost, autolim=False)
        artists.append((line, ghost, edges))
    fig.text(.04, .155, "Target: synthetic altered humanoid · no retarget ground truth", color="white", fontsize=11)
    fig.text(.04, .11, "Shared scale; all cameras follow SOURCE XZ root; source ground shift for all; no smoothing.", color="#b4c3d6", fontsize=10)
    fig.text(.04, .065, "Gray: source in reconstruction panel. Static target rest pose is not displayed.", color="#9aacc2", fontsize=9)
    stamp = fig.text(.79, .845, "", color="#b4c3d6", fontsize=10)
    indices = range(0, len(source), 2)
    try:
        for output_frame, frame in enumerate(indices):
            stamp.set_text(f"{frame / fps:.2f} / {len(source) / fps:.2f} s")
            for panel, (line, ghost, edges) in enumerate(artists):
                xyz = displayed[panel][frame][:, [0, 2, 1]]
                line.set_segments(xyz[edges])
                if panel == 1:
                    xyz = displayed[0][frame][:, [0, 2, 1]]
                    ghost.set_segments(xyz[edges])
            path = frames_dir / f"{output_frame:05d}.png"
            fig.savefig(path, facecolor=fig.get_facecolor())
            if output_frame == len(indices) // 2:
                shutil.copyfile(path, directory / "preview.png")
    finally:
        plt.close(fig)
    return {"frames": len(indices), "video_fps": fps / 2,
            "frames_directory": str(frames_dir), "preview": str(directory / "preview.png"),
            "trajectory": str(directory / "trajectory.png")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing motion.npz")
    args = parser.parse_args()
    print(json.dumps(render(args.directory)))


if __name__ == "__main__":
    main()
