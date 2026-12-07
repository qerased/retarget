"""Render generic animal motion comparisons with NumPy and Matplotlib.

Usage: python experiments/render_animals.py CASE_DIRECTORY
Input: motion.npz and optional report.json. Output: frames/*.png at fps / 2,
preview.png (middle rendered frame), and trajectory.png (absolute root motion).
Coordinates are Y-up; joint zero is the root. No inference or normalization is
performed here. By default all panels use one source-XZ camera, scale and floor.
--root-relative writes a supplemental morphology view to pose_only/: each
sequence loses its own XYZ root trajectory. Original artifacts are untouched.
"""

import argparse
import json
from pathlib import Path
import shutil
import textwrap

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection


COLORS = ("#55c7ef", "#76df9b", "#ffbd69")
MOTIONS = ("source", "reconstruction", "retargeted")
DISCLAIMER = "Retarget: no paired ground truth. Contacts are not enforced or validated; no footlocking."


def load_motion(directory):
    """Validate finite real motions and rooted trees with arbitrary joint counts."""
    required = (*MOTIONS, "source_parents", "target_parents", "fps")
    with np.load(Path(directory) / "motion.npz", allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"motion.npz missing keys: {sorted(missing)}")
        keys = (*required, "target_rest") if "target_rest" in archive else required
        data = {key: archive[key].copy() for key in keys}
    for key in (*MOTIONS, "fps", *(("target_rest",) if "target_rest" in data else ())):
        array = data[key]
        if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"{key} must contain finite real numbers")
        data[key] = array.astype(float)
    fps = data["fps"]
    if fps.size != 1 or float(fps.item()) <= 0:
        raise ValueError("fps must be one finite positive number")
    data["fps"] = float(fps.item())
    for key in MOTIONS:
        array = data[key]
        if array.ndim != 3 or array.shape[-1] != 3 or not all(array.shape):
            raise ValueError(f"{key} must have nonempty shape (T, J, 3)")
    frames, source_joints, _ = data["source"].shape
    target_joints = data["retargeted"].shape[1]
    if data["reconstruction"].shape != data["source"].shape:
        raise ValueError("reconstruction must match source shape")
    if len(data["retargeted"]) != frames:
        raise ValueError("retargeted must have the same frame count as source")
    if "target_rest" in data and data["target_rest"].shape != (1, target_joints, 3):
        raise ValueError("target_rest must have shape (1, target joint count, 3)")
    for key, count in (("source_parents", source_joints), ("target_parents", target_joints)):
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


def load_metadata(directory):
    path = Path(directory) / "report.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(report, dict):
        raise ValueError("report.json must contain an object")

    def compact(key, default="", width=120):
        value = report.get(key)
        if value is None:
            value = default
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return textwrap.shorten(" ".join(value.split()), width=width, placeholder="...")

    source = compact("source_label", "Source", 32)
    target = compact("target_label", "Target", 32)
    labels = (f"SOURCE · {source}", "SELF RECONSTRUCTION", f"{source} → {target}")
    model = compact("model_label", "Model unspecified", 100)
    details = []
    for key in ("normalization", "note"):
        value = compact(key, width=145)
        if value:
            details.append(f"{key.capitalize()}: {value}")
    return labels, model, details


def render(directory, root_relative=False):
    directory = Path(directory)
    data = load_motion(directory)
    labels, model, details = load_metadata(directory)
    source, fps = data["source"], data["fps"]
    sequences = [data[key] for key in MOTIONS]
    floor = float(np.percentile(source[:, :, 1].min(axis=1), 5))
    if not root_relative:
        # Absolute diagnostics preserve prediction offsets, independently of camera.
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        try:
            time = np.arange(len(source)) / fps
            for seq, color, label, style in zip(sequences, COLORS, labels, ("-", "--", ":")):
                axes[0].plot(time, seq[:, 0, 1], color=color, linestyle=style, label=label)
                axes[1].plot(seq[:, 0, 0], seq[:, 0, 2], color=color, linestyle=style, label=label)
            axes[0].axhline(floor, color="#555555", lw=.8, label="Source-derived floor")
            axes[0].set(xlabel="Time (s)", ylabel="Absolute root Y (input units)")
            axes[1].set(xlabel="Absolute root X (input units)", ylabel="Absolute root Z (input units)")
            axes[1].set_aspect("equal", adjustable="datalim")
            for ax in axes:
                ax.grid(alpha=.2)
            axes[0].legend(fontsize=8)
            fig.suptitle(f"Absolute root trajectories · {model}\n{DISCLAIMER}", fontsize=10)
            fig.savefig(directory / "trajectory.png", dpi=150)
        finally:
            plt.close(fig)

    output_directory = directory / "pose_only" if root_relative else directory
    if root_relative:
        # Explicitly discard each sequence's own full XYZ root trajectory.
        displayed = [seq - seq[:, 0:1, :] for seq in sequences]
        floor = float(np.percentile(displayed[0][:, :, 1].min(axis=1), 5))
        # One shared source-pose reference plane, not physical ground/contact.
        displayed = [seq - np.array([0., floor, 0.]) for seq in displayed]
    else:
        translation = source[:, 0:1, :].copy()
        translation[:, :, 1] = floor
        displayed = [seq - translation for seq in sequences]
    # One fixed set of bounds for all motions and all frames; rest is not shown.
    points = np.concatenate([seq.reshape(-1, 3) for seq in displayed])
    span = max(float(np.ptp(points, axis=0).max()), .01)
    radius = max(float(np.abs(points[:, [0, 2]]).max()) + .05 * span, .1 * span)
    low = min(0., float(points[:, 1].min())) - .05 * span
    high = max(0., float(points[:, 1].max())) + .05 * span
    frames_dir = output_directory / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for path in frames_dir.glob("*.png"):
        if path.stem.isdigit():
            path.unlink()
    fig = plt.figure(figsize=(14.4, 8.1), dpi=100, facecolor="#101727")
    indices = range(0, len(source), 2)
    try:
        heading = "ROOT-RELATIVE / TRAJECTORY ERRORS REMOVED" if root_relative else "ANIMAL MOTION · RECONSTRUCTION / RETARGET"
        fig.text(.035, .95, heading, color="white", fontsize=20)
        fig.text(.035, .905, model, color="#b4c3d6", fontsize=11)
        for i, detail in enumerate(details):
            fig.text(.035, .875 - i * .025, detail, color="#9aacc2", fontsize=9)
        artists = []
        for panel, (title, color) in enumerate(zip(labels, COLORS)):
            ax = fig.add_axes([.015 + panel * .33, .22, .32, .55], projection="3d", facecolor="#101727")
            ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=(low, high))
            ax.set_box_aspect((2 * radius, 2 * radius, high - low))
            ax.view_init(elev=15, azim=-65)
            ax.set_axis_off()
            ax.set_title(textwrap.fill(title, 40), color=color, fontsize=11)
            for value in np.linspace(-radius, radius, 7):
                ax.plot([-radius, radius], [value, value], [0, 0], color="#31415a", lw=.6)
                ax.plot([value, value], [-radius, radius], [0, 0], color="#31415a", lw=.6)
            parents = data["target_parents" if panel == 2 else "source_parents"]
            edges = np.array([(int(p), i) for i, p in enumerate(parents) if p >= 0], dtype=int).reshape(-1, 2)
            line = Line3DCollection([], colors=color, linewidths=3)
            ax.add_collection3d(line, autolim=False)
            # Markers also keep valid one-joint rigs visible.
            markers, = ax.plot([], [], [], linestyle="none", marker="o", markersize=2.5, color=color)
            artists.append((line, markers, edges))
        fig.text(.035, .17, DISCLAIMER, color="white", fontsize=11)
        camera_note = (
            "Supplemental morphology only: each sequence's own XYZ root removed; shared scale and source-pose reference plane."
            if root_relative else
            "Shared scale / SOURCE XZ camera / source-derived floor for all. Predictions are not separately centered."
        )
        coordinates_note = (
            "Independent root centering hides trajectory errors. Grid is not physical ground. See original absolute trajectory.png."
            if root_relative else
            "Input coordinates preserved; no alignment, smoothing or contact correction is applied by this renderer."
        )
        fig.text(.035, .125, camera_note, color="#b4c3d6", fontsize=10)
        fig.text(.035, .08, coordinates_note, color="#9aacc2", fontsize=10)
        stamp = fig.text(.035, .035, "", color="#b4c3d6", fontsize=10)
        for output_frame, frame in enumerate(indices):
            plane_label = "source-pose reference Y" if root_relative else "source floor Y"
            stamp.set_text(f"Time {frame / fps:.3f} s | frame {frame} | playback {fps / 2:g} fps | {plane_label}={floor:.6g}")
            for seq, (line, markers, edges) in zip(displayed, artists):
                xyz = seq[frame][:, [0, 2, 1]]
                line.set_segments(xyz[edges])
                markers.set_data_3d(xyz[:, 0], xyz[:, 1], xyz[:, 2])
            path = frames_dir / f"{output_frame:05d}.png"
            fig.savefig(path, facecolor=fig.get_facecolor())
            if output_frame == len(indices) // 2:
                shutil.copyfile(path, output_directory / "preview.png")
    finally:
        plt.close(fig)
    return {"frames": len(indices), "video_fps": fps / 2,
            "frames_directory": str(frames_dir), "preview": str(output_directory / "preview.png"),
            "trajectory": str(directory / "trajectory.png")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Case containing motion.npz and optional report.json")
    parser.add_argument("--root-relative", action="store_true",
                        help="Supplemental pose_only/ view: remove each own XYZ root; hides trajectory errors")
    args = parser.parse_args()
    print(json.dumps(render(args.directory, root_relative=args.root_relative)))


if __name__ == "__main__":
    main()
