"""Render DIRECTORY/motion.npz as four comparison panels (NumPy/Matplotlib).

Usage: python experiments/render_gauge_contacts.py DIRECTORY
Writes frames/*.png (play at input fps / 2), preview.png and trajectory.png.
Y is up. All cameras follow the SOURCE root in XZ at a shared fixed scale.
Grounded arrays are supplied by evaluation; this renderer never fits alignment.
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


KEYS = ("source", "baseline_raw", "augmented_raw", "augmented_grounded")
LABELS = ("SOURCE", "BASELINE RAW", "AUGMENTED RAW", "AUGMENTED + HEIGHT ALIGNMENT")
COLORS = ("#55c7ef", "#e69f00", "#cc79a7", "#009e73", "#737373")
CAVEAT = "Constant Y translation only; not IK or footlocking. Height alignment is not a geometric-model gain."


def load_motion(directory):
    """Load numeric world coordinates, validating topology and alignment claims."""
    with np.load(Path(directory) / "motion.npz", allow_pickle=False) as archive:
        required = (*KEYS, "source_parents", "target_parents", "fps")
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"motion.npz missing keys: {sorted(missing)}")
        keys = (*required, "baseline_grounded") if "baseline_grounded" in archive else required
        data = {key: archive[key].copy() for key in keys}
    fps = data["fps"]
    if fps.size != 1 or not np.isfinite(fps).all() or float(fps.item()) <= 0:
        raise ValueError("fps must be one finite positive number")
    data["fps"] = float(fps.item())
    motion_keys = (*KEYS, "baseline_grounded") if "baseline_grounded" in data else KEYS
    frames = None
    for key in motion_keys:
        array = np.asarray(data[key], dtype=float)
        joints = 21 if key == "source" else 20
        if array.ndim != 3 or array.shape[1:] != (joints, 3) or not len(array):
            raise ValueError(f"{key} must have shape (T, {joints}, 3), T > 0")
        if not np.isfinite(array).all():
            raise ValueError(f"{key} contains nonfinite coordinates")
        if frames is not None and len(array) != frames:
            raise ValueError(f"{key} must have the same frame count as source")
        frames = len(array)
        data[key] = array
    for key, count in (("source_parents", 21), ("target_parents", 20)):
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
    for prefix in ("augmented", "baseline"):
        corrected = f"{prefix}_grounded"
        if corrected not in data:
            continue
        delta = data[corrected] - data[f"{prefix}_raw"]
        expected = np.array([0., delta[0, 0, 1], 0.])
        scale = max(float(np.ptp(data["source"], axis=1).max()), 1e-6)
        if not np.allclose(delta, expected, rtol=0, atol=1e-5 * scale):
            raise ValueError(f"{corrected} must differ from raw by one constant Y translation")
    return data


def evaluation_caption(directory):
    """Do not infer held-out status from filenames or missing metadata."""
    path = Path(directory) / "report.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(report, dict):
        raise ValueError("report.json must contain an object")
    role = report.get("evaluation_role")
    normalized = str(role or "").lower().replace("-", "_").replace(" ", "_")
    if "regression" in normalized or "previously_seen" in normalized:
        caption = "REGRESSION: previously seen during development; not a new probe"
    elif "probe" in normalized or normalized in ("new", "unseen", "held_out"):
        caption = "NEW PROBE (reported evaluation role; not a pretraining holdout claim)"
    else:
        caption = "Evaluation role unspecified" if not role else f"Evaluation role: {role} (unclassified)"
    filename = report.get("file")
    if filename:
        caption += f" | {filename}"
    return caption + "\nAuthor-pretraining overlap unknown"


def render(directory):
    directory = Path(directory)
    data = load_motion(directory)
    caption = evaluation_caption(directory)
    source, fps = data["source"], data["fps"]
    sequences = [data[key] for key in KEYS]
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    reported_floor = report.get("models", {}).get("augmented", {}).get("grounding", {}).get("ground_y")
    floor = float(reported_floor) if reported_floor is not None else float(np.percentile(source[:, :, 1].min(axis=1), 5))
    # Absolute diagnostics use the supplied coordinates, never the camera transform.
    plot_keys = list(KEYS)
    plot_labels = list(LABELS)
    if "baseline_grounded" in data:
        plot_keys.append("baseline_grounded")
        plot_labels.append("BASELINE + HEIGHT ALIGNMENT")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    try:
        time = np.arange(len(source)) / fps
        for key, label, color, style in zip(plot_keys, plot_labels, COLORS, ("-", "--", "-.", ":", (0, (5, 2)))):
            root = data[key][:, 0]
            axes[0].plot(time, root[:, 1], color=color, linestyle=style, label=label)
            axes[1].plot(root[:, 0], root[:, 2], color=color, linestyle=style, label=label)
        axes[0].axhline(floor, color="black", linewidth=.8, label="Source-derived floor")
        axes[0].set(xlabel="Time (s)", ylabel="Absolute root Y (model units)")
        axes[1].set(xlabel="Absolute root X (model units)", ylabel="Absolute root Z (model units)")
        axes[1].set_aspect("equal", adjustable="datalim")
        axes[0].legend(fontsize=8)
        for ax in axes:
            ax.grid(alpha=.25)
        fig.suptitle("Absolute root trajectories: all raw and available corrected motions\n" + caption + "\n" + CAVEAT, fontsize=10)
        axes[1].set_title("Y translation leaves XZ unchanged: corrected curves overlap raw", fontsize=9)
        fig.savefig(directory / "trajectory.png", dpi=140)
    finally:
        plt.close(fig)

    translation = source[:, 0:1, :].copy()
    translation[:, :, 1] = floor
    displayed = [seq - translation for seq in sequences]
    points = np.concatenate([seq.reshape(-1, 3) for seq in displayed])
    span = max(float(np.ptp(points, axis=0).max()), .01)
    radius = max(float(np.abs(points[:, [0, 2]]).max()) + .05 * span, .1 * span)
    low = min(0., float(points[:, 1].min())) - .05 * span
    high = max(0., float(points[:, 1].max())) + .05 * span
    frames_dir = directory / "frames"
    frames_dir.mkdir(exist_ok=True)
    for path in frames_dir.glob("*.png"):
        if path.stem.isdigit():
            path.unlink()
    fig = plt.figure(figsize=(16, 8), dpi=100, facecolor="#101727")
    indices = range(0, len(source), 2)
    try:
        fig.text(.025, .95, "GAUGE AUGMENTATION / RAW VS HEIGHT ALIGNMENT", color="white", fontsize=20)
        wrapped = "\n".join(textwrap.fill(line, 145) for line in caption.splitlines())
        fig.text(.025, .91, wrapped, color="#b4c3d6", fontsize=10, va="top")
        artists = []
        for panel, (title, color) in enumerate(zip(LABELS, COLORS)):
            ax = fig.add_axes([.005 + panel * .25, .22, .245, .57], projection="3d", facecolor="#101727")
            ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=(low, high))
            ax.set_box_aspect((2 * radius, 2 * radius, high - low))
            ax.view_init(elev=15, azim=-65)
            ax.set_axis_off()
            ax.set_title(title.replace(" + ", " +\n"), color=color, fontsize=11)
            for value in np.linspace(-radius, radius, 7):
                ax.plot([-radius, radius], [value, value], [0, 0], color="#31415a", lw=.6)
                ax.plot([value, value], [-radius, radius], [0, 0], color="#31415a", lw=.6)
            parents = data["source_parents" if panel == 0 else "target_parents"]
            edges = np.array([(int(p), i) for i, p in enumerate(parents) if p >= 0])
            line = Line3DCollection([], colors=color, linewidths=3)
            ax.add_collection3d(line, autolim=False)
            artists.append((line, edges))
        dy = data["augmented_grounded"][0, 0, 1] - data["augmented_raw"][0, 0, 1]
        fig.text(.025, .17, f"Last panel: supplied constant Y translation = {dy:+.6g} model units; not IK / footlocking.", color="white", fontsize=11)
        fig.text(.025, .125, "Shared scale and SOURCE XZ camera; same source-derived floor for every panel; no separate centering.", color="#b4c3d6", fontsize=11)
        fig.text(.025, .08, "Height improvement from alignment is postprocessing, not evidence of better learned geometry.", color="#b4c3d6", fontsize=11)
        stamp = fig.text(.025, .035, "", color="#b4c3d6", fontsize=10)
        for output_frame, frame in enumerate(indices):
            stamp.set_text(f"Time {frame / fps:.3f} s | frame {frame} | playback {fps / 2:g} fps | source floor Y={floor:.6g}")
            for seq, (line, edges) in zip(displayed, artists):
                line.set_segments(seq[frame][:, [0, 2, 1]][edges])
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
    parser.add_argument("directory", type=Path, help="Directory containing motion.npz and optional report.json")
    args = parser.parse_args()
    print(json.dumps(render(args.directory)))


if __name__ == "__main__":
    main()
