# Multi-clip pilot: reconstruction improves, retarget contacts remain unresolved

The predeclared protocol is `generalization_manifest.json`: 8 training clips
(1474 frames), 2 validation clips (353 frames), 3 test clips (2120 frames).
Raw sources and SHA256 are pinned. The same reduced diagnostic objective as the
single-clip experiment is used, without augmentation. This isolates expanding
the motion data; it does not test the repaired augmentation or reproduce the
full paper's training recipe.

Training: published weights, Adam1e-4, cosine decay, batch32, seed42, FP32,
4000 steps. Clips are sampled uniformly, then contiguous windows within the
selected clip. Training took432.7s on one Thor, excluding preparation/rendering.
Checkpoint3250 was selected using the validation clip-macro mean of pose+root
percentage errors. `selection_locked.json` is written before test inference.
No test-based checkpoint selection, hyperparameter update or retraining followed.

| Excluded from OUR fine-tuning | Frames | Pose before → after | Root before → after |
|---|---:|---:|---:|
| walk_normal | 195 | 17.20% → 1.61% | 126.92% → 2.43% |
| run_normal | 24 | 19.11% → 3.22% | 86.67% → 4.56% |
| dance-short_normal | 1901 | 17.65% → 9.03% | 69.15% → 6.99% |

Pose is mean Euclidean root-relative joint error / source rest height; root is
mean absolute trajectory error / the same height. Reported per clip, not pooled
across the minute-long dance and the0.8-second run. Dance framewise pose-error
p95 is16.89%. These are diagnostic examples, not population-level evidence.
The author's pretraining set is unknown; clip-level separation here does not
establish unseen-pretraining examples, new performers, or unseen real rigs.
Raw and rounded prepared-motion exact duplicates are rejected, but near-duplicate
capture sequences/performer overlap are not exhaustively audited.

The fixed synthetic retarget has arms×1.4, legs×0.8, torso×1.2 and Chest removed
(21→20 joints). Raw predictions are exported with no IK/smoothing/contact repair.
There is no paired ground truth for this target. Visually, the walk target floats
above the source-derived ground plane. Median lowest target foot clearance is
9.51% of source height versus0.028% for source. This is a descriptive common-ground
check, not a generic retarget-accuracy score or a ground-truth contact metric.
Training on one source rig without augmentation does not establish cross-rig
quality. Reconstruction scores must not be presented as retargeting scores.

## Reproduce

From repository root in the prepared compatible environment:

```sh
python experiments/prepare_generalization.py /path/to/experiment
python experiments/generalize_clips.py /path/to/experiment
python experiments/verify_generalization.py /path/to/experiment
python experiments/plot_generalization.py /path/to/experiment
python experiments/diagnose_generalization_ground.py /path/to/experiment
python experiments/render_generalization.py /path/to/experiment/results/dataset-1_walk_normal_001
ffmpeg -framerate 15 -i /path/to/experiment/results/dataset-1_walk_normal_001/frames/%05d.png \
  -c:v libx264 -pix_fmt yuv420p /path/to/experiment/results/dataset-1_walk_normal_001/demo.mp4
```

Fresh-process checkpoint reload reproduces saved reconstruction AND retarget
positions. Independent bvhio checks exported source/reconstruction/retarget
animations within2.3e-6 model units. All three videos were fully decoded with
ffmpeg. Camera follows source XZ identically for all actual motions; target
rest ghost is omitted so its static world origin cannot distort camera bounds.
Absolute trajectories are plotted separately. Tests/verification establish
numerical correctness, not physical plausibility.

The next controlled experiment should address skeleton variation and contact
preservation. Add corrected rest-frame augmentation with known FK invariants,
keep reconstruction and retarget diagnostics separate, and introduce independent
target rigs. A successful same-rig reconstruction is insufficient for quadrupeds.

Model code base:89a1f18; image `diplom/flattening:thor-demo1`, Torch2.9.1+cu130,
PyG2.5.1, SciPy1.15.3, NumPy1.26.4, bvhio1.5.4. The actual executed runner,
manifest and selected weights have SHA256 in the artifact workspace. Small
results are committed under `generalization_results/`; full local artifacts:
`~/diplom/docs/iteration_03/generalization_thor/`. Remote workspace:
`~/diplom-env/flattening/generalization` on zomb4.

Bandai Namco Research motion data are CC BY-NC4.0; download preserves LICENSE.
