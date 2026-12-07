# Single-clip training diagnostic

This experiment asks whether the existing architecture can learn to reconstruct
one motion. Training and evaluation use the same clip; it does not measure
retargeting, held-out accuracy, animal motion, or the causal effect of the
augmentation fix.

From the repository root, in the prepared Thor environment:

```sh
python experiments/overfit_clip.py --input prepared.bvh --output results/overfit \
  --steps 2000 --lr 0.0001
python experiments/verify_overfit.py results/overfit
python experiments/render_overfit.py results/overfit
ffmpeg -framerate 15 -i results/overfit/frames/%05d.png -c:v libx264 \
  -pix_fmt yuv420p results/overfit/demo.mp4
```

The encoder/decoder are the existing 128-wide, four-layer, eight-head model.
Default initialization is random (seed42); `--init pretrained` is explicit.
FP32, Adam, cosine learning-rate decay, gradient norm clipping1.0, contiguous
32-frame batches sampled with replacement. All225 frames of the chosen run
clip are evaluated. There is no augmentation in this initial diagnostic.

Objective uses position100, root-child position100, geodesic rotation5,
root-position10 and velocity1. Rotation targets are physical local matrices
from the source quaternions, avoiding the legacy row/column target ambiguity.
This deliberately reduced diagnostic omits augmentation/latent consistency,
acceleration loss and the original full-dataset training/scheduler machinery.
It is not a reproduction of the paper's training recipe.

The predefined gate is both root-relative mean joint error and absolute root
trajectory error below1% of source rest height. Metrics are evaluated every100
steps; a passing checkpoint takes priority over nonpassing checkpoints, then
minimum sum of the two errors selects the best checkpoint. Metrics/config,
checkpoint, BVHs and arrays are saved. `verify_overfit.py` reloads the weights
and independently checks exported motion using bvhio.

Camera translation in the video uses the source XZ root for BOTH panels, so
prediction trajectory errors are not removed independently. A separate plot
shows the absolute root trajectory. No smoothing or IK is applied.

## Observed Thor run (2026-12-07)

| Initialization / initial LR | Best pose error | Best root error | Training time | Gate |
|---|---:|---:|---:|---|
| Random / 1e-3 | 10.00% | 179.43% | 246s | fail |
| Random / 1e-4 | 2.31% | 1.17% | 276s | fail |
| Published weights / 1e-4 | 0.294% | 0.411% | 243s | pass |

Same seed42, source clip and objective. First two runs used2000 steps;
fine-tuning stopped at1900. Its initial errors were15.455% and156.240%.
Times are wall-clock training/evaluation/export timings; portions overlapped on
one Thor, so these are not isolated GPU benchmarks. Recorded peak Torch
allocated memory was88.23MiB, not total process/system memory usage.

Fresh-process checkpoint reload reproduced the metrics. Independent bvhio FK
matched exported reconstruction within2.1e-6 model units. All original run
scripts, including the first runner before checkpoint-selection/argument-guard
corrections, are retained beside their artifacts. Neither correction affects
the failed first run's result. Weight/runner hashes are in overfit_results.json.

This confirms learning on one known clip. It does not establish generalization,
retargeting quality, or that the rest-pose augmentation fix caused improvement:
this diagnostic used no augmentation. Next use a fixed multi-clip split and
separately evaluate reconstruction and retargeting on unseen motion/skeletons.
