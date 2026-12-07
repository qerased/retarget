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

## Controlled gauge/contact pilot

```sh
python experiments/prepare_generalization.py /path/to/gauge_workspace \
  --manifest experiments/gauge_contacts_manifest.json
PYTHONPATH=. python experiments/generalize_clips.py /path/to/gauge_workspace
PYTHONPATH=. python experiments/evaluate_gauge_contacts.py \
  /path/to/gauge_workspace /path/to/no_augmentation_workspace/results
python experiments/render_gauge_contacts.py /path/to/gauge_workspace/comparison/CLIP
python -m unittest discover -s tests -p test_gauge_view.py
python -m unittest discover -s tests -p test_grounding.py
```

Run training/evaluation from the repository root with the published weights,
CUDA dependencies and checkpoint config available. The baseline uses the
original generalization manifest and same 4000-step budget. Do not initialize
this run from the previously fine-tuned baseline. The new manifest fixes eight
train, two validation, three previously inspected regression and two fresh
probe clips. Author-pretraining overlap is unknown. All clips share a human rig.

Gauge augmentation changes joint coordinate frames consistently with FK and
the checkpoint's row-input/column-output rotation representation. It preserves
world motion, lengths and topology; it does not simulate another species.
Evaluation tests original/source-only/target-only/both-frame changes and saves
both models' predictions. Only validation selects checkpoints.

The altered-proportion 20-joint target is a separate stress test without paired
GT. `grounding.py` applies one constant Y translation based on heuristic source
contacts, using exact Foot/Toes names. This is offline height alignment, not IK,
footlocking, a quadruped contact detector or a learned improvement. It leaves
velocity unchanged and can worsen penetration. Both raw and aligned outputs
are independently checked with bvhio. The renderer uses the evaluation floor
and a shared source-following camera, never separate prediction alignment.

A leaf-only target frame rotation can leave every decoder input unchanged while
changing the local rotation target. `test_leaf_rotation_target_is_not_observable_from_rest_positions`
records this counterexample: exact local rotation supervision is not identifiable
from these inputs in general. It does not prevent exact world-position FK and
has not been shown to explain the measured errors.

Observed 2026-12-07: selected augmented step4000, 488.7s. Fresh walk/run probes:
both-gauge pose errors6.28→4.41% and5.89→3.84% relative to the no-augmentation
baseline. Original-rig pose errors2.09→2.46% and2.21→2.22%; there is a tradeoff,
not universal improvement. Constant height alignment reduces walking hover but
augmented dance minimum foot height worsens from−7.09 to−16.04% of source height.
One seed, two fresh probes, no significance estimate or quadruped validation.
