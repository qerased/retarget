# Fork audit: inference and training geometry

This fork preserves attribution to `sinzlab/retarget` (base commit
`f575b7f7d3cd55cb34d18b9065a6f5e09d646ca0`). These are bug fixes, not a new
retargeting method. Published quality and quadruped generalization have **not**
been reproduced.

## Fixed defects

- NumPy contact detection called `.clone()`, preventing Animation construction.
  The smoothing kernel now also supports clips shorter than ten frames.
- Matrix-to-quaternion sign branches overlapped at equal largest components.
  Exact -90° around Z could become +90°. SciPy's stable conversion replaces it.
- GPU inference passed CUDA tensors into CPU/NumPy decoding. Decode now detaches
  a CPU copy without moving the caller's batch.
- Bundled weights require width128, while defaults were width64. The tracked
  `models/local/good-wave-692_model_config.json` supplies width128, four layers,
  eight heads and the existing default feature order. **Eight heads is the
  retained upstream configuration assumption, not metadata recovered from the
  weights.** Strict state-dict loading does not validate attention-head count.
- A one-frame target skeleton previously failed against a multi-frame source.
  Only target rest geometry/topology condition decoding; target graph count now
  follows source frame count.
- BVH export used incorrect Euler decomposition/reordering. All six channel
  orders now preserve FK when checked with an independent reader. Root offset
  is zero for absolute root channels; CLI retains source frame duration.
- Removing the Bandai Namco dummy root discarded frame-dependent world motion.
  Detachment now snapshots and restores every frame's world position/rotation.
  The author-specific correction loop now includes the final frame.
- Rest-pose augmentation supplied inconsistent rotation and position targets.
  This is fixed for **new training**, without changing pretrained inference's
  6D input/output conventions. Existing weights are untouched.

## Training defect and repair

Let E extract the first two matrix rows; D constructs a rotation from columns.
The legacy contract is D(E(R)) = Rᵀ. Network input features retain E(R), while
network output is decoded with D. Globally changing E or D would change the
meaning of the supplied checkpoint.

For local frame changes A, offsets transform as o'_j = A_parent o_j. Physical
local rotations must transform as R'_root = R_root A_rootᵀ and
R'_j = A_parent R_j A_jᵀ. The old augmentor decoded row features as columns,
then row-encoded its output, obtaining a generally incompatible rotation target.

Concrete counterexample: identity motion, root-to-child offset (1,0,0), root
frame rotation +45° about Z. Stored position remains (1,0,0), but FK of the old
rotation target gives (0,1,0), a distance √2 away. Position and geodesic losses
therefore cannot both attain their minima. Identity frame changes alone mask
this bug because the two transposes cancel.

The fix recovers physical input R = D(d)ᵀ before the frame change and encodes
output targets as E(R'ᵀ). Tests cover the counterexample, random rotations on a
branching hierarchy and identity changes. This proves target consistency; it
**does not prove** how much this bug affected `good-wave-692`. Training provenance
for that checkpoint is incomplete. Do not mix resumed training results across
this change without recording the source revision.

## Measured result on Thor

Same two publicly sourced Bandai Namco clips, same weights, no training or IK:

| Clip | Previous prepared demo error | Final fork network FK error |
|---|---:|---:|
| bow_active_001 | 18.7165% | 18.7139% |
| run_elderly_003 | 15.4508% | 15.4551% |

Metric: mean Euclidean root-relative joint error divided by source rest height.
Final differences include the final preprocessing frame correction.

The remaining error is already present in the network's predicted rotations
passed through training FK. Returned Animation agrees with that FK within
2.0e-7 model units; independent BVH export FK within 2.2e-6. Decoder repair alone
reduces CPU/GPU differences from ~1e-4 to below 8e-7, but does not restore quality.
See `audit.json` and `decoder_fix_comparison.json` (the latter isolates decoder
changes before the final-frame correction).

`checkpoint_ablations.json` is exploratory: changing head count or transposing
input features improves these two clips somewhat, but no variant establishes
correct checkpoint provenance or good quality. These are **not adopted fixes**,
validation results, or evidence that two heads were used in training.

## Reproduction

Run from the repository root in an environment containing compatible PyTorch,
PyG, SciPy, pydantic, wandb, and the preprocessing extras:

```sh
python -m pip install -e '.[preprocessing]'
python tests/test_inference_regressions.py
python tests/test_training_geometry.py
python -m scripts.run --model_name good-wave-692 \
  --src_path /path/to/prepared.bvh --device cuda --output_dir results/fork
```

On Jetson use the prepared CUDA-compatible environment, not a generic pip Torch
installation. Tested on Thor, Python3.12.16, Torch2.9.1+cu130, PyG2.5.1,
SciPy1.15.3, NumPy1.26.4, bvhio1.5.4. No CUDA-specific numerical patch was needed.
The original dataset-dependent `tests/test_augmentor.py` is not part of this
claim: its required processed dataset is absent.

The audit scripts expect the previous reproduction workspace mounted at `/work`
(`inputs`, `processed_preserved`, `resolved_model_config.json`), this checkout on
`PYTHONPATH`, and repository root as the current directory. Run `audit_fork.py`
for preparation → bundled checkpoint → FK → independent BVH verification.
`run_fork_demo.py` retains the earlier controlled synthetic humanoid target for
comparison; it is not an animal result.

Raw clips are not redistributed here. They came from Bandai Namco Research's
Motiondataset, commit `74ead3ba1ae4696404e6086233779f60de8bf9ef`, under CC BY-NC4.0.
Their original provenance/license files remain in the reproduction workspace.

## Remaining work

A controlled training comparison is required to evaluate the repaired targets:
first demonstrate single-clip overfitting, then compare identical train/test
splits and seeds with/without this augmentation repair. Do not use the two
already-inspected clips as a held-out test set. Exact author processed data and
checkpoint configuration are still missing.

The legacy BVH loader filters human bone names and infers scale heuristically.
That remains unsuitable for arbitrary quadrupeds; changing this input contract
requires its own fixtures and normalization specification before animal training.
Validation rotation targets without augmentation also retain row encoding;
existing default validation requests only position/root losses, but adding
geodesic validation requires conversion to the output convention first.
