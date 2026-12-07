# Dog representation controls

Frozen animal_fit1500 checkpoint, one known 155-frame dog clip; no training.
24 locked cases: identity, 8 proportion changes, 9 local-frame changes, 6 helper changes.
Source/checkpoint hashes and exact conditions: `dog_controls_manifest.json`.

Prepare WORK/inputs/dog_run.bvh and copy manifest to WORK/manifest.json. In the existing Thor environment (CUDA PyTorch, bvhio 1.5.4 and project dependencies), from repository root:

```sh
python -m unittest discover -s tests -p 'test_rig_variants.py'
python -m unittest discover -s tests -p 'test_dog_contact_metrics.py'
python -m experiments.run_dog_controls WORK --checkpoint ANIMAL_FIT_BEST_PT
# Optional post-hoc intervention, chosen after the locked experiment:
python -m experiments.diagnose_fixed_helper WORK
```

Runner requires a fresh WORK/results directory and verifies hashes. Results and numeric audit are in dog_controls_results; large inputs, checkpoint and videos are intentionally not committed. Full protocol, charts and videos: workspace docs/iteration_03/12_dog_controls.md and dog_controls_thor/demo.html.

Identity pose error 3.517% source rest extent; target-only gauge 15deg 7.129%; target-only fixed root helper 75.619%. Oracle helper clamp after decoding still 60.232%. Proportions use angular-copy diagnostic references, NOT physical ground truth. Gauge changes the rest descriptor; fixed helpers are not constrained in the model. This does not refute an invariance guarantee of the paper. Contacts had no source support samples: slip unavailable, not zero.

Runtime parity tolerance was amended from 2e-10 to 2e-6 after identifying input quaternion roundoff. Zero/nonzero gauge roundtrips have identical max world drift 4.626e-7. Unit tests with proper unit quaternions remain strict. No thresholds, weights or cases were tuned to outputs.
