# Exploratory dog → horse pilot

This experiment uses the existing Flattening architecture. It is not a new
retargeting method, a reproduction of the paper's training recipe, or a held-out
animal benchmark. Source assets and outputs are not committed with this code.

## Data and import

`animal_manifest.json` pins three source files by SHA256:

- AI4Animation/SIGGRAPH2018 `D1_010_KAN01_002.bvh`: dog mocap, 21 named joints,
  155 frames at approximately60fps. [Source](https://github.com/sebastianstarke/AI4Animation),
  motion capture terms CC BY-NC4.0, Sebastian Starke and collaborators.
- MoCapAnythingV2 demo `Dog#Dog-Idle/y0.bvh`: 53 named joints, 91 frames at30fps.
- Same demo `Horse#HorseALL-FeetUp/y0.bvh`: 63 named joints, 139 frames at30fps.
  [Demo source](https://huggingface.co/datasets/kehong/MoCapAnythingV2-data-sample).
  Its underlying Truebones-derived assets retain source terms; do not assume
  an unrestricted redistribution license or describe these as verified live-animal mocap.

`prepare_animals.py` downloads only those three files; the AI4Animation member
requires a33MB archive download. No full animal corpus is downloaded.

The legacy production BVH loader filters human names. `animal_bvh.py` instead
retains all named joints, excludes BVH End Sites and checks FK against bvhio.
It preserves bvhio channel semantics: translation channels replace the matching
offset component; root offset is not added twice. It rejects animated non-root
translations and scaling, and bakes constant translations into offsets.
Normalization is uniform1/maxXYZ-rest-extent, independently for each rig. This
compares shape at equal overall extent, not physical dog/horse sizes. Axes and
frame rate remain unchanged. No root recentering, contact correction, bone
pruning, correspondence map or smoothing is applied.

## Commands

Run in the existing Thor CUDA environment, from repository root with published
weights `models/local/good-wave-692_best_model.pt`:

```sh
python experiments/prepare_animals.py /work/animals
PYTHONPATH=. python experiments/animal_pilot.py /work/animals \
  --human-checkpoint /work/gauge/results/best.pt
PYTHONPATH=. python experiments/fit_animals.py /work/animals --steps 1500
PYTHONPATH=. python experiments/animal_pilot.py /work/animals \
  --animal-checkpoint /work/animals/fit/best.pt
python experiments/render_animals.py /work/animals/fit_results/dog_mocap_to_horse__animal_fit
python -m unittest discover -s tests -p test_animal_bvh.py
```

Zero-shot variants: published weights and our previous human-gauge checkpoint.
The calibration run independently starts from published weights. It fits ALL
three clips, including horse motion, with the prior diagnostic loss, Adam1e-4,
cosine decay, seed42, no augmentation, and1500steps. Checkpoint selection uses
the SAME fitted clips; there is no validation/test split. Cross-rig inference
uses target rest offsets/parents only, but the calibrated weights HAVE seen the
horse reconstruction task. Do not call this unseen-rig generalization.

`results/` and `fit_results/` remain separate. Every source/reconstruction/target
export is independently re-read, checked for finite coordinates and compared
frame by frame. Bone-length preservation is an FK invariant, not evidence of
semantic correctness. Self-reconstruction has GT; cross-species retargeting does
not. Pose/root errors are percentages of source maximum rest extent, not height.

The default renderer uses shared scale and source XZ camera. Severe trajectory
errors can make all skeletons appear small; absolute root plots retain those
errors. Any optional root-relative view must be identified as removing trajectory
errors, and cannot replace the original raw-motion comparison.

## Observed pilot (2026-12-07)

1500 steps took225.2s; selected step1500. Known-clip pose/root errors
(percent maximum rest extent), published → calibrated:

- Moving dog:42.85/297.80 →3.52/3.84.
- Static dog:21.82/56.67 →0.28/0.08.
- Horse reconstruction:33.72/58.57 →4.32/0.66.

Post-run temporal audit found Dog-Idle world joint positions exactly constant.
Treat that file as a static rig control, not a second motion success. Dynamic
transfer is demonstrated only with the AI4Animation dog clip. In that case,
source root Z span is13.104 normalized units vs target8.270; target posture also
remains visually incorrect. Low reconstruction error did NOT solve retargeting.
The horse has leading Hips/C_ctrl/Bip01 helpers unlike the mocap dog's body root;
canonical root representation is a next hypothesis, not a demonstrated cause.

Raw and supplemental `--root-relative` videos are separate. The latter writes
`pose_only/`, explicitly removes every own XYZ root and hides trajectory errors.
Compact numerical evidence is in `animal_results/`. There is no paired transfer
GT, independent test set, contact-quality claim or improvement-significance claim.
