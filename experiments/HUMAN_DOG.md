# Reciprocal dog run ↔ human run probes

No training or model-code changes. `human_dog_manifest.json` defines two inputs
already present in local research artifacts: AI4Animation dog mocap155frames
(~60fps) and the independently verified Bandai `run_proud_001` source BVH141frames
(30fps). Both rigs have21 named joints; their geometry/topology differ. Equal
joint counts do not imply correspondences. Source data licenses remain CC BY-NC4.0;
no BVH/weights/video are committed here.

Copy the two manifest inputs to a fresh workspace, preserving hashes, then use
the unchanged runner:

```sh
PYTHONPATH=. python experiments/animal_pilot.py /work/human_dog \
  --animal-checkpoint /work/animals/fit/best.pt
PYTHONPATH=. python experiments/animal_pilot.py /work/human_dog \
  --human-checkpoint /work/gauge/results/best.pt
python experiments/render_animals.py /work/human_dog/fit_results/dog_run_to_human__animal_fit
python experiments/render_animals.py /work/human_dog/results/human_run_to_dog__human_gauge
```

The second call also evaluates published weights. Thus BOTH directions have ALL
three checkpoints, including same-checkpoint comparisons. Primary demo examples
use source-domain checkpoints: animal_fit for dog and human_gauge for human.
Optional `--root-relative` renders a separate pose-only video, prominently labeled
as removing every sequence's own XYZ trajectory; it hides translation errors.
Raw videos and absolute root plots remain available.

Target motion is not fed into inference. Independent unit rest-extent scaling,
unchanged FPS/trajectory, no hand/front-paw anchors, IK, grounding or smoothing.
There is no declared unique semantic policy for human-to-quadruped motion and
no paired cross-species GT. Dog clip was fitted by animal_fit. Human run_proud
was outside our human training but already inspected during prior development;
this is regression/exploration, not a fresh held-out benchmark. Author pretraining
overlap is unknown.

Observed self reconstruction pose/root percentages of maximum rest extent:

| Source | Published | Human-gauge | Animal-fit |
|---|---:|---:|---:|
| Dog |42.85 /297.80 |60.93 /166.57 |3.52 /3.84 |
| Human |14.73 /125.51 |2.22 /2.51 |12.80 /50.75 |

These are NOT transfer accuracy. Inspected target poses remain unnatural in both
primary directions despite much better source reconstruction. No quantitative
naturalness/contact claim is made. Compact reports are in `human_dog_results/`:
24 independent BVH FK checks and12 fully decoded MP4s, max export error1.87e-6.
