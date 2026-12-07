# BoneViz pig target substitution

`export_boneviz_rest.cpp` links BoneViz's existing io/core libraries and Qt6,
uses its actual importer, calls `resetPose()`, and emits the displayed world
rest positions. This inherits BoneViz's scale handling; it does not claim a
complete FBX skin/bind-pose roundtrip. Compile from the workspace parent with
the available local toolchain (adjust paths for another machine):

```sh
c++ -std=c++17 -fPIC retarget/experiments/export_boneviz_rest.cpp \
  -Iboneviz/src -I/tmp/boneviz-toolchain/usr/include/x86_64-linux-gnu/qt6 \
  -I/tmp/boneviz-toolchain/usr/include/x86_64-linux-gnu/qt6/QtCore \
  -I/tmp/boneviz-toolchain/usr/include/x86_64-linux-gnu/qt6/QtGui \
  /tmp/boneviz-build/libboneviz_io.a /tmp/boneviz-build/libboneviz_core.a \
  -L/tmp/boneviz-toolchain/usr/lib/x86_64-linux-gnu \
  -Wl,-rpath,/tmp/boneviz-toolchain/usr/lib/x86_64-linux-gnu \
  -lQt6Gui -lQt6Core -lassimp -lpugixml -o /tmp/export-boneviz-rest
LD_LIBRARY_PATH=/tmp/boneviz-toolchain/usr/lib/x86_64-linux-gnu \
  /tmp/export-boneviz-rest boneviz/skeletons/pig.fbx pig_rest.json
python retarget/experiments/prepare_pig.py pig_rest.json /work/pig/inputs/pig_rest.bvh
```

The explicit `Armature` component has58 nodes; `symmetryfix1` is an unrelated
singleton root and is excluded, not attached by a fictitious edge. Named `_end`
nodes remain. World rest edge vectors become offsets in world-aligned local
frames. Translation of Armature is removed; the downstream animal loader applies
the same independent unit-extent normalization as before. Original FBX local
axes and skin weights are not exported with the output BVH.

Use a copy of the animal manifest with target=`pig_rest.bvh`, corrected SHA256,
IDs/labels and the same two dog inputs. Then run the unchanged animal pilot:

```sh
PYTHONPATH=. python experiments/animal_pilot.py /work/pig \
  --animal-checkpoint /work/animals/fit/best.pt
python experiments/render_animals.py /work/pig/fit_results/dog_mocap_to_pig__animal_fit
python experiments/render_animals.py /work/pig/fit_results/dog_mocap_to_pig__animal_fit --root-relative
```

No new fitting: this is the SAME dog+horse-calibrated checkpoint. Pig was absent
from our fine-tuning, source dog clips were present; author-pretraining overlap
is unknown. It is not a controlled species ablation: rigs include different
helpers and local frame preparation differs.

Observed pilot: target rest matches the58 BoneViz positions after translation
and normalization to4.13e-9 maximum absolute error. All8 BVH exports independently
passed FK checks and4 MP4s decoded. Dynamic source root Z span13.104; horse8.270;
pig6.620 normalized units. Target substitution did not solve posture, contacts or
trajectory fidelity. These are descriptive diagnostics, not paired-GT transfer
accuracy. Dog-Idle is a static pose control. Small evidence files are in
`pig_results/`; no source FBX/BVH/checkpoint/video is distributed with this code.
