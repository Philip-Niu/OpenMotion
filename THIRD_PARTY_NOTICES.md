# Third-party components

The Apache-2.0 license covers the OpenMotion project code. The small joint fixtures in `examples/general` accompany the component tests. The six-task data contain aggregate measurements. Registry entries, revision IDs and citations identify other projects and do not confer redistribution rights.

| Component | How OpenMotion uses it | Terms or project |
| --- | --- | --- |
| MuJoCo | Physics engine installed by pip | [MuJoCo](https://github.com/google-deepmind/mujoco) |
| NumPy and PyYAML | Numerical arrays and configuration parsing | [NumPy](https://github.com/numpy/numpy), [PyYAML](https://github.com/yaml/pyyaml) |
| Gymnasium and ONNX Runtime | Environment APIs and policy inference | [Gymnasium](https://github.com/Farama-Foundation/Gymnasium), [ONNX Runtime](https://github.com/microsoft/onnxruntime) |
| mjlab, MuJoCo Warp and RSL-RL | Optional training environments and optimization | [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [RSL-RL](https://github.com/leggedrobotics/rsl_rl) |

The checkout includes interface code for external systems. Native solver repositories, vendor scenes, motion clips and pretrained policies must be obtained separately under their respective terms. Inspect the revision of each dependency and asset before redistributing derived packages. A license named in a catalog describes the corresponding upstream item only.

The wheel contains the core Python package and catalog resources. The repository also includes research protocols, tests and tools. No weight archives, robot mesh collections or compiled third-party simulators are distributed here.
