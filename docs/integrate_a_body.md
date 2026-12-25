# Integrate a body

A body is a MuJoCo model plus the anatomy the framework needs in order to command it.
Adding one is a catalog record and — if you want terrain-policy training — a training
spec. Both are validated by tests rather than by convention.

---

## 1. Model requirements

The model must be a MuJoCo XML that compiles standalone:

- exactly **one free joint** for the floating base;
- every actuated joint has an actuator whose gains and effort limit are readable, either
  from the model (`actuator_gainprm`, `actuator_biasprm`, `jnt_actfrcrange`) or from the
  OpenMotion controller that drives it;
- foot collision geometry that can be identified;
- any mesh directories resolvable relative to the XML.

## 2. Catalog record

Add an entry to `openmotion/catalog/robots.json`:

```json
{
  "id": "booster_t1",
  "name": "Booster T1",
  "availability": "catalog_only",
  "model_candidates": ["${PROJECT_ROOT}/.cache/openmotion/playground/booster_t1/*/scene.xml"],
  "sources": [{"kind": "upstream", "url": "...", "revision": "..."}]
}
```

`model_candidates` are globs; `${PROJECT_ROOT}`, `${HOME}` and `${ASSET_ROOT}` expand.
Several matches are an error rather than a silent pick, so pin the path when a cache can
hold more than one revision.

```bash
openmotion catalog robots --id booster_t1
openmotion list bodies --check-files        # resolves each model, reports missing ones
```

## 3. Deployment contract

Add a profile so the framework knows the trunk, feet, joint order and stance. The
profile is what keeps body-specific detail out of controllers:

```python
LeggedProfile(name=..., trunk_body=..., feet=(...), joint_names=(...), standing_qpos=...)
```

`openmotion/robots/profile.py` can derive most of it from the model
(`profile_from_model`) for a conventional biped or quadruped; hand-write it when the
naming is unusual.

## 4. Training the body (optional)

To make the body trainable into a terrain-aware policy, add a `BipedSpec` to
`openmotion/training/mjlab_biped.py`:

```python
'booster_t1': BipedSpec(
    key='booster_t1', label='Booster T1',
    model='.cache/openmotion/playground/booster_t1/*/scene.xml',
    root_body='Trunk',
    foot_sites=('left_foot', 'right_foot')),
```

Two gain sources are supported:

- **leave `controller` empty** when the servo gains live in the MJCF;
- **set `controller='native_legacy:<robot_id>'`** (or `native_bhl`, `native_cassie`) when
  the body uses motor actuators and keeps its gains in an OpenMotion controller. The
  registration then also reads the nominal pose from the controller.

Add `trunk_body` when the free-root origin is not the trunk (Berkeley Humanoid Lite's
root sits near the ground and its trunk is `imu_2`); the height scan, upright reward and
centre of mass follow the trunk, not the root.

The registration creates whatever the model lacks: foot sites on the named foot bodies,
`gyro`/`velocimeter` sensors on an IMU site, and a subtree angular-momentum sensor. The
initial height is derived by forward kinematics so the lowest foot surface starts on the
ground.

## 5. Checks that must pass

```bash
openmotion list bodies --check-files                    # the model resolves
openmotion list training                                # the spec is well formed
python -m pytest tests/test_mjlab_biped.py -q           # contracts for every registered body
python -m pytest tests/test_declared_body_adapters.py tests/test_walking_profile_contracts.py -q
```

Then confirm the body actually builds in a scene and, if registered for training, trains
for two iterations before you spend GPU hours:

```bash
python tools/train_openmotion.py "OpenMotion-<Label>-Rough" \
  --env.scene.num-envs=64 --agent.max-iterations=2 --agent.logger=tensorboard \
  --agent.run-name=<body>_smoke
```

## 6. Recorded limitations

A body that cannot be registered yet must be recorded with its blocker rather than
silently omitted — `openmotion list training` prints blocked bodies with the reason, and
`tools/build_trainability_report.py` writes the same statement into
`evidence/body_trainability_v1.json`. Current examples: a body whose root is not a free
joint, a body whose closed-loop rod joints make the action space differ from the joint
space, and a body an order of magnitude smaller than the metre-scale terrain set.
