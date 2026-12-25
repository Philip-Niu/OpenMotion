# Integrate a controller

A controller is anything that turns the framework's raw observation dict into joint
commands. Classical gait generators, optimisation-based planners, learned policies and
packaged upstream checkpoints all use the same two methods.

---

## 1. The interface

```python
class MyController:
    def reset(self, robot) -> None: ...
    def act(self, observation: dict) -> JointCommand: ...
```

- `observation` is the dict from `RobotSession.observe()`: `t`, `base_pos`, `base_quat`,
  `projected_gravity`, `joint_pos`, `joint_vel`, `angular_velocity`,
  `linear_velocity_body`, `joint_pos_rel_home`, `joint_names`, `dt`, `foot_pos`,
  `foot_height`, `stand_height`. Take what you need; adding a sensor is additive.
- `JointCommand(offsets, joint_names)` carries **position offsets from the home pose** in
  the body's joint order. If your order differs, the session raises — do not silently
  reorder.

Controllers that emit absolute targets for a specific actuator set (for example a policy
shipped with its own PD gains) implement the small adapter layer instead, reproducing
the upstream control callback exactly and documenting the difference.

## 2. Registration

```python
from openmotion.runtime import register_controller

register_controller(
    "my_method",
    lambda **parameters: MyController(**parameters),
    description="One line on what it is and what it needs",
    implementation="what computes the action",
)
```

Duplicate keys fail rather than overwrite, so a name collision is a build error.

```bash
openmotion controllers          # lists executable adapters only
```

A catalog method is not automatically an executable controller: `openmotion catalog
algorithms` lists references, `openmotion controllers` lists what can actually run, and
the two counts are reported separately everywhere.

## 3. Provenance and privileges

Every controller should expose a `provenance` mapping. The framework copies it into each
run record, so a result can be traced to a checkpoint without re-running anything:

```python
self.provenance = {
    "checkpoint_path": str(path), "checkpoint_sha256": sha256(path),
    "model_path": ..., "model_sha256": ...,
    "control_hz": 50.0, "physics_dt_s": 0.005,
    "callback_contract": "how observations map to actions, in one sentence",
}
```

**Declare information privileges.** If the controller reads simulator state that
hardware would not provide — true root position, true base velocity, terrain height from
the simulator, a footstep plan built from ground truth — state it in the provenance and
in the cohort manifest. Two privileges are already in use and recorded this way: a
centreline route follower that reads the root pose, and policies that consume base linear
velocity from a simulated velocimeter.

A method comparison is only meaningful between controllers whose privileges match, so
declare them even when they seem obvious.

## 4. Learned policies

Two deployment shapes are supported:

- **ONNX with a declared contract** — register through the `onnx` factory with a spec
  that pins the observation layout, action scale, control rate and initial command. The
  adapter validates the model against the spec at load time.
- **A policy trained in this repository** — an mjlab velocity task registers the body and
  the terrain family; the exported ONNX is deployed through a dedicated evaluator that
  reproduces the training observation exactly (including height scan geometry, decimation
  and actuator order). See
  `training_terrain_policies.md`.

If a policy's observation includes a terrain height scan, reproduce the scan geometry
exactly — ray count, ordering, alignment, miss value and scale. A mismatch there produces
a policy that appears to work in one arena and not another.

## 5. Checks that must pass

```bash
openmotion controllers                      # the key is listed
openmotion list controllers --json          # description and implementation recorded
python -m pytest tests/ -q                  # full suite, cheap and fast
```

Then run one frozen experiment and confirm the record carries your provenance:

```bash
openmotion run examples/general/<your>.yaml --output outputs/<cohort>
python -c "import json,glob;print(json.load(open(sorted(glob.glob('outputs/<cohort>/runs/*.json'))[0]))['controller_provenance'])"
```

## 6. Diagnostic switches worth building in

Two switches have repeatedly distinguished "the controller is weak" from "the adapter is
wrong", and every learned-policy adapter should offer them:

- **zero command** — a policy that cannot stand still has a capability problem; one that
  stands perfectly but ignores motion commands has a tracking problem.
- **injected fake sensation** — add a constant to one observation channel and check the
  response is opposite in sign when the injection is negated. A symmetric response proves
  the channel's index, frame and sign; no response proves it is not being read at all.

Both are recorded as ordinary trials, so the diagnosis is evidence rather than an
anecdote.
