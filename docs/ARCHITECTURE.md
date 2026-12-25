# OpenMotion architecture

OpenMotion composes **bodies × controllers × tasks** into reproducible experiments and
keeps the evidence. This document defines the layers, their interfaces, the registries
that enumerate them, and the entry points that drive them.

---

## 1. Layers

```
┌────────────────────────────────────────────────────────────────────────────┐
│  OpenMotion-Zoo      capability inventory: bodies, controllers, policies,  │
│                      training tasks, recorded cohorts      (openmotion.zoo)│
├────────────────────────────────────────────────────────────────────────────┤
│  OpenMotion-Study    frozen cohorts · algorithm×body×task matrix ·         │
│                      hard-course ladder · terrain-family training          │
├────────────────────────────────────────────────────────────────────────────┤
│  OpenMotion-Infra    bodies · controllers · tasks · runners · registries   │
└────────────────────────────────────────────────────────────────────────────┘
```

Each layer only talks to the one below it through a registry and a protocol. Nothing
above reaches into a model file, and nothing below knows about evaluation.

| Layer | Module | Responsibility |
|---|---|---|
| Body | `openmotion.robots`, `openmotion.sim` | compile a model, expose a profile (trunk, feet, joint order, stance), step physics |
| Controller | `openmotion.runtime`, `openmotion.policies`, `openmotion.control` | reset/act on a raw observation dict; declare provenance and privileges |
| Task | `openmotion.bench` | scene, success rule, difficulty, protocol-only vs runtime |
| Runner | `openmotion.experiments` | freeze a config, run trials, write records + traces + hashes |
| Training | `openmotion.training` | register a body as an mjlab velocity task over a terrain family |
| Discovery | `openmotion.discovery` | enumerate every layer with one shape |

---

## 2. Interfaces

### Body — `RobotSession`

```python
robot = RobotSession("path/to/model.xml", name="booster_t1", dt=0.005)
observation = robot.observe()          # the raw dict, framework-agnostic
robot.step(JointCommand(offsets, robot.joint_names))
```

The session owns the actuator contract (`motor` vs `position`), the joint order and the
home pose. `observe()` returns a dict — not a vector — so a controller takes only what
it needs and a new sensor is additive.
See [`integrate_a_body.md`](integrate_a_body.md).

### Controller — `reset` / `act`

```python
controller.reset(robot)
command = controller.act(observation)  # JointCommand in the body's joint order
```

One API for every algorithm family: classical gait generators, capture-point planners,
bounded kinematic QP, learned ONNX policies, packaged upstream checkpoints. A controller
must be able to state:

- `provenance` — checkpoint path and hash, model hash, control frequency, callback contract;
- **information privileges** — any simulator state it reads that hardware would not have.

Both are recorded with every trial.
See [`integrate_a_controller.md`](integrate_a_controller.md).

### Task — `TaskSpec`

`openmotion.bench.task_registry` holds the frozen task set. A task declares its success
rule, difficulty and status. Tasks marked `protocol_only` have a spec and an evaluator
but no runtime wiring yet, and are reported as such instead of being counted as
available.

### Runner — frozen experiment

A run is defined by a YAML config plus an output directory. The runner writes a manifest
that pins the arena profile, seeds, duration, command scaling and the SHA-256 of every
source file it depends on, then refuses to write into an existing cohort with a
different manifest. That is what makes a cohort citable.

### Training — terrain-family task

`openmotion.training` registers a body as an mjlab `Velocity` task over a declared
terrain family (stock rough, hard-course family, flat). The registration reads the pose
and servo gains from the MJCF or from the body's OpenMotion controller, creates missing
foot sites and IMU sensors, and derives the grounded initial height by forward
kinematics. See `training_terrain_policies.md`.

### Evidence

```
outputs/<cohort>/
  manifest.json      arena profile, seeds, duration, source hashes
  runs/<id>.json     one trial: status, success, termination reason, hashes, provenance
  traces/<id>.npz    recorded states at the control rate
  models/<id>.mjb    the exact compiled model, hash-pinned
```

`status=completed` and `success=true` are separate fields: a completed trial can be a
fall, and a cohort reports completed, successful, excluded and errored trials with
separate denominators.

---

## 3. Registries

| Registry | Enumerates | Entry |
|---|---|---|
| `openmotion.catalog` | bodies and method references, with sources | `openmotion catalog robots\|algorithms` |
| `openmotion.runtime` | executable controller factories | `openmotion controllers` |
| `openmotion.bench.task_registry` | tasks with runtime/protocol status | `openmotion list tasks` |
| `openmotion.training` | bodies registrable as terrain tasks | `openmotion list training` |
| `outputs/*/manifest.json` | frozen cohorts | `openmotion list cohorts` |
| `checkpoints/**`, `outputs/**` | policy exports | `openmotion list policies` |

`openmotion list <layer>` prints any of them; `openmotion zoo` aggregates all of them.

---

## 4. Entry points

| Command | Stage | Needs |
|---|---|---|
| `openmotion doctor` | environment check | — |
| `openmotion validate MANIFEST.json` | cohort preflight | — |
| `openmotion status` | current evidence index | source checkout |
| `openmotion catalog <kind>` | discovery | — |
| `openmotion controllers` | discovery | — |
| `openmotion list <layer>` | discovery | — |
| `openmotion zoo [--output DIR]` | capability report | — |
| `openmotion run <config> --output DIR` | frozen evaluation | MuJoCo |
| `openmotion train --body B --terrain T` | terrain-policy training | mjlab + GPU (`--execute`) |
| `openmotion hardcourse --policy P` | course evaluation | MuJoCo (`--execute`) |
| `openmotion matrix` | derived evidence | source checkout (`--execute`) |
| `openmotion site` | offline catalog page | source checkout (`--execute`) |

Commands that need the training stack print the exact command they would run and only
execute with `--execute`, so the CLI is usable on a machine without a GPU.

`scripts/` holds repository-level helpers (environment setup, asset fetching for users
who want them); `tools/` holds the implementations the CLI dispatches to. A pip-installed
package can still use every `--execute`-free command.

---

## 5. Extension points

| To add | Do this | Guide |
|---|---|---|
| A body | catalog record + profile + optional mjlab registration | [`integrate_a_body.md`](integrate_a_body.md) |
| A controller | implement `reset`/`act`, register a factory, declare provenance | [`integrate_a_controller.md`](integrate_a_controller.md) |
| A benchmark or task | add a `TaskSpec`, an arena profile if needed, a cohort recipe | [`integrate_a_benchmark.md`](integrate_a_benchmark.md) |
| A terrain family | compose mjlab sub-terrains and register a task | `training_terrain_policies.md` |

Each guide ends with the checks that must pass, so an addition is verifiable rather than
asserted.

---

## 6. Contracts the framework enforces

1. **Native indices survive scene construction.** Adding an arena must not move a robot
   body, geom, joint, actuator or sensor index, must not change total mass, and must
   preserve keyframes.
2. **Joint order is the body's contract.** A controller whose joint order differs from
   the session's raises; actuator-order permutation is the adapter's job, not the
   caller's.
3. **Frozen cohorts are immutable.** A different manifest in an existing output
   directory is an error, not an overwrite.
4. **Every number is traceable.** A trial records the model hash, trace hash, controller
   provenance and its information privileges.
5. **Coverage is never reported as execution.** Catalog counts and executable counts are
   separate fields everywhere, including in the zoo.
