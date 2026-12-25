# Integrate a benchmark

A benchmark in OpenMotion is a **task family plus a frozen protocol**. Adding one means
defining the task, freezing the protocol, and recording a cohort that can be cited.

---

## 1. Two kinds of task

`openmotion.bench.task_registry` separates specification from execution:

| Status | Meaning |
|---|---|
| `benchmark_runtime` | wired to a runtime key; a cohort can be produced today |
| `protocol_only` | specification and evaluator exist; no runtime wiring yet |

A `protocol_only` task is reported as such and never counted as available. Promote it by
giving it a runtime key and producing a cohort.

## 2. Declare the task

```python
TaskSpec(
    task_id="velocity_track", family="tracking", difficulty="L2",
    title="Velocity tracking",
    description="Track a piecewise forward/lateral command profile on level ground.",
    runtime_key=None,                     # set when wired
    status="protocol_only",
    default_horizon_s=20.0,
    command_fields=("forward_speed", "lateral_speed"),
    required_capabilities=("floating_base", "position_or_torque"),
)
```

The declaration is what the catalog, the zoo and the protocol validators read, so it must
stay a literal.

## 3. Freeze the protocol before measuring

A task is only comparable once its protocol is frozen. Pin, in the cohort manifest:

- **arena profile** — the scene family and its version, e.g.
  `normalized_hard_course_v3_native_contacts`;
- **seeds** — every trial carries its seed; curated showcases and unbiased evaluations
  use separate cohorts;
- **horizon and command scaling** — the exact duration and command normalisation;
- **success rule** — stated as a predicate, not as a threshold you may move later;
- **source hashes** — SHA-256 of the runner, arena module and controller adapters.

The runner refuses to write into an existing output directory whose manifest differs,
which is what makes a cohort a fixed object rather than a moving target.

## 4. Success rules that do not lie

Two failure modes are common enough to be called out:

1. **A threshold that a do-nothing policy passes.** A velocity-tracking task scored only
   by RMSE against the command will accept a robot that stands still, because the error
   of standing is finite. Score against the command *and* against a zero-response
   baseline, and require improvement on the latter.
2. **A showcase mistaken for a rate.** A curated set of successes is legitimate as a
   demonstration and illegitimate as a success rate. Keep both, label them, and never
   merge their denominators. A cohort therefore reports completed, successful, excluded
   and errored trials separately, and the renderer's success-only filter is documented as
   a presentation choice.

A third, easier to miss: the task must fail when the robot leaves the intended support.
A course whose low receiver plane is not terminal will happily record a robot that fell
into a gap and kept walking underneath the course.

## 5. Geometry and difficulty

Terrain is defined in normalized units (multiples of the body's nominal trunk height) so
the same task is meaningful for a 0.5 m and a 1.0 m body. Freeze the parameters in a
literal table, version the scene family (`v2`, `v3`, ...), and never edit a frozen family
in place — a new version is a new cohort.

Verify the geometry numerically rather than visually:

```bash
python tools/check_hard_course_geometry.py outputs/<cohort> --robot <robot_id>
```

This prints the centreline support profile and every unsupported span, so "the gap is
0.18 H" is a measurement rather than an intention.

## 6. Produce and record the cohort

```bash
openmotion hardcourse --policy <onnx> --cohort <name> --levels 1,2,3,4,5,6,7,8,9,10 --execute
openmotion list cohorts
python tools/summarize_cohort.py outputs/<cohort> --detail
```

Then add a test that pins the geometry and the success rule, following
`tests/test_hard_course.py`. A benchmark without a test is a script.

## 7. Checks that must pass

```bash
openmotion list tasks                        # the task appears with its status
python -m pytest tests/test_task_registry.py tests/test_protocol_tasks.py -q
python -m pytest tests/ -q
```

## 8. Presentation

Videos are a separate artifact from evidence. The renderer replays recorded states from
the trace and refuses to re-simulate, so what a viewer sees is what was recorded:

```bash
openmotion site --execute                     # offline catalog page
python tools/render_biped_presentation.py --catalog hard_course_v3 \
  --dataset outputs/<cohort> --output videos/<name> --workers 4
```

Mark curated output as curated. A reviewer who cannot tell a demonstration from an
evaluation will assume the worse of the two.
