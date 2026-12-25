# Protocol registry

OpenMotion protocols are addressable as stable identities rather than only Python
declarations. `openmotion.bench.protocol_registry` derives a canonical record from
the task registry, adds `protocol_version: v1`, and computes a SHA-256 digest over
the exact JSON fields. Copy that digest into a cohort's
`evidence.protocol_sha256` before requesting a rollout.

The registry is separate from execution evidence. A protocol digest proves which
task definition was selected; it does not prove that a body, adapter, or policy ran
successfully.

```bash
openmotion protocols                 # compact IDs and digests
openmotion protocols --json          # complete machine-readable registry
openmotion protocols --task rough \
  --capability floating_base \
  --capability terrain_contact \
  --command forward_speed=0.2

# The hard-course ladder is versioned as one protocol; L01--L10 are frozen levels.
openmotion protocols --task hard_course_ladder \
  --capability floating_base \
  --capability terrain_contact \
  --command forward_speed=0.4 \
  --horizon 30
```

The binding preflight checks required capabilities, required command fields and
finite numeric values. Extra fields are retained as warnings so a plugin may carry
additional sensors or tuning parameters. A failed preflight is an adapter or
configuration issue, not a failed locomotion trial; no simulator is imported and
no asset is downloaded.

When a task definition changes, its digest changes and the contributor must create
a new cohort. Do not edit a frozen evidence manifest to replace an old digest. For
example, the current `hard_course_ladder` binding is recorded in the T1 probe with
digest `a6514e927468570ada9f29741f769d335ce3acda5e6821347796740723547500`.
For new community protocols, add a `TaskSpec` to `openmotion.bench.task_registry`, add
the corresponding protocol-binding test, and document the success predicate and
scene version before promoting `protocol_only` to `benchmark_runtime`.
