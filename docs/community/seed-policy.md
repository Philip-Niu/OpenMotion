# Seed policy

OpenMotion treats a reset seed as part of the evidence contract.  A seed label
only becomes interpretable when the cohort declares how reset, noise,
disturbance and terrain randomization use it.  The task protocol digest remains a
separate identity, so adding a seed policy does not rewrite historical task
definitions.

The registry is `openmotion/catalog/seed_policy_v1.json` and is exposed through
`openmotion.bench.seed_policy`:

```bash
openmotion seed-policies
openmotion seed-policies --json
openmotion seed-policies --policy deterministic_reset_v1
```

`deterministic_reset_v1` is frozen for replay evidence.  It means zero joint
noise, no stochastic disturbance, a fixed geometry digest, and a trace-level
`seed` field.  It supports replay consistency evidence and is deliberately not a
benchmark claim by itself.  The canonical MJLab hard-course runner also exposes
`--seed-policy stochastic_reset_v1 --joint-noise-std <radians>`: this applies a
seeded Gaussian perturbation to hinge/slide joint positions, keeps the floating
base and geometry fixed, zeros joint velocity, and records `reset_state_hash` in
each run and trace.  The registry entry remains planned until its exact reset
distribution is frozen and at least five distinct seeds are executed in a
preregistered cohort.

New cohort manifests may add `seed_policy_id` and
`seed_policy_sha256`.  The fields are optional for historical manifests, which
remain auditable without being silently reclassified.  An executed cohort may
bind only a frozen policy; a planned cohort may reference a planned policy to
make the missing gate explicit.
