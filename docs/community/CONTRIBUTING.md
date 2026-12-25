# Contributing to OpenMotion

Contributions should make one implementation or one compatibility claim easier to reproduce. Keep robot assets, control logic, task definitions and result interpretation independently inspectable.

## Before changing code

Read the [plugin contracts](plugin-contracts.md), capability labels and [network policy](network-and-assets.md). Inspect the existing asset/cache roots and installed environment before requesting anything new. A paper reference or upstream repository entry is not permission to download it or execute its setup scripts.

Describe the bounded contribution: the body or controller contract, supported model revision, source/checkpoint provenance, required dependencies and intended task. Distinguish a new implementation from an adapter, an asset-path correction or a documentation-only research entry.

## Implementation and evidence

1. Add the controller implementation with explicit units, frames, ordering, cadence and reset behavior. Register a lazy factory only for executable code.
2. Declare body requirements and a reproducible model resolver. Reject unsupported actuation or joint orders before running a trial.
3. Add meaningful tests for the changed behavior. Seeded perturbations must survive controller reset. Use an independent upstream formula or executable oracle for policy adapters where available.
4. Run focused tests, then the project test suite with the existing environment. `pytest.ini` pins collection to `tests/`; do not collect vendored external suites.
5. Use development seeds, such as 10 and 11, for diagnosis. Keep tuning and final evaluation cohorts separate. Do not rerun final seeds selectively or replace poor outcomes with tuned replacements.
6. Freeze source and protocol before final trials. Run `openmotion protocols --task <id>` with the adapter's declared capabilities, copy the reported digest into `evidence.protocol_sha256`, and save all requested results (including adapter errors and completed failures) with artifact hashes and trajectory references.
   Declare a matching `seed_policy_id` and `seed_policy_sha256`; use `deterministic_reset_v1` for replay evidence and do not label an unfrozen stochastic policy as an executed benchmark.
7. Rebuild the offline evidence portal. Inspect exact condition groups, denominator counts, invalid cells and scene/reset hash comparisons.

The benchmark runner is responsible for matched body asset profiles and task geometry. A learned controller and a classical baseline compared on different joint gains or default poses are different deployment conditions, even if both have the same robot marketing name.

## Review description

Explain what changed, the affected contract, how it was tested and the remaining limitation. Include source/checkpoint digests or a clear provenance path. Report executed failures separately from missing assets, invalid adapters and unimplemented combinations. Avoid claims such as “supports all algorithms” based on catalog entries or factory registration.

Do not add a network-backed CI setup, dependency installation step, foreign repository fetch or checkpoint download as a side effect of ordinary testing. A public release or upstream submission is a separate action requiring an explicit request.
