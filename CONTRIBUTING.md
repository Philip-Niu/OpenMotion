# Contributing

Choose a [body](docs/integrate_a_body.md), [controller](docs/integrate_a_controller.md), [task](docs/integrate_a_benchmark.md) or reproducible result. Start with [the small plugin](examples/general/contributor_roundtrip/plugin.py).

1. State the expected units, coordinate frame, joint order, timing and reset behavior.
2. Add a small CPU test for the new behavior and one incompatible input. Declare optional dependencies and skip unavailable external assets explicitly.
3. Record the upstream revision and asset license. Keep models, checkpoints, credentials and local machine paths outside the repository.
4. For an experiment, report the selection rule, test seeds, denominators, task definition and unsuccessful trials. Give a revised protocol or dataset its own identifier.

Run `python -m pytest -m core -q` and `python benchmarks/six_tasks/reproduce.py` from the repository root before a change is merged.
