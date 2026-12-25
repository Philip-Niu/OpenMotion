# Local resources

Installing the package fetches the dependencies in [pyproject.toml](../../pyproject.toml) from your configured package index. The small simulation example uses the checked-in actuator and XML files. Table 6 can be recomputed offline with Python alone.

For a native controller, check the model, checkpoint and motion requirements in the corresponding adapter. Keep external assets in a local untracked directory. Record their revision, license, hash, units, joint order and controller frequency. Run `python -m openmotion list bodies --check-files` to inspect available models.

Experiment bundles can include Python plugins. Inspect the bundle and its code before executing it. Reproduction should use the original assets and recorded versions. See [third-party notices](../../THIRD_PARTY_NOTICES.md).
