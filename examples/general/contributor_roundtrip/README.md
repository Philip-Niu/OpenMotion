# Contributor roundtrip fixture

This four-file example integrates an external body descriptor, one controller,
and one executable task without modifying OpenMotion registries. It uses one
motor-driven hinge on a floating body with zero gravity. The task measures a
physical joint excursion; it does not measure locomotion or policy quality.

From Source, use an installed OpenMotion environment:

```powershell
python -m openmotion --root examples/general/contributor_roundtrip run examples/general/contributor_roundtrip/experiment.yaml --output NEW_RUN
python -m openmotion bundle-export NEW_RUN --output NEW_BUNDLE
python -m openmotion bundle-check NEW_BUNDLE --json
python -m openmotion bundle-run NEW_BUNDLE --output NEW_REPLAY
python -m openmotion compare NEW_RUN NEW_REPLAY --output NEW_COMPARISON --json
```

For the stronger qualification, copy this fixture directory and
`tools/qualify_contributor_roundtrip.py` outside the checkout, then run the script
in the installed package environment with `--fixture FIXTURE --output NEW_DIR`.
It renames the original model/descriptor/plugin tree and original bundle so the
old paths are unavailable before replaying a copied bundle in another directory.
It requires two completed trials, equal task outcomes, and exact equality of
every stored NumPy trace array. Each output path must be new.

Schema 2 has its own body/task reset lifecycle. This example does not claim that
schema 1's explicit `native_keyframe` reset option is accepted by schema 2.
