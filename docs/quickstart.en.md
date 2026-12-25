# From installation to a reproducible experiment

Use **Python 3.12+** and the repository root for the examples below. The core
package provides the runner, component APIs, recording and evaluation tools.
Robot models and trained policies belong to their separately declared deployments.

## 1. Install and find an entry point

Create and activate an environment first (POSIX shell):

```bash
python3.12 -m venv .venv
. .venv/bin/activate
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1`. Then install the source and its declared core
dependencies using your configured package index:

```bash
python -m pip install -e .
python -m openmotion doctor
python -m openmotion controllers
python -m openmotion list bodies --check-files
```

For a provisioned offline environment with dependencies and the build backend
already installed, use `python -m pip install --no-index --no-deps
--no-build-isolation -e .` instead. An explicitly supplied release wheel can replace
the editable source; this snapshot does not assume a public PyPI release.
[Qualified dependency versions](../examples/general/requirements-qualified.txt)
describe the retained Linux environment, rather than a promise that every native
deployment accepts every compatible MuJoCo version.

`doctor` distinguishes required and optional dependencies. A catalog entry is
discovery information; `--check-files` tells you whether the expected local files
are present. For measured, scoped results rather than implementation references:

```bash
python -m openmotion methods --scope execution --id supermimic --json
python -m openmotion methods --scope execution --id agile_g1 --json
```

These queries do not start a simulator or certify your machine's runtime.

## 2. Load and run the supplied small deployment

The [contributor roundtrip](../examples/general/contributor_roundtrip/README.md)
includes a real XML model, body descriptor, controller plugin and executable task.
It needs no robot download or trained weights. Its task measures a motor-driven
joint in zero gravity; it is a component workflow example, not walking evidence.

From the repository root, copy it to a new working directory:

```bash
python -c "import shutil; shutil.copytree('examples/general/contributor_roundtrip', 'my_trial')"
cd my_trial
python -m openmotion --root . plugin-check plugin.py --json
python -c "from openmotion.bodies import load_body_descriptor; b=load_body_descriptor('body.yaml'); print(b.id, b.resolved_model_path)"
python -m openmotion --root . run experiment.yaml --output run
```

The experiment declares its body, plugin, task, two reset seeds and duration.
`run/runs.jsonl` contains the per-trial task outcome and relative trace path;
follow those paths to the recorded arrays. Keep unsuccessful and incomplete
trials alongside successful ones. Use new output names when repeating a run.

## 3. Export, resolve resources and rebuild

Continue in `my_trial`:

```bash
python -m openmotion bundle-export run --output bundle
python -m openmotion bundle-check bundle --json
python -m openmotion bundle-run bundle --output replay
python -m openmotion compare run replay --output comparison --json
```

`bundle-check` checks the manifest and resource identities without executing the
plugin. `bundle-run` executes the declared plugin and experiment. `compare`
compares existing run records; it does not run another controller.

The small fixture can carry its own XML and plugin. Larger bundles may declare
external requirements. Read the exact missing keys from `bundle-check`, then bind
your existing, matching files using the options accepted by that bundle format:

```bash
python -m openmotion bundle-check bundle --model ROBOT_ID=/path/to/scene.xml --policy ROBOT_ID=/path/to/policy.onnx --json
python -m openmotion bundle-run bundle --model ROBOT_ID=/path/to/scene.xml --policy ROBOT_ID=/path/to/policy.onnx --output replay_with_local_assets
```

`ROBOT_ID` is the bundle's declared identifier, not a new alias. Terrain bundles
also accept `--resource KEY=/path/to/file` for their exact declared keys. Bind only
the requirements actually reported by your bundle. A matching filename is not
enough: keep the model dependencies, checkpoint hashes and applicable notices.
No missing input is silently downloaded or replaced. See
[asset handling](community/network-and-assets.md).


## Next steps

[Body](integrate_a_body.md) · [Controller](integrate_a_controller.md) · [Task](integrate_a_benchmark.md) · [Benchmark](../benchmarks/six_tasks/README.md)
