# External benchmark examples

| File | Purpose | Evidence level |
| --- | --- | --- |
| `humanoidbench_walk.yaml` | Pinned HumanoidBench `h1hand-walk-v0` configuration record | `api_smoke` (no policy claim) |

`humanoidbench_walk.yaml` is a valid, parseable YAML document. It records the
configuration used by the revision run; the CLI takes the equivalent values as
flags. `body` must agree with the task id prefix (`h1hand-walk-v0` → `h1hand`).

```bash
python tools/openmotion_external_benchmark.py smoke \
  --repo "$REPO" --python "$PY" --task h1hand-walk-v0 --body h1hand \
  --seed 0 --steps 50 --policy zero \
  --external-pythonpath "$HB_EXTRA" --output "$OUT"
```

`MUJOCO_GL=egl` is required on a headless host for the MuJoCo render
context; the CPU physics still runs on the host and the EGL context is used for
rendering setup. This is not a zero-GPU measurement.

The pinned source is a codeload tarball at commit
`cb1189039151c8aadaaa987b442da54383c87fab`; `humanoid-bench/SOURCE_ARCHIVE.json`
records its SHA-256 and URL because the extracted directory is not a git checkout.

Outputs: `record.json`, `trace.npz`, `manifest.json`, `SHA256SUMS.json`, and
`job.json`. `export-result` maps them to `openmotion.external_result.v1`, which the
public `python -m openmotion result-check` validator accepts.

See `Source/docs/benchmark_revision_report.md` for the fix log and evidence.
