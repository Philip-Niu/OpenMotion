"""Run the bundled two-seed MuJoCo experiment and compare a replay."""
from __future__ import annotations

import subprocess
import json
import numpy as np
import sys
import tempfile
from pathlib import Path


def main() -> None:
    fixture = Path(__file__).resolve().parent / "general" / "contributor_roundtrip"
    out = Path(tempfile.mkdtemp(prefix="openmotion-"))
    print(f"Experiment directory: {out}", flush=True)

    def cli(*args: str | Path) -> None:
        subprocess.run([sys.executable, "-m", "openmotion", *args], cwd=fixture, check=True)

    cli("--root", fixture, "run", "experiment.yaml", "--output", out / "run")
    cli("bundle-export", out / "run", "--output", out / "bundle")
    cli("bundle-check", out / "bundle", "--json")
    cli("bundle-run", out / "bundle", "--output", out / "replay")
    cli("compare", out / "run", out / "replay", "--output", out / "comparison", "--json")
    comparison = json.loads((out / "comparison/comparison.json").read_text(encoding="utf-8"))
    traces = sorted((out / "run").glob("trace_*.npz"))
    if not comparison["compatible"] or len(traces) != 2:
        raise RuntimeError("Missing or incompatible experiment traces")
    for trace in traces:
        with np.load(trace, allow_pickle=False) as original, np.load(
            out / "replay" / trace.name, allow_pickle=False
        ) as replay:
            if set(original.files) != set(replay.files):
                raise RuntimeError("Trace fields differ")
            for field in original.files:
                np.testing.assert_array_equal(original[field], replay[field])
    print(f"Run and replay verified. Results: {out}")


if __name__ == "__main__":
    main()
