"""Print report deployment × task counts and optionally export one JSON file."""
import argparse
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def report_matrix():
    report = runpy.run_path(str(ROOT / "benchmarks" / "six_tasks" / "reproduce.py"))
    return {"schema": "openmotion.report.six_tasks.v1", "tasks": report["TASKS"],
            "n_per_cell": 50, "results": report["summarize"]()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    content = json.dumps(report_matrix(), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(content + "\n")
    else:
        print(content)

