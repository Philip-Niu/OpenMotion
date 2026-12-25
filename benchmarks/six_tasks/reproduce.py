#!/usr/bin/env python3
"""Recompute Table 6 from aggregate task counts, using only the standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ("flat_tracking", "slope_traversal", "step_traversal", "rough_traversal", "stop_go", "push_recovery")


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = k / n
    center = p + z**2 / (2*n)
    delta = z * math.sqrt(p*(1-p)/n + z**2 / (4*n**2))
    factor = 100 / (1 + z**2/n)
    return max(0, (center-delta)*factor), min(100, (center+delta)*factor)


def load_cells(folder: Path = HERE) -> dict[str, dict]:
    meta = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    source = folder / "cells.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta["cells_sha256"]:
        raise ValueError("cells.csv differs from the report snapshot")
    rows = {}
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key, task = row["deployment"], row["task"]
            if task not in TASKS or row["mode"] not in ("CG", "OL"):
                raise ValueError(f"Unknown task or command mode for {key}")
            cell = rows.setdefault(key, {"robot": row["robot"], "mode": row["mode"], "cells": {}})
            if task in cell["cells"] or any(row[k] != cell[k] for k in ("robot", "mode")):
                raise ValueError(f"Duplicate or inconsistent record for {key} / {task}")
            n, passed, upright = (int(row[k]) for k in ("n", "passed", "upright"))
            if n != 50 or not 0 <= passed <= upright <= n:
                raise ValueError(f"Invalid task counts for {key} / {task}")
            cell["cells"][task] = row
    if len(rows) != 15 or len({v["robot"] for v in rows.values()}) != 8:
        raise ValueError("Expected 15 configurations on 8 bodies")
    if any(set(item["cells"]) != set(TASKS) for item in rows.values()):
        raise ValueError("Each configuration needs six distinct tasks")
    return rows


def summarize(folder: Path = HERE) -> list[dict]:
    results = []
    for name, item in load_cells(folder).items():
        cells = item["cells"]
        counts = {t: int(cells[t]["passed"]) for t in TASKS}
        n = sum(int(cells[t]["n"]) for t in TASKS)
        upright = sum(int(cells[t]["upright"]) for t in TASKS)
        passed = sum(counts.values())
        low, high = wilson(passed, n)
        results.append(dict(deployment=name, mode=item["mode"], **counts,
                            passed=passed, trials=n, rate_pct=f"{100*passed/n:.1f}",
                            low95_pct=f"{low:.1f}", high95_pct=f"{high:.1f}",
                            upright_pct=f"{100*upright/n:.1f}",
                            flat_cot=f"{float(cells['flat_tracking']['mean_cot']):.2f}"))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Create a new CSV with the 15 rows of Table 6")
    args = parser.parse_args()
    rows = summarize()
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Deployment                    Passes    Rate       Wilson 95%     Upright    CoT")
    for r in rows:
        print(f"{r['deployment']:<28} {r['passed']:3}/{r['trials']} {r['rate_pct']:>6}%"
              f"    [{r['low95_pct']:>4}, {r['high95_pct']:>4}]    {r['upright_pct']:>5}%    {r['flat_cot']}")
    print(f"{len(rows)} configurations, {len(rows)*len(TASKS)} cells, {sum(r['trials'] for r in rows):,} scored trials")


if __name__ == "__main__":
    main()
