"""Guard the published cohort and the corrected AGILE command channel."""
from pathlib import Path
import runpy
import shutil
import pytest

pytestmark = pytest.mark.core
BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "six_tasks"
MODULE = runpy.run_path(str(BENCH / "reproduce.py"))


def test_table_6_snapshot():
    result = {r["deployment"]: r for r in MODULE["summarize"]()}
    assert sum(r["trials"] for r in result.values()) == 4500
    assert result["t1_playground_cg"]["passed"] == 245
    assert result["t1_playground_ol"]["upright_pct"] == "65.3"
    assert result["g1_agile_ol"]["passed"] == 212
    assert result["g1_agile_cg"]["passed"] == 216
    assert result["g1_agile_ol"]["stop_go"] == 50


def test_reject_altered_count_file(tmp_path):
    shutil.copy(BENCH / "protocol.json", tmp_path)
    (tmp_path / "cells.csv").write_text("partial\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        MODULE["summarize"](tmp_path)

