#!/usr/bin/env python3
"""Build the offline, project-level OpenMotion atlas page.

The atlas is deliberately derived from the same registries as the programme
matrix.  It is a scope and provenance view, not a leaderboard: no score is
pooled across bodies, algorithms, tasks, privileges, or evidence states.
"""
from __future__ import annotations

import html
import json
from pathlib import Path


def _read(root: Path, relative: str) -> dict:
    return json.loads((root / relative).read_text(encoding="utf-8"))


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def build_atlas(root: Path) -> str:
    contract = _read(root, "openmotion/catalog/program_contract_v1.json")
    inventory = _read(root, "openmotion/catalog/program_inventory_20261003.json")
    domains = _read(root, "openmotion/catalog/motion_domains_v1.json")
    evidence = _read(root, "evidence/index_v05.json")
    audit = _read(root, "evidence/platform_surface_audit.json")

    counts = inventory.get("counts", {})
    counts = {**inventory.get("catalog", {}), **inventory.get("runtime", {}), **counts}
    snapshot = contract.get("current_snapshot", {})
    gate_status = contract.get("gate_status", {})
    evidence_rows_source = evidence.get("records", evidence.get("manifests", []))
    evidence_counts = {
        "total": len(evidence_rows_source),
        "benchmark": sum(1 for row in evidence_rows_source
                          if row.get("state") == "benchmark"),
        "pending": sum(1 for row in evidence_rows_source
                        if row.get("state") == "pending_verification"),
        "curated": sum(1 for row in evidence_rows_source
                        if row.get("state") == "curated_only"),
    }
    cards = [
        ("Robot profiles", counts.get("robot_profiles", snapshot.get("robot_profiles", 0)),
         "catalog cards"),
        ("Algorithm records", counts.get("algorithm_records", snapshot.get("algorithm_records", 0)),
         "mechanisms and baselines"),
        ("Task specifications", counts.get("task_specifications", snapshot.get("task_specifications", 0)),
         "versioned capability questions"),
        ("Motion domains", counts.get("motion_domains", snapshot.get("motion_domains", 0)),
         "active plus planned"),
        ("Controller factories", counts.get("registered_controller_factories",
                                               snapshot.get("registered_controller_factories", 0)),
         "typed runtime adapters"),
        ("Evidence cohorts", evidence_counts["total"],
         f"{evidence_counts['benchmark']} benchmark eligible"),
    ]
    card_html = "\n".join(
        f'<div class="card"><strong>{_esc(value)}</strong><span>{_esc(label)}</span>'
        f'<small>{_esc(note)}</small></div>' for label, value, note in cards
    )

    domain_rows = "\n".join(
        '<tr><td><code>{}</code></td><td><span class="status {}">{}</span></td>'
        '<td>{}</td><td>{}</td></tr>'.format(
            _esc(row.get("id", "")),
            "active" if row.get("status") == "active" else "planned",
            _esc(row.get("status", "")),
            _esc(row.get("question", "")),
            _esc(", ".join(row.get("task_tracks", []))),
        ) for row in domains.get("domains", [])
    )

    def gate_class(value: str) -> str:
        return "pass" if value.startswith("passed") else ("plan" if value in {"planned", "planning_only"} else "wait")

    gate_rows = "\n".join(
        '<tr><td><code>{}</code></td><td><span class="status {}">{}</span></td></tr>'.format(
            _esc(name), gate_class(str(value)), _esc(value)
        ) for name, value in gate_status.items()
    )

    evidence_rows = "\n".join(
        '<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>'.format(
            _esc(row.get("cohort_id", row.get("evidence_id", row.get("id", "")))),
            _esc(row.get("state", row.get("evidence_state", "unknown"))),
            _esc(", ".join(row.get("body_profiles", row.get("robots", []))) or "—"),
            _esc(", ".join(row.get("tasks", [])) or "—"),
        ) for row in evidence_rows_source
    ) or '<tr><td colspan="4">No evidence manifests indexed.</td></tr>'

    benchmark_claim = bool(audit.get("benchmark_claim", contract.get("current_snapshot", {}).get("benchmark_claim", False)))
    claim_text = "No benchmark claim is currently published." if not benchmark_claim else "Benchmark cohorts are present; inspect their manifests before comparison."
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenMotion Atlas</title>
<style>
:root {{ --ink:#17202b; --muted:#667085; --line:#d9e0e8; --blue:#1f5f8b; --blue2:#eaf3fa; --green:#24745b; --green2:#e8f6ef; --amber:#8b5a16; --amber2:#fff4df; --paper:#fbfcfe; }}
* {{ box-sizing:border-box; }} body {{ margin:0; font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--paper); line-height:1.5; }}
main {{ max-width:1220px; margin:0 auto; padding:42px 28px 64px; }} header {{ display:flex; justify-content:space-between; gap:30px; align-items:flex-end; border-bottom:2px solid var(--ink); padding-bottom:20px; }}
h1 {{ margin:0; font-size:42px; letter-spacing:-.04em; }} h2 {{ margin:36px 0 12px; font-size:22px; }} p {{ max-width:920px; margin:8px 0; }} .eyebrow {{ color:var(--blue); font-weight:700; letter-spacing:.12em; text-transform:uppercase; font-size:12px; }}
.links {{ text-align:right; font-size:13px; }} a {{ color:var(--blue); text-decoration:none; }} a:hover {{ text-decoration:underline; }}
.hero {{ margin:26px 0 20px; padding:22px 24px; border:1px solid #b8cede; border-radius:14px; background:linear-gradient(135deg,#f4f9fd,#fff); }} .axis {{ font-family:ui-monospace,SFMono-Regular,monospace; color:var(--blue); font-size:16px; font-weight:700; }}
.cards {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:10px; margin-top:22px; }} .card {{ border:1px solid var(--line); background:#fff; border-radius:10px; padding:14px 12px; min-height:104px; display:flex; flex-direction:column; }} .card strong {{ font-size:27px; line-height:1.1; }} .card span {{ font-weight:700; margin-top:7px; font-size:13px; }} .card small {{ color:var(--muted); margin-top:auto; font-size:11px; }}
.notice {{ margin-top:18px; padding:13px 16px; border-left:4px solid var(--amber); background:var(--amber2); color:#5a3a0f; }}
.grid2 {{ display:grid; grid-template-columns:1.2fr .8fr; gap:20px; align-items:start; }} .panel {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }} .panel h3 {{ margin:0; padding:14px 16px; background:var(--blue2); font-size:16px; }} table {{ width:100%; border-collapse:collapse; font-size:13px; }} th,td {{ padding:9px 12px; text-align:left; vertical-align:top; border-top:1px solid var(--line); }} th {{ color:var(--muted); font-weight:600; background:#fcfdff; }} code {{ font-size:12px; }} .status {{ display:inline-block; border-radius:999px; padding:2px 8px; font-size:11px; font-weight:700; }} .status.active,.status.pass {{ color:var(--green); background:var(--green2); }} .status.planned,.status.plan {{ color:var(--amber); background:var(--amber2); }} .status.wait {{ color:#7a3f62; background:#f8eaf2; }}
.footer {{ margin-top:34px; color:var(--muted); font-size:12px; border-top:1px solid var(--line); padding-top:15px; }}
@media(max-width:900px) {{ .cards {{ grid-template-columns:repeat(3,1fr); }} .grid2 {{ grid-template-columns:1fr; }} header {{ display:block; }} .links {{ text-align:left; margin-top:12px; }} }}
@media(max-width:560px) {{ main {{ padding:26px 14px; }} h1 {{ font-size:32px; }} .cards {{ grid-template-columns:repeat(2,1fr); }} }}
</style></head><body><main>
<header><div><div class="eyebrow">OpenMotion · programme atlas</div><h1>From showcase to motion infrastructure</h1></div>
<div class="links"><a href="START_HERE.html">Start here</a><br><a href="docs/OPENMOTION_GRAND_PROGRAM_v1.md">Grand programme</a> · <a href="openmotion/catalog/program_contract_v1.json">Contract JSON</a></div></header>
<section class="hero"><p>OpenMotion is a versioned map of robot motion research. Every claim is addressed by one shared coordinate system:</p><p class="axis">algorithm × body × task × information privilege × evidence</p><p>The 10×10 biped page is a curated projection. This atlas is the project-level view used to grow adapters, protocols, evidence and release artifacts across motion domains.</p></section>
<div class="cards">{card_html}</div>
<div class="notice"><strong>Evidence boundary.</strong> {_esc(claim_text)} Catalog entries, curated clips and training telemetry remain visible with their own states.</div>
<h2>Domain expansion map</h2><div class="panel"><table><thead><tr><th>Domain</th><th>State</th><th>Capability question</th><th>Tracks</th></tr></thead><tbody>{domain_rows}</tbody></table></div>
<h2>Release and evidence surfaces</h2><div class="grid2"><div class="panel"><h3>Evidence cohorts</h3><table><thead><tr><th>Cohort</th><th>State</th><th>Body</th><th>Task</th></tr></thead><tbody>{evidence_rows}</tbody></table></div>
<div class="panel"><h3>Promotion gates</h3><table><thead><tr><th>Gate</th><th>Status</th></tr></thead><tbody>{gate_rows}</tbody></table></div></div>
<h2>Navigate the platform</h2><div class="panel"><table><tbody>
<tr><td><strong>Catalog</strong></td><td><a href="openmotion/catalog/robots.json">robots</a> · <a href="openmotion/catalog/algorithms.json">algorithms</a> · <a href="openmotion/catalog/task_registry_v1.json">tasks</a> · <a href="openmotion/catalog/runtime_support.json">runtime</a></td></tr>
<tr><td><strong>Coverage</strong></td><td><a href="docs/program_matrix_v1.md">programme matrix</a> · <a href="docs/coverage_graph_v1.md">coverage graph</a> · <a href="evidence/platform_surface_audit.json">platform audit</a></td></tr>
<tr><td><strong>Contribution</strong></td><td><a href="docs/community/plugin-contracts.md">plugin contracts</a> · <a href="docs/community/roadmap.md">roadmap</a> · <a href="docs/community/CONTRIBUTING.md">contributing</a></td></tr>
<tr><td><strong>Presentation</strong></td><td><a href="biped_challenge.html">biped challenge</a> · <a href="walking_matrix_10x10.html">10×10 curated view</a> (<code>biped_10x10</code>)</td></tr>
</tbody></table></div>
<div class="footer">Generated from canonical registries. The page is offline and contains no external assets. Generated by <code>tools/build_program_atlas.py</code>.</div>
</main></body></html>'''


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = (args.output or (root / "program_atlas.html")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_atlas(root), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
