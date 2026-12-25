"""Render a self-contained HTML view of the published six-task matrix."""
import argparse
from html import escape
from pathlib import Path
from build_algorithm_body_task_matrix import report_matrix


def render():
    matrix = report_matrix()
    head = "".join(f"<th>{escape(t.replace('_', ' ').title())}</th>" for t in matrix["tasks"])
    lines = []
    for row in matrix["results"]:
        name = escape(row["deployment"].rsplit("_", 1)[0].replace("_", " "))
        cells = []
        for t in matrix["tasks"]:
            rate = row[t] / matrix["n_per_cell"]
            cells.append(f'<td style="background:rgba(12,147,141,{0.43*rate:.3f})">{row[t]}</td>')
        lines.append(f'<tr><th>{name}</th><td>{row["mode"]}</td>{"".join(cells)}'
                     f'<td><b>{row["rate_pct"]}%</b></td><td>{row["upright_pct"]}%</td></tr>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenMotion | Six tasks on eight bipeds</title>
<style>
body{{font:16px/1.5 system-ui;color:#143445;max-width:1180px;margin:4vw auto;padding:0 4vw}}
small{{font-weight:700;color:#05736d}}h1{{font:600 clamp(29px,4vw,49px) Georgia;margin:.3em 0}}
table{{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.55em .75em;text-align:right;border-bottom:1px solid #dce4e4}}
th:first-child{{text-align:left;white-space:nowrap}}thead{{background:#163c4a;color:white}}
p{{max-width:80ch}}div{{overflow:auto}}tbody tr:hover{{background:#eef6f5}}
</style><main><small>Fortune AI &nbsp; / &nbsp; OpenMotion</small>
<h1>Six tasks on eight bipeds</h1><p>Each task column counts passes out of 50.
The final columns pool 300 trials per deployment. Upright counts trials reaching 20 seconds.</p>
<div><table><thead><tr><th>Controller</th><th>Mode</th>{head}<th>Overall</th><th>Upright</th></tr></thead>
<tbody>{''.join(lines)}</tbody></table></div>
<p><b>OL</b> uses preset commands. <b>CG</b> corrects heading using lateral position and yaw.
Both modes retain the policy’s feedback loop.</p></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("openmotion.html"))
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as dest:
        dest.write(render())
    print(args.output.resolve())

