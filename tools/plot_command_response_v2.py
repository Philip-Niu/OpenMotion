"""Publication plots of frozen command-response analysis; never edits raw trials."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

BLUE, ORANGE, GRAY, INK = '#17628f', '#b85b16', '#687b86', '#152e3c'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root, output):
    analysis_path = root / 'analysis.json'
    a = json.loads(analysis_path.read_text(encoding='utf-8'))
    p = a['protocol']
    assert a['schema'] == 'openmotion.command_response_analysis.v2'
    assert len(a['groups']) == 3
    output.mkdir(parents=True, exist_ok=True)
    for font in ('Times New Roman', 'SimSun'):
        font_manager.findfont(font, fallback_to_default=False)
    specs = []
    for group in a['groups']:
        name = f"{group['deployment']}__tracking__{p['seeds'][0]}.json"
        assert digest(root / name) == a['source_files_sha256'][name]
        r = json.loads((root / name).read_text())
        specs.append((group, math.sqrt(p['gravity_m_s2'] * r['H']),
                      math.sqrt(p['gravity_m_s2'] / r['H'])))

    words = {
        'en': dict(profile='(a) Shared command profile', response='Measured speed / √(gH)',
                   command='Requested speed / √(gH)', time='Dimensionless time τ',
                   ascending='Increasing command', descending='Decreasing command',
                   zero='Zero-input comparison', identity='Ideal response',
                   stop='Time to confirmed stop (τ)', transition='Command before stop / √(gH)',
                   confirmed='Confirmed', censored='Not confirmed by observation end',
                   count='confirmed', sample='reset seeds per condition'),
        'zh': dict(profile='(a) 共同指令序列', response='实测速度 / √(gH)',
                   command='目标速度 / √(gH)', time='无量纲时间 τ',
                   ascending='递增指令', descending='递减指令',
                   zero='零输入对照', identity='理想响应',
                   stop='确认停稳用时 (τ)', transition='停止前指令 / √(gH)',
                   confirmed='已确认', censored='观测结束时未确认',
                   count='已确认', sample='个初态种子 / 条件')}
    names = ['G1', 'T1', 'MicroDuck']
    plot_data = []
    for lang in ('en', 'zh'):
        t = words[lang]
        with plt.rc_context({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 9,
                             'axes.titlesize': 11, 'axes.spines.top': False,
                             'axes.spines.right': False, 'axes.linewidth': .7,
                             'pdf.fonttype': 42, 'savefig.facecolor': 'white'}):
            fig = plt.figure(figsize=(174 / 25.4, 164 / 25.4))
            gs = fig.add_gridspec(3, 3, height_ratios=[.58, 1.25, 1.08],
                                  left=.105, right=.985, bottom=.1, top=.95,
                                  hspace=.72, wspace=.29)
            profile = fig.add_subplot(gs[0, :])
            edges = np.r_[0, p['segment_end_tau']]
            profile.stairs(p['forward_command_sqrt_gH'], edges, baseline=None,
                           color=INK, linewidth=1.5)
            for index in (10, 12, 14):
                profile.axvspan(edges[index], edges[index + 1], color=BLUE, alpha=.09)
            profile.set(title=t['profile'], xlim=(0, edges[-1]), ylim=(-.005, .175),
                        xticks=np.arange(0, 241, 30), yticks=[0, .075, .15],
                        xlabel=t['time'])
            profile.set_ylabel('v / √(gH)')

            response_axes, stop_axes = [], []
            all_response = [0., .15]
            for j, (group, velocity_scale, time_scale) in enumerate(specs):
                ax = fig.add_subplot(gs[1, j]); response_axes.append(ax)
                asc = list(range(0, 6)); desc = list(range(6, 11))
                # Seed is the sampling unit. Native-time final-third means come
                # from the frozen analyzer; no additional smoothing or fitting.
                for indices, cond, color, marker, linestyle in (
                    (asc, 'tracking_mean', BLUE, 'o', '-'),
                    (desc, 'tracking_mean', ORANGE, '^', '-'),
                    (asc, 'zero_mean', GRAY, 's', ':')):
                    x, means, spread = [], [], []
                    for index in indices:
                        row = group['response_curve'][index]
                        values = [pair[cond][0] / velocity_scale for pair in row['pairs']
                                  if pair['available']]
                        x.append(row['target_sqrt_gH'])
                        means.append(np.mean(values) if values else np.nan)
                        spread.append(np.std(values, ddof=1) if len(values) > 1 else np.nan)
                        if values:
                            all_response.extend(values)
                            ax.scatter(np.full(len(values), x[-1]), values, color=color,
                                       marker=marker, s=7, alpha=.18, linewidths=0)
                        if lang == 'en':
                            plot_data.append(dict(body=group['deployment'], segment=index,
                                                  series=cond, target=x[-1], values=values,
                                                  available=len(values), planned=len(p['seeds'])))
                    ax.errorbar(x, means, yerr=spread, color=color, marker=marker,
                                markersize=3, linestyle=linestyle, linewidth=1.05,
                                elinewidth=.8, capsize=1.8)
                ax.plot([0, .15], [0, .15], '--', color='#aab6bc', linewidth=.8, zorder=0)
                ax.set(title=f'({chr(98+j)}) {names[j]}', xlim=(-.008, .158),
                       xticks=[0, .05, .1, .15], xlabel=t['command'])
                if j == 0:
                    ax.set_ylabel(t['response'])

                stop = fig.add_subplot(gs[2, j]); stop_axes.append(stop)
                entries = group['stopping']['tracking'][:3]
                for x, entry in enumerate(entries):
                    for i, value in enumerate(entry['values']):
                        offset = (i - (len(entry['values']) - 1) / 2) * .012
                        known = value['latency_s'] is not None
                        end = value['latency_s'] if known else value['observed_s']
                        if end is None:
                            continue  # Counts retain all planned trials below.
                        stop.scatter(x + offset, end * time_scale, marker='o' if known else '^',
                                     s=15, facecolors=BLUE if known else 'white',
                                     edgecolors=BLUE if known else ORANGE, linewidths=.7,
                                     alpha=.65 if known else .8)
                    stop.text(x, 17.15, f"{entry['confirmed']}/{entry['planned']}",
                              ha='center', va='center', fontsize=9, color=INK)
                stop.set(title=f'({chr(101+j)}) {names[j]}', xlim=(-.5, 2.5),
                         ylim=(0, 18.6), xticks=[0, 1, 2], xticklabels=['0.03', '0.12', '0.06'],
                         yticks=[0, 5, 10, 15], xlabel=t['transition'])
                if j == 0:
                    stop.set_ylabel(t['stop'])
            upper = max(.17, math.ceil(max(all_response) * 100) / 100 + .005)
            lower = min(-.005, math.floor(min(all_response) * 100) / 100 - .005)
            for j, ax in enumerate(response_axes):
                ax.set_ylim(lower, upper)
                if j:
                    ax.tick_params(labelleft=False)
            for j, ax in enumerate(stop_axes):
                if j:
                    ax.tick_params(labelleft=False)
            for ax in [profile, *response_axes, *stop_axes]:
                ax.grid(axis='y', linewidth=.45, color='#e1e7ea')
                ax.tick_params(length=2.5, pad=2)
            fig.legend(handles=[Line2D([], [], color=BLUE, marker='o', markersize=3, label=t['ascending']),
                                Line2D([], [], color=ORANGE, marker='^', markersize=3, label=t['descending']),
                                Line2D([], [], color=GRAY, linestyle=':', marker='s', markersize=3, label=t['zero'])],
                       loc='center', bbox_to_anchor=(.55, .757), ncol=3, frameon=False,
                       handlelength=1.5, columnspacing=1)
            fig.legend(handles=[Line2D([], [], color='#aab6bc', linestyle='--', label=t['identity']),
                                Line2D([], [], color=BLUE, marker='o', linestyle='none', markersize=4, label=t['confirmed']),
                                Line2D([], [], color=ORANGE, marker='^', markerfacecolor='white', linestyle='none',
                                       markersize=4, label=t['censored'])],
                       loc='lower center', bbox_to_anchor=(.55, .005), ncol=3, frameon=False,
                       handlelength=1.5, columnspacing=1)
            for ext in ('pdf', 'png'):
                fig.savefig(output / f'command_response_v2_{lang}.{ext}', dpi=300)
            plt.close(fig)
    provenance = dict(schema='openmotion.command_response_figure.v2', study_role=p['study_role'],
                      analysis_sha256=digest(analysis_path), plot_source_sha256=digest(Path(__file__)),
                      independent_unit='reset seed; frozen policies and fixed command profile',
                      transforms=['Protocol command profile uses nominal dimensionless boundaries.',
                                  'Response points use actual native-time final-third intervals.',
                                  'Faint points are all available seed values, solid marks are mean +/- sample SD.',
                                  'Increasing and decreasing command branches retain their temporal order.',
                                  'Confirmed-stop latency is end of the third qualifying nonoverlapping bin.',
                                  'Open triangles mark observation-end censoring, not measured stopping times.',
                                  'Stop-count denominators retain every planned reset seed.',
                                  'The extended final zero hold is excluded from plotted counts to avoid double counting.'],
                      response_source_values=plot_data)
    (output / 'command_response_v2_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.cohort, args.output)
