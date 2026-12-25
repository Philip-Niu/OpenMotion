"""Plot the independent TWIST2 motion-tracking track from frozen records."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(r'/path/to/openmotion\Paper\data\twist2_motion_track_v1')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8})
rows = list(csv.DictReader((DATA / 'test_summary.csv').open(encoding='utf-8')))
clips = [r['clip'].replace('0807_yanjie_walk_', 'clip ').replace('.pkl', '') for r in rows]
success = [float(r['success_rate']) * 100 for r in rows]
joint = [float(r['mean_joint_tracking_rmse_rad']) for r in rows]
height = [float(r['mean_root_height_rmse_m']) for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
ax = axes[0]
bars = ax.bar(clips, success, color='#007E80', width=0.55)
ax.set_ylim(0, 105)
ax.set_ylabel('Task success (%)')
ax.set_title('TWIST2 motion track: success per clip', color='#24425f', fontsize=8)
for bar, value in zip(bars, success):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f'{value:.0f}', ha='center', fontsize=7)
ax = axes[1]
x = np.arange(len(clips))
ax.bar(x - 0.18, joint, width=0.34, color='#376CA5', label='joint RMSE (rad)')
ax.bar(x + 0.18, height, width=0.34, color='#C48628', label='root-height RMSE (m)')
ax.set_xticks(x)
ax.set_xticklabels(clips)
ax.set_title('Tracking error per clip', color='#24425f', fontsize=8)
ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout()
out = DATA / 'twist2_motion_track_panel'
fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
fig.savefig(out.with_suffix('.svg'), bbox_inches='tight')
fig.savefig(out.with_suffix('.png'), dpi=300, bbox_inches='tight')
print('wrote', out)
