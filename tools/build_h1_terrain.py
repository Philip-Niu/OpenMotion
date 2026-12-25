"""Build H1 terrain variants for the six-task development pilot.

The upstream unitree_rl_gym H1 scene is a flat plane; variants inject boxes into a copy of
the scene next to the original so the `include file="h1.xml"` and mesh paths keep working.
Geometry follows the frozen champion terrain definitions at H = 0.98 m (H1 profile height).
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

H = 0.98
START = 0.8 * H
MU = 0.8


def add_box(worldbody, name, pos, half, quat=(1, 0, 0, 0), rgba='0.45 0.52 0.59 1'):
    ET.SubElement(worldbody, 'geom', {
        'name': name, 'type': 'box', 'pos': ' '.join(f'{v:.6f}' for v in pos),
        'size': ' '.join(f'{v:.6f}' for v in half), 'quat': ' '.join(f'{v:.6f}' for v in quat),
        'friction': f'{MU} 0.005 0.0001', 'condim': '3', 'conaffinity': '15', 'rgba': rgba,
    })


def write_variant(source: Path, target: Path, terrain: str, seed: int = 1) -> dict:
    tree = ET.parse(source)
    worldbody = tree.getroot().find('worldbody')
    params = {'terrain': terrain, 'H_m': H}
    if terrain == 'flat':
        tree.write(target, encoding='unicode')
        return params
    if terrain == 'ramp':
        angle = math.radians(8)
        length = 4 * H
        thick = .05 * H
        add_box(worldbody, 'bench_ramp',
                [START + length / 2, 0, length * math.tan(angle) / 2 - thick / math.cos(angle)],
                [length / (2 * math.cos(angle)), 2 * H, thick],
                [math.cos(angle / 2), 0, -math.sin(angle / 2), 0])
        height = length * math.tan(angle)
        add_box(worldbody, 'bench_ramp_exit', [24.8 * H, 0, height / 2], [20 * H, 2 * H, height / 2])
        params.update(ramp_angle_deg=8.0, ramp_length_m=length, ramp_rise_m=height)
    elif terrain == 'steps':
        depth = .55 * H
        for i in range(4):
            height = (i + 1) * .06 * H
            add_box(worldbody, f'bench_step_{i}', [START + (i + .5) * depth, 0, height / 2],
                    [depth / 2, 2 * H, height / 2])
        add_box(worldbody, 'bench_steps_exit', [23 * H, 0, .12 * H], [20 * H, 2 * H, .12 * H])
        params.update(step_riser_heights_m=[(i + 1) * .06 * H for i in range(4)], step_depth_m=depth)
    elif terrain == 'rough':
        rng = np.random.default_rng(seed + 47000)
        tile = .3 * H
        heights = []
        for i in range(12):
            for j in range(10):
                height = float(rng.uniform(.005, .05) * H)
                heights.append(height)
                add_box(worldbody, f'bench_tile_{i}_{j}',
                        [START + (i + .5) * tile, (j - 4.5) * tile, height / 2],
                        [tile / 2, tile / 2, height / 2], rgba='0.45 0.49 0.54 1')
        params.update(rough_tile_min_m=min(heights), rough_tile_max_m=max(heights),
                      rough_tile_size_m=tile, rough_seed=seed)
    else:
        raise ValueError(terrain)
    tree.write(target, encoding='unicode')
    return params


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    args = ap.parse_args(argv)
    scene = Path(args.scene)
    out = {}
    for terrain in ('flat', 'ramp', 'steps', 'rough'):
        out[terrain] = write_variant(scene, scene.with_name(f'scene_bench_{terrain}.xml'), terrain)
    manifest = {'schema': 'openmotion.h1_terrain.v1', 'H_m': H, 'start_x_m': START, 'variants': out}
    (scene.parent / 'terrain_manifest_v1.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
