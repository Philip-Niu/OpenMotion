"""Build Cassie native terrain XML variants for the six-task qualification.

The native C `CassieSim` takes an XML path, so terrain is injected directly into
copies of the original `cassie.xml`. Geometry follows the frozen champion terrain
definitions (terrain_matrix.py) at H = 1.0 m: 8-degree ramp with exit platform,
four 0.06 m steps with exit platform, 12x10 seeded rough tiles, and a flat variant.
All generated files are written next to the original model so meshdir and texture
paths keep resolving.
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

H = 1.0
START = 0.8 * H
MU = 0.8


def add_box(worldbody, name, pos, half, quat=(1, 0, 0, 0), rgba='0.45 0.52 0.59 1'):
    ET.SubElement(worldbody, 'geom', {
        'name': name, 'type': 'box', 'pos': ' '.join(f'{v:.6f}' for v in pos),
        'size': ' '.join(f'{v:.6f}' for v in half), 'quat': ' '.join(f'{v:.6f}' for v in quat),
        'friction': f'{MU} 0.005 0.0001', 'condim': '3', 'conaffinity': '15',
        'rgba': rgba,
    })


def write_variant(source: Path, target: Path, terrain: str, seed: int = 1) -> dict:
    tree = ET.parse(source)
    root = tree.getroot()
    worldbody = root.find('worldbody')
    params: dict = {'terrain': terrain, 'H_m': H}
    if terrain == 'flat':
        tree.write(target, encoding='unicode')
        return params
    if terrain == 'ramp':
        angle = math.radians(8)
        length = 4 * H
        thick = 0.05 * H
        pos = [START + length / 2, 0, length * math.tan(angle) / 2 - thick / math.cos(angle)]
        half = [length / (2 * math.cos(angle)), 2 * H, thick]
        quat = [math.cos(angle / 2), 0, -math.sin(angle / 2), 0]
        add_box(worldbody, 'bench_ramp', pos, half, quat)
        height = length * math.tan(angle)
        add_box(worldbody, 'bench_ramp_exit', [24.8 * H, 0, height / 2], [20 * H, 2 * H, height / 2])
        params.update(ramp_angle_deg=8.0, ramp_length_m=length, ramp_rise_m=height, ramp_thickness_m=thick)
    elif terrain == 'steps':
        depth = 0.55 * H
        for i in range(4):
            height = (i + 1) * 0.06 * H
            add_box(worldbody, f'bench_step_{i}', [START + (i + 0.5) * depth, 0, height / 2],
                    [depth / 2, 2 * H, height / 2])
        add_box(worldbody, 'bench_steps_exit', [23 * H, 0, 0.12 * H], [20 * H, 2 * H, 0.12 * H])
        params.update(step_riser_heights_m=[(i + 1) * 0.06 for i in range(4)],
                      step_depth_m=depth, steps_exit_height_m=0.24 * H)
    elif terrain == 'rough':
        rng = np.random.default_rng(seed + 47000)
        tile = 0.3 * H
        heights = []
        for i in range(12):
            for j in range(10):
                height = float(rng.uniform(0.005, 0.05) * H)
                heights.append(height)
                add_box(worldbody, f'bench_tile_{i}_{j}',
                        [START + (i + 0.5) * tile, (j - 4.5) * tile, height / 2],
                        [tile / 2, tile / 2, height / 2], rgba='0.45 0.49 0.54 1')
        params.update(rough_tile_min_m=min(heights), rough_tile_max_m=max(heights),
                      rough_tile_size_m=tile, rough_seed=seed)
    else:
        raise ValueError(terrain)
    tree.write(target, encoding='unicode')
    return params


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    args = ap.parse_args(argv)
    root = Path(args.source_root)
    source = root / 'cassie/cassiemujoco/cassie.xml'
    out = {}
    for terrain in ('flat', 'ramp', 'steps', 'rough'):
        target = source.with_name(f'cassie_bench_{terrain}.xml')
        out[terrain] = write_variant(source, target, terrain)
    manifest = {'schema': 'openmotion.cassie_native_terrain.v1', 'H_m': H, 'start_x_m': START,
                'variants': out}
    (root / 'terrain_manifest_v1.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
