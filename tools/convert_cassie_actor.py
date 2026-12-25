"""Convert the audited XHN-1 Cassie actor checkpoint to the OpenMotion npz contract.

The upstream Gaussian_FF_Actor uses no input normalization by default (obs_mean=0,
obs_std=1, README: "observation normalization WIP"), so the converted file carries
identity statistics. Weights are copied byte-identically from the pinned actor.pt.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True, help='cassie_native_source root')
    ap.add_argument('--checkpoint', default='nodelta_neutral_StateEst_symmetry_speed0-3_freq1-2')
    args = ap.parse_args()
    root = Path(args.source_root)
    repo = root
    import sys
    sys.path.insert(0, str(repo))
    actor_path = root / 'trained_models' / args.checkpoint / 'actor.pt'
    actor = torch.load(actor_path, map_location='cpu', weights_only=False)
    state = actor.state_dict()
    expected = {
        'actor_layers.0.weight': (256, 49), 'actor_layers.0.bias': (256,),
        'actor_layers.1.weight': (256, 256), 'actor_layers.1.bias': (256,),
        'means.weight': (10, 256), 'means.bias': (10,),
    }
    payload = {}
    for key, shape in expected.items():
        if key not in state:
            raise ValueError(f'missing actor parameter {key}')
        value = state[key].detach().cpu().numpy().astype(np.float32)
        if value.shape != shape:
            raise ValueError(f'shape mismatch {key}: {value.shape} != {shape}')
        payload[key] = value
    payload['obs_mean'] = np.zeros(49, dtype=np.float32)
    payload['obs_std'] = np.ones(49, dtype=np.float32)
    out = root / 'converted' / args.checkpoint / 'actor.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print({'output': str(out), 'sha256': digest, 'actor_pt_sha256': hashlib.sha256(actor_path.read_bytes()).hexdigest(),
           'obs_normalization': 'identity (upstream obs_mean=0, obs_std=1)'})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
