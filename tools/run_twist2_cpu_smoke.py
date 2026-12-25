"""Bounded native-model physical replay after TWIST2 CPU contract qualification."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openmotion.integrations.twist2.runtime import Replay, inverse_xyzw
from openmotion.model_assets import semantic_model_sha256


def main(root, output, seconds):
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError('smoke duration must be within (0,30] seconds')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('new output directory required')
    import torch
    import mujoco
    torch.set_num_threads(1)
    from openmotion.integrations.twist2 import runtime
    replay = Replay(root)
    m, d = replay.model, replay.data
    H = float(d.qpos[2]); initial = d.qpos.copy()
    ticks = math.ceil(seconds / m.opt.timestep)
    frozen = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(runtime.__file__)]}
    manifest = dict(schema='openmotion.twist2_physical_smoke.v1', stage='deployment_smoke',
                    planned_s=ticks * float(m.opt.timestep), policy_hz=100, reference_hz=50,
                    physics_dt=float(m.opt.timestep), source_sha256=frozen,
                    model_sha256=semantic_model_sha256(m), initial_qpos=initial.tolist(),
                    stop_limits=dict(height_fraction_of_initial=.45,tilt_rad=1.),
                    assets=[{k:f[k] for k in ('path','sha256')} for f in replay.reference.manifest['required_files']],
                    upstream_success=None,
                    transport='simulation clock: reference at ticks 0,20,...; policy at 0,10,...; native PD every tick')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    rows=[]; reason='horizon'; begin=time.perf_counter(); error=None
    try:
        for i in range(ticks):
            replay.tick()
            finite=all(np.isfinite(getattr(d,k)).all() for k in ('qpos','qvel','ctrl'))
            qw=d.qpos[3:7]
            tilt=math.acos(float(np.clip(1-2*(qw[1]**2+qw[2]**2),-1,1))) if finite else np.nan
            if not finite: reason='nonfinite'
            elif d.qpos[2] < .45*H: reason='height_limit'
            elif tilt > 1.: reason='tilt_limit'
            if i%10==0 or reason!='horizon' or i==ticks-1:
                rows.append(dict(time_s=float(d.time),qpos=d.qpos.copy(),qvel=d.qvel.copy(),
                                 ctrl=d.ctrl.copy(),reference35=replay.held_command.copy(),
                                 raw_action=replay.last_action.copy(),tilt_rad=tilt,
                                 native_velocity_body=inverse_xyzw(qw[[1,2,3,0]],d.qvel[:3])))
            if reason!='horizon':break
    except Exception as exc:
        reason='infrastructure_error';error=f'{type(exc).__name__}: {exc}'
    values={k:np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
    path=output/'trace.npz';np.savez_compressed(path,**values)
    metrics={}
    if rows and all(np.isfinite(v).all() for v in values.values()):
        metrics=dict(joint_position_rmse_rad=float(np.sqrt(np.mean((values['qpos'][:,7:36]-values['reference35'][:,6:35])**2))),
                     height_rmse_m=float(np.sqrt(np.mean((values['qpos'][:,2]-values['reference35'][:,2])**2))),
                     forward_velocity_rmse_m_s=float(np.sqrt(np.mean((values['native_velocity_body'][:,0]-values['reference35'][:,0])**2))),
                     max_tilt_rad=float(values['tilt_rad'].max()),minimum_root_height_m=float(values['qpos'][:,2].min()),
                     planar_displacement_m=float(np.linalg.norm(d.qpos[:2]-initial[:2])))
    summary=dict(schema=manifest['schema'],stage='deployment_smoke',status='infrastructure_error' if error else 'executed',
                 planned_s=manifest['planned_s'],elapsed_s=float(d.time),physics_ticks=replay.tick_index,
                 full_horizon=reason=='horizon',terminal_reason=reason,error=error,upstream_success=None,
                 metric_scope='descriptive equally weighted post-step samples every ten physics ticks plus final sample; current held command reference; single native reset',
                 metrics=metrics,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),wall_s=time.perf_counter()-begin,
                 source_frozen=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items()))
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))
    return int(bool(error))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=15.)
    a=p.parse_args();raise SystemExit(main(a.root,a.output,a.seconds))
