"""CPU source-oracle qualification only. Never calls mj_step or Replay.tick."""
from __future__ import annotations
import argparse
import ast
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from openmotion.integrations.twist2.runtime import Replay,extract,LOW


def qualify(root,catalog=None):
    import torch
    import onnxruntime as ort
    torch.set_num_threads(1)
    replay=Replay(root,catalog,load_model=True)
    params=replay.parameters
    model=replay.model
    joints=[model.joint(int(j)).name for j in model.actuator_trnid[:,0]]
    qpos_adrs=[int(model.jnt_qposadr[int(j)]) for j in model.actuator_trnid[:,0]]
    qvel_adrs=[int(model.jnt_dofadr[int(j)]) for j in model.actuator_trnid[:,0]]
    assert model.nq==36 and model.nv==35 and model.nu==29
    assert qpos_adrs==list(range(7,36)) and qvel_adrs==list(range(6,35)), 'native action/state joint ordering mismatch'
    np.testing.assert_array_equal(replay.data.qpos,params.mujoco_default_dof_pos)
    np.testing.assert_array_equal(replay.data.qvel,np.zeros(35))
    ns=extract(root,'deploy_real/data_utils/rot_utils.py',
               {'quatToEuler','quat_rotate_inverse_torch','euler_from_quaternion_torch'},dict(np=np,torch=torch))
    command_ns=extract(root,'deploy_real/server_motion_lib.py',{'build_mimic_obs'},
                       dict(torch=torch,np=np,MotionLib=type(replay.reference.lib),
                            euler_from_quaternion_torch=ns['euler_from_quaternion_torch'],
                            quat_rotate_inverse_torch=ns['quat_rotate_inverse_torch']),cpu_device=True)
    fps=float(replay.reference.lib._motion_fps[0]);length=float(replay.reference.lib._motion_lengths[0])
    times=[0.,.5/fps,1/fps,1.5/fps,.02,.137,.5*length,length-0.5/fps,length,length+.5/fps]
    command_errors=[]
    for t in times:
        # CPU-only substitution and continuous time encoded via t_step*control_dt.
        expected=command_ns['build_mimic_obs'](replay.reference.lib,t,1.,torch.tensor([0],dtype=torch.int))[0]
        actual=replay.reference.command(t)
        error=float(np.max(np.abs(actual-expected)));command_errors.append(error)
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=3e-7)
    # Extract executable original observation statements, excluding all transport/viewer.
    source=Path(root)/LOW;tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RealTimePolicyController')
    run=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    policy_if=next(n for n in ast.walk(run) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
                   and isinstance(n.test.left,ast.BinOp) and isinstance(n.test.left.op,ast.Mod))
    selected=[]
    names={'rpy','obs_body_dof_vel','obs_proprio','obs_full','obs_hist','future_obs','obs_buf'}
    for node in policy_if.body:
        keep=False
        if isinstance(node,ast.Assign):
            target=node.targets[0]
            keep=isinstance(target,ast.Name) and target.id in names
            keep=keep or isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='obs_body_dof_vel'
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
            fun=node.value.func
            keep=isinstance(fun,ast.Attribute) and fun.attr=='append' and isinstance(fun.value,ast.Attribute) and fun.value.attr=='proprio_history_buf'
        if keep:selected.append(node)
    if len(selected)!=9:raise ValueError('original observation extraction changed: '+str(len(selected)))
    code=compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec')
    owner=SimpleNamespace(**vars(params),last_action=np.zeros(29,dtype=np.float32),
                          proprio_history_buf=deque((np.zeros(127,dtype=np.float32) for _ in range(10)),maxlen=10))
    wrapper_ns=extract(root,LOW,{'OnnxPolicyWrapper','load_onnx_policy'},dict(torch=torch,np=np,ort=ort))
    oracle_policy=wrapper_ns['load_onnx_policy'](str(Path(root)/'assets/ckpts/twist2_1017_20k.onnx'),'cpu')
    errors=[];action_errors=[];torque_errors=[]
    rng=np.random.default_rng(7321)
    for i in range(15):
        qpos=params.mujoco_default_dof_pos.copy();qpos[7:]+=rng.normal(0,.05,29)
        q=rng.normal(size=4);qpos[3:7]=q/np.linalg.norm(q)
        qvel=rng.normal(0,.2,35);command=replay.reference.command(i*.013)
        env=dict(np=np,self=owner,quatToEuler=ns['quatToEuler'],quat=qpos[3:7],
                 dof_pos=qpos[7:36],dof_vel=qvel[6:35],ang_vel=qvel[3:6],action_mimic=command.astype(float))
        exec(code,env)
        expected=env['obs_buf'].astype(np.float32)[None,:]
        actual=replay.observation(command,qpos,qvel)
        errors.append(float(np.max(np.abs(expected-actual))))
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-7)
        expected_action=oracle_policy(torch.from_numpy(expected)).numpy().squeeze()
        action=replay.infer(actual)
        action_errors.append(float(np.max(np.abs(expected_action-action))))
        np.testing.assert_allclose(action,expected_action,rtol=2e-5,atol=3e-6)
        owner.last_action=expected_action.copy()
        target=np.clip(expected_action,-10.,10.)*owner.action_scale+owner.default_dof_pos
        torque=np.clip((target-qpos[7:36])*owner.stiffness-qvel[6:35]*owner.damping,-owner.torque_limits,owner.torque_limits)
        torque_errors.append(float(np.max(np.abs(torque-replay.torque(qpos,qvel)))))
        np.testing.assert_allclose(torque,replay.torque(qpos,qvel),rtol=2e-5,atol=5e-4)
    assert replay.data.time==0 and replay.tick_index==0
    return dict(schema='openmotion.twist2_cpu_qualification.v1',passed=True,physics_steps=0,
                transport_scope='deterministic t0 reference-before-policy; 1ms physics/100Hz policy/50Hz reference; not asynchronous wall-clock equivalence',
                command_times_s=times,command_max_abs_error=max(command_errors),motion_fps=fps,motion_length_s=length,
                synthetic_states=15,observation_max_abs_error=max(errors),action_max_abs_error=max(action_errors),
                torque_max_abs_error=max(torque_errors),native_model=dict(nq=replay.model.nq,nv=replay.model.nv,nu=replay.model.nu,time_s=replay.data.time),
                actuator_joint_order=joints,actuator_qpos_addresses=qpos_adrs,actuator_qvel_addresses=qvel_adrs,
                reference_frames='MotionLib original root world position/velocity; scalar-last quaternion; inverse rotation into root frame; command35 oracle checked in full',
                providers=replay.policy.get_providers(),torch_version=torch.__version__,ort_version=ort.__version__,
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [Path(__file__),Path(__file__).parents[1]/'openmotion/integrations/twist2/runtime.py']},
                limitations=['No physics rollout or locomotion claim','CPU device-only reference oracle; original source/asset hashes verified before loading',
                             'External NVIDIA-noticed helper dependency remains; redistribution terms unresolved'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--catalog',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=qualify(args.root,args.catalog)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
