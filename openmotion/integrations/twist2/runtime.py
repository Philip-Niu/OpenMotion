"""Deterministic CPU replay of TWIST2's released observation/action contract.

Upstream MIT code is extracted from verified external sources at runtime.
NVIDIA-noticed quaternion dependencies remain external and retain their notices.
Scheduling intentionally replaces asynchronous Redis/wall-clock transport.
"""
from __future__ import annotations
import ast
from collections import deque
import hashlib
import importlib
import json
import math
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
import numpy as np

COMMIT = 'b06178f19a22f2138cbd31f60c6d494bc263f67d'
MOTION = 'assets/example_motions/0807_yanjie_walk_001.pkl'
POLICY = 'assets/ckpts/twist2_1017_20k.onnx'
XML = 'assets/g1/g1_sim2sim_29dof.xml'
LOW = 'deploy_real/server_low_level_g1_sim.py'


def verify_assets(root, catalog=None):
    """Verify pinned trusted provenance before any source execution/unpickling."""
    root = Path(root).resolve()
    catalog = Path(catalog) if catalog else Path(__file__).parents[2]/'catalog'/'twist2_release_v1.json'
    manifest = json.loads(catalog.read_text(encoding='utf-8-sig'))
    if manifest['commit'] != COMMIT or manifest['repository'] != 'https://github.com/amazon-far/TWIST2':
        raise ValueError('pinned official provenance required')
    for f in manifest['required_files']:
        p = (root/f['path']).resolve()
        if not p.is_relative_to(root) or not f['downloaded'] or not f['sha256']:
            raise ValueError('incomplete or unsafe asset record')
        b = p.read_bytes()
        if len(b) != f['source_bytes'] or hashlib.sha256(b).hexdigest() != f['sha256']:
            raise ValueError('asset hash mismatch: '+f['path'])
        blob = hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        if blob != f['git_blob_sha1']:
            raise ValueError('official Git blob mismatch: '+f['path'])
    return manifest


def extract(root, relative, names, namespace, cpu_device=False):
    """Extract named definitions only; omit module-level service/import effects."""
    p = Path(root)/relative
    tree = ast.parse(p.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if len(nodes) != len(names):
        raise ValueError('upstream definition missing')
    if cpu_device:
        class DeviceOnly(ast.NodeTransformer):
            def visit_Constant(self, node):
                return ast.copy_location(ast.Constant('cpu'), node) if node.value == 'cuda' else node
        nodes = [DeviceOnly().visit(n) for n in nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(p), 'exec'), namespace)
    return namespace


def native_parameters(root):
    """Reuse only literal native array/scalar assignments from upstream init."""
    tree = ast.parse((Path(root)/LOW).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealTimePolicyController')
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    names = {'num_actions','default_dof_pos','mujoco_default_dof_pos','stiffness','damping',
             'torque_limits','action_scale','ankle_idx','n_mimic_obs','n_proprio','n_obs_single','history_len','total_obs_size'}
    owner = SimpleNamespace()
    for node in init.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == 'self' and target.attr in names:
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(Path(root)/LOW),'exec'), {'np':np,'self':owner})
    if set(vars(owner)) != names or owner.total_obs_size != 1432:
        raise ValueError('native parameter extraction mismatch')
    return owner


def euler_wxyz(q):
    """Independent standard quaternion-to-Euler formula, radians."""
    w,x,y,z = np.asarray(q)
    return np.array([math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                     math.asin(float(np.clip(2*(w*y-z*x),-1,1))),
                     math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))])


def inverse_xyzw(q, v):
    """Independent standard inverse quaternion rotation; float32 arithmetic."""
    xyz,w = q[:3],q[3]
    return v*(2*w*w-1)-2*w*np.cross(xyz,v)+2*xyz*np.dot(xyz,v)


def verify_motion(root, name):
    """Verify an official example motion against the pinned motion manifest."""
    root = Path(root).resolve()
    catalog = Path(__file__).parents[2] / 'catalog' / 'twist2_motion_manifest_v1.json'
    manifest = json.loads(catalog.read_text(encoding='utf-8-sig'))
    if manifest['commit'] != COMMIT or manifest['repository'] != 'https://github.com/amazon-far/TWIST2':
        raise ValueError('pinned motion provenance required')
    record = manifest['motions'].get(name)
    if not record:
        raise ValueError('motion not in pinned manifest: ' + name)
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('unsafe motion path')
    b = path.read_bytes()
    if len(b) != record['size'] or hashlib.sha256(b).hexdigest() != record['sha256']:
        raise ValueError('motion hash mismatch: ' + name)
    blob = hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest()
    if blob != record['git_blob_sha1']:
        raise ValueError('official motion Git blob mismatch: ' + name)
    return manifest


class Reference:
    def __init__(self, root, catalog=None, motion=None):
        self.root = Path(root)
        self.motion = Path(motion).name if motion else Path(MOTION).name
        self.motion_path = self.root / 'assets' / 'example_motions' / self.motion if self.motion != Path(MOTION).name else self.root / MOTION
        self.manifest = verify_assets(root,catalog)
        if self.motion != Path(MOTION).name:
            verify_motion(root, self.motion)
        import torch
        # External original dependencies, including their original notices.
        sys.path.insert(0,str(self.root/'pose'))
        try:
            tu = importlib.import_module('pose.utils.torch_utils')
            it = importlib.import_module('pose.utils.isaacgym_torch_utils')
            for module,relative in ((tu,'pose/pose/utils/torch_utils.py'),(it,'pose/pose/utils/isaacgym_torch_utils.py')):
                if Path(module.__file__).resolve() != (self.root/relative).resolve():
                    raise ValueError('unexpected cached external helper module')
        finally:
            sys.path.pop(0)
        import os
        import yaml
        from tqdm import tqdm
        ns = dict(torch=torch,np=np,os=os,pickle=pickle,yaml=yaml,tqdm=tqdm)
        for name in ('quat_diff','quat_to_exp_map','slerp','euler_from_quaternion'):
            ns[name] = getattr(tu,name)
        for name in ('quat_rotate_inverse','quat_mul','quat_conjugate'):
            ns[name] = getattr(it,name)
        ns = extract(root,'pose/pose/utils/motion_lib_pkl.py',{'smooth','MotionLib'},ns)
        # Only the exact hash-verified official sample is eligible for pickle.load.
        self.lib = ns['MotionLib'](str(self.motion_path),device='cpu')
        if self.lib.num_motions() != 1:
            raise ValueError('one released reference required')
        self.torch = torch

    def frame(self,time_s):
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError('finite nonnegative reference time required')
        return self.lib.calc_motion_frame(self.torch.zeros(1,dtype=self.torch.int),
                                         self.torch.tensor([time_s],dtype=self.torch.float32))

    def command(self,time_s):
        pos,rot,vel,angular,dof,*_ = self.frame(time_s)
        q = rot[0].numpy(); rpy = euler_wxyz(q[[3,0,1,2]])
        local_v = inverse_xyzw(q,vel[0].numpy())
        local_w = inverse_xyzw(q,angular[0].numpy())
        # Preserve float32 command source dtype before JSON-like float promotion.
        return np.concatenate((local_v[:2],pos[0,2:3].numpy(),rpy[:2],local_w[2:3],dof[0].numpy())).astype(np.float32)


class Replay:
    """Explicit simulation-clock scheduler; tick() is the only physics entry."""
    def __init__(self, root, catalog=None, load_model=True, motion=None, phase_s=0.0):
        self.reference = Reference(root,catalog,motion=motion)
        self.phase_s = float(phase_s)
        self.parameters = native_parameters(root)
        self.root = Path(root)
        import onnxruntime as ort
        opts = ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.policy = ort.InferenceSession(str(self.root/POLICY),sess_options=opts,providers=['CPUExecutionProvider'])
        if self.policy.get_inputs()[0].shape[-1] != 1432 or self.policy.get_outputs()[0].shape[-1] != 29:
            raise ValueError('released ONNX contract mismatch')
        self.model = self.data = None
        if load_model:
            import mujoco
            self.model = mujoco.MjModel.from_xml_path(str(self.root/XML))
            self.model.opt.timestep = .001
            self.data = mujoco.MjData(self.model)
            self.reset()
        else:
            self.reset_buffers()

    def set_initial_from_reference(self, phase_s=None, joint_noise_std=0.0, seed=None):
        """Set the simulator state to the reference pose at a phase (+ optional joint noise)."""
        import mujoco
        phase = self.phase_s if phase_s is None else float(phase_s)
        frame = self.reference.frame(phase)
        pos, rot, vel, angular, dof = frame[0], frame[1], frame[2], frame[3], frame[4]
        qpos = np.zeros(self.model.nq, dtype=float)
        qpos[:3] = pos[0].numpy()
        # MotionLib uses xyzw; MuJoCo qpos uses wxyz.
        qpos[3:7] = rot[0].numpy()[[3, 0, 1, 2]]
        qpos[7:36] = dof[0].numpy()
        if joint_noise_std > 0 and seed is not None:
            rng = np.random.default_rng(int(seed))
            qpos[7:36] += rng.normal(0.0, joint_noise_std, 29)
        qvel = np.zeros(self.model.nv, dtype=float)
        qvel[:3] = vel[0].numpy()
        qvel[3:6] = angular[0].numpy()
        if len(frame) > 5 and hasattr(frame[5], 'shape') and frame[5].shape[-1] == 29:
            qvel[6:35] = frame[5][0].numpy()
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
        self.reset_buffers()

    def reset_buffers(self):
        # Tests and partial construction may call reset_buffers before __init__.
        self.phase_s = float(getattr(self, 'phase_s', 0.0))
        self.tick_index = 0
        self.history = deque((np.zeros(127,dtype=np.float32) for _ in range(10)),maxlen=10)
        self.last_action = np.zeros(29,dtype=np.float32)
        self.target = None
        self.held_command = None

    def reset(self):
        import mujoco
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:] = self.parameters.mujoco_default_dof_pos
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model,self.data)
        self.reset_buffers()

    def observation(self,command,qpos,qvel):
        p = self.parameters
        dof = np.asarray(qpos)[7:36]; vel = np.asarray(qvel)[6:35].copy()
        vel[p.ankle_idx] = 0
        rpy = euler_wxyz(np.asarray(qpos)[3:7])
        proprio = np.concatenate((np.asarray(qvel)[3:6]*.25,rpy[:2],dof-p.default_dof_pos,vel*.05,self.last_action))
        # Redis JSON round-trip promoted float32 command entries to Python floats.
        current = np.concatenate((np.asarray(command,dtype=float),proprio))
        old = np.asarray(self.history).flatten()
        self.history.append(current)
        return np.concatenate((current,old,np.asarray(command,dtype=float))).astype(np.float32)[None,:]

    def infer(self,obs):
        raw = self.policy.run(None,{self.policy.get_inputs()[0].name:obs})[0].squeeze()
        if raw.shape != (29,) or not np.isfinite(raw).all():
            raise ValueError('invalid policy output')
        self.last_action = raw.copy()
        self.target = np.clip(raw,-10.,10.)*self.parameters.action_scale+self.parameters.default_dof_pos
        return raw

    def torque(self,qpos,qvel):
        if self.target is None:
            raise ValueError('policy target required')
        p = self.parameters
        return np.clip((self.target-np.asarray(qpos)[7:36])*p.stiffness-np.asarray(qvel)[6:35]*p.damping,
                       -p.torque_limits,p.torque_limits)

    def tick(self):
        """Advance exactly 1ms; reference then inference execute at t=0 (+phase offset)."""
        if self.model is None:
            raise ValueError('native model not loaded')
        import mujoco
        i = self.tick_index
        if i % 20 == 0:
            self.held_command = self.reference.command(self.phase_s + i*.001)
        if i % 10 == 0:
            self.infer(self.observation(self.held_command,self.data.qpos,self.data.qvel))
        self.data.ctrl[:] = self.torque(self.data.qpos,self.data.qvel)
        mujoco.mj_step(self.model,self.data)
        self.tick_index += 1
