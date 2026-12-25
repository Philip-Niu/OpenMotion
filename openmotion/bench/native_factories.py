"""Exact upstream native callback sessions for reproducible CPU benchmarks.

Playground executes its unchanged OnnxController class, including callback
counter phase and T1's qvel-view mutation. Human joystick input alone is replaced
by an explicit physical-unit command. No generic RobotSession loop is used.
"""
from __future__ import annotations
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import numpy as np


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _root_view(root):
    """Bind archived resources without altering the canonical source tree."""
    root=Path(root).resolve()
    if (root/'external').is_dir() and (root/'assets').is_dir():return root
    view=Path(tempfile.gettempdir())/('openmotion_native_'+hashlib.sha256(str(root).encode()).hexdigest()[:12])
    view.mkdir(exist_ok=True)
    targets={'external':root.parent/'03_ecosystem/external','assets':root.parent/'02_robots/assets',
             '.cache':root/'.cache','checkpoints':root.parent/'05_experiments/checkpoints'}
    for name,target in targets.items():
        link=view/name
        if target.exists() and not link.exists():link.symlink_to(target,target_is_directory=True)
    return view


class NativeSession:
    def __init__(self,spec):
        import mujoco
        from openmotion.runtime import project_root
        self.spec=dict(spec);self.root=project_root(spec.get('root'));self.view=_root_view(self.root)
        self.method=spec.get('method','playground');self.robot_key=spec.get('robot',spec.get('robot_key'))
        if not self.robot_key:raise ValueError('deployment must declare robot')
        self.command=np.asarray(spec.get('command',[.3,0.,0.]),dtype=float)
        self._scene_installed=False
        if self.method in ('playground','native_playground'):
            self._init_playground()
        elif self.method in ('native_legacy','native_microduck'):
            from openmotion.policies.native_legacy import NativeLegacyController
            if self.method=='native_microduck':
                from openmotion.policies.native_microduck import NativeMicroduckController
                self.controller=NativeMicroduckController(root=self.view,command=self.command,policy_key=spec.get('policy_key','velstand'),action_scale=float(spec.get('action_scale',1.0)))
            else:self.controller=NativeLegacyController(self.robot_key,root=self.view,command=self.command,config_overrides=spec.get('config_overrides'))
            self.path=self.controller.model_path;self.model=self.controller.load_model()
            self.data=mujoco.MjData(self.model);self.controller.reset(self.model,self.data)
            self.nominal=self.data.qpos.copy();self._meta=dict(self.controller.provenance)
            self._meta.update(callback_schedule=('native infer/apply before BAM+physics at counter0 then each4ticks' if self.method=='native_microduck' else 'upstream PD then mj_step, then counter increment and inference on modulo'),command_range_status=(spec.get('command_range_status','native nonroller infer_policy main limits vx +/-0.3m/s') if self.method=='native_microduck' else spec.get('command_range_status','upstream config cmd_init; trained support range undeclared')))
            self._trunk=self.controller.root_body_name
        else:raise ValueError('unqualified native method '+self.method)
        self._base_xml=self.path.read_text(encoding='utf-8') if self.method in ('playground','native_playground') else None
        self._asset_paths=self._collect_assets()
        names=[self.model.joint(int(j)).name for j in self.model.actuator_trnid[:,0]]
        # Torso contact is explicit; limbs are not guessed into forbidden sets.
        self.contract=dict(schema='openmotion.native_contract.v1',deployment_id=spec.get('id'),robot=self.robot_key,
            method=self.method,trunk_body=self._trunk,forbidden_contact_bodies=[self._trunk],controlled_joint_names=names,
            command_range=self._command_range(),command_units=['m/s','m/s','rad/s'],
            qualification_status='pending_independent_equivalence',qualification_scope='exact controller schedule and native body; locomotion smoke outcomes recorded separately',
            physics_dt=float(self.model.opt.timestep),control_dt=(.02 if self.method in ('playground','native_playground') else self.controller.control_dt),asset_paths=[str(p) for p in self._asset_paths],
            native_metadata=self._meta,privileges=['native proprioceptive state','explicit commanded twist'],
            forbidden_contact_scope='named trunk only; no unverified broad body-part classifier')
        self.reset()
        if self.method=='native_microduck':
            from openmotion.model_assets import semantic_model_sha256
            def contract_hash(value):
                return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            fields=['actuator_'+f for f in self.controller.ACTUATOR_FIELDS]+['dof_'+f for f in self.controller.DOF_FIELDS]
            actuator={field:dict(dtype=str(getattr(self.model,field).dtype),shape=list(getattr(self.model,field).shape),values=getattr(self.model,field).tolist()) for field in fields}
            actuator['bam_parameter_sha256']=_sha(self.controller.provenance['bam_parameters'])
            observation=dict(width=61,joint_names=names,command_contract=self.controller.provenance['command_contract'],
                groups=[['body_gyro',3,'rad/s'],['projected_gravity',3,'unit_vector'],['joint_offset',14,'rad'],['joint_velocity',14,'rad/s'],['previous_action',14,'raw_policy_coefficient'],['command',13,'physical_command13']],
                source_sha256=_sha(self.controller.source_path),action_width=14,action_scale=1.,action_mapping='target_qpos_rad = default_pose + action',
                reset_joint_qpos=self.controller.default.tolist(),command_units=['m/s','m/s','rad/s','rad','rad','rad','rad','m','m','m','rad','rad','rad'])
            self.contract.update(physical_model_sha256=semantic_model_sha256(self.model),actuator_contract_sha256=contract_hash(actuator),
                observation_contract_sha256=contract_hash(observation),pair_contract_scope='native-reset model before terrain installation; identities exclude checkpoint weights',
                observation_contract=observation)
        evidence_path=Path(spec.get('qualification_file',self.root.parent/'experiments/benchmark_upgrade/preflight/native_equivalence.json'))
        if evidence_path.is_file():
            from openmotion.model_assets import semantic_model_sha256
            evidence=json.loads(evidence_path.read_text()).get(spec.get('id'),{})
            if evidence.get('passed') and evidence.get('semantic_model_sha256')==semantic_model_sha256(self.model):
                expected=evidence.get('source_sha256',{})
                if expected and all(Path(p).is_file() and _sha(p)==digest for p,digest in expected.items()):
                    self.contract['qualification_status']='qualified'
                    self.contract['qualification_evidence']=dict(path=str(evidence_path),sha256=_sha(evidence_path),record=evidence)

    def _command_range(self):
        if self.method in ('playground','native_playground'):
            return [-1.5,1.5] if self.robot_key in ('unitree_g1','apptronik_apollo') else [-1.,1.]
        # Not a claim about training support: registry must freeze a documented
        # experimental acceptance interval if upstream only gives cmd_init.
        value=self.spec.get('command_range')
        if value is None:raise ValueError('native_legacy requires explicit command_range; upstream training support undeclared')
        return list(value)

    def _init_playground(self):
        import mujoco
        import onnxruntime as ort
        from openmotion.policies.playground import PlaygroundController
        self.adapter=PlaygroundController(self.robot_key,root=self.view)
        self.path=self.adapter.model_path(self.robot_key,root=self.view)
        self.model=mujoco.MjModel.from_xml_path(str(self.path));self.data=mujoco.MjData(self.model)
        short={'unitree_g1':'g1','booster_t1':'t1','apptronik_apollo':'apollo','berkeley_humanoid':'bh'}[self.robot_key]
        self._source=Path(self.adapter.provenance['native_callback_path'])
        tree=ast.parse(self._source.read_text(encoding='utf8'))
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OnnxController')
        owner=self
        class Gamepad:
            def __init__(self,**kw):self.scales=kw
            def get_command(self):return owner.command.copy()
        def session(path,providers):
            opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
            return ort.InferenceSession(path,sess_options=opts,providers=['CPUExecutionProvider'])
        ns={'np':np,'mujoco':mujoco,'rt':SimpleNamespace(InferenceSession=session),'Gamepad':Gamepad}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(self._source),'exec'),ns)
        self._callback_class=ns['OnnxController'];self._dt=.005 if short=='apollo' else .002
        self.model.opt.timestep=self._dt;self._reset_index=0 if short in ('apollo','t1') else 1
        adaptations=[]
        if self._reset_index>=self.model.nkey:
            if not self.spec.get('allow_named_reset',False):raise ValueError(f'native reset index {self._reset_index} invalid for nkey={self.model.nkey}; explicit allow_named_reset required')
            self._reset_index=self.model.key('home').id;adaptations.append('invalid native index1 explicitly replaced by named home')
        mujoco.mj_resetDataKeyframe(self.model,self.data,self._reset_index)
        self.nominal=self.data.qpos.copy()
        self._trunk={'g1':'pelvis','t1':'Trunk','apollo':'torso_link','bh':'torso'}[short]
        # Resolve explicit sensor parent if upstream uses a different trunk spelling.
        site_name={'g1':'imu_in_pelvis','t1':'imu','apollo':'imu','bh':'imu'}[short]
        self._trunk=self.model.body(int(self.model.site(site_name).bodyid)).name
        self._meta=dict(self.adapter.provenance)
        self._meta.update(native_callback_role='actual unchanged upstream OnnxController class executed from AST',
            source_sha256=_sha(self._source),inference_schedule='native delayed modulo callback, not immediate wrapper schedule',executed_runtime='captured native XML + actual unchanged upstream callback AST + CPU ORT',callback_schedule='actual mjcb_control; counter += 1 then modulo n_substeps; first inference after N callbacks',
            reset_index=self._reset_index,reset_qpos=self.nominal.tolist(),adaptations=adaptations,
            native_T1_qvel_side_effect='retained unchanged: first two joint qvel entries masked through view' if short=='t1' else 'none',
            command_range_status='native joystick physical output envelope; not a claim about training support',
            native_sim_dt=self._dt,native_control_dt=.02)

    def _collect_assets(self):
        paths={self.path.resolve()}
        if self.method in ('playground','native_playground'):
            paths.add(self._source.resolve())
            for record in self.adapter.provenance['deployment_resources']:
                p=Path(record['original_path'])
                if p.is_file():paths.add(p.resolve())
        else:
            records=self.controller.provenance.get('source_sha256',{})
            paths.update(Path(p).resolve() for p in records)
            paths.add(self.controller.policy_path.resolve())
            # Include every actual mesh used by the native XML tree.
            paths.update(p.resolve() for p in self.path.parent.rglob('*') if p.is_file())
        return sorted(paths,key=str)

    def reset(self):
        import mujoco
        if self.method in ('playground','native_playground'):
            mujoco.mj_resetDataKeyframe(self.model,self.data,self._reset_index)
            self.controller=self._callback_class(
                str(self.adapter.provenance['checkpoint_path']),
                np.array(self.model.key(self.adapter.spec.keyframe).qpos[7:]),
                .02,round(.02/self._dt),action_scale=self.adapter.spec.action_scale)
            mujoco.mj_forward(self.model,self.data)
        else:
            self.controller.reset(self.model,self.data)
            if self.method=='native_legacy':self._reset_legacy_ast()

    def set_command(self,vx,vy,wz):
        value=np.asarray([vx,vy,wz],dtype=float)
        if not np.isfinite(value).all():raise ValueError('finite physical twist required')
        self.command=value.copy()
        if self.method in ('native_legacy','native_microduck'):self.controller.set_command(value)
        if self.method=='native_legacy' and hasattr(self,'_legacy_ns'):self._legacy_ns['cmd']=value.astype(np.float32)

    def tick(self):
        import mujoco
        if self.method=='native_legacy':
            exec(self._legacy_code,self._legacy_ns);return
        if self.method=='native_microduck':self.controller.step_physics();return
        mujoco.set_mjcb_control(self.controller.get_control)
        try:mujoco.mj_step(self.model,self.data)
        finally:mujoco.set_mjcb_control(None)

    def install_scene(self,terrain,seed):
        if self._scene_installed:raise ValueError('scene installation is single use')
        from openmotion.bench.native_geometry import make_native_scene
        profile=SimpleNamespace(standing_qpos=self.nominal.copy(),trunk_body=self.model.body(self._trunk).id,path=self.path)
        env=SimpleNamespace(model=self.model,data=self.data,profile=profile,model_xml=self._base_xml,model_assets={})
        if self.method=='native_microduck':
            # Native infer_policy.load_mujoco_with_bam rewrites these fields;
            # restore only the controller's declared BAM actuator/DOF fields.
            original=self.model
            def restore_native_parameters(model):
                fields=['actuator_'+f for f in self.controller.ACTUATOR_FIELDS]+['dof_'+f for f in self.controller.DOF_FIELDS]
                for field in fields:getattr(model,field)[:]=getattr(original,field)
                import mujoco
                mujoco.mj_setConst(model,mujoco.MjData(model))
                return fields
            env.restore_native_parameters=restore_native_parameters
        scene=make_native_scene(SimpleNamespace(env=env),terrain,seed)
        self.model,self.data=env.model,env.data;self._scene_installed=True
        self.reset();return scene

    def _reset_legacy_ast(self):
        import torch
        c=self.controller;source=Path(c.provenance['source'])
        tree=ast.parse(source.read_text(encoding='utf8'))
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
        main=next(n for n in tree.body if isinstance(n,ast.If))
        context=next(n for n in main.body if isinstance(n,ast.With) and any(isinstance(x,ast.While) for x in n.body))
        loop=next(n for n in context.body if isinstance(n,ast.While))
        ns={**c.config,'np':np,'torch':torch,'time':SimpleNamespace(time=lambda:0.,sleep=lambda t:None),
            'mujoco':__import__('mujoco'),'viewer':SimpleNamespace(sync=lambda:None)}
        for k in ('kps','kds','default_angles','cmd_scale'):ns[k]=np.array(c.config[k],dtype=np.float32)
        ns.update(m=self.model,d=self.data,action=np.zeros(c.n,dtype=np.float32),
            target_dof_pos=ns['default_angles'].copy(),obs=np.zeros(c.obs_size,dtype=np.float32),counter=0,
            policy=torch.jit.load(str(c.policy_path),map_location='cpu'),cmd=self.command.astype(np.float32))
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),ns)
        self._legacy_code=compile(ast.Module(body=loop.body,type_ignores=[]),str(source),'exec')
        self._legacy_ns=ns
        self._meta.update(executed_loop='unchanged upstream deploy_mujoco while-body AST; viewer/time no-ops',
            native_callback_role='upstream executable loop; existing NativeLegacyController used only for asset/config/reset validation')

    def diagnostics(self):
        if self.method in ('playground','native_playground'):
            return {'policy_action':self.controller._last_action.copy(),'policy_counter':np.array([self.controller._counter])}
        return {}


def factory(spec):
    """Return a one-physics-tick session for native_benchmark's public interface."""
    return NativeSession(spec)









