"""Native Berkeley Humanoid Lite PPO with upstream observation and PD semantics."""
from pathlib import Path
import hashlib
import mujoco
import numpy as np
import onnxruntime as ort
import yaml

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class NativeBHLController:
    def __init__(self,robot_key='berkeley_humanoid_lite',*,root=None,command=(.3,0,0),policy_key='biped_50hz'):
        self.root=Path(root) if root else Path(__file__).resolve().parents[2]
        repo=self.root/'external/berkeley-humanoid-lite'
        self.config_path=repo/'configs'/f'policy_{policy_key}.yaml'
        self.cfg=yaml.safe_load(self.config_path.read_text())
        self.model_path=self.root/'.cache/openmotion/bhl/official/scene.xml'
        self.policy_path=repo/self.cfg['policy_checkpoint_path']
        self.root_body_name='imu_2' # CAD free-root origin is at floor level, not torso.
        self.physics_dt=self.cfg['physics_dt'];self.control_dt=self.cfg['policy_dt']
        self.decimation=round(self.control_dt/self.physics_dt)
        self.n=self.cfg['num_joints'];self.default=np.asarray(self.cfg['default_joint_positions'])
        self.kp=np.asarray(self.cfg['joint_kp']);self.kd=np.asarray(self.cfg['joint_kd']);self.limits=np.asarray(self.cfg['effort_limits'])
        opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.policy=ort.InferenceSession(str(self.policy_path),sess_options=opts,providers=['CPUExecutionProvider'])
        self.input_name=self.policy.get_inputs()[0].name
        self.set_command(command)
        self.provenance={'controller':'native_bhl','policy_key':policy_key,'checkpoint_sha256':digest(self.policy_path),
            'config_sha256':digest(self.config_path),'model_sha256':digest(self.model_path),
            'upstream_assets_commit':'fc90fedd008b1e56a22e3c5221548d6b24f49707',
            'upstream_lowlevel_commit':'652777cc7c49884e7cd7ddfada758dc1979bf627',
            'physics':'native inertial tensors, collision geometry, joints and motors; no external forces',
            'visuals':'pinned official visual meshes, native explicit inertial and collision geometry',
            'observation':'command, body angular velocity, projected gravity, joint offset, joint velocity, previous clipped action',
            'motor':'upstream sensor-sampled PD each 0.5 ms with per-joint effort limits',
            'nominal_height_reference':'imu_2 body; CAD free-root origin is near ground'}
    def load_model(self):
        m=mujoco.MjModel.from_xml_path(str(self.model_path));m.opt.timestep=self.physics_dt;return m
    @property
    def nominal_qpos(self):
        q=self.load_model().qpos0.copy();q[:3]=self.cfg['default_base_position'];q[7:]=self.default;return q
    def set_command(self,command):
        self.command=np.asarray(command,dtype=np.float32)
        if self.command.shape!=(3,) or not np.isfinite(self.command).all():raise ValueError('finite 3D command required')
    def reset(self,model,data,*,initialize=True):
        ref=self.load_model()
        if (model.nq,model.nv,model.nu)!=(ref.nq,ref.nv,ref.nu):raise ValueError('BHL dimensions changed')
        for field in ['actuator_trnid','actuator_gear','actuator_gainprm','actuator_biasprm']:
            if not np.array_equal(getattr(model,field),getattr(ref,field)):raise ValueError(field+' changed')
        if [model.joint(i).name for i in range(model.njnt)] != [ref.joint(i).name for i in range(ref.njnt)]:raise ValueError('joint order changed')
        if abs(model.opt.timestep-self.physics_dt)>1e-12:raise ValueError('native timestep changed')
        self.model,self.data=model,data
        if initialize:
            mujoco.mj_resetData(model,data);data.qpos[:]=self.nominal_qpos
        mujoco.mj_forward(model,data)
        self.counter=0;self.previous=np.zeros(self.n);self.target=self.default.copy()
        self.obs=np.zeros(self.policy.get_inputs()[0].shape,dtype=np.float32)
        self.sensors=data.sensordata.copy()
        self.last_observation=self.obs.copy()
    def step_physics(self):
        n=self.n;s=self.sensors
        if self.counter%self.decimation==0:
            q=s[3*n:3*n+4];w,qv=q[0],q[1:];v=np.array([0,0,-1.])
            gravity=v*(2*w*w-1)-np.cross(qv,v)*w*2+qv*np.dot(qv,v)*2
            current=np.r_[self.command,s[3*n+4:3*n+7],gravity,s[:n]-self.default,s[n:2*n],self.previous].astype(np.float32)
            self.last_consumed_command=np.asarray(self.command,dtype=float).reshape(-1)[:3].copy()
            width=self.cfg['num_observations'];self.obs[:]=np.r_[self.obs[0,width:],current]
            self.last_observation=self.obs.copy()
            self.previous=np.clip(self.policy.run(None,{self.input_name:self.obs})[0][0],self.cfg['action_limit_lower'],self.cfg['action_limit_upper'])
            self.target=self.previous*self.cfg['action_scale']+self.default
        torque=self.kp*(self.target-s[:n])-self.kd*s[n:2*n]
        self.data.ctrl[:]=np.clip(torque,-self.limits,self.limits)
        mujoco.mj_step(self.model,self.data)
        self.sensors=self.data.sensordata.copy()
        self.counter+=1
