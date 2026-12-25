"""Validate a processed measured motion with official loader/FK and optional short task physics.
No policy/training, reference rewriting or external network connections are permitted.
"""
import argparse,os,sys,json,hashlib,subprocess,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--motion',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--steps',type=int,default=5);a=p.parse_args();out=Path(a.output)
 if out.exists():raise FileExistsError(out)
 w=out.parent;w.mkdir(parents=True,exist_ok=True);attempts=[]
 def audit(event,args):
  if event=='socket.connect':attempts.append(str(args[1]));raise PermissionError('External connections forbidden during validation')
 sys.addaudithook(audit)
 os.environ.update({'WANDB_MODE':'offline','WANDB_DISABLED':'true','WANDB_BASE_URL':'http://127.0.0.1:9'})
 import numpy as np,torch,mujoco,warp
 warp.config.kernel_cache_dir=str(w/'cache/warp')
 import mjlab,mjlab.tasks,supermimic,supermimic.tasks
 from mjlab.tasks.registry import load_env_cfg
 from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec,G1_XML
 from mjlab.utils.forward_kinematics import ForwardKinematics
 from mjlab.tasks.tracking.mdp.commands import MotionLoader
 task='SuperMimic-GenCoord-G1';cfg=load_env_cfg(task,play=True);model=get_spec().compile()
 ids=[i for i in range(model.njnt) if model.jnt_type[i]==mujoco.mjtJoint.mjJNT_HINGE]
 bodyids=torch.arange(1,model.nbody,dtype=torch.long);bodyrows=torch.tensor([model.body(n).id-1 for n in cfg.commands['motion'].body_names]);qadr=torch.tensor([int(model.jnt_qposadr[i]) for i in ids])
 fk=ForwardKinematics(model,bodyids,qadr,bodyrows,device='cpu');motion=MotionLoader(a.motion,fk,device='cpu')
 frames=torch.tensor(np.linspace(0,motion.time_step_total-1,12,dtype=int));pos,quat,lin,ang=motion.body_state(frames);data=mujoco.MjData(model);errs={k:[] for k in ['position_m','quat_sign_invariant_error','linear_velocity_mps','angular_velocity_radps']}
 for k,f in enumerate(frames.tolist()):
  data.qpos[:3]=motion.root_pos_w[f];data.qpos[3:7]=motion.root_quat_w[f];data.qpos[np.asarray(qadr)]=motion.joint_pos[f]
  data.qvel[:3]=motion.root_lin_vel_w[f];inverse=np.asarray(data.qpos[3:7]).copy();inverse[1:]*=-1;local=np.empty(3);mujoco.mju_rotVecQuat(local,np.asarray(motion.root_ang_vel_w[f]),inverse);data.qvel[3:6]=local
  data.qvel[[int(model.jnt_dofadr[i]) for i in ids]]=motion.joint_vel[f];mujoco.mj_forward(model,data)
  for b,row in enumerate(bodyrows.tolist()):
   bid=row+1;jp=np.empty((3,model.nv));jr=np.empty((3,model.nv));mujoco.mj_jacBody(model,data,jp,jr,bid)
   errs['position_m'].append(float(abs(pos[k,b].numpy()-data.xpos[bid]).max()))
   q=quat[k,b].numpy();truth=data.xquat[bid];errs['quat_sign_invariant_error'].append(float(min(abs(q-truth).max(),abs(q+truth).max())))
   errs['linear_velocity_mps'].append(float(abs(lin[k,b].numpy()-jp@data.qvel).max()));errs['angular_velocity_radps'].append(float(abs(ang[k,b].numpy()-jr@data.qvel).max()))
 maxima={k:max(v) for k,v in errs.items()};assert all(v<2e-5 for v in maxima.values()),maxima
 report={'task':task,'motion':str(Path(a.motion).resolve()),'motion_sha256':hashlib.sha256(Path(a.motion).read_bytes()).hexdigest(),'frames':motion.time_step_total,'fps':motion.fps,'joint_names':fk.joint_names,'target_xml':str(G1_XML),'target_xml_sha256':hashlib.sha256(G1_XML.read_bytes()).hexdigest(),'official_loader_passed':True,'official_fk_vs_mujoco_jacobian_max_errors':maxima,'actor_terms':list(cfg.observations['actor'].terms),'no_policy_loaded':True,'no_training':True,'network_connections_blocked':True,'network_attempts':attempts,'device':a.device}
 out.write_text(json.dumps(report,indent=2)+'\n');print('LOADER_FK_PASS',json.dumps(maxima),flush=True)
 # A genuine official tracking environment using measured reference; zero policy actions only.
 from mjlab.envs import ManagerBasedRlEnv
 cfg.scene.num_envs=1;cfg.commands['motion'].motion_file=a.motion
 env=ManagerBasedRlEnv(cfg=cfg,device=a.device);obs,extras=env.reset()
 to_np=lambda x:x.detach().cpu().numpy().copy() if hasattr(x,'detach') else np.asarray(x).copy()
 qpos=[to_np(env.sim.data.qpos)];qvel=[to_np(env.sim.data.qvel)];states=[]
 for step in range(a.steps):
  action=torch.zeros((1,env.action_manager.total_action_dim),device=a.device);obs,reward,terminated,truncated,extras=env.step(action)
  qpos.append(to_np(env.sim.data.qpos));qvel.append(to_np(env.sim.data.qvel));assert np.isfinite(qpos[-1]).all() and np.isfinite(qvel[-1]).all()
  states.append({'step':step+1,'reward':to_np(reward).tolist(),'terminated':to_np(terminated).tolist(),'truncated':to_np(truncated).tolist()})
 trace=out.with_suffix('.trace.npz');np.savez_compressed(trace,qpos=np.asarray(qpos),qvel=np.asarray(qvel));report.update(official_task_environment_constructed=True,physics_steps=a.steps,step_records=states,trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),action_semantics='Zero raw policy offsets through official29-joint action manager; not a trained actor or task-performance evaluation.',network_attempts=attempts)
 env.close();out.write_text(json.dumps(report,indent=2)+'\n');print('OFFICIAL_TASK_PHYSICS_PASS',flush=True)
if __name__=='__main__':main()
