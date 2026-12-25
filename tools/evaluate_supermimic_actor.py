"""Offline frozen native SuperMimic actor development evaluation; never a benchmark."""
from pathlib import Path
import argparse,json,hashlib,os,socket,sys,math

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--motion',required=True);ap.add_argument('--output',required=True);ap.add_argument('--seeds',default='61001,61002,61003,61004,61005');ap.add_argument('--duration',type=float,default=14);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if (out/'summary.json').exists():raise FileExistsError(out)
 seeds=[int(x) for x in a.seeds.split(',')];assert len(seeds)==len(set(seeds)) and all(not 77001<=seed<=77050 for seed in seeds) and 0<a.duration<=14
 os.environ.update(WANDB_MODE='offline',WANDB_DISABLED='true');attempts=[]
 def audit(event,args):
  if event=='socket.connect':attempts.append(str(args[1]));raise PermissionError('Offline evaluation forbids connections')
 sys.addaudithook(audit)
 import numpy as np,torch
 import mjlab.tasks,supermimic.tasks
 from mjlab.envs import ManagerBasedRlEnv
 from mjlab.rl import RslRlVecEnvWrapper
 from mjlab.tasks.registry import load_env_cfg
 from supermimic.scripts.train import TrainConfig
 from supermimic.runners.supermimic_runner import build_world_model,build_actor
 from supermimic.tasks.task_spec import build_actor_obs_td
 ck=Path(a.checkpoint);cfg=TrainConfig.from_task('SuperMimic-GenCoord-G1').runner;cfg.actor_obs='proprio'
 ec=load_env_cfg('SuperMimic-GenCoord-G1',play=True);ec.scene.num_envs=1;ec.auto_reset=False;ec.seed=seeds[0];ec.commands['motion'].motion_file=a.motion;ec.commands['motion'].sampling_mode='start';ec.observations['actor'].enable_corruption=True
 env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=ec,device=a.device));base=env.unwrapped;cmd=base.command_manager.get_term('motion')
 wm=build_world_model(cfg,env,a.device);wm.load_bundle(torch.load(ck/'world_model.pt',map_location=a.device));actor=build_actor(cfg,wm,a.device);actor.load_state_dict(torch.load(ck/'actor.pt',map_location=a.device));actor.eval();actor.requires_grad_(False)
 rep=wm.representation;spec=next(x for x in actor.task_specs if x.name=='motion');widths=rep.proprio_term_widths(29)
 initial={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()};results=[]
 def arr(x):return x.detach().cpu().numpy().copy() if hasattr(x,'detach') else np.asarray(x).copy()
 # Installed ONNX supplies its actual reference backend: no runtime package installation.
 from onnx.reference import ReferenceEvaluator
 onnx=ReferenceEvaluator(str(ck/'policy_motion.onnx'));onnames=[x.name for x in onnx.proto_.graph.input]
 for seed in seeds:
  torch.manual_seed(seed);np.random.seed(seed);base.reset(seed=seed);ids=torch.zeros(1,dtype=torch.long,device=a.device);cmd.reset_to_frame(ids,0);base.sim.forward();cmd.update_relative_body_poses();base.sim.sense();from supermimic_reset_contract import check_reset;reset_contract=check_reset(base,env,cmd,0,rep)
  history=None;trace={k:[] for k in ['time','frame','qpos','qvel','ctrl','actuator_force','qfrc_actuator','action','reference_joint_pos','reference_root_pos','joint_rmse','root_position_error','reward']};errors=[];reasons=[];maxdiff=0.;feedback_delta=None;initial_qpos=arr(base.sim.data.qpos);initial_qvel=arr(base.sim.data.qvel);start=float(arr(base.sim.data.time).flat[0])
  with torch.no_grad():
   for step in range(math.ceil(a.duration/base.step_dt)):
    obs=env.get_observations();full=obs['full_state'];aux=rep.extract_aux_state(full);sensor=rep.compute_actor_sensor(rep.represent(full),wm.sim_context.read(base),aux_state=aux,sim_actor_obs=obs['actor'],noisy=False)
    history=sensor.unsqueeze(1).repeat(1,cfg.history_length,1) if history is None else torch.cat([history[:,1:],sensor.unsqueeze(1)],dim=1)
    assert torch.equal(history[:,-1],sensor)
    if step==0:
     assert torch.equal(history,sensor.unsqueeze(1).repeat(1,cfg.history_length,1));reset_contract['history_seed_max_abs_error']=0.;reset_contract['actor_history_length']=cfg.history_length
    frame=cmd.time_steps.clone();goal=spec.extract_training_goal(cmd.motion,frame,aux);td=build_actor_obs_td({'motion':goal},history);action=actor(td)
    if step==0:
     probe=history.clone();probe[:,-1,0]+=0.01;feedback_delta=float((actor(build_actor_obs_td({'motion':goal},probe))-action).abs().max());assert feedback_delta>0
    # Same observation, same motion-encoder route; compare before executing native actor.
    if True:
     pieces=torch.split(history,widths,dim=-1);term_major=torch.cat([x.flatten(start_dim=1) for x in pieces],dim=-1);x=torch.cat([term_major,goal],dim=-1);feed={onnames[0]:arr(x),onnames[1]:arr(frame.reshape(1,1)).astype(np.float32)}
     oa=onnx.run(None,feed)[0];diff=float(np.max(np.abs(oa-arr(action))));errors.append(diff);maxdiff=max(maxdiff,diff)
     if diff>2e-4:raise AssertionError(f'Torch/ONNX action mismatch {diff}')
    _,reward,done,extra=env.step(action)
    values={'time':float(arr(base.sim.data.time).flat[0])-start,'frame':int(cmd.time_steps[0]),'qpos':arr(base.sim.data.qpos)[0],'qvel':arr(base.sim.data.qvel)[0],'ctrl':arr(base.sim.data.ctrl)[0],'actuator_force':arr(base.sim.data.actuator_force)[0],'qfrc_actuator':arr(base.sim.data.qfrc_actuator)[0],'action':arr(action)[0],'reference_joint_pos':arr(cmd.joint_pos)[0],'reference_root_pos':arr(cmd.motion.root_pos_w[cmd.time_steps])[0],'reward':float(reward[0])}
    values['joint_rmse']=float(np.sqrt(np.mean((values['qpos'][7:]-values['reference_joint_pos'])**2)));values['root_position_error']=float(np.linalg.norm(values['qpos'][:3]-values['reference_root_pos']))
    for k,v in values.items():trace[k].append(v)
    if not all(np.isfinite(np.asarray(v)).all() for v in values.values()):reasons=['nonfinite'];break
    if bool(done[0]):reasons=[n for n in base.termination_manager.active_terms if bool(base.termination_manager.get_term(n)[0])];break
  tp=out/f'seed_{seed}.npz';np.savez_compressed(tp,initial_qpos=initial_qpos,initial_qvel=initial_qvel,**{k:np.asarray(v) for k,v in trace.items()});row={'seed':seed,'steps':len(trace['time']),'duration_s':trace['time'][-1] if trace['time'] else 0,'termination_reasons':reasons or ['requested_horizon'],'joint_rmse_rad_mean':float(np.mean(trace['joint_rmse'])),'root_position_error_m_mean':float(np.mean(trace['root_position_error'])),'max_abs_action':float(np.abs(trace['action']).max()),'onnx_same_observation_max_abs_error':maxdiff,'trace_sha256':sha(tp),'reset_contract':reset_contract,'initial_reference_frame':0,'feedback_counterfactual_max_abs_action_delta':feedback_delta,'feedback_counterfactual':'Observation channel0 +0.01 at same goal; diagnostic action never executed'};results.append(row);(out/'progress.json').write_text(json.dumps(results,indent=2));print('DEV_SEED',json.dumps({k:v for k,v in row.items() if k!='reset_contract'}),flush=True)
 assert all(torch.equal(v.detach().cpu(),initial[k]) for k,v in actor.state_dict().items())
 report={'scope':'Five development seeds on training-source motion; frozen actor closed-loop, no benchmark/performance claim','checkpoint':str(ck),'checkpoint_sha256':{n:sha(ck/n) for n in ['actor.pt','world_model.pt','policy_motion.onnx']},'motion_sha256':sha(a.motion),'actor_frozen_unchanged':True,'action_source':'Official motion encoder + decoder on current simulated proprioception and reference goal, not trajectory joint replay','initialization':'Official deterministic reset_to_frame(0), target FK, no per-step qpos/qvel rewriting','observation_corruption':True,'additional_representation_noise':False,'physics_dt':base.physics_dt,'policy_dt':base.step_dt,'network_attempts':attempts,'results':results};(out/'summary.json').write_text(json.dumps(report,indent=2));env.close()
if __name__=='__main__':main()
