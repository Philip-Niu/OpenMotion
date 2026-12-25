# Safe default prints the selected authorized arm; no runtime imports or writes.
import sys,json,argparse
_parser=argparse.ArgumentParser(description='Two-arm native horizon development contrast. External resource guard required.')
_parser.add_argument('--arm',choices=['A','B'],required=True);_parser.add_argument('--execute',action='store_true');_args=_parser.parse_args()
_PLAN={'status': 'authorized bounded development contrast; print-only unless --execute', 'seed': 61000, 'num_envs': 128, 'buffer_size': 128, 'max_iterations': 2000, 'save_interval': 2000, 'actor_obs': 'proprio', 'replay_ratio': 4, 'wm': {'num_batches': 1, 'batch_size': 128, 'horizon': 4}, 'policy': {'num_batches': 1, 'batch_size': 128, 'horizon': 8}, 'checkpoint_semantics': 'Only initial iteration0 and actual final iteration1999; original weights never renamed', 'guard': {'workspace_gib': 16, 'free_gib': 40, 'gpu_mib': 12288, 'timeout_s': 1800}, 'evaluation': {'phase0_seeds': [61001, 61002, 61003, 61004, 61005], 'new_phases': [200, 600], 'new_phase_seeds': [63001, 63002]}, 'contrast': 'B changes only wm.horizon4→8, apart from run identifier; native horizon-dependent update cadence is recorded, not compensated', 'launch_order': 'A first; report actual result before continuing B; no third arm'}
_PLAN['arm']=_args.arm;_PLAN['wm']['horizon']=4 if _args.arm=='A' else 8
if not _args.execute:
 print(json.dumps(_PLAN,indent=2));sys.exit(0)
"""Bounded native SuperMimic training proof; no performance inference or external uploads."""
from pathlib import Path
import os,sys,json,hashlib,socket,shutil,time,dataclasses
W=Path('outputs/supermimic');PROOF=W/'proof'/f'arm_{_args.arm}_seed61000_2000';PROOF.mkdir(parents=True,exist_ok=True)
if (PROOF/'training_updates.json').exists():raise FileExistsError('Existing proof must not be overwritten')
attempts=[]
def audit(event,args):
 if event=='socket.connect':
  sock,address=args
  if sock.family==socket.AF_UNIX:return
  if isinstance(address,tuple) and address[0] in ('127.0.0.1','::1'):return
  attempts.append(str(address));raise PermissionError('External connection forbidden by training proof wrapper')
sys.addaudithook(audit)
os.environ.update({'WANDB_MODE':'offline','WANDB_DISABLED':'true','WANDB_BASE_URL':'http://127.0.0.1:9'})
import torch,warp
import random,numpy as np
random.seed(61000);np.random.seed(61000);torch.manual_seed(61000)
warp.config.kernel_cache_dir=str(W/'cache/warp')
import mjlab.tasks,supermimic.tasks
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env,setup_device
import supermimic.runners.supermimic_runner as native
motion=W/'motions/g1_mpc_flat_4_18_fps50.npz';validation=json.loads((W/'metadata/motion_loader_physics_cpu.json').read_text())
assert validation['official_task_environment_constructed'] and validation['official_loader_passed']
assert hashlib.sha256(motion.read_bytes()).hexdigest()==validation['motion_sha256']
# The upstream helper calls W&B APIs even in offline mode for pruning; keep checkpoint persistence local.
saves=[]
def local_checkpoint_store(files,*args,**kwargs):
 dest=PROOF/'checkpoints'/f'save_{len(saves):03d}';dest.mkdir(parents=True)
 entry=[]
 for name in files:
  source=Path(name);target=dest/source.name;shutil.copyfile(source,target);entry.append({'file':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'bytes':target.stat().st_size})
 saves.append(entry);(PROOF/'checkpoint_manifest.json').write_text(json.dumps(saves,indent=2))
native.log_model_artifact=local_checkpoint_store
cfg=TrainConfig.from_task('SuperMimic-GenCoord-G1');cfg.env.seed=61000;cfg.num_envs=128;cfg.device='cuda:0';cfg.registry_name=None;cfg.motion_file=str(motion)
cfg.env.commands['motion'].motion_file=str(motion);cfg.env.commands['motion'].sampling_mode='external'
cfg.runner.run_name=f'openmotion_arm_{_args.arm}_seed61000_2000'
cfg.runner.buffer_size=128;cfg.runner.max_iterations=2000;cfg.runner.save_interval=2000;cfg.runner.actor_obs='proprio';cfg.runner.replay_ratio=4
cfg.runner.wm.num_batches=1;cfg.runner.wm.batch_size=128;cfg.runner.wm.horizon=_PLAN['wm']['horizon']
cfg.runner.policy.num_batches=1;cfg.runner.policy.batch_size=128;cfg.runner.policy.horizon=8
# Default learned model / actor widths and latent dimension remain official defaults.
settings={'seed':61000,'num_envs':128,'arm':_args.arm,'buffer_size':128,'max_iterations':2000,'save_interval':2000,'actor_obs':'proprio','replay_ratio':4,'wm':dataclasses.asdict(cfg.runner.wm),'policy':dataclasses.asdict(cfg.runner.policy),'dynamics_hidden_dims':cfg.runner.dynamics_hidden_dims,'actor_hidden_dims':cfg.runner.actor_hidden_dims,'latent_dim':cfg.runner.latent_dim,'motion_sha256':hashlib.sha256(motion.read_bytes()).hexdigest(),'instrumentation':['Offline W&B metrics; external socket connections denied.','Replace only remote artifact log/prune callback with local hash-preserving checkpoint copies.','Observe real learner updates and parameter changes; do not change optimizer math or rewards.']}
(PROOF/'settings.json').write_text(json.dumps(settings,indent=2));device=setup_device(cfg.device);env=create_env(cfg.env,cfg.num_envs,device)
r=native.SuperMimicRunner(env=env,cfg=cfg.runner,task_id='SuperMimic-GenCoord-G1',registry_name=None,device=device)
modules={'world_model':r.world_model_learner.dynamics,'actor':r.policy_learner.actor};initial={k:{n:p.detach().cpu().clone() for n,p in m.named_parameters()} for k,m in modules.items()};updates={'world_model':[],'policy':[]};iteration={'index':-1}
_original_step=r.step
def observed_step():
 iteration['index']+=1;result=_original_step();base=env.unwrapped;assert bool(torch.isfinite(base.sim.data.qpos.detach()).all()) and bool(torch.isfinite(base.sim.data.qvel.detach()).all())
 row={'iteration_index':iteration['index'],'collected_transitions':int(result),'mean_native_step_reward':float(base.reward_buf.mean()),'mean_pelvis_height_m':float(base.sim.data.qpos[:,2].mean()),'update_counts':{k:len(v) for k,v in updates.items()}}
 with (PROOF/'iteration_curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 return result
r.step=observed_step
for label,learner in [('world_model',r.world_model_learner),('policy',r.policy_learner)]:
 original=learner.update
 def observed(*args,_original=original,_label=label,**kwargs):
  result=_original(*args,**kwargs);row={k:float(v.detach().cpu()) for k,v in result.items() if isinstance(v,torch.Tensor) and v.numel()==1};assert all(__import__('math').isfinite(v) for v in row.values());row['iteration_index']=iteration['index'];updates[_label].append(row)
  if len(updates[_label])%10==0:(PROOF/'update_progress.json').write_text(json.dumps({'counts':{k:len(v) for k,v in updates.items()},'last':row,'network_attempts':attempts},indent=2))
  return result
 learner.update=observed
# Save final tensors before native cleanup closes environment; IO only.
original_cleanup=r._cleanup
def cleanup_with_final_save():
 from supermimic.runners.exporter import export_actor_as_onnx
 dest=PROOF/'final_iteration1999';dest.mkdir()
 torch.save(r._wm.bundle(),dest/'world_model.pt');torch.save(r.policy_learner.actor.state_dict(),dest/'actor.pt')
 if getattr(r.policy_learner,'critic',None) is not None:torch.save(r.policy_learner.critic.state_dict(),dest/'critic.pt')
 export_actor_as_onnx(actor=r.policy_learner.actor,env=env.unwrapped,path=str(dest),run_name='native_seed61000_final_iteration1999',term_widths=r._representation.proprio_term_widths(r._num_actions))
 files=[{'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(dest.iterdir()) if p.is_file()]
 (PROOF/'final_checkpoint_manifest.json').write_text(json.dumps({'iteration_index':1999,'iterations_completed':2000,'update_counts':{k:len(v) for k,v in updates.items()},'seed':61000,'files':files},indent=2))
 original_cleanup()
r._cleanup=cleanup_with_final_save

completed=False;error=None;start=time.time()
try:r.run();completed=True
except BaseException as exc:error=repr(exc);raise
finally:
 changes={}
 for label,module in modules.items():
  diff=[];changed=0;finite=True
  for name,p in module.named_parameters():
   x=p.detach().cpu();d=(x-initial[label][name]).double();changed+=int(bool(torch.any(d!=0)));diff.append(float((d*d).sum()));finite=finite and bool(torch.isfinite(x).all())
  changes[label]={'changed_parameter_tensors':changed,'parameter_delta_l2':sum(diff)**.5,'all_parameters_finite':finite}
 report={'completed_requested_iterations':completed,'requested_iterations':2000,'error':error,'elapsed_s':time.time()-start,'update_counts':{k:len(v) for k,v in updates.items()},'updates':updates,'parameter_changes':changes,'checkpoint_save_count':len(saves),'network_attempts':attempts,'settings':settings,'scope':'Genuine bounded native learning execution proof on processed measured MPC reference; not task success, benchmark performance, or general deployed support.'}
 (PROOF/'training_updates.json').write_text(json.dumps(report,indent=2));print('TRAINING_PROOF',json.dumps({k:v for k,v in report.items() if k not in ['updates','settings']}),flush=True)
