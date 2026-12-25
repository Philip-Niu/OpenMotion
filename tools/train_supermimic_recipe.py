"""Portable A recipe. Published runs used archived wrappers, not this later tool."""
from pathlib import Path
import argparse,json,hashlib,os,subprocess,sys
PIN='5fb92297ab4fe3d86629d9f0c635334791bb0d5f'
MJLAB_PIN='379c55e88b1dec73f93943e524a879b2ebbf45c5'
def source_identity(root,pin,proof):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from openmotion.integrations.supermimic import verify_runtime_snapshot
    if proof:
        return verify_runtime_snapshot(root,pin,json.loads(proof.read_text(encoding='utf-8')))
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_NO_REPLACE_OBJECTS='1',GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='')
    def git(*argv):return subprocess.run(['git','-C',str(root),*argv],capture_output=True,check=True,env=env,timeout=30).stdout
    if git('rev-parse','HEAD').decode().strip()!=pin:raise ValueError('Source HEAD does not match pinned commit')
    records=git('ls-tree','-r','-z',pin).split(b'\0');expected={}
    for record in records:
        if not record:continue
        meta,name=record.split(b'\t',1);mode,kind,digest=meta.split();name=name.decode()
        if name.startswith('src/') or name in ('LICENSE','pyproject.toml'):
            if kind!=b'blob' or mode not in (b'100644',b'100755'):raise ValueError('Unsupported runtime file')
            p=root/name
            if p.is_symlink():raise ValueError('Runtime symlink forbidden')
            b=p.read_bytes();actual=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
            if actual!=digest.decode():raise ValueError('Runtime blob differs from pinned Git tree: '+name)
            expected[name]=actual
    if not {'LICENSE','pyproject.toml'}<=expected.keys():raise ValueError('Incomplete source tree')
    for p in (root/'src').rglob('*'):
        if '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo'):continue
        if p.is_symlink() or (p.is_file() and p.relative_to(root).as_posix() not in expected):raise ValueError('Unverified extra runtime file')
    return {'passed':True,'commit_sha1':pin,'runtime_files_verified':len(expected),'identity_mode':'pinned_git_runtime_blobs'}
def completion_evidence(requested, collections, update_rows):
    expected_updates=list(range(3,requested))
    complete=(len(collections)==requested and
              [x['iteration_index'] for x in collections]==list(range(requested)) and
              all(x['collected_transitions']==128 for x in collections) and
              all([x['iteration_index'] for x in update_rows[k]]==expected_updates
                  for k in ('world_model','policy')))
    return {'observed_complete':complete,'requested_iterations':requested,
            'iterations_completed':len(collections),
            'last_collected_iteration':collections[-1]['iteration_index'] if collections else None,
            'real_transitions':sum(x['collected_transitions'] for x in collections),
            'update_counts':{k:len(v) for k,v in update_rows.items()},
            'expected_update_iteration_indices':expected_updates}

parser=argparse.ArgumentParser(description=__doc__)
for flag in ('output','motion','motion-validation','cache-dir','official-source','mjlab-source'):parser.add_argument('--'+flag,type=Path,required=True)
parser.add_argument('--policy-horizon',type=int,choices=(8,32),default=8)
parser.add_argument('--seed',type=int,required=True);parser.add_argument('--collection-steps',type=int,default=20000)
parser.add_argument('--official-snapshot-proof',type=Path);parser.add_argument('--mjlab-snapshot-proof',type=Path)
parser.add_argument('--output-free-gib',type=int,choices=(16,40),default=40)
parser.add_argument('--root-free-gib',type=int,default=40)
parser.add_argument('--checkpoint-storage',choices=('hardlink','move'),default='hardlink')
parser.add_argument('--execute',action='store_true');args=parser.parse_args()
if args.root_free_gib<40:parser.error('Root filesystem floor must remain at least40GiB')
for name,value in vars(args).items():
 if isinstance(value,Path):setattr(args,name,value.expanduser().resolve())
if not 0<=args.seed<2**31 or 77001<=args.seed<=77050:parser.error('Use an explicit development seed outside formal pool77001-77050')
if args.collection_steps<5:parser.error('collection-steps must be at least5')
if args.output.exists():parser.error('Output must not exist; evidence is never overwritten')
plan={'seed':args.seed,'collection_steps':args.collection_steps,'num_envs':128,'buffer_size':128,'replay_ratio':4,'wm':{'num_batches':1,'batch_size':128,'horizon':4},'policy':{'num_batches':1,'batch_size':128,'horizon':args.policy_horizon},'actor_obs':'proprio','history_length':1,'save_interval':args.collection_steps,'final_iteration':args.collection_steps-1,'source_pins':{'supermimic':PIN,'mjlab':MJLAB_PIN},'output':str(args.output),'motion':str(args.motion),'motion_validation':str(args.motion_validation),'cache_dir':str(args.cache_dir),'execute':args.execute,'checkpoint_semantics':'Native iteration0 (first collection, zero learner updates) and true post-loop final only','guard_requirements':'Idle GPU; external1800s process supervisor; >=40GiB free; <=12GiB GPU; initial+final about300-400MiB; no install/upload','provenance':'Later portable tool, not retroactive source of three published runs'}
plan['resource_guards']={'output_free_GiB':args.output_free_gib,'root_free_GiB':args.root_free_gib,'root_volume':'Filesystem root containing the Python executable','checkpoint_storage':args.checkpoint_storage}
if not args.execute:print(json.dumps(plan,indent=2));raise SystemExit(0)
if sys.version_info[:2]!=(3,13):raise RuntimeError('Official pinned pair requires Python3.13')
identity={'supermimic':source_identity(args.official_source.resolve(),PIN,args.official_snapshot_proof),'mjlab':source_identity(args.mjlab_source.resolve(),MJLAB_PIN,args.mjlab_snapshot_proof)}
import shutil
ROOT_VOLUME=Path(Path(sys.executable).resolve().anchor)
def check_storage_free(output_path):
 if shutil.disk_usage(ROOT_VOLUME).free<args.root_free_gib*1024**3:raise RuntimeError(f'Requires{args.root_free_gib}GiB free root filesystem')
 if shutil.disk_usage(output_path).free<args.output_free_gib*1024**3:raise RuntimeError(f'Requires{args.output_free_gib}GiB free output filesystem')
check_storage_free(args.output.resolve().parent)
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
if gpu.stdout.strip():raise RuntimeError('GPU has active compute jobs; nothing launched')
if not args.motion.is_file() or not args.motion_validation.is_file():raise FileNotFoundError('Motion and official loader validation required')

from pathlib import Path
import os,sys,json,hashlib,socket,shutil,time,dataclasses
final_index=args.collection_steps-1
PROOF=args.output.resolve();PROOF.mkdir(parents=True,exist_ok=False)
os.chdir(PROOF)
for key in ('WANDB_DIR','WANDB_CACHE_DIR','WANDB_CONFIG_DIR','TMPDIR','MPLCONFIGDIR'):
 p=PROOF/'runtime'/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
if (PROOF/'training_updates.json').exists():raise FileExistsError('Existing proof must not be overwritten')
attempts=[]
def audit(event,args):
 if event=='socket.connect':
  sock,address=args
  if sock.family==socket.AF_UNIX:return
  if isinstance(address,tuple) and address[0] in ('127.0.0.1','::1'):return
  attempts.append(str(address));raise PermissionError('External connection forbidden by training proof wrapper')
sys.addaudithook(audit)
os.environ.pop('WANDB_API_KEY',None)
os.environ.update({'WANDB_MODE':'offline','WANDB_DISABLED':'true','WANDB_BASE_URL':'http://127.0.0.1:9'})
import torch,warp
import random,numpy as np
execution_start=time.monotonic()
def resource_check():
 if time.monotonic()-execution_start>1800:raise TimeoutError('1800s execution guard')
 check_storage_free(PROOF)
 if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated()>12*1024**3:raise RuntimeError('12GiB GPU limit')
random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
args.cache_dir.mkdir(parents=True,exist_ok=True);warp.config.kernel_cache_dir=str(args.cache_dir.resolve())
import mjlab,supermimic,mjlab.tasks,supermimic.tasks
assert Path(supermimic.__file__).resolve().is_relative_to(args.official_source.resolve())
assert Path(mjlab.__file__).resolve().is_relative_to(args.mjlab_source.resolve())
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env,setup_device
import supermimic.runners.supermimic_runner as native
motion=args.motion.resolve();validation=json.loads(args.motion_validation.read_text(encoding='utf-8'))
assert validation['official_task_environment_constructed'] and validation['official_loader_passed']
assert hashlib.sha256(motion.read_bytes()).hexdigest()==validation['motion_sha256']
# The upstream helper calls W&B APIs even in offline mode for pruning; keep checkpoint persistence local.
saves=[];deferred_initial_moves=[];CHECKPOINT_STORAGE=args.checkpoint_storage
def local_checkpoint_store(files,*callback_args,**kwargs):
 dest=PROOF/'checkpoints'/f'save_{len(saves):03d}';dest.mkdir(parents=True)
 entry=[]
 for name in files:
  source=Path(name);target=dest/source.name
  if target.exists():raise FileExistsError(target)
  if CHECKPOINT_STORAGE=='move':
   digest=hashlib.sha256(source.read_bytes()).hexdigest();size=source.stat().st_size
   deferred_initial_moves.append({'source':source,'target':target,'sha256':digest,'bytes':size})
  else:
   os.link(source,target);digest=hashlib.sha256(target.read_bytes()).hexdigest();size=target.stat().st_size
  entry.append({'file':str(target),'sha256':digest,'bytes':size})
 saves.append(entry)
 if CHECKPOINT_STORAGE=='move':
  (PROOF/'initial_export_staging.json').write_text(json.dumps({'status':'awaiting_native_uploader_shutdown','actual_files':[{'file':str(x['source']),'sha256':x['sha256'],'bytes':x['bytes']} for x in deferred_initial_moves]},indent=2))
 else:(PROOF/'checkpoint_manifest.json').write_text(json.dumps(saves,indent=2))

def commit_initial_artifacts_after_native_shutdown():
 # Only called by successful native _cleanup, which run invokes after uploader.shutdown().
 if CHECKPOINT_STORAGE!='move':return
 assert len(saves)==1 and len(deferred_initial_moves)==6
 for item in deferred_initial_moves:
  source,target=item['source'],item['target']
  assert not source.is_symlink() and not target.exists()
  assert source.stat().st_dev==target.parent.stat().st_dev
  assert hashlib.sha256(source.read_bytes()).hexdigest()==item['sha256']
  source.rename(target)
  (PROOF/'initial_export_staging.json').write_text(json.dumps({'status':'moving_after_native_uploader_shutdown','actual_files':[{'file':str(x['target'] if x['target'].exists() else x['source']),'sha256':x['sha256'],'bytes':x['bytes']} for x in deferred_initial_moves]},indent=2))
  assert hashlib.sha256(target.read_bytes()).hexdigest()==item['sha256'] and target.stat().st_size==item['bytes']
 (PROOF/'checkpoint_manifest.json').write_text(json.dumps(saves,indent=2))
 record={'status':'moved_after_native_uploader_shutdown','same_volume_ordinary_files':True,'verified_artifact_count':6,'files':saves[0]}
 (PROOF/'initial_export_staging.json').write_text(json.dumps(record,indent=2))
 (PROOF/'INITIAL_ARTIFACT_MOVE_VERIFIED.json').write_text(json.dumps(record,indent=2))
 deferred_initial_moves.clear()
native.log_model_artifact=local_checkpoint_store
cfg=TrainConfig.from_task('SuperMimic-GenCoord-G1');cfg.env.seed=args.seed;cfg.num_envs=128;cfg.device='cuda:0';cfg.registry_name=None;cfg.motion_file=str(motion)
cfg.env.commands['motion'].motion_file=str(motion);cfg.env.commands['motion'].sampling_mode='external'
cfg.runner.run_name=f'openmotion_recipe_H{args.policy_horizon}_seed{args.seed}_{args.collection_steps}'
cfg.runner.buffer_size=128;cfg.runner.max_iterations=args.collection_steps;cfg.runner.save_interval=args.collection_steps;cfg.runner.actor_obs='proprio';cfg.runner.replay_ratio=4
cfg.runner.wm.num_batches=1;cfg.runner.wm.batch_size=128;cfg.runner.wm.horizon=4
cfg.runner.policy.num_batches=1;cfg.runner.policy.batch_size=128;cfg.runner.policy.horizon=args.policy_horizon
# Default learned model / actor widths and latent dimension remain official defaults.
settings={'seed':args.seed,'num_envs':128,'buffer_size':128,'max_iterations':args.collection_steps,'save_interval':args.collection_steps,'actor_obs':'proprio','replay_ratio':4,'wm':dataclasses.asdict(cfg.runner.wm),'policy':dataclasses.asdict(cfg.runner.policy),'dynamics_hidden_dims':cfg.runner.dynamics_hidden_dims,'actor_hidden_dims':cfg.runner.actor_hidden_dims,'latent_dim':cfg.runner.latent_dim,'motion_sha256':hashlib.sha256(motion.read_bytes()).hexdigest(),'instrumentation':['Offline W&B metrics; external socket connections denied.','Replace only remote artifact log/prune callback with local hash-preserving checkpoint copies.','Observe real learner updates and parameter changes; do not change optimizer math or rewards.']}
(PROOF/'source_identity.json').write_text(json.dumps(identity,indent=2));(PROOF/'recipe_plan.json').write_text(json.dumps(plan,indent=2))
seed_calls=[]
from mjlab.utils import random as native_random
original_seed_rng=native_random.seed_rng
def record_seed_rng(seed,*pos,**kw):
 seed_calls.append(int(seed));return original_seed_rng(seed,*pos,**kw)
native_random.seed_rng=record_seed_rng
(PROOF/'settings.json').write_text(json.dumps(settings,indent=2));device=setup_device(cfg.device);env=create_env(cfg.env,cfg.num_envs,device)
assert env.unwrapped.cfg.seed==args.seed
(PROOF/'actual_config.json').write_text(json.dumps({'env':dataclasses.asdict(cfg.env),'runner':dataclasses.asdict(cfg.runner),'actual_env_seed':env.unwrapped.cfg.seed},indent=2,default=repr))
r=native.SuperMimicRunner(env=env,cfg=cfg.runner,task_id='SuperMimic-GenCoord-G1',registry_name=None,device=device)
modules={'world_model':r.world_model_learner.dynamics,'actor':r.policy_learner.actor};initial={k:{n:p.detach().cpu().clone() for n,p in m.named_parameters()} for k,m in modules.items()};updates={'world_model':[],'policy':[]};iteration={'index':-1};collections=[]
def tensor_manifest(state):
 rows=[];aggregate=hashlib.sha256()
 for name,value in sorted(state.items()):
  x=value.detach().cpu().contiguous();raw=x.reshape(-1).view(torch.uint8).numpy().tobytes();digest=hashlib.sha256(raw).hexdigest();row={'name':name,'shape':list(x.shape),'dtype':str(x.dtype),'sha256':digest};rows.append(row);aggregate.update(json.dumps(row,sort_keys=True).encode())
 return {'sha256':aggregate.hexdigest(),'tensors':rows}

def capture_initial_audit(stage):
 from supermimic.representations import extract_actor_goal
 base=env.unwrapped;obs=env.get_observations();ctx=r._sim_context.read(base)
 arrays={name:getattr(base.sim.data,name).detach().cpu().numpy().copy() for name in ['qpos','qvel','ctrl','qfrc_applied','xfrc_applied']}
 arrays.update(env_origins=base.scene.env_origins.detach().cpu().numpy().copy(),wm_goal_cached=obs['goal'].detach().cpu().numpy().copy(),actor_goal_cached=extract_actor_goal(obs['goal']).detach().cpu().numpy().copy(),full_state=obs['full_state'].detach().cpu().numpy().copy(),actor_sensor=obs['actor'].detach().cpu().numpy().copy(),motion_frame=r.motion_cmd.time_steps.detach().cpu().numpy().copy(),sim_context=ctx.detach().cpu().numpy().copy(),torch_cpu_rng=torch.get_rng_state().numpy().copy())
 for i,state in enumerate(torch.cuda.get_rng_state_all()):arrays[f'torch_cuda_rng_{i}']=state.numpy().copy()
 np.savez_compressed(PROOF/f'{stage}_state_domain_rng.npz',**arrays)
 states={'world_model':r._wm.dynamics.state_dict(),'actor':r.policy_learner.actor.state_dict(),'critic':r.policy_learner.critic.state_dict()}
 manifests={key:tensor_manifest(value) for key,value in states.items()};normalizers={key:tensor_manifest({n:v for n,v in value.items() if 'normalizer' in n}) for key,value in states.items()}
 nr=np.random.get_state();rng={'python_state':random.getstate(),'numpy_state':[nr[0],nr[1].tolist(),int(nr[2]),int(nr[3]),float(nr[4])],'torch_initial_seed':torch.initial_seed(),'torch_cuda_initial_seed':torch.cuda.initial_seed(),'actual_env_seed':base.cfg.seed,'native_seed_calls':seed_calls,'warp_seed_contract':'Pinned seed_rng invokes wp.rand_init(seed); no opaque simulator/kernel RNG state is claimed captured. Warp simulation remains non-bit-deterministic.','exact_resume_claim':False}
 payload={'stage':stage,'policy_horizon':args.policy_horizon,'model_states':manifests,'normalizer_states':normalizers,'sim_context_specs':[x.name for x in r._sim_context.specs],'goal_scope':'Cached native WM goal and its pinned actor projection, prior to first collection; no additional policy/noise call.','sim_context_state':{k:v.detach().cpu().tolist() for k,v in r._sim_context.state_dict().items()},'arrays':{k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in arrays.items()},'rng':rng,'npz_sha256':hashlib.sha256((PROOF/f'{stage}_state_domain_rng.npz').read_bytes()).hexdigest()}
 (PROOF/f'{stage}_audit.json').write_text(json.dumps(payload,indent=2))

iteration_clock={'start':None,'index':None}
def finish_iteration_clock(reason):
 if iteration_clock['start'] is None:return
 row={'iteration_index':iteration_clock['index'],'elapsed_s':time.perf_counter()-iteration_clock['start'],'boundary':reason,'semantics':'Collection plus WM/policy/critic learner calls and native logging; iteration0 includes initial checkpoint IO. Excludes one-time audit capture and final export.'}
 with (PROOF/'iteration_wall_curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 iteration_clock['start']=None
capture_initial_audit('pre_run_pre_collection')
_original_step=r.step
def observed_step():
 finish_iteration_clock('next_iteration_start')
 iteration['index']+=1
 if iteration['index']==0:capture_initial_audit('first_collection_pre_step')
 if iteration['index']%100==0:resource_check()
 iteration_clock.update(start=time.perf_counter(),index=iteration['index'])
 phase_before=r.motion_cmd.time_steps.clone();result=_original_step();base=env.unwrapped;assert bool(torch.isfinite(base.sim.data.qpos.detach()).all()) and bool(torch.isfinite(base.sim.data.qvel.detach()).all())
 row={'iteration_index':iteration['index'],'collected_transitions':int(result),'mean_native_step_reward':float(base.reward_buf.mean()),'mean_pelvis_height_m':float(base.sim.data.qpos[:,2].mean()),'phase_histogram_14bins':torch.histc(phase_before.float(),bins=14,min=0,max=700).int().tolist(),'terminated_count':int(base.termination_manager.terminated.sum()),'update_counts':{k:len(v) for k,v in updates.items()}}
 collections.append({'iteration_index':iteration['index'],'collected_transitions':int(result)})
 with (PROOF/'iteration_curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 return result
r.step=observed_step
for label,learner in [('world_model',r.world_model_learner),('policy',r.policy_learner)]:
 original=learner.update
 def observed(*args,_original=original,_label=label,**kwargs):
  result=_original(*args,**kwargs);row={k:float(v.detach().cpu()) for k,v in result.items() if isinstance(v,torch.Tensor) and v.numel()==1};assert all(__import__('math').isfinite(v) for v in row.values());row['iteration_index']=iteration['index'];updates[_label].append(row)
  if len(updates[_label])%100==0:(PROOF/'update_progress.json').write_text(json.dumps({'counts':{k:len(v) for k,v in updates.items()},'last':row,'network_attempts':attempts},indent=2))
  return result
 learner.update=observed
# Only stage a complete observed run before native cleanup. Publish after normal return.
original_cleanup=r._cleanup
cleanup_called=False
staged_checkpoint=None

def cleanup_with_final_save():
 global cleanup_called,staged_checkpoint
 finish_iteration_clock('native_cleanup_entry')
 cleanup_called=True
 evidence=completion_evidence(args.collection_steps,collections,updates)
 (PROOF/'cleanup_progress.json').write_text(json.dumps({**evidence,'completed_requested_iterations':False,'active_exception':sys.exc_info()[0] is not None},indent=2))
 try:
  if not evidence['observed_complete'] or sys.exc_info()[0] is not None:return
  commit_initial_artifacts_after_native_shutdown()
  from supermimic.runners.exporter import export_actor_as_onnx
  dest=PROOF/f'pending_iteration{evidence["last_collected_iteration"]}';dest.mkdir()
  torch.save(r._wm.bundle(),dest/'world_model.pt');torch.save(r.policy_learner.actor.state_dict(),dest/'actor.pt')
  if getattr(r.policy_learner,'critic',None) is not None:torch.save(r.policy_learner.critic.state_dict(),dest/'critic.pt')
  export_actor_as_onnx(actor=r.policy_learner.actor,env=env.unwrapped,path=str(dest),run_name=f'native_seed{args.seed}_iteration{evidence["last_collected_iteration"]}',term_widths=r._representation.proprio_term_widths(r._num_actions))
  staged_checkpoint=dest
 finally:original_cleanup()

def publish_final_checkpoint():
 evidence=completion_evidence(args.collection_steps,collections,updates)
 if not evidence['observed_complete'] or staged_checkpoint is None:
  raise RuntimeError('Native runner returned without the full observed collection/update sequence and staged checkpoint')
 dest=PROOF/f'final_iteration{evidence["last_collected_iteration"]}'
 staged_checkpoint.rename(dest)
 files=[{'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(dest.iterdir()) if p.is_file()]
 (PROOF/'final_checkpoint_manifest.json').write_text(json.dumps({**evidence,'iteration_index':evidence['last_collected_iteration'],'completed_requested_iterations':True,'seed':args.seed,'files':files},indent=2))
 return True
r._cleanup=cleanup_with_final_save

completed=False;error=None;start=time.time()
try:
 r.run()
 completed=publish_final_checkpoint()
except BaseException as exc:error=repr(exc);raise
finally:
 if not cleanup_called:
  cleanup_called=True
  try:original_cleanup()
  except BaseException as cleanup_error:
   if error is None:error=repr(cleanup_error)
 changes={}
 for label,module in modules.items():
  diff=[];changed=0;finite=True
  for name,p in module.named_parameters():
   x=p.detach().cpu();d=(x-initial[label][name]).double();changed+=int(bool(torch.any(d!=0)));diff.append(float((d*d).sum()));finite=finite and bool(torch.isfinite(x).all())
  changes[label]={'changed_parameter_tensors':changed,'parameter_delta_l2':sum(diff)**.5,'all_parameters_finite':finite}
 report={'completed_requested_iterations':bool(completed and completion_evidence(args.collection_steps,collections,updates)['observed_complete']),'actual_progress':completion_evidence(args.collection_steps,collections,updates),'requested_iterations':args.collection_steps,'error':error,'elapsed_s':time.time()-start,'update_counts':{k:len(v) for k,v in updates.items()},'updates':updates,'parameter_changes':changes,'checkpoint_save_count':len(saves),'network_attempts':attempts,'settings':settings,'scope':'Genuine bounded native learning execution proof on processed measured MPC reference; not task success, benchmark performance, or general deployed support.'}
 (PROOF/'training_updates.json').write_text(json.dumps(report,indent=2));print('TRAINING_PROOF',json.dumps({k:v for k,v in report.items() if k not in ['updates','settings']}),flush=True)
