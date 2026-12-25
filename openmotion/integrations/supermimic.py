"""SuperMimic official external-runner and exported-policy integration.

No training dependency is imported by OpenMotion. Source checkout, supported
isolated Python runtime, motion data and checkpoint are separate capabilities.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, tomllib, re
from pathlib import Path, PurePosixPath
TASKS=('SuperMimic-GenCoord-G1','SuperMimic-MaxCoord-G1')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _probe(argv, **kwargs):
    """Bounded read-only subprocess, with failures represented as evidence."""
    try:
        env=dict(kwargs.pop('env', os.environ));env['PYTHONIOENCODING']='utf-8'
        # Python probes emit strict UTF-8 JSON; malformed encoding remains a failed probe.
        # Git/GPU diagnostics may contain host-local bytes, which are display-only.
        python_probe='-c' in argv
        return subprocess.run(argv, capture_output=True, text=True, encoding='utf-8',
            errors='strict' if python_probe else 'replace', timeout=30, env=env, **kwargs)
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(argv, 127, '', f'{type(exc).__name__}: {exc}')

def git(root,*args):
    r=_probe(['git','-C',str(root),*args])
    return r.stdout.strip() if r.returncode==0 else None


def verify_runtime_snapshot(root, expected_commit, proof):
    """Offline commit-object -> complete Merkle tree -> runtime blob proof.

    Only src/**, pyproject.toml and LICENSE are covered, not a clean/full checkout.
    The manifest's self-declared commit/tree id is never a trust anchor.
    """
    root = Path(root)
    if not isinstance(expected_commit, str) or not re.fullmatch('[0-9a-f]{40}', expected_commit):
        raise ValueError('snapshot requires an explicit lowercase SHA1 commit pin')
    if not isinstance(proof, dict) or set(proof) != {'git_repository', 'tree_manifest'}:
        raise ValueError('snapshot proof requires git_repository and tree_manifest only')
    repository, manifest = Path(proof['git_repository']), Path(proof['tree_manifest'])
    if not root.is_dir() or not repository.is_dir() or not manifest.is_file():
        raise ValueError('snapshot root, Git object repository, or tree manifest is missing')
    env = {k:v for k,v in os.environ.items() if k not in (
        'GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES')}
    # Partial clones may otherwise fetch a missing object from a promisor remote.
    # Both lazy fetching and every transport are disabled for this offline proof.
    env.update(GIT_NO_REPLACE_OBJECTS='1', GIT_OPTIONAL_LOCKS='0',
               GIT_NO_LAZY_FETCH='1', GIT_ALLOW_PROTOCOL='')
    # Binary stdout is essential: text/newline decoding can change object bytes.
    raw = subprocess.run(['git','-C',str(repository),'cat-file','commit',expected_commit],
        capture_output=True, timeout=30, env=env)
    if raw.returncode:
        raise ValueError('pinned Git commit object is unavailable')
    commit_hash = hashlib.sha1(b'commit '+str(len(raw.stdout)).encode()+b'\0'+raw.stdout).hexdigest()
    if commit_hash != expected_commit:
        raise ValueError('Git commit object SHA1 differs from pin')
    header = raw.stdout.split(b'\n',1)[0]
    if not re.fullmatch(rb'tree [0-9a-f]{40}', header):
        raise ValueError('invalid commit root-tree header')
    root_tree = header[5:].decode('ascii')
    data = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if not isinstance(data,dict) or data.get('truncated') is not False or not isinstance(data.get('tree'), list):
        raise ValueError('complete non-truncated recursive tree manifest required')
    entries = {}
    for row in data['tree']:
        if not isinstance(row,dict): raise ValueError('invalid Git tree entry')
        name = row.get('path')
        if (not isinstance(name,str) or not name or '\\' in name or '\0' in name
                or PurePosixPath(name).is_absolute() or any(p in ('','.','..') for p in name.split('/'))):
            raise ValueError('unsafe Git tree path')
        if name in entries:
            raise ValueError('duplicate Git tree path')
        if (row.get('type'),row.get('mode')) not in (
                ('tree','040000'),('blob','100644'),('blob','100755'),('blob','120000'),('commit','160000')):
            raise ValueError('unsupported Git tree entry type/mode')
        if not re.fullmatch('[0-9a-f]{40}', str(row.get('sha',''))):
            raise ValueError('invalid Git tree object SHA1')
        entries[name] = row
    parents = {'': []}
    for name,row in entries.items():
        parent = str(PurePosixPath(name).parent)
        parent = '' if parent == '.' else parent
        if parent and (parent not in entries or entries[parent]['type'] != 'tree'):
            raise ValueError('Git tree is missing an ancestor')
        parents.setdefault(parent,[]).append(row)
        if row['type'] == 'tree': parents.setdefault(name,[])
    for parent,children in parents.items():
        children = sorted(children,key=lambda x:(PurePosixPath(x['path']).name+('/' if x['type']=='tree' else '')).encode())
        body = b''.join((x['mode'].lstrip('0')+' '+PurePosixPath(x['path']).name).encode()+b'\0'+bytes.fromhex(x['sha']) for x in children)
        actual = hashlib.sha1(b'tree '+str(len(body)).encode()+b'\0'+body).hexdigest()
        if actual != (entries[parent]['sha'] if parent else root_tree):
            raise ValueError(f'Git Merkle tree mismatch: {parent or "<root>"}')
    subset = {name:row for name,row in entries.items()
              if name.startswith('src/') and row['type'] != 'tree' or name in ('pyproject.toml','LICENSE')}
    if not {'pyproject.toml','LICENSE'} <= subset.keys() or not any(p.startswith('src/') for p in subset):
        raise ValueError('runtime source subset is incomplete')
    verified = []
    for name,row in sorted(subset.items()):
        p = root/name
        relative = p.relative_to(root)
        if row['type'] != 'blob' or row['mode'] == '120000' or any((root/Path(*relative.parts[:i])).is_symlink() for i in range(1,len(relative.parts)+1)):
            raise ValueError(f'unsupported runtime symlink/submodule: {name}')
        if not p.is_file(): raise ValueError(f'missing runtime source: {name}')
        b = p.read_bytes()
        if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest() != row['sha']:
            raise ValueError(f'runtime Git blob mismatch: {name}')
        verified.append([name, row['sha'], hashlib.sha256(b).hexdigest()])
    for p in (root/'src').rglob('*'):
        name = p.relative_to(root).as_posix()
        if '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo'): continue
        if p.is_symlink() or (p.is_file() and name not in subset):
            raise ValueError(f'unverified extra runtime source: {name}')
    return dict(passed=True, commit_sha1=commit_hash, root_tree_sha1=root_tree,
        tree_manifest_sha256=sha(manifest), tree_entries_verified=len(entries),
        runtime_files_verified=len(verified), runtime_scope='src/** + pyproject.toml + LICENSE; bytecode caches excluded',
        runtime_scope_sha256=hashlib.sha256(json.dumps(verified,separators=(',',':')).encode()).hexdigest(),
        whole_checkout_verified=False, git_repository=str(repository), tree_manifest=str(manifest))

def pack_term_major(history,goal):
    """Explicit ordered [H,width] sensor terms, then task goal (official ONNX)."""
    import numpy as np
    arrays=[np.asarray(x,dtype=np.float32) for x in history]
    if not arrays or any(a.ndim!=2 for a in arrays):raise ValueError('ordered [history,width] arrays required')
    if len({a.shape[0] for a in arrays})!=1:raise ValueError('history lengths differ')
    x=np.concatenate([*(a.reshape(-1) for a in arrays),np.asarray(goal,dtype=np.float32).reshape(-1)])[None]
    if not np.isfinite(x).all():raise ValueError('nonfinite observation')
    return x

class SuperMimicOnnxPolicy:
    """CPU inference for official policy_velocity/motion.onnx exports.

    Caller owns robot sensors, canonical joint ordering and target construction.
    This adapter does not infer a robot-control mapping from tensor dimensions.
    """
    def __init__(self,path):
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        self.inputs={x.name:x for x in self.session.get_inputs()}
        if set(self.inputs) not in ({'obs'},{'obs','time_step'}):raise ValueError('not official SuperMimic exported input contract')
        self.metadata=self.session.get_modelmeta().custom_metadata_map
    def infer(self,obs,time_step=None):
        import numpy as np
        obs=np.asarray(obs,dtype=np.float32)
        expected=self.inputs['obs'].shape
        if obs.ndim!=2 or len(expected)!=obs.ndim or any(isinstance(s,int) and s!=a for s,a in zip(expected,obs.shape)) or not np.isfinite(obs).all():raise ValueError('invalid observation shape/values')
        feed={'obs':obs}
        if 'time_step' in self.inputs:
            if time_step is None:raise ValueError('motion export requires time_step')
            typ=self.inputs['time_step'].type
            feed['time_step']=np.asarray(time_step,dtype=np.int64 if 'int64' in typ else np.float32).reshape(obs.shape[0],1)
        result=dict(zip([x.name for x in self.session.get_outputs()],self.session.run(None,feed)))
        if 'actions' not in result or not all(np.isfinite(x).all() for x in result.values()):raise ValueError('invalid official output')
        return result

def check_requirements(requirements, versions, marker_environment):
    from packaging.requirements import Requirement
    checks=[]
    for value in requirements:
        req=Requirement(value)
        applies=not req.marker or req.marker.evaluate(environment=dict(marker_environment, extra=''))
        version=versions.get(req.name.lower().replace('_','-'))
        checks.append(dict(requirement=value,applies=applies,installed=version,
            passed=not applies or bool(version and (not req.specifier or req.specifier.contains(version,prereleases=True)))))
    return checks

def doctor(cfg):
    roots={k:Path(cfg.get(k) or '__missing_source__') for k in ('source','mjlab_source')}
    snapshots = cfg.get('source_snapshots') or {}
    if not isinstance(snapshots,dict) or set(snapshots)-set(roots):
        raise ValueError('source_snapshots keys must be source or mjlab_source')
    sources={};expected=cfg.get('expected_commits',{})
    for k,p in roots.items():
        license=p/'LICENSE';commit=git(p,'rev-parse','HEAD')
        sources[k]=dict(path=str(p),exists=p.is_dir(),commit=commit,expected_commit=expected.get(k),
            pin_matches=bool(expected.get(k) and commit==expected[k]),origin=git(p,'config','--get','remote.origin.url'),
            license_sha256=sha(license) if license.is_file() else None)
        proof = snapshots.get(k)
        if proof is not None:
            try:
                verified = verify_runtime_snapshot(p, expected.get(k), proof)
            except (OSError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired) as exc:
                verified = dict(passed=False,error=f'{type(exc).__name__}: {exc}')
            sources[k].update(identity_mode='git_tree_snapshot_runtime_subset',snapshot_verification=verified,
                pin_matches=verified['passed'],commit=verified.get('commit_sha1'))
        else:
            sources[k]['identity_mode'] = 'git_head_pin'
    py=cfg.get('python') or sys.executable
    code="import sys,json,importlib.metadata as m; from packaging.markers import default_environment; print(json.dumps(dict(python=list(sys.version_info[:3]),marker_environment=default_environment(),versions={d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()})))"
    probe=_probe([py,'-c',code])
    try:runtime=json.loads(probe.stdout)
    except ValueError:runtime={'error':probe.stderr.strip()}
    supported=runtime.get('python',[0,0])[:2]==[3,13]
    versions=runtime.pop('versions',{})
    runtime['packages']={k:versions.get(k) for k in ('supermimic','mjlab','torch','warp-lang','mujoco-core','mujoco-warp','tensordict','tyro','wandb')}
    ck=Path(cfg['checkpoint']) if cfg.get('checkpoint') else None
    motion=Path(cfg['motion_file']) if cfg.get('motion_file') else None
    probe_env=os.environ.copy();probe_env['CUDA_VISIBLE_DEVICES']=''
    probe_env['PYTHONPATH']=os.pathsep.join(str(p/'src') for p in roots.values())
    task = cfg.get('task', TASKS[0])
    config_code=f"import mjlab.tasks,supermimic.tasks; from mjlab.tasks.registry import load_env_cfg; c=load_env_cfg({task!r}); print(list(c.observations),list(c.actions))"
    if all(x['pin_matches'] for x in sources.values()):
        cp=_probe([py,'-c',config_code],env=probe_env)
        config_probe=dict(passed=cp.returncode==0,stdout=cp.stdout[-2000:],error=cp.stderr[-4000:])
    else:
        config_probe=dict(passed=False,skipped=True,stdout='',
                          error='source identity unverified; configuration import not executed')
    checks=[];errors=[]
    for key,root in roots.items():
        try:
            requirements=tomllib.loads((root/'pyproject.toml').read_text(encoding='utf-8'))['project']['dependencies']
            if not runtime.get('marker_environment'):raise ValueError('target marker environment unavailable')
            for row in check_requirements(requirements,versions,runtime['marker_environment']):checks.append(dict(row,source=key))
        except (OSError,ValueError,KeyError,ImportError) as exc:errors.append(f'{key}: {type(exc).__name__}: {exc}')
    dependency_check=dict(passed=bool(checks) and not errors and all(c['passed'] for c in checks),requirements=checks,errors=errors)
    pins_match=all(x['pin_matches'] for x in sources.values())
    ready=dependency_check['passed'] and pins_match and supported and config_probe['passed'] and bool(motion and motion.is_file())
    return dict(schema='openmotion.supermimic.integration.v1',sources=sources,runtime=runtime,
        official_config_probe=config_probe,dependency_check=dependency_check,source_pins_match=pins_match,
        python_supported=supported,required_python='>=3.13,<3.14',
        mjlab_requirement='official sibling mjlab_research editable; generic mjlab version is insufficient',
        checkpoint_present=bool(ck and ck.is_file()),motion_data_present=bool(motion and motion.is_file()),
        checkpoint_configured=ck is not None,
        status='external_runner_ready' if ready else 'external_runner_blocked',policy_deployed=False,
        warnings=[] if ck and ck.is_file() else ['No checkpoint configured/present in this config; no deployed-policy competence is established.'],
        official_tasks=list(TASKS),checkpoint_access='official play requires caller-supplied WandB run; no public anonymous checkpoint URL in pinned README',
        blockers=[msg for ok,msg in [(pins_match,'source commits missing or different from explicit pins'),
            (dependency_check['passed'],'runtime dependencies missing or incompatible'),
            (config_probe['passed'],'official task configuration import failed'),
            (supported,'isolated Python3.13 runtime required'),
            (bool(motion and motion.is_file()),'local motion file missing')] if not ok])

def gpu_gate():
    check=_probe(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'])
    compute=_probe(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'])
    try:
        rows=[row for row in check.stdout.splitlines() if row.strip()]
        busy=not rows or any(float(row.split(',')[0])>10 or float(row.split(',')[1])>1024 for row in rows)
    except (ValueError,IndexError):busy=True
    pids=[row.strip() for row in compute.stdout.splitlines() if row.strip()]
    return dict(blocked=busy or check.returncode!=0 or compute.returncode!=0 or bool(pids),
        gpu_probe=check.stdout.strip(),compute_pids=pids,
        gpu_probe_returncode=check.returncode,compute_probe_returncode=compute.returncode,
        error=check.stderr+compute.stderr)

def training_options(cfg):
    """Require a reviewable finite training budget; never inherit upstream defaults."""
    options = cfg.get('training')
    if not isinstance(options, dict):
        raise ValueError('explicit training budget required: num_envs, buffer_size, max_iterations, save_interval, actor_obs')
    required = ('num_envs', 'buffer_size', 'max_iterations', 'save_interval', 'actor_obs')
    missing = [key for key in required if key not in options]
    if missing:
        raise ValueError('missing training budget fields: ' + ', '.join(missing))
    for key in required[:-1]:
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'training.{key} must be a positive integer')
    if options['max_iterations'] < 2:
        raise ValueError('max_iterations must exceed step-zero checkpoint creation')
    if options['save_interval'] >= options['max_iterations']:
        raise ValueError('save_interval must be below max_iterations to retain a later checkpoint')
    if options['actor_obs'] not in ('proprio', 'rep_state'):
        raise ValueError('training.actor_obs must be proprio or rep_state')
    if not isinstance(options.get('expect_onnx', False), bool):
        raise ValueError('training.expect_onnx must be boolean')
    if options.get('expect_onnx') and options['actor_obs'] != 'proprio':
        raise ValueError('official ONNX export requires actor_obs=proprio; motion frames must also be <=15000')
    return {key: options[key] for key in required} | {'expect_onnx': options.get('expect_onnx', False)}


def command(cfg,mode):
    if cfg.get('task',TASKS[0]) not in TASKS:raise ValueError('unknown official task')
    cmd=[cfg['python'],str(Path(cfg['source'])/'src/supermimic/scripts'/f'{mode}.py'),cfg.get('task',TASKS[0])]
    if mode=='train':
        if not cfg.get('motion_file'):raise ValueError('local motion_file required; no implicit WandB download')
        budget = training_options(cfg)
        cmd+=['--motion-file',cfg['motion_file'],'--runner.run-name',cfg.get('run_name','openmotion_supermimic')]
        for key, flag in [('num_envs','--num-envs'), ('buffer_size','--runner.buffer-size'),
                          ('max_iterations','--runner.max-iterations'), ('save_interval','--runner.save-interval'),
                          ('actor_obs','--runner.actor-obs')]:
            cmd += [flag, str(budget[key])]
    else:
        if not cfg.get('wandb_path'):raise ValueError('official play requires explicit wandb_path')
        cmd+=['--wandb-path',cfg['wandb_path']]
        if cfg.get('motion_file'):cmd+=['--motion-file',cfg['motion_file']]
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['doctor','plan','launch']);p.add_argument('--config',required=True);p.add_argument('--mode',choices=['train','play'],default='train');p.add_argument('--manifest',required=True)
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'));r=doctor(cfg)
    if a.action!='doctor':
        try:
            r['command']=command(cfg,a.mode)
            if a.mode == 'train':
                r['training_budget'] = training_options(cfg)
                r['onnx_export'] = dict(actor_configured=r['training_budget']['actor_obs']=='proprio',
                    motion_frame_limit=15000, guaranteed=False,
                    note='Official export additionally requires <=15000 motion frames; a saved checkpoint is not trained-control evidence.')
        except ValueError as e:r['command_error']=str(e)
    r['integration_source_sha256']=sha(__file__);r['host']=platform.node();r['action']=a.action
    if a.action=='launch':
        # No implicit dependency resolution and no background queueing.
        r['gpu_gate']=gpu_gate()
        work_dir = Path(cfg['work_dir']) if cfg.get('work_dir') else None
        r['work_directory'] = dict(path=str(work_dir) if work_dir else None,
            passed=a.mode != 'train' or bool(work_dir and work_dir.is_dir()))
        if r['gpu_gate']['blocked'] or r['status']!='external_runner_ready' or 'command' not in r or not r['work_directory']['passed']:
            r['launch_status']='blocked_busy_gpu_or_dependencies'
        else:r['launch_status']='ready_foreground'
    target=Path(a.manifest)
    if target.exists():raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
    if a.action=='launch':
        if r['launch_status']!='ready_foreground':raise SystemExit(2)
        env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(Path(cfg['source'])/'src'),str(Path(cfg['mjlab_source'])/'src')]);subprocess.run(r['command'],cwd=cfg.get('work_dir',cfg['source']),env=env,check=True)
if __name__=='__main__':main()
