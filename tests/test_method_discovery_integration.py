import json
import subprocess
import sys
from pathlib import Path
import pytest
from openmotion.catalog.method_review import method_review
from openmotion.integrations import supermimic as sm


def test_recent_listing_preserves_exact_roles_and_unknowns():
    report=method_review('recent')
    raw=json.loads((Path(__file__).parents[1]/'openmotion/catalog/recent_methods_20261125.json').read_text(encoding='utf8'))
    assert [r['role'] for r in report['collections']['recent']]==[r['role'] for r in raw['items']]
    for actual,expected in zip(report['collections']['recent'],raw['items']):
        assert all(actual[k]==v for k,v in expected.items())
        assert actual['evidence_stage']==expected['review_stage']
    supermimic=method_review('recent',key='supermimic')['collections']['recent'][0]
    assert supermimic['openmotion_status']=='not_implemented_by_this_catalog'
    assert supermimic['weight_license']=='not_verified'
    with pytest.raises(KeyError):method_review(key='missing-method')


def test_listing_does_not_import_optional_backends():
    code="""
import sys,importlib.abc
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,*args):
  if fullname.split('.')[0] in {'numpy','torch','mujoco','mjlab','onnxruntime','supermimic'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Reject())
from openmotion.cli import main
assert main(['methods','--scope','recent','--id','supermimic','--json'])==0
"""
    subprocess.run([sys.executable,'-X','utf8','-c',code],cwd=Path(__file__).parents[1],check=True,capture_output=True,text=True,encoding='utf-8')


def test_probe_missing_executable_and_deadline_are_evidence(monkeypatch):
    def missing(*a,**kw):raise FileNotFoundError('missing interpreter')
    monkeypatch.setattr(sm.subprocess,'run',missing)
    r=sm.doctor({'source':'missing','mjlab_source':'missing','python':'missing-python'})
    assert r['status']=='external_runner_blocked' and not r['source_pins_match']
    assert 'FileNotFoundError' in r['runtime']['error']
    def timeout(*a,**kw):
        assert kw['timeout']==30
        raise subprocess.TimeoutExpired(a[0],30)
    monkeypatch.setattr(sm.subprocess,'run',timeout)
    assert sm._probe(['missing']).returncode==127


def test_requirements_apply_target_markers():
    from packaging.markers import default_environment
    env=default_environment();env['sys_platform']='win32'
    checks=sm.check_requirements(['absent; sys_platform == "linux"','needed>=2; sys_platform == "win32"'],{'needed':'1'},env)
    assert checks[0]['passed'] and not checks[0]['applies']
    assert checks[1]['applies'] and not checks[1]['passed']


def test_doctor_checks_both_projects_and_explicit_pins(tmp_path,monkeypatch):
    for name in ('source','mjlab_source'):
        p=tmp_path/name;p.mkdir();(p/'pyproject.toml').write_text('[project]\ndependencies=["'+name+'-dep>=2"]')
    monkeypatch.setattr(sm,'git',lambda p,*args:'actual' if args[0]=='rev-parse' else 'official-origin')
    runtime=dict(python=[3,13,0],marker_environment=__import__('packaging.markers',fromlist=['default_environment']).default_environment(),versions={'source-dep':'1','mjlab-source-dep':'2'})
    def probe(argv,**kw):return subprocess.CompletedProcess(argv,0,json.dumps(runtime) if 'importlib.metadata' in argv[-1] else 'config loaded','')
    monkeypatch.setattr(sm,'_probe',probe)
    r=sm.doctor(dict(source=str(tmp_path/'source'),mjlab_source=str(tmp_path/'mjlab_source'),expected_commits={'source':'stale','mjlab_source':'actual'}))
    assert not r['source_pins_match']
    assert {x['source'] for x in r['dependency_check']['requirements']}=={'source','mjlab_source'}
    assert not r['dependency_check']['passed'] and r['status']=='external_runner_blocked'


def test_idle_gpu_with_live_compute_pid_still_blocks(monkeypatch):
    monkeypatch.setattr(sm,'_probe',lambda argv:subprocess.CompletedProcess(argv,0,'1234\n' if '--query-compute-apps=pid' in argv else '0, 50\n',''))
    gate=sm.gpu_gate();assert gate['blocked'] and gate['compute_pids']==['1234']


def test_term_major_packer_shapes_and_nonfinite():
    import numpy as np
    x=sm.pack_term_major([np.arange(6).reshape(2,3),np.arange(4).reshape(2,2)],[.2,0,0])
    assert x.shape==(1,13) and np.array_equal(x[0,:6],np.arange(6))
    with pytest.raises(ValueError):sm.pack_term_major([np.zeros((1,3)),np.zeros((2,3))],[0])
    with pytest.raises(ValueError):sm.pack_term_major([np.array([[float('nan')]])],[0])


def training_cfg(**updates):
    budget=dict(num_envs=128,buffer_size=128,max_iterations=1000,save_interval=100,actor_obs='proprio',expect_onnx=True)
    budget.update(updates)
    return dict(source='official source',python='isolated-python',motion_file='licensed motion.npz',training=budget)


def test_training_command_forwards_explicit_official_budget():
    cmd=sm.command(training_cfg(),'train')
    for flag,value in [('--num-envs','128'),('--runner.buffer-size','128'),('--runner.max-iterations','1000'),('--runner.save-interval','100'),('--runner.actor-obs','proprio')]:
        assert cmd[cmd.index(flag)+1]==value
    assert cmd[cmd.index('--motion-file')+1]=='licensed motion.npz'
    assert '1000000' not in cmd


@pytest.mark.parametrize('budget', [None, {}, {'num_envs':128}])
def test_training_never_inherits_unbounded_defaults(budget):
    cfg=training_cfg();cfg['training']=budget
    with pytest.raises(ValueError):sm.command(cfg,'train')


@pytest.mark.parametrize('changes', [dict(num_envs=0),dict(buffer_size=True),dict(max_iterations=1),dict(save_interval=1000),dict(actor_obs='rep_state'),dict(actor_obs='unknown')])
def test_invalid_training_budget_or_onnx_contract_rejected(changes):
    with pytest.raises(ValueError):sm.command(training_cfg(**changes),'train')


def test_rep_state_training_requires_no_onnx_expectation():
    cfg=training_cfg(actor_obs='rep_state',expect_onnx=False)
    assert sm.command(cfg,'train')[-1]=='rep_state'
    assert sm.training_options(cfg)['expect_onnx'] is False


def test_play_does_not_need_training_budget():
    cfg=dict(source='source',python='python',wandb_path='explicit/run/id')
    assert sm.command(cfg,'play')[-2:]==['--wandb-path','explicit/run/id']


@pytest.mark.parametrize('missing_budget,missing_workdir', [(True,False),(False,True)])
def test_launch_rejects_missing_budget_or_workdir_before_child(tmp_path,monkeypatch,missing_budget,missing_workdir):
    cfg=training_cfg();cfg['work_dir']=str(tmp_path)
    if missing_budget:cfg.pop('training')
    if missing_workdir:cfg.pop('work_dir')
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg));manifest=tmp_path/'manifest.json'
    monkeypatch.setattr(sm,'doctor',lambda cfg:dict(status='external_runner_ready'))
    monkeypatch.setattr(sm,'gpu_gate',lambda:dict(blocked=False))
    def forbidden(*a,**kw):raise AssertionError('must not start training child')
    monkeypatch.setattr(sm.subprocess,'run',forbidden)
    monkeypatch.setattr(sys,'argv',['tool','launch','--config',str(path),'--manifest',str(manifest)])
    with pytest.raises(SystemExit) as error:sm.main()
    assert error.value.code==2
    assert json.loads(manifest.read_text())['launch_status']=='blocked_busy_gpu_or_dependencies'
