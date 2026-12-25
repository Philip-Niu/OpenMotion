"""Accepted-source bindings and scoped candidate CLI, without simulator imports."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import os
import pytest

SOURCE = Path(__file__).parents[1]
MODULE = runpy.run_path(str(SOURCE/'tools/build_execution_catalog.py'))
H, T = MODULE['HORIZON'], MODULE['T1']

def put(root, relative, value):
    p=root/relative;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(value if isinstance(value,bytes) else json.dumps(value).encode())
    return hashlib.sha256(p.read_bytes()).hexdigest()

@pytest.fixture
def accepted_root(tmp_path):
    root=tmp_path/'evidence';root.mkdir();pairs=[]
    for i,seed in enumerate([61000,61010,61020]):
        row={'training_seed':seed,'accepted':True,'initialization_stages_metadata_equal':True,
             'completion_counts':{'8':3 if i==0 else 5,'32':5},
             'common_prefix_five_reset_means':{'8':{'joint_mean_step_rmse_rad':.2},'32':{'joint_mean_step_rmse_rad':.04}}}
        for field,digest,suffix in [('archive_file','archive_sha256','tar.gz'),('common_prefix_file','common_prefix_sha256','prefix.json'),('root_raw_review_file','root_raw_review_sha256','review.json')]:
            row[field]=f'{seed}.{suffix}';row[digest]=put(root,H+row[field],b'fixture-archive' if suffix=='tar.gz' else {'accepted':True})
        pairs.append(row)
    proof=put(root,H+'identity.json',{'bound':True})
    put(root,H+'FINAL_COHORT_ACCEPTANCE.json',{'schema':'openmotion.supermimic.three_seed_acceptance.v1','all_pairs_accepted':True,'accepted_training_seeds':[61000,61010,61020],'training_initial_models_distinct_across_three_seeds':True,'all_six_algorithm_configs_structurally_equal_after_declared_axes':True,'source_proof_sha256':{'identity.json':proof},'pairs':pairs,'completion_totals':{'8':13,'32':15},'budget_per_trained_policy':{'collections':20000,'real_transitions':2560000,'world_model_updates':19997,'policy_updates':19997,'policy_imagined_positions_H8':20476928,'policy_imagined_positions_H32':81907712}})
    rows=[];qualified=[];old=[]
    for label in [71001,71002,71003]:
        for method in ['agile','playground']:
            digest=hashlib.sha256(f'{method}{label}'.encode()).hexdigest();proto=hashlib.sha256(str(label).encode()).hexdigest()
            rows.append({'method':method,'development_initial':label,'qualified':True,'task_success':True,'trace_sha256':digest,'execution_protocol_sha256':proto,'duration_s':20.})
            qualified.append({'method':method,'initial_label':label,'raw_sha256':digest,'execution_protocol_sha256':proto,'original_task_success':None,'original_missing_evidence':['old_static_dimension_gate'],'score':{'task_id':'flat_tracking','task_success':True,'elapsed_s':20.,'task_evidence':{'verified':True,'validator_id':'openmotion.native_mujoco_flat_evidence.v4','compiled_model_sha256':'b'*64},'scorer_id':'score.v3','contract_sha256':'c'*64,'metrics':{'forward_H':7.}}})
            old.append({'method':method,'initial_label':label,'trace_sha256':digest,'execution_protocol_sha256':proto})
    records={'FINAL_COMPACT_RESULTS.json':{'other_common_tasks_completed':False,'raw_source_preserved':True,'new_rollouts_for_requalification':0,'wheel_sha256':'a'*64,'actuation_protocol':'shared_motor_pd_v1','rows':rows},'qualification047/SUMMARY.json':{'identity':{'wheel_sha256':'a'*64,'engine':'3.13.0','core_version':'0.4.7'},'results':qualified},'qualification047/MODULE_IDENTITY.json':{'accepted':True},'qualification047/PROTECTED_IDENTITIES.json':{'raw_rewritten':False,'before':{'model':'b'*64},'after':{'model':'b'*64}}}
    bindings={n:put(root,T+n,v) for n,v in records.items()}
    put(root,T+'ROOT_FINAL_ACCEPTANCE.json',{'accepted':True,'local_wheel_to_remote_installed_identity_match':True,'wheel_sha256':'a'*64,'source_record_sha256':bindings})
    put(root,T+'SIX_TRIAL_SUMMARY.json',{'model_sha256':'b'*64,'execution_protocol_id':'openmotion.t1.shared_motor_pd_v1.flat.v1','trials':old})
    return root

def test_extensions_preserve_statistical_and_task_units(accepted_root):
    h,methods=MODULE['reviewed_extensions'](accepted_root)
    assert h['evaluation_count']==30 and h['training_seeds']==[61000,61010,61020]
    assert h['nested_resets']['per_policy']==5 and h['nested_resets']['independent_training_units'] is False
    assert [(a['horizon'],a['completion_count'],a['evaluation_count']) for a in h['arms']]==[(8,13,15),(32,15,15)]
    assert all(m['cohorts'][0]['six_task_qualification'] is False and m['cohorts'][0]['common_tasks_qualified']==['flat_tracking'] for m in methods)
    assert all('training_seeds' not in m['cohorts'][0] and m['cohorts'][0]['initial_states']==3 for m in methods)

@pytest.mark.parametrize('case',['missing_identity','changed_prefix','escaped_anchor','wrong_budget','unaccepted'])
def test_horizon_binding_or_acceptance_failure_is_closed(accepted_root,case):
    root=accepted_root;p=root/H/'FINAL_COHORT_ACCEPTANCE.json';j=json.loads(p.read_text())
    if case=='missing_identity':(root/H/'identity.json').unlink()
    elif case=='changed_prefix':put(root,H+'61000.prefix.json',{'changed':True})
    elif case=='escaped_anchor':j['source_proof_sha256']={'../../../../escape.json':'a'*64}
    elif case=='wrong_budget':j['budget_per_trained_policy']['policy_updates']=20000
    else:j['all_pairs_accepted']=False
    put(root,H+'FINAL_COHORT_ACCEPTANCE.json',j)
    with pytest.raises((ValueError,FileNotFoundError)):MODULE['reviewed_extensions'](root)

@pytest.mark.parametrize('case',['missing_module','six_tasks','duplicate','raw_identity'])
def test_t1_scope_and_exact_bindings(accepted_root,case):
    root=accepted_root
    if case=='missing_module':(root/T/'qualification047/MODULE_IDENTITY.json').unlink()
    else:
        p=root/T/'FINAL_COMPACT_RESULTS.json';j=json.loads(p.read_text())
        if case=='six_tasks':j['other_common_tasks_completed']=True
        elif case=='duplicate':j['rows'][-1]=copy.deepcopy(j['rows'][0])
        else:j['rows'][0]['trace_sha256']='d'*64
        digest=put(root,T+'FINAL_COMPACT_RESULTS.json',j)
        f=json.loads((root/T/'ROOT_FINAL_ACCEPTANCE.json').read_text());f['source_record_sha256']['FINAL_COMPACT_RESULTS.json']=digest;put(root,T+'ROOT_FINAL_ACCEPTANCE.json',f)
    with pytest.raises((ValueError,FileNotFoundError)):MODULE['reviewed_extensions'](root)

def test_existing_cli_reads_candidate_without_promoting_runtime(accepted_root,tmp_path,monkeypatch,capsys):
    h,methods=MODULE['reviewed_extensions'](accepted_root)
    anchor=h['evidence'][0]
    legacy={'id':'old_budget','body':'unitree_g1','training_seeds':[61000,61010,61020],'evaluation_count':15,'completion_count':14,'task_scope':'Historical budget cohort','evidence':[anchor]}
    data={'schema':'openmotion.execution_records.v1','as_of':'2026-12-02','semantics':'scoped candidate','methods':[{'id':'supermimic','cohorts':[legacy,h]}]+methods}
    manifest=tmp_path/'candidate.json';put(tmp_path,'candidate.json',data)
    import openmotion.catalog.execution_review as review
    original=review.execution_review
    monkeypatch.setattr(review,'execution_review',lambda **kw:original(manifest=manifest,**kw))
    from openmotion.cli import main
    assert main(['methods','--scope','execution','--id','supermimic'])==0
    text=capsys.readouterr().out
    assert 'evaluations=15 completed=14' in text and 'evaluations=30 completed=28' in text and '5 nested' in text
    assert main(['methods','--scope','execution','--id','agile_t1','--json','--evidence-root',str(accepted_root)])==0
    row=json.loads(capsys.readouterr().out)['collections']['execution'][0]
    assert row['local_runtime_availability']=='not_probed' and row['cohorts'][0]['six_task_qualification'] is False
    (accepted_root/T/'qualification047/MODULE_IDENTITY.json').unlink()
    assert main(['methods','--scope','execution','--id','agile_t1','--json','--evidence-root',str(accepted_root)])==1
    row=json.loads(capsys.readouterr().out)['collections']['execution'][0]
    assert row['cohorts'][0]['evidence_integrity']=='incomplete_or_changed'


@pytest.fixture
def g1_root(tmp_path):
    """Copy only accepted small local records; no remote or simulator access."""
    original=SOURCE.parent; prefix=MODULE['G1']
    if not (original/prefix/'ROOT_FINAL_ACCEPTANCE.json').is_file():
        pytest.skip('Optional accepted G1 study records absent')
    root=tmp_path/'g1'; final=json.loads((original/prefix/'ROOT_FINAL_ACCEPTANCE.json').read_text())
    names=['ROOT_FINAL_ACCEPTANCE.json',*final['source_record_sha256']]
    compact=json.loads((original/prefix/'FINAL_COMPACT_RESULTS.json').read_text())
    names.append(compact['public_phase_fix_regression']['result_file'])
    for name in names:
        target=root/prefix/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original/prefix/name,target)
    return root


def test_g1_keeps_failures_and_native_protocol_boundaries(g1_root):
    methods=MODULE['reviewed_g1'](g1_root)
    assert [m['id'] for m in methods]==['playground_g1','agile_g1']
    assert [sum(o['success'] for o in m['cohorts'][0]['outcomes']) for m in methods]==[0,3]
    for m in methods:
        c=m['cohorts'][0]
        assert c['development_only'] and not c['six_task_qualification']
        assert c['initial_states']==3 and 'training_seeds' not in c
        assert c['native_agile_height_condition_m']==.74 and c['native_height_is_common_requested_height'] is False
        assert c['PG_clock_boundary']['common_first_event_s']==0.
        assert c['PG_clock_boundary']['conditional_one_callback_per_physics_step_first_s']==.018
        assert c['public_phase_correction']['new_controller_rollouts']==0


@pytest.mark.parametrize('case',['missing','changed_sha','metric','audit','scope','protocol'])
def test_g1_exact_binding_and_semantic_failures(g1_root,case):
    prefix=MODULE['G1'];root=g1_root
    if case=='missing':(root/prefix/'INDEPENDENT_REPLAY.json').unlink()
    elif case=='changed_sha':put(root,prefix+'FINAL_IDENTITIES.json',{'tampered':True})
    else:
        name='FINAL_COMPACT_RESULTS.json'
        if case=='audit':name='NATIVE_POLICY_EVENT_AUDIT.json'
        data=json.loads((root/prefix/name).read_text())
        if case=='metric':data['rows'][0]['forward_H']+=.01
        elif case=='audit':data['results'][0]['zero_command_phase_override_exercised']=True
        elif case=='protocol':data['rows'][0]['execution_protocol_sha256']='d'*64
        else:data['native_height_is_common_requested_height']=True
        digest=put(root,prefix+name,data)
        final=json.loads((root/prefix/'ROOT_FINAL_ACCEPTANCE.json').read_text())
        final['source_record_sha256'][name]=digest
        put(root,prefix+'ROOT_FINAL_ACCEPTANCE.json',final)
    with pytest.raises((ValueError,FileNotFoundError)):MODULE['reviewed_g1'](root)


@pytest.fixture
def complete_root(tmp_path):
    original=SOURCE.parent
    if not (original/MODULE['G1']/'ROOT_FINAL_ACCEPTANCE.json').exists():pytest.skip('Optional study absent')
    data=MODULE['build'](original,'2026-12-02',include_reviewed_extensions=True)
    paths={a['path'] for m in data['methods'] for c in m['cohorts'] for a in c['evidence']}
    root=tmp_path/'complete'
    for relative in paths:
        target=root/relative;target.parent.mkdir(parents=True,exist_ok=True)
        # Immutable input links avoid duplicating the large accepted archives.
        # Mutations below first unlink their own directory entry.
        try:os.link(original/relative,target)
        except OSError:pytest.skip('Same-volume hardlinks required for bounded study test')
    return root


def test_snapshot_generation_is_repeatable_and_legacy_selection_explicit(complete_root):
    root=complete_root;build=MODULE['build']
    full=build(root,'2026-12-02',include_reviewed_extensions=True)
    assert full==build(root,'2026-12-02',include_reviewed_extensions=True)
    assert 'candidate_status' not in full and not full['source_identity_drift_requires_review']
    assert len(full['source_snapshot']['accepted_refreshes'])==1
    refreshed=[c for m in full['methods'] for c in m['cohorts'] if c.get('source_identity_status')=='accepted_source_refresh']
    assert len(refreshed)==2
    assert all(c['source_identity_drift'][0]['packaged_sha256'].startswith('6adddd') for c in refreshed)
    legacy=build(root,'2026-12-02')
    assert len(legacy['methods'])==3 and 'reviewed_extensions' not in legacy


def test_unaccepted_new_source_drift_remains_pending(complete_root):
    path=complete_root/MODULE['TERRAIN']/'PAPER_EVIDENCE.json'
    old=path.read_bytes();path.unlink();path.write_bytes(old+b'\n')
    data=MODULE['build'](complete_root,'2026-12-02',include_reviewed_extensions=True)
    assert data['candidate_status']=='requires_source_identity_review_before_packaging'
    assert len(data['source_identity_drift_requires_review'])==2
    assert not data['source_snapshot']['accepted_refreshes']


def test_refresh_cannot_authorize_different_old_or_new_identity(complete_root):
    path=complete_root/MODULE['CATALOG_REVIEW']/'ROOT_SOURCE_REFRESH_ACCEPTANCE.json'
    data=json.loads(path.read_text());path.unlink()
    data['source_refresh']['packaged_sha256']='e'*64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='exact root acceptance'):
        MODULE['build'](complete_root,'2026-12-02',include_reviewed_extensions=True)
