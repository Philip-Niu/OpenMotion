"""External semantics and integrity tests. Fixtures are not benchmark results."""
import copy
import hashlib
import json

import pytest

from openmotion.bench.external_results import SCHEMA, summarize_external_results, validate_external_result
from openmotion.cli import main


@pytest.fixture
def record(tmp_path):
    raw = b'{"test_fixture":true,"purpose":"contract tests only"}\n'
    (tmp_path/'trace.jsonl').write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return {
        'schema':SCHEMA, 'run_id':'fixture-seed-1',
        'context':{'benchmark':'fixture', 'task':'walk', 'controller_id':'random-actions',
                   'source_sha256':digest, 'configuration_sha256':digest,
                   'model_sha256':digest, 'protocol_sha256':digest, 'checkpoint_sha256':None,
                   'horizon_steps':1000, 'step_dt_s':.02},
        'execution':{'stage':'api_smoke', 'status':'executed', 'seed':1, 'steps':1000,
                     'elapsed_s':20., 'stop_reason':'budget', 'error':None},
        'upstream':{'terminated':False, 'truncated':False, 'episode_return':750.,
                    'success':None, 'success_source':None, 'metadata':{'success_bar':700}},
        'derived_metrics':{'return_gate':{'value':True,'unit':'boolean','definition_sha256':digest}},
        'trace':{'path':'trace.jsonl','sha256':digest,'format':'fixture-jsonl'}
    }


def signal(row, value):
    row['upstream']['success'] = value
    row['upstream']['success_source'] = {
        'kind':'environment_signal','definition':'terminal task flag',
        'code_location':'fixture/task.py:info.task_success'}


def test_return_threshold_metadata_does_not_become_official_success(record, tmp_path):
    report = summarize_external_results([record], tmp_path)
    assert report['valid_records'] == 1
    group, = report['groups']
    assert group['unknown_success'] == 1
    assert group['success_denominator'] == 0 and group['success_rate'] is None
    assert group['episode_return_mean'] == 750
    signal(record, True)
    record['upstream']['success_source']['kind'] = 'return_threshold'
    assert not validate_external_result(record, tmp_path)['passed']


def test_early_success_and_simultaneous_end_flags_are_preserved(record, tmp_path):
    record['execution'].update(steps=10, elapsed_s=.2, stop_reason='environment')
    record['upstream'].update(terminated=True, truncated=True)
    signal(record, True)
    assert validate_external_result(record, tmp_path)['passed']
    group, = summarize_external_results([record], tmp_path)['groups']
    assert group['success_rate'] == 1 and group['elapsed_s']['max'] == .2


def test_success_denominator_and_infrastructure_error_are_distinct(record, tmp_path):
    rows = [copy.deepcopy(record) for _ in range(4)]
    for i,row in enumerate(rows): row['run_id'] = f'fixture-{i}'
    signal(rows[0], True)
    signal(rows[1], False)
    rows[3]['execution'].update(status='error', steps=2, elapsed_s=.04,
                                stop_reason='error', error='fixture step exception')
    rows[3]['upstream'].update(terminated=None, truncated=None, episode_return=None)
    group, = summarize_external_results(rows, tmp_path)['groups']
    assert group['known_success'] == group['known_failure'] == group['unknown_success'] == 1
    assert group['success_denominator'] == 2 and group['success_rate'] == .5
    assert group['status_counts']['error'] == 1 and group['episode_return_n'] == 3


@pytest.mark.parametrize('change', ['task','model_sha256','configuration_sha256','protocol_sha256','horizon_steps','privilege'])
def test_different_protocols_and_privileges_are_not_pooled(record, tmp_path, change):
    second = copy.deepcopy(record)
    second['run_id'] = 'second'
    second['context'][change] = 2000 if change == 'horizon_steps' else ('b'*64 if change.endswith('sha256') else 'other')
    if change == 'horizon_steps': second['execution'].update(steps=2000, elapsed_s=40.)
    report = summarize_external_results([record, second], tmp_path)
    assert report['valid_records'] == 2 and len(report['groups']) == 2


def test_smoke_replay_and_policy_stages_are_not_pooled(record, tmp_path):
    rows = [copy.deepcopy(record) for _ in range(3)]
    for i, (row, stage) in enumerate(zip(rows, ['api_smoke','action_replay','trained_policy_rollout'])):
        row['run_id'] = str(i)
        row['execution']['stage'] = stage
        row['context']['checkpoint_sha256'] = 'b'*64
    assert len(summarize_external_results(rows, tmp_path)['groups']) == 3
    rows[2]['context']['checkpoint_sha256'] = None
    assert not validate_external_result(rows[2], tmp_path)['passed']


@pytest.mark.parametrize('mode', ['missing','modified','escape','absolute','windows_drive'])
def test_bad_trace_is_an_evidence_problem_not_physical_failure(record, tmp_path, mode):
    if mode == 'missing': (tmp_path/'trace.jsonl').unlink()
    elif mode == 'modified': (tmp_path/'trace.jsonl').write_bytes(b'changed')
    else: record['trace']['path'] = {'escape':'../trace.jsonl','absolute':'/trace.jsonl','windows_drive':'C:/trace.jsonl'}[mode]
    signal(record, False)
    report = summarize_external_results([record], tmp_path)
    assert report['invalid_records'] == 1 and report['groups'] == []


@pytest.mark.parametrize('section,key,value', [
    ('execution','seed',True), ('execution','steps',True), ('execution','steps',1001),
    ('execution','steps',-1), ('execution','elapsed_s',0), ('execution','status',[]),
    ('execution','stage',{}), ('upstream','episode_return',float('nan')),
    ('upstream','success',1), ('upstream','terminated','false'),
    ('execution','error','unexpected fixture error')])
def test_malformed_records_fail_closed(record, tmp_path, section, key, value):
    record[section][key] = value
    assert not validate_external_result(record, tmp_path)['passed']


def test_duplicate_ids_and_conflicting_success_definitions_fail(record, tmp_path):
    assert summarize_external_results([record, record], tmp_path)['invalid_records'] == 2
    second = copy.deepcopy(record)
    second['run_id'] = 'second'
    signal(record, True)
    signal(second, False)
    second['upstream']['success_source']['definition'] = 'different predicate'
    report = summarize_external_results([record, second], tmp_path)
    assert report['invalid_records'] == 2 and report['groups'] == []


def test_unrun_does_not_become_zero_performance(record, tmp_path):
    record['execution'].update(status='unrun', stop_reason='unrun', error='not scheduled for execution yet', steps=0, elapsed_s=0)
    record['upstream'].update(terminated=None, truncated=None, episode_return=None)
    record['trace'] = None
    group, = summarize_external_results([record], tmp_path)['groups']
    assert group['status_counts']['unrun'] == 1 and group['success_rate'] is None
    assert group['episode_return_mean'] is None
    assert summarize_external_results([], tmp_path)['groups'] == []


@pytest.mark.parametrize('key', ['success','success_source','episode_return','terminated'])
def test_omitted_outcome_fields_are_not_silently_unknown(record, tmp_path, key):
    del record['upstream'][key]
    report = summarize_external_results([record], tmp_path)
    assert report['invalid_records'] == 1 and report['groups'] == []


def test_repeated_seeds_remain_visible(record, tmp_path):
    second = copy.deepcopy(record)
    second['run_id'] = 'second'
    group, = summarize_external_results([record, second], tmp_path)['groups']
    assert group['episode_return_n'] == 2
    assert group['distinct_executed_seeds'] == 1 and group['repeated_seed_attempts'] == 1


def test_extreme_numeric_values_and_bad_object_keys_do_not_crash(record, tmp_path):
    for section,key,value in [('context','step_dt_s',10**400),
                              ('execution','steps',10**400),
                              ('upstream','episode_return',10**400)]:
        row = copy.deepcopy(record)
        row[section][key] = value
        assert not validate_external_result(row, tmp_path)['passed']
    record['context'][1] = 'invalid object key'
    assert summarize_external_results([record], tmp_path)['invalid_records'] == 1


def test_large_finite_means_and_invalid_trace_root(record, tmp_path):
    second = copy.deepcopy(record)
    second['run_id'] = 'second'
    record['upstream']['episode_return'] = second['upstream']['episode_return'] = 1e308
    group, = summarize_external_results([record, second], tmp_path)['groups']
    assert group['episode_return_mean'] == 1e308
    assert not validate_external_result(record, None)['passed']


def test_partial_step_error_retains_actual_elapsed_time(record, tmp_path):
    record['execution'].update(status='error', stop_reason='error', error='failed inside control step',
                               steps=2, elapsed_s=.047)
    record['upstream'].update(terminated=None, truncated=None, episode_return=None)
    assert validate_external_result(record, tmp_path)['passed']


def test_trace_symlink_cannot_escape_artifact_root(record, tmp_path):
    root = tmp_path/'evidence'
    root.mkdir()
    try:
        (root/'trace.jsonl').symlink_to(tmp_path/'trace.jsonl')
    except OSError:
        pytest.skip('symlink creation is not available on this host')
    report = summarize_external_results([record], root)
    assert report['invalid_records'] == 1


def test_cli_validates_artifacts_and_reports_unreadable_inputs(record, tmp_path, capsys):
    path = tmp_path/'record.json'
    path.write_text(json.dumps(record), encoding='utf8')
    out = tmp_path/'audit.json'
    assert main(['result-check', str(path), '--trace-root', str(tmp_path), '--output', str(out)]) == 0
    assert json.loads(out.read_text())['valid_records'] == 1
    capsys.readouterr()
    assert main(['result-check', str(tmp_path/'absent.json'), '--trace-root', str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['invalid_records'] == 1 and len(report['input_errors']) == 1
