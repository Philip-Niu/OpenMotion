"""CPU replay and result-status contracts for the public scoring command."""
import hashlib
import json
import pytest

from openmotion.cli import main
from openmotion.bench.trace_v2 import write_trace_v2
from test_common_task_scoring_v3 import trace
from test_physical_preparation_contract import physical


def test_real_physics_failure_is_a_valid_measurement(tmp_path, capsys):
    arrays, metadata = physical()
    p = write_trace_v2(tmp_path/'native.npz', arrays, metadata)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    result = tmp_path/'result.json'
    args = ['common-score', str(p), '--task', 'flat_tracking', '--height', '1']
    assert main([*args, '--output', str(result)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(result.read_text()) == report
    assert report['ok'] and report['task_evidence']['verified']
    assert report['task_success'] is False
    assert report['physical_preparation']['preparation_duration_s'] == pytest.approx(.3)
    assert main([*args, '--require-success']) == 1
    assert json.loads(capsys.readouterr().out)['task_success'] is False
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before


def test_analytic_success_cannot_become_qualified_through_cli(tmp_path, capsys):
    arrays, metadata = trace(tmp_path)
    p = write_trace_v2(tmp_path/'analytic.npz', arrays, metadata)
    assert main(['common-score',str(p),'--task','flat_tracking','--height','1']) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['ok'] and report['measurement_gates_pass']
    assert report['task_success'] is None


def test_requested_speed_cannot_be_lowered_to_match_measurements(tmp_path, capsys):
    arrays, metadata = trace(tmp_path)
    p = write_trace_v2(tmp_path/'analytic.npz', arrays, metadata)
    assert main(['common-score',str(p),'--task','flat_tracking','--height','1',
                 '--command-mps','.1']) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report['ok']
    assert 'normalization' in report['problems'][0]


def test_task_identity_is_not_relabelled_by_cli(tmp_path, capsys):
    arrays, metadata = trace(tmp_path)
    p = write_trace_v2(tmp_path/'analytic.npz', arrays, metadata)
    assert main(['common-score',str(p),'--task','stop_go','--height','1']) == 1
    assert not json.loads(capsys.readouterr().out)['ok']


@pytest.mark.parametrize('height',['0','-1','nan','inf'])
def test_invalid_height_is_input_error(tmp_path, capsys, height):
    p=tmp_path/'present.npz';p.write_bytes(b'not accessed with invalid height')
    assert main(['common-score',str(p),'--task','flat_tracking','--height',height]) == 2
    assert 'finite and positive' in capsys.readouterr().err


def test_missing_trace_is_input_error(tmp_path, capsys):
    assert main(['common-score',str(tmp_path/'missing.npz'),'--task','flat_tracking',
                 '--height','1']) == 2
    assert 'common-score:' in capsys.readouterr().err


def test_existing_results_and_input_are_preserved(tmp_path, capsys):
    arrays, metadata=trace(tmp_path)
    p=write_trace_v2(tmp_path/'analytic.npz',arrays,metadata)
    before=p.read_bytes()
    result=tmp_path/'result.json';result.write_text('retained result')
    args=['common-score',str(p),'--task','flat_tracking','--height','1','--output']
    assert main([*args,str(result)]) == 2
    assert result.read_text() == 'retained result'
    assert main([*args,str(p)]) == 2
    assert p.read_bytes() == before
