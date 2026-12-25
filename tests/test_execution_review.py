import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from openmotion.catalog.execution_review import execution_review
from openmotion.catalog.method_review import method_review


def record_fixture(tmp_path):
    evidence = tmp_path/'root'/'measurements'/'result.json'
    evidence.parent.mkdir(parents=True)
    evidence.write_text('{"executed": true}', encoding='utf-8')
    anchor = {'path': 'measurements/result.json', 'sha256': hashlib.sha256(evidence.read_bytes()).hexdigest()}
    data = {'schema': 'openmotion.execution_records.v1', 'methods': [
        {'id': 'real_method', 'cohorts': [{'id': 'one', 'evidence': [anchor]}]}]}
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(data), encoding='utf-8')
    return manifest, evidence, data


def test_hash_match_never_probes_or_promotes_runtime(tmp_path):
    manifest, evidence, _ = record_fixture(tmp_path)
    row = execution_review(manifest=manifest, evidence_root=evidence.parents[1])['methods'][0]
    assert row['cohorts'][0]['evidence_integrity'] == 'matched'
    assert row['local_runtime_availability'] == 'not_probed'
    assert row['evidence_stage'] == 'recorded_execution'


def test_changed_and_missing_evidence_are_visible(tmp_path):
    manifest, evidence, _ = record_fixture(tmp_path)
    evidence.write_text('changed')
    row = execution_review(manifest=manifest, evidence_root=evidence.parents[1])['methods'][0]
    assert row['cohorts'][0]['evidence'][0]['integrity'] == 'mismatch'
    assert row['cohorts'][0]['evidence_integrity'] == 'incomplete_or_changed'
    evidence.unlink()
    row = execution_review(manifest=manifest, evidence_root=evidence.parents[1])['methods'][0]
    assert row['cohorts'][0]['evidence'][0]['integrity'] == 'missing'


@pytest.mark.parametrize('path', ['../secret', '/private/result', 'C:/private/result', 'a\\result'])
def test_portable_path_cannot_escape_explicit_evidence_root(tmp_path, path):
    manifest, _, data = record_fixture(tmp_path)
    data['methods'][0]['cohorts'][0]['evidence'][0]['path'] = path
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        execution_review(manifest=manifest)


def test_duplicate_method_or_cohort_rejected(tmp_path):
    manifest, _, data = record_fixture(tmp_path)
    data['methods'].append(data['methods'][0])
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='duplicate'):
        execution_review(manifest=manifest)
    data['methods'].pop()
    data['methods'][0]['cohorts'].append(data['methods'][0]['cohorts'][0])
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='duplicate'):
        execution_review(manifest=manifest)


def test_families_and_historical_snapshot_are_preserved():
    history = method_review('recent', key='supermimic')['collections']['recent'][0]
    current = method_review('execution', key='supermimic')['collections']['execution'][0]
    assert history['openmotion_status'] == 'not_implemented_by_this_catalog'
    assert current['primary_family'] == history['primary_family']
    assert current['cohorts'][0]['training_seeds'] == [61000,61010,61020]
    assert current['cohorts'][0]['evidence_integrity'] == 'not_checked'
    result = method_review('all', key='supermimic')
    assert set(result['collections']) == {'taxonomy','recent','execution'}
    assert len(result['collections']['execution']) == 1
    with pytest.raises(KeyError):
        method_review('execution',key='unmeasured_method')


def test_native_configurations_keep_separate_denominators():
    rows = method_review('execution',family='model_optimization')['collections']['execution']
    assert len(rows) == 2
    assert all(len(row['cohorts']) == 3 for row in rows)
    assert all(c['trial_count'] == 3 and c['initial_states'] == 1 for row in rows for c in row['cohorts'])
    assert sum(x['success'] for row in rows for c in row['cohorts'] for x in c['outcomes']) == 4


def test_installed_style_query_needs_no_simulator_or_repository():
    code = '''
import sys, importlib.abc
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'numpy','torch','mujoco','mjlab','onnxruntime','supermimic'}:
   raise AssertionError(fullname)
sys.meta_path.insert(0, Reject())
from openmotion.cli import main
assert main(['methods','--scope','execution','--id','supermimic','--json']) == 0
'''
    result = subprocess.run([sys.executable,'-X','utf8','-c',code], cwd=Path(__file__).parents[1],
                            capture_output=True,text=True,encoding='utf-8',check=True)
    data = json.loads(result.stdout)
    row = data['collections']['execution'][0]
    assert row['local_runtime_availability'] == 'not_probed'


def test_generator_is_reproducible_from_existing_evidence():
    # Source checkout check; public users can supply an explicit independent root.
    root = Path(__file__).parents[2]
    source = root/'quality/mpc_common_adapter_20261202/qualification/release044/RELEASE044_RESULTS.json'
    if not source.exists():
        pytest.skip('Study artifacts are an optional separate download')
    import runpy
    build = runpy.run_path(str(Path(__file__).parents[1]/'tools/build_execution_catalog.py'))['build']
    packaged = json.loads((Path(__file__).parents[1]/'openmotion/catalog/execution_records_v1.json').read_text(encoding='utf-8'))
    extended = bool(packaged.get('reviewed_extensions'))
    data = build(root, '2026-12-02', include_reviewed_extensions=extended)
    assert data == build(root, '2026-12-02', include_reviewed_extensions=extended)
    # The immutable baseline and accepted refresh are explicit inputs. Never
    # normalize away changing identities to make reproducibility pass.
    assert data == packaged
    path=Path(__file__).parents[1]/'openmotion/catalog/execution_records_v1.json'
    assert path.read_bytes()==(json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    for method in data['methods']:
        for cohort in method['cohorts']:
            for anchor in cohort['evidence']:
                assert anchor['sha256']==hashlib.sha256((root/anchor['path']).read_bytes()).hexdigest()


def test_cli_names_independent_units_and_missing_evidence_fails(tmp_path, capsys):
    from openmotion.cli import main
    assert main(['methods','--scope','execution','--id','supermimic']) == 0
    output = capsys.readouterr().out
    assert 'training_seeds=3 evaluations=15 completed=14' in output
    assert main(['methods','--scope','execution','--id','supermimic',
                 '--evidence-root',str(tmp_path),'--json']) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['collections']['execution'][0]['cohorts'][0]['evidence_integrity'] == 'incomplete_or_changed'
    with pytest.raises(ValueError, match='scope'):
        method_review('recent', evidence_root=tmp_path)
