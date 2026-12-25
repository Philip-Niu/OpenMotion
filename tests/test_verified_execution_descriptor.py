import hashlib
import json
from pathlib import Path
import pytest
from openmotion.catalog.execution_review import execution_records, resolve_resource


def test_new_records_preserve_all_results():
    all_rows = execution_records()
    rows = [r for r in all_rows if r.get('record_id')]
    assert len(rows) == 24
    assert sum(r['success'] is True for r in rows) == 12
    assert all(type(r['success']) is bool for r in rows)
    assert all(r['development_only'] for r in rows)
    assert len(execution_records(method='agile_g1', body='unitree_g1', task='rough_traversal')) == 1
    assert len(execution_records(method='bwc_preview_zmp_jvrc1', body='jvrc1', task='flat_tracking')) == 2
    assert execution_records(method='bwc_preview_zmp_jvrc1', body='unitree_g1') == []
    assert all(r['success'] is False for r in rows if r['method'].startswith('bwc_'))


def test_external_resource_resolution(tmp_path):
    payload = b'real evidence placeholder for path test'
    (tmp_path/'trace.npz').write_bytes(payload)
    resource = {'dataset':'explicit', 'path':'trace.npz', 'sha256':hashlib.sha256(payload).hexdigest()}
    assert resolve_resource(resource, {})['status'] == 'root_not_supplied'
    assert resolve_resource(resource, {'explicit':tmp_path})['status'] == 'matched'
    (tmp_path/'trace.npz').write_bytes(b'changed')
    assert resolve_resource(resource, {'explicit':tmp_path})['status'] == 'mismatch'
    for path in ('../outside', '/absolute', 'C:/private', 'a\\b'):
        with pytest.raises(ValueError):
            resolve_resource({**resource, 'path':path}, {'explicit':tmp_path})


def test_descriptor_portable_and_history():
    path=Path(__file__).parents[1]/'openmotion/catalog/verified_experiments_20261202.json'
    text=path.read_text(encoding='utf-8')
    assert '/home/' not in text and '/media/' not in text and 'C:\\' not in text
    data=json.loads(text)
    assert data['record_count']==24
    histories=[c['aborted_invocation_history'] for m in data['methods'] for c in m['cohorts'] if c.get('aborted_invocation_history')]
    assert len(histories)==1 and len(histories[0])==1
