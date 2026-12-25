"""Verify measurement ZIP in memory using matching installed metric code, never archive code."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
import zipfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from openmotion.bench import command_response_metrics as metric

def sha(data): return hashlib.sha256(data).hexdigest()
def equivalent(a,b):
    if isinstance(b,dict): return isinstance(a,dict) and a.keys()==b.keys() and all(equivalent(a[k],v) for k,v in b.items())
    if isinstance(b,list): return isinstance(a,list) and len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if type(b) is float: return isinstance(a,(int,float)) and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)
    return a==b

def verify(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        assert len(names)==len(set(names)), 'duplicate ZIP entry'
        for n in names:
            p=PurePosixPath(n)
            assert n and '\\' not in n and ':' not in n and not p.is_absolute() and '..' not in p.parts and str(p)==n, 'unsafe ZIP path'
        assert z.testzip() is None, 'CRC failure'
        index=json.loads(z.read('export_manifest.json'))
        assert index['schema']=='openmotion.command_response_measurement_export.v1'
        assert set(names)==set(index['entries'])|{'export_manifest.json'}
        for n,info in index['entries'].items():
            data=z.read(n); assert len(data)==info['bytes'] and sha(data)==info['sha256'],n
            assert z.getinfo(n).file_size==info['bytes']
        assert sha(Path(metric.__file__).read_bytes())==index['metric_source_sha256'], 'installed metric source differs'
        assert sha(z.read('source/openmotion/bench/command_response_metrics.py.txt'))==index['metric_source_sha256']
        manifest=json.loads(z.read('manifest.json')); summary=json.loads(z.read('summary.json'))
        assert sha(z.read('manifest.json'))==index['original_manifest_sha256']
        protocol=metric.validate_protocol(manifest['protocol'])
        canonical=json.dumps(protocol,sort_keys=True,separators=(',',':')).encode()
        assert sha(canonical)==manifest['protocol_sha256']
        planned=manifest['planned']; mappings=index['trials']
        assert len(planned)==len(mappings)==summary['planned']
        expected={(d,s,c) for d in protocol['deployments'] for s in protocol['seeds'] for c in protocol['conditions']}
        assert {(r['deployment'],r['seed'],r['condition']) for r in planned}==expected
        assert len(planned)==len(expected)
        records={}; recomputed=0
        for request,mapping in zip(planned,mappings):
            name='{deployment}__{condition}__{seed}.json'.format(**request)
            assert mapping['record_path']==name and sha(z.read(name))==mapping['record_sha256']
            r=json.loads(z.read(name)); assert all(r[k]==v for k,v in request.items())
            assert r['protocol_sha256']==manifest['protocol_sha256'] and r['study_role']==protocol['study_role']
            assert mapping['status']==r['status']
            key=(r['deployment'],r['seed'],r['condition']); assert key not in records; records[key]=r
            if r.get('contract'):
                assert sha(z.read(r['contract']['path']))==r['contract']['sha256']
            tr=mapping['trace']; assert bool(tr)==bool(r.get('trace'))
            if tr:
                assert tr['original_path']==r['trace']['path'] and tr['original_sha256']==r['trace']['sha256']
                raw=z.read(tr['measurement_path']); assert sha(raw)==tr['measurement_sha256']
                with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
                    assert arrays.files==tr['included_fields'] and not any(k.startswith('state_') for k in arrays.files)
                    assert set(arrays.files)==set(tr['fields'])
                    for k in arrays.files:
                        a=arrays[k]; info=tr['fields'][k]
                        assert a.dtype.str==info['dtype'] and list(a.shape)==info['shape'] and sha(a.tobytes())==info['sha256']
                    if r['status']=='executed':
                        actual=metric.evaluate_trace(arrays,protocol,r['H'],r['schedule'],r['metrics']['terminal_reason'])
                        assert equivalent(actual,r['metrics']),name+' metric mismatch'
                        assert len(arrays['end_s'])==r['completed_physics_ticks']==r['trace']['intervals']
                        if len(arrays['end_s']): assert math.isclose(float(arrays['end_s'][-1]),r['recorded_elapsed_s'],abs_tol=1e-9)
                        recomputed+=1
            elif r['status']=='executed': raise AssertionError('executed trial missing trace')
        assert sum(r['status']=='executed' for r in records.values())==summary['executed']
        assert sum(r['status']=='infrastructure_error' for r in records.values())==summary['errors']
        assert sum(r['status']=='rejected' for r in records.values())==summary['rejected']
        assert sum(r['status']=='executed' and r['metrics']['full_horizon'] for r in records.values())==summary['full_horizons']
        assert summary['result_files']==[m['record_path'] for m in mappings]
        for body in protocol['deployments']:
            for seed in protocol['seeds']:
                a,b=(records[(body,seed,c)] for c in protocol['conditions'])
                if a.get('initial') and b.get('initial'): assert a['initial']==b['initial'], 'initial pair mismatch'
        return dict(verified=True,trials=len(records),metrics_recomputed=recomputed,bytes=path.stat().st_size,sha256=sha(path.read_bytes()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    a=p.parse_args();print(json.dumps(verify(a.archive),indent=2))
