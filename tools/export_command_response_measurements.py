"""Export a frozen cohort without physical state arrays; never rewrites sources."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np

def digest(data): return hashlib.sha256(data).hexdigest()

def safe(name):
    p=PurePosixPath(name)
    if not name or '\\' in name or ':' in name or p.is_absolute() or '..' in p.parts or str(p)!=name:
        raise ValueError('unsafe archive path: '+name)
    return name

def export(root, output):
    root=root.resolve(); output=output.resolve()
    if output.exists(): raise FileExistsError(output)
    manifest=json.loads((root/'manifest.json').read_text())
    entries={}; mappings=[]
    def add(name,data):
        safe(name)
        if name in entries:
            if entries[name]!=data: raise ValueError('conflicting entry '+name)
        entries[name]=data
    def original(name):
        safe(name); path=(root/name).resolve()
        if not path.is_relative_to(root): raise ValueError('source escaped cohort')
        data=path.read_bytes(); add(name,data); return data
    for name in ('manifest.json','summary.json','analysis.json'): original(name)
    for request in manifest['planned']:
        name='{deployment}__{condition}__{seed}.json'.format(**request)
        record=json.loads(original(name))
        if record.get('contract'):
            c=record['contract']; assert digest(original(c['path']))==c['sha256']
        mapping=dict(record_path=name,record_sha256=digest(entries[name]),status=record['status'],trace=None)
        if record.get('trace'):
            tr=record['trace']; safe(tr['path']); path=(root/tr['path']).resolve()
            if not path.is_relative_to(root): raise ValueError('trace escaped cohort')
            raw=path.read_bytes(); assert digest(raw)==tr['sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as source:
                fields={k:source[k] for k in source.files if not k.startswith('state_')}
                excluded=[k for k in source.files if k.startswith('state_')]
            buf=io.BytesIO(); np.savez_compressed(buf,**fields)
            target='measurements/'+Path(tr['path']).name
            if target in entries: raise ValueError('duplicate measurement path')
            add(target,buf.getvalue())
            with np.load(io.BytesIO(buf.getvalue()),allow_pickle=False) as check:
                assert check.files==list(fields)
                for k,a in fields.items():
                    assert check[k].dtype==a.dtype and check[k].shape==a.shape and check[k].tobytes()==a.tobytes()
            mapping['trace']=dict(original_path=tr['path'],original_sha256=tr['sha256'],original_bytes=len(raw),measurement_path=target,measurement_sha256=digest(buf.getvalue()),included_fields=list(fields),excluded_state_fields=excluded,
                fields={k:dict(dtype=a.dtype.str,shape=list(a.shape),sha256=digest(a.tobytes())) for k,a in fields.items()})
        mappings.append(mapping)
    source_root=Path(__file__).resolve().parents[1]
    snapshots=['openmotion/bench/command_response_metrics.py','tools/analyze_command_response.py',
               'tools/export_command_response_measurements.py','tools/verify_command_response_export.py']
    for name in snapshots: add('source/'+name+'.txt',(source_root/name).read_bytes())
    index=dict(schema='openmotion.command_response_measurement_export.v1',
        original_records_unchanged=True,physical_state_arrays_excluded=True,
        trace_identity='Original record.trace SHA256 identifies full SSD trace, never measurement subset.',
        original_manifest_sha256=digest(entries['manifest.json']),trials=mappings,
        metric_source_sha256=digest((source_root/snapshots[0]).read_bytes()),
        entries={n:dict(sha256=digest(b),bytes=len(b)) for n,b in sorted(entries.items())})
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,data in sorted(entries.items()): z.writestr(name,data)
            z.writestr('export_manifest.json',json.dumps(index,indent=2).encode())
    except BaseException:
        output.unlink(missing_ok=True); raise
    return dict(path=str(output),bytes=output.stat().st_size,sha256=digest(output.read_bytes()),trials=len(mappings))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(export(a.root,a.output),indent=2))
