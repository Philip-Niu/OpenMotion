"""Verify and aggregate a frozen v2 command cohort, retaining missing outcomes."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from openmotion.bench.command_response_metrics import evaluate_trace,validate_protocol
from openmotion.bench.native_benchmark import canonical_hash,file_hash


def equivalent(actual,expected):
    if isinstance(expected,dict):
        return actual.keys()==expected.keys() and all(equivalent(actual[k],v) for k,v in expected.items())
    if isinstance(expected,list):
        return len(actual)==len(expected) and all(equivalent(a,b) for a,b in zip(actual,expected))
    if type(expected) is float:return math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-10)
    return actual==expected


def main(root):
    manifest=json.loads((root/'manifest.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    protocol=validate_protocol(manifest['protocol'])
    assert manifest['protocol_sha256']==canonical_hash(protocol)
    assert not manifest['preflight_only']
    records={};hashes={n:file_hash(root/n) for n in ('manifest.json','summary.json')};csv_rows=[]
    for request in manifest['planned']:
        name=f'{request["deployment"]}__{request["condition"]}__{request["seed"]}.json'
        r=json.loads((root/name).read_text());hashes[name]=file_hash(root/name)
        assert all(r[k]==v for k,v in request.items())
        assert r['protocol_sha256']==manifest['protocol_sha256'] and r['study_role']==protocol['study_role']
        if r.get('contract'):
            c=r['contract'];assert file_hash(root/c['path'])==c['sha256'];hashes[c['path']]=c['sha256']
        if r.get('trace'):
            tr=r['trace'];assert file_hash(root/tr['path'])==tr['sha256'];hashes[tr['path']]=tr['sha256']
        if r['status']=='executed':
            with np.load(root/r['trace']['path'],allow_pickle=False) as trace:
                metrics=evaluate_trace(trace,protocol,r['H'],r['schedule'],r['metrics']['terminal_reason'])
                assert equivalent(metrics,r['metrics']),name+' metric mismatch'
                assert len(trace['end_s'])==r['completed_physics_ticks']==r['trace']['intervals']
                assert math.isclose(float(trace['end_s'][-1]),r['recorded_elapsed_s'],abs_tol=1e-9)
        records[(r['deployment'],r['seed'],r['condition'])]=r
        m=r.get('metrics') or {}
        csv_rows.append({**request,'status':r['status'],**{k:m.get(k) for k in
            ('full_horizon','exposure_s','terminal_reason','metric_valid','forward_rmse_m_s','lateral_rmse_m_s',
             'forward_rmse_sqrt_gH','lateral_rmse_sqrt_gH','max_tilt_rad','completed_segments')}})
    assert len(records)==summary['planned']==len(manifest['planned'])
    assert sum(r['status']=='executed' for r in records.values())==summary['executed']
    groups=[]
    for body in protocol['deployments']:
        group=dict(deployment=body,planned_pairs=len(protocol['seeds']),conditions={},response_curve=[],stopping={})
        for seed in protocol['seeds']:
            a,b=(records[(body,seed,c)] for c in protocol['conditions'])
            if a.get('initial') and b.get('initial'):
                assert a['initial']==b['initial'], 'paired reset mismatch'
        for condition in protocol['conditions']:
            rows=[records[(body,s,condition)] for s in protocol['seeds']]
            executed=[r for r in rows if r['status']=='executed']
            full=[r for r in executed if r['metrics']['full_horizon'] and r['metrics']['metric_valid']]
            observed=[r for r in executed if r['metrics']['metric_valid']]
            group['conditions'][condition]=dict(planned=len(rows),executed=len(executed),
                full_horizons=sum(r['metrics']['full_horizon'] for r in executed),
                infrastructure_errors=sum(r['status']=='infrastructure_error' for r in rows),
                rejected=sum(r['status']=='rejected' for r in rows),
                exposure_s=[r['metrics']['exposure_s'] for r in executed],
                terminal_reasons=[r['metrics']['terminal_reason'] for r in executed],
                full_horizon_forward_rmse_m_s=[r['metrics']['forward_rmse_m_s'] for r in full],
                observed_interval_forward_rmse_m_s=[r['metrics']['forward_rmse_m_s'] for r in observed])
            stopping=[]
            for index in (10,12,14,'final_zero_hold'):
                values=[]
                for r in rows:
                    entry=dict(seed=r['seed'],status=r['status'],observed_s=None,latency_s=None,censored=True)
                    if r['status']=='executed':
                        s=r['metrics']['final_zero_hold'] if isinstance(index,str) else r['metrics']['segments'][index]
                        entry.update(observed_s=s['settling']['censor_time_s'],latency_s=s['settling']['latency_s'],
                                     censored=s['settling']['censored'],complete=s['complete'])
                    values.append(entry)
                stopping.append(dict(segment=index,values=values,confirmed=sum(v['latency_s'] is not None for v in values),planned=len(rows)))
            group['stopping'][condition]=stopping
        for index,speed in enumerate(protocol['forward_command_sqrt_gH']):
            pairs=[]
            for seed in protocol['seeds']:
                a,b=(records[(body,seed,c)] for c in ('tracking','zero_command'))
                value=dict(seed=seed,available=False,tracking_mean=None,zero_mean=None,paired_delta_sqrt_gH=None)
                if a['status']==b['status']=='executed':
                    sa=a['metrics']['segments'][index]['steady_mean_velocity_body']
                    sb=b['metrics']['segments'][index]['steady_mean_velocity_body']
                    if sa is not None and sb is not None:
                        scale=math.sqrt(protocol['gravity_m_s2']*a['H'])
                        value.update(available=True,tracking_mean=sa,zero_mean=sb,paired_delta_sqrt_gH=(sa[0]-sb[0])/scale)
                pairs.append(value)
            detected=sum(v['available'] and v['paired_delta_sqrt_gH']>.01 for v in pairs)
            group['response_curve'].append(dict(segment=index,target_sqrt_gH=speed,pairs=pairs,
                available_pairs=sum(v['available'] for v in pairs),planned_pairs=len(pairs),
                above_response_threshold=detected,detected=detected>=math.ceil(.8*len(pairs))))
        ascending=[v for v in group['response_curve'][1:6] if v['detected']]
        group['first_detected_ascending_target_sqrt_gH']=ascending[0]['target_sqrt_gH'] if ascending else None
        group['detection_definition']='paired final-third change >0.01 sqrt(gH) in >=80% of all planned seed pairs; missing pairs stay in denominator'
        groups.append(group)
    out=dict(schema='openmotion.command_response_analysis.v2',study_role=protocol['study_role'],
             unique_trials=len(records),source_files_sha256=hashes,protocol=protocol,groups=groups,
             analysis_source_sha256=file_hash(Path(__file__)),metric_source_sha256=manifest['source_sha256'])
    (root/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with (root/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    print(json.dumps([{ 'body':g['deployment'],'conditions':g['conditions'],
                      'first_detected_ascending_target_sqrt_gH':g['first_detected_ascending_target_sqrt_gH'],
                      'stopping_counts':{c:[s['confirmed'] for s in v] for c,v in g['stopping'].items()}} for g in groups],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('cohort',type=Path);main(parser.parse_args().cohort)
