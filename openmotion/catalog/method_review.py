"""Read-only survey discovery; review stages are not runtime qualifications."""
import json
from importlib.resources import files

def method_review(scope='all',family=None,key=None,evidence_root=None):
    if scope not in {'all', 'taxonomy', 'recent', 'execution'}:
        raise ValueError(f'unknown method review scope {scope!r}')
    if evidence_root is not None and scope not in {'all', 'execution'}:
        raise ValueError('Evidence-root checks require scope all or execution')
    taxonomy=json.loads(files('openmotion.catalog').joinpath('algorithm_taxonomy_v1.json').read_text(encoding='utf8'))
    recent=json.loads(files('openmotion.catalog').joinpath('recent_methods_20261125.json').read_text(encoding='utf8'))
    algorithms=json.loads(files('openmotion.catalog').joinpath('algorithms.json').read_text(encoding='utf8'))
    base={r['id']:r for r in algorithms['algorithms']}
    groups={}
    if scope in ('all','taxonomy'):
        groups['taxonomy']=[dict(r,name=base.get(r['catalog_id'],{}).get('name'),official_repository=base.get(r['catalog_id'],{}).get('upstream_repo'),evidence_stage=r.get('integration_status')) for r in taxonomy['mappings']]
    if scope in ('all','recent'):
        groups['recent']=[dict(r,evidence_stage=r.get('review_stage')) for r in recent['items']]
    execution = None
    if scope in ('all','execution'):
        from openmotion.catalog.execution_review import execution_review
        execution = execution_review(evidence_root=evidence_root)
        groups['execution'] = execution['methods']
    for group,rows in groups.items():
        groups[group]=[r for r in rows if (family is None or r.get('primary_family')==family) and (key is None or r.get('id',r.get('catalog_id'))==key)]
    if key is not None and not any(groups.values()):raise KeyError(f'unknown method review id {key!r}')
    result = dict(schema='openmotion.method_review.v1',scope='Editorial taxonomy and scoped execution records. Collections overlap and must not be added. Runtime availability is checked separately with integration doctor.',families=taxonomy['families'],collections=groups,sources=['algorithm_taxonomy_v1.json','recent_methods_20261125.json','algorithms.json'])
    if execution is not None:
        result['sources'].append('execution_records_v1.json')
        result['execution_as_of'] = execution['as_of']
        result['execution_semantics'] = execution['semantics']
    return result
