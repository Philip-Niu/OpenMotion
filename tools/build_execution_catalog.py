"""Derive the current execution view from accepted, scoped study results.

Usage: python tools/build_execution_catalog.py --evidence-root /OpenMotion
       --as-of 2026-12-02 --output openmotion/catalog/execution_records_v1.json
The original records remain immutable. No controller or training process starts.
"""
from pathlib import Path
import argparse
import hashlib
import json
import datetime


MPC = 'quality/mpc_common_adapter_20261202/qualification/release044/RELEASE044_RESULTS.json'
SM = 'quality/algorithm_execution_20261201/supermimic_convergence/multiseed_20261202/'
TERRAIN = 'quality/mpc_terrain_adapter_20261202/'
HORIZON = 'quality/supermimic_recipe_design_20261202/horizon_replication_20261202/'
T1 = 'quality/agile_t1_20261202/shared_flat_development/'
G1 = 'quality/agile_g1_common_20261202/actual_shared_flat/'
CATALOG_REVIEW = 'quality/execution_catalog_update_20261202/'
BASELINE_SHA256 = '55024598260bf2cdb5a8258058676862d2259adcb6bb75b1997bc117d2d48a1a'


def verified_reader(root):
    """Confine explicit evidence reads and collect portable, byte-bound anchors."""
    root=Path(root).resolve(); anchors={}
    def read(relative, expected=None):
        if not isinstance(relative,str) or '\\' in relative or ':' in relative:
            raise ValueError('Evidence paths must be portable')
        path=(root/relative).resolve()
        if not path.is_relative_to(root): raise ValueError('Evidence escapes root')
        raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        if expected is not None and digest!=expected:
            raise ValueError('Accepted evidence identity mismatch: '+relative)
        anchors[path.relative_to(root).as_posix()]=digest
        return json.loads(raw) if path.suffix=='.json' else None
    return read, lambda:[{'path':p,'sha256':h} for p,h in sorted(anchors.items())]


def reviewed_g1(root):
    """Bind compact G1 results to accepted full identity, physics and event audits."""
    read,evidence=verified_reader(root)
    final=read(G1+'ROOT_FINAL_ACCEPTANCE.json')
    if (final.get('accepted') is not True or final.get('development_only') is not True
            or final.get('six_task_qualification') is not False
            or final.get('physical_test_rows_unchanged') is not True
            or final.get('body')!='unitree_g1' or final.get('task')!='flat_tracking'):
        raise ValueError('G1 cohort lacks scoped root acceptance')
    required={'FINAL_COMPACT_RESULTS.json','FINAL_IDENTITIES.json','INDEPENDENT_REPLAY.json',
              'NATIVE_POLICY_EVENT_AUDIT.json','root_remote_check.py'}
    if not required.issubset(final['source_record_sha256']):
        raise ValueError('Missing exact G1 audit anchors')
    for path,digest in final['source_record_sha256'].items():read(G1+path,digest)
    compact=read(G1+'FINAL_COMPACT_RESULTS.json'); identities=read(G1+'FINAL_IDENTITIES.json')
    replay=read(G1+'INDEPENDENT_REPLAY.json'); events=read(G1+'NATIVE_POLICY_EVENT_AUDIT.json')
    if (compact['success_counts']!=final['success_counts'] or final['success_counts']!={'agile':3,'playground':0}
            or compact['development_initials']!=[71001,71002,71003]
            or compact['native_qualified_count']!=6 or compact['controller_rollouts']!=6
            or compact['new_rollouts_for_audits']!=0 or identities['all145_py_json_exact'] is not True
            or identities['overlays'] is not False
            or compact['wheel_sha256']!=identities['wheel_sha256'] or compact['wheel_sha256']!=final['wheel_sha256']
            or compact['model_sha256']!=identities['compiled_shared_model_sha256']
            or compact['model_sha256']!=final['compiled_model_sha256']
            or compact['model_sha256']!=replay['model_sha256']
            or compact['native_agile_height_condition_m']!=.74
            or compact['native_height_is_common_requested_height'] is not False
            or compact['PG_clock_boundary']!=final['PG_scope'] or events['clock_boundary']!=final['PG_scope']):
        raise ValueError('G1 acceptance, identity or protocol scope mismatch')
    regression=compact['public_phase_fix_regression']
    read(G1+regression['result_file'],final['public_zero_phase_regression_sha256'])
    if (regression['sha256']!=final['public_zero_phase_regression_sha256']
            or regression['new_controller_rollouts']!=0 or regression['physics_steps']!=0
            or regression['historical_raw_and_plans_model_unchanged'] is not True):
        raise ValueError('Public phase correction must not replace historical G1 trials')
    expected={(m,s) for m in ('agile','playground') for s in (71001,71002,71003)}
    def indexed(rows):
        data={(r['method'],r['initial_label']):r for r in rows}
        if len(rows)!=6 or set(data)!=expected:raise ValueError('Incomplete G1 method/reset rows')
        return data
    rows=indexed(compact['rows']); full=indexed(identities['trials'])
    rp={r['trace']:r for r in replay['results']}; ev={r['trace']:r for r in events['results']}
    if len(rp)!=6 or len(ev)!=6:raise ValueError('Incomplete G1 replay/event audit')
    for key,row in rows.items():
        f=full[key]; r=rp[row['raw_file']]; e=ev[row['raw_file']]
        if (row['raw_sha256']!=f['sha256'] or row['raw_sha256']!=r['trace_sha256']
                or row['raw_sha256']!=e['raw_sha256'] or f['file']!=row['raw_file']
                or row['execution_protocol_sha256']!=f['execution_protocol_sha256']
                or row['task_success'] is not (key[0]=='agile') or f['task_success']!=row['task_success']
                or row['native_qualified'] is not True or f['native_qualified'] is not True
                or r['all_checks_passed'] is not True or r['external_force_present'] is not False
                or e['all_checks_passed'] is not True or e['zero_command_phase_override_exercised'] is not False
                or row['all_physics_PD_frame_checks_passed'] is not True
                or row['all_native_event_observation_target_gain_checks_passed'] is not True
                or row['physics_ticks_replayed']!=r['physics_steps'] or r['physics_steps']!=10000
                or e['held_physics_ticks']!=10000 or e['actual_control_events']!=row['policy_events_audited']
                or row['policy_events_audited']!=1000 or f['validator_id']!=compact['validator_id']
                or f['measurement_failure_gates']!=row['failure_gates']):
            raise ValueError('G1 compact row disagrees with full audit binding')
        for short,long in [('forward_H','forward_heights'),('max_lateral_H','max_lateral_H'),
                           ('max_tilt_rad','max_tilt_rad'),('mean_speed_mps','mean_forward_speed_mps'),
                           ('tracking_rmse_mps','tracking_rmse_mps')]:
            if row[short]!=f['metrics'][long]:raise ValueError('G1 compact metric mismatch')
    methods=[]
    for method,name in [('playground','MuJoCo Playground G1 frozen policy'),('agile','AGILE G1 velocity policy')]:
        selected=[rows[method,s] for s in (71001,71002,71003)]
        methods.append({'id':method+'_g1','name':name,'primary_family':'reward_rl',
            'role':'frozen_policy_execution_controller',
            'implementation_relation':'Distinct released controller on the shared G1 motor-PD deployment; native callback startup trajectory equivalence is not claimed.',
            'entry_points':[{'kind':'explicit_shared_plant_protocol','path':'integrations/agile_t1/run_common.py'}],
            'cohorts':[{'id':'common_flat_development_shared_motor_pd_g1_20261202','body':'unitree_g1',
                'profile':'shared_motor_pd_v1','development_only':True,'six_task_qualification':False,
                'task_scope':'One flat_tracking task, three development initial states; AGILE 3/3, Playground 0/3; no training-seed or six-task inference.',
                'common_tasks_qualified':['flat_tracking'],'development_initials':[71001,71002,71003],
                'initial_states':3,'trial_count':3,'independent_unit':'development_initial_state',
                'engine':compact['engine'],'core_version':compact['core_version'],'wheel_sha256':final['wheel_sha256'],
                'normalization_height_m':compact['H_m'],'requested_speed_mps':compact['physical_requested_speed_mps'],
                'native_agile_height_condition_m':.74,'native_height_is_common_requested_height':False,
                'PG_clock_boundary':final['PG_scope'],
                'historical_zero_phase_scope':compact['original_inactive_zero_command_phase_difference'],
                'public_phase_correction':{'new_controller_rollouts':0,'historical_trials_unchanged':True,
                    'regression_sha256':regression['sha256'],'current_source_sha256':regression['new_public_controller_sha256']},
                'source_scope':compact['scope'],
                'outcomes':[{'task':'flat_tracking','initial_state':r['initial_label'],'success':r['task_success'],
                    'failure_gates':r['failure_gates'],'duration_s':r['duration_s'],
                    'validator_id':compact['validator_id'],'model_sha256':compact['model_sha256'],
                    'raw_trace_sha256':r['raw_sha256'],'execution_protocol_sha256':r['execution_protocol_sha256'],
                    'metrics':full[method,r['initial_label']]['metrics']} for r in selected],
                'evidence':evidence()}]})
    return methods


def reviewed_extensions(root):
    """Load accepted cohorts and verify every declared local identity, not physics."""
    root = root.resolve()
    anchors = {}

    def read(relative, expected=None):
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Accepted evidence resolves outside the evidence root')
        raw = path.read_bytes()  # Missing exact anchors must fail closed.
        digest = hashlib.sha256(raw).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f'Accepted evidence identity mismatch: {relative}')
        anchors[path.relative_to(root).as_posix()] = digest
        return json.loads(raw) if path.suffix == '.json' else None

    def evidence():
        return [{'path': path, 'sha256': digest} for path, digest in sorted(anchors.items())]

    accepted = read(HORIZON+'FINAL_COHORT_ACCEPTANCE.json')
    if (accepted.get('schema') != 'openmotion.supermimic.three_seed_acceptance.v1'
            or accepted.get('all_pairs_accepted') is not True
            or accepted.get('accepted_training_seeds') != [61000,61010,61020]
            or accepted.get('training_initial_models_distinct_across_three_seeds') is not True
            or accepted.get('all_six_algorithm_configs_structurally_equal_after_declared_axes') is not True):
        raise ValueError('Horizon cohort lacks accepted independent training pairs')
    for relative, digest in accepted['source_proof_sha256'].items():
        read(HORIZON+relative, digest)
    pairs = accepted['pairs']
    if len(pairs) != 3 or [p['training_seed'] for p in pairs] != [61000,61010,61020]:
        raise ValueError('Incomplete or duplicate horizon training pairs')
    for pair in pairs:
        if pair.get('accepted') is not True or pair.get('initialization_stages_metadata_equal') is not True:
            raise ValueError('Unaccepted or unmatched horizon pair')
        for field, hash_field in [('archive_file','archive_sha256'),
                                  ('common_prefix_file','common_prefix_sha256'),
                                  ('root_raw_review_file','root_raw_review_sha256')]:
            read(HORIZON+pair[field], pair[hash_field])
    budget = accepted['budget_per_trained_policy']
    if (budget['collections'], budget['real_transitions'], budget['world_model_updates'],
            budget['policy_updates'], budget['policy_imagined_positions_H8'],
            budget['policy_imagined_positions_H32']) != (20000,2560000,19997,19997,20476928,81907712):
        raise ValueError('Horizon accepted budget differs from the predefined contrast')
    totals = {str(h): sum(p['completion_counts'][str(h)] for p in pairs) for h in (8,32)}
    if totals != accepted['completion_totals'] or totals != {'8':13,'32':15}:
        raise ValueError('Horizon completion counts disagree')
    horizon = {
        'id': 'g1_motion_horizon_paired_20261202', 'body': 'unitree_g1',
        'task_scope': 'Training-reference native motion tracking; 3 paired training seeds x 2 horizons x 5 nested development resets; H8 completion 13/15, H32 15/15. Not common-task qualification.',
        'task': 'native_motion_tracking', 'common_task_qualification': False,
        'training_seeds': accepted['accepted_training_seeds'],
        'independent_unit': 'paired_training_seed',
        'nested_resets': {'labels':[61001,61002,61003,61004,61005], 'per_policy':5,
                          'paired_across_horizons':True, 'independent_training_units':False},
        'evaluation_count':30, 'completion_count':28,
        'arms': [{'horizon':h, 'evaluation_count':15, 'completion_count':totals[str(h)],
                  'training_seed_summaries':[{'training_seed':p['training_seed'],
                     'completion_count':p['completion_counts'][str(h)],
                     'common_prefix_five_reset_means':p['common_prefix_five_reset_means'][str(h)]}
                    for p in pairs]} for h in (8,32)],
        'budget_per_policy':budget,
        'metric_scope':'All paired resets retained; errors use common observed prefixes; completion uses actual native duration. Not matched FLOPs or elapsed time.',
        'source_scope':'Fresh six-policy cohort, separate from the historical 14/15 budget cohort; accepted archive/config/log identities, not a new physics replay.',
        'evidence':evidence(),
    }
    anchors.clear()
    final = read(T1+'ROOT_FINAL_ACCEPTANCE.json')
    if final.get('accepted') is not True or final.get('local_wheel_to_remote_installed_identity_match') is not True:
        raise ValueError('T1 shared-flat cohort has not been accepted')
    for relative, digest in final['source_record_sha256'].items():
        read(T1+relative, digest)
    compact = read(T1+'FINAL_COMPACT_RESULTS.json')
    qualification = read(T1+'qualification047/SUMMARY.json')
    original = read(T1+'SIX_TRIAL_SUMMARY.json')
    protected = read(T1+'qualification047/PROTECTED_IDENTITIES.json')
    if (compact.get('other_common_tasks_completed') is not False
            or compact.get('raw_source_preserved') is not True
            or compact.get('new_rollouts_for_requalification') != 0
            or protected.get('raw_rewritten') is not False
            or protected.get('before') != protected.get('after')
            or qualification['identity']['wheel_sha256'] != final['wheel_sha256']
            or compact['wheel_sha256'] != final['wheel_sha256']):
        raise ValueError('T1 identity or qualification scope differs from acceptance')
    expected = {(method,label) for method in ('agile','playground') for label in (71001,71002,71003)}
    def indexed(rows, initial):
        result = {(r['method'],r[initial]):r for r in rows}
        if len(rows)!=6 or set(result)!=expected:
            raise ValueError('Incomplete or duplicate T1 method/reset rows')
        return result
    rows = indexed(compact['rows'], 'development_initial')
    qualified = indexed(qualification['results'], 'initial_label')
    old = indexed(original['trials'], 'initial_label')
    for key,row in rows.items():
        q = qualified[key]; score=q['score']
        if (row.get('qualified') is not True or row.get('task_success') is not True
                or score['task_id']!='flat_tracking' or score.get('task_success') is not True
                or score['task_evidence'].get('verified') is not True
                or row['trace_sha256']!=q['raw_sha256'] or row['trace_sha256']!=old[key]['trace_sha256']
                or row['execution_protocol_sha256']!=q['execution_protocol_sha256']
                or row['execution_protocol_sha256']!=old[key]['execution_protocol_sha256']):
            raise ValueError('T1 result disagrees with its exact raw/qualification binding')
        if (row['duration_s'] != score['elapsed_s']
                or score['task_evidence']['validator_id'] != 'openmotion.native_mujoco_flat_evidence.v4'
                or score['task_evidence']['compiled_model_sha256'] != original['model_sha256']):
            raise ValueError('T1 replay identity or observed duration differs')
    for label in (71001,71002,71003):
        if rows['agile',label]['execution_protocol_sha256'] != rows['playground',label]['execution_protocol_sha256']:
            raise ValueError('T1 paired reset has different execution protocols')
    methods=[]
    for method,name in [('playground','MuJoCo Playground T1 frozen policy'),('agile','AGILE T1 velocity policy')]:
        selected=[rows[method,label] for label in (71001,71002,71003)]
        scores=[qualified[method,label]['score'] for label in (71001,71002,71003)]
        methods.append({
            'id':method+'_t1', 'name':name, 'primary_family':'reward_rl',
            'role':'frozen_policy_execution_controller',
            'implementation_relation':'Released T1 policy on an explicitly shared motor-PD plant; not a claim of native actuator equivalence or framework-wide qualification.',
            'entry_points':[{'kind':'explicit_shared_plant_protocol','path':'integrations/agile_t1/run_common.py'}],
            'cohorts':[{
                'id':'common_flat_development_shared_motor_pd_v1_20261202',
                'body':'booster_t1', 'profile':compact['actuation_protocol'],
                'task_scope':'One common flat_tracking task, three paired development initial states; no training-seed or six-task qualification.',
                'initial_states':3, 'trial_count':3, 'independent_unit':'development_initial_state',
                'development_initials':[71001,71002,71003],
                'training_seeds': None,
                'common_tasks_qualified':['flat_tracking'], 'six_task_qualification':False,
                'execution_protocol_id':original['execution_protocol_id'],
                'execution_protocol_sha256_by_initial':{str(r['development_initial']):r['execution_protocol_sha256'] for r in selected},
                'engine':qualification['identity']['engine'],
                'core_version':qualification['identity']['core_version'],
                'wheel_sha256':final['wheel_sha256'],
                'scorer_id':scores[0]['scorer_id'], 'contract_sha256':scores[0]['contract_sha256'],
                'source_scope':'Accepted 0.4.7 requalification of retained original raw traces; no new controller rollouts.',
                'outcomes':[{'task':'flat_tracking','initial_state':r['development_initial'],
                    'success':r['task_success'],'duration_s':r['duration_s'],
                    'validator_id':s['task_evidence']['validator_id'],
                    'model_sha256':s['task_evidence']['compiled_model_sha256'],
                    'raw_trace_sha256':r['trace_sha256'],
                    'execution_protocol_sha256':r['execution_protocol_sha256'],
                    'prior_task_success':qualified[method,r['development_initial']].get('original_task_success'),
                    'prior_missing_evidence':qualified[method,r['development_initial']].get('original_missing_evidence',[]),
                    'metrics':s['metrics']} for r,s in zip(selected,scores)],
                'evidence':evidence(),
            }],
        })
        # Absence is intentional: these are development reset observations,
        # never independent training seeds (the text CLI branches on presence).
        methods[-1]['cohorts'][0].pop('training_seeds')
    return horizon, methods


def build(root, as_of, *, include_reviewed_extensions=False):
    datetime.date.fromisoformat(as_of)
    def load(relative):
        path = root / relative
        return json.loads(path.read_text(encoding='utf-8'))
    def anchor(relative):
        return {'path': relative, 'sha256': hashlib.sha256((root/relative).read_bytes()).hexdigest()}
    mpc = load(MPC)
    if mpc['schema'] != 'openmotion.native_mpc_release044_acceptance.v1':
        raise ValueError('Unexpected MPC qualification schema')
    sm = load(SM+'multiseed_results.json')
    if sm['schema'] != 'openmotion.supermimic.multiseed-development.v1':
        raise ValueError('Unexpected learned-model study schema')
    terrain = load(TERRAIN+'PAPER_EVIDENCE.json')
    if terrain['schema'] != 'openmotion.native_mpc_terrain_paper_evidence.v1' or terrain['physical_evidence_valid'] != 6:
        raise ValueError('Unexpected terrain evidence cohort')
    methods = []
    for prefix, label in [('centroidal', 'Centroidal MPC'), ('wb', 'Whole-body acceleration MPC')]:
        cohorts = []
        for config in ['common_20261202', 'common_zero_20261202']:
            runs = [r for r in mpc['runs'] if r['run'].startswith(config+'/'+prefix+'_')]
            if len(runs) != 3 or len({r['run'] for r in runs}) != 3:
                raise ValueError('MPC cohort is incomplete or duplicated')
            tasks = {r['score']['task_id'] for r in runs}
            if tasks != {'flat_tracking', 'stop_go', 'push_recovery'}:
                raise ValueError('MPC task coverage differs from source cohort')
            outcomes = []
            for r in runs:
                score = r['score']
                if score['task_evidence'].get('verified') is not True or type(score['task_success']) is not bool:
                    raise ValueError('MPC row lacks native-qualified task evidence')
                outcomes.append({
                    'task': score['task_id'], 'success': score['task_success'],
                    'failure_gates': score['failure_gates'], 'duration_s': score['elapsed_s'],
                    'validator_id': score['task_evidence']['validator_id'],
                    'model_sha256': score['task_evidence']['compiled_model_sha256'],
                    'raw_native_steps_sha256': r['raw_native_steps_sha256'],
                    'source_journal_sha256': r['source_journal_sha256'],
                })
            cohorts.append({
                'id': config, 'body': 'unitree_g1', 'profile': 'native_wb_humanoid_mpc',
                'initial_states': 1, 'trial_count': len(runs), 'outcomes': outcomes,
                'task_scope': 'One fixed initial state; three tasks; asynchronous execution.',
                'startup': 'task_command_preparation' if config == 'common_20261202' else 'zero_command_preparation',
                'engine': mpc['installed_binding']['engine_package'],
                'scorer_id': runs[0]['score']['scorer_id'],
                'contract_sha256': runs[0]['score']['contract_sha256'],
                'evidence': [anchor(MPC)],
            })
        terrain_rows = [x for x in terrain['rows'] if x['id'].startswith(prefix+'_')]
        if len(terrain_rows) != 3 or {x['task'] for x in terrain_rows} != {'slope_traversal','step_traversal','rough_traversal'}:
            raise ValueError('Incomplete terrain task cohort')
        for row in terrain_rows:
            original = load(TERRAIN+'qualification/'+row['id']+'.qualification.json')
            if original['score']['task_evidence'].get('verified') is not True or original['score']['task_success'] != row['task_success']:
                raise ValueError('Terrain qualification disagrees with derived summary')
        cohorts.append({
            'id': terrain['cohort'], 'body': 'unitree_g1', 'profile': 'native_wb_humanoid_mpc',
            'initial_states': 1, 'trial_count': 3,
            'task_scope': 'Frozen body-scaled terrains; one initial state; native ground-plane controller information retained.',
            'startup': 'zero_command_preparation',
            'controller_terrain_perception': False,
            'outcomes': [{'task': x['task'], 'success': x['task_success'],
                          'failure_gates': x['failure_gates'], 'duration_s': x['actual_duration_s'],
                          'forward_H': x['forward_H'], 'terrain_contact_observed': not x['contacts']['early_before_any_terrain_foot_contact']}
                         for x in terrain_rows],
            'evidence': [anchor(TERRAIN+'PAPER_EVIDENCE.json')]+
                        [anchor(TERRAIN+'qualification/'+x['id']+'.qualification.json') for x in terrain_rows],
        })
        methods.append({
            'id': 'wb_humanoid_mpc_'+prefix, 'name': label,
            'primary_family': 'model_optimization', 'role': 'execution_controller',
            'official_repository': 'https://github.com/manumerous/wb_humanoid_mpc',
            'implementation_relation': 'Native formulations in the same upstream controller stack.',
            'entry_points': [{'kind': 'native_record_replay', 'path': 'integrations/wb_humanoid_mpc/pair_probe/qualify_common.py'}],
            'cohorts': cohorts,
        })
    if len(sm['runs']) != 3 or sm['episode_count'] != 15 or sm['completion_count'] != 14:
        raise ValueError('Learned-model source is not the reviewed three-seed cohort')
    methods.append({
        'id': 'supermimic', 'name': 'SuperMimic',
        'role': 'learned_dynamics_and_policy_training',
        'entry_points': [{'kind': 'parameterized_native_training', 'path': 'tools/train_supermimic_recipe.py'}],
        'cohorts': [{
            'id': 'g1_motion_multiseed_20261202', 'body': 'unitree_g1',
            'task_scope': 'One measured 14-second G1 motion reference; native training and termination rules.',
            'training_seeds': [r['training_seed'] for r in sm['runs']],
            'collection_steps_per_seed': [r['training']['collection_steps'] for r in sm['runs']],
            'evaluation_count': sm['episode_count'], 'completion_count': sm['completion_count'],
            'independent_unit': 'training_seed',
            'protocol_sha256': sm['immutable_protocol_sha256'],
            'evaluation_design': 'Five paired development initial states per policy on the training reference.',
            'evidence': [anchor(SM+'multiseed_results.json'), anchor(SM+'ROOT_RECOMPUTE.json'), anchor(SM+'immutable_protocol.json')],
        }],
    })
    # Use the existing reviewed repository identity, not a guessed upstream URL.
    recent = json.loads((Path(__file__).resolve().parents[1]/'openmotion/catalog/recent_methods_20261125.json').read_text(encoding='utf-8'))
    original = next(x for x in recent['items'] if x['id'] == 'supermimic')
    methods[-1]['official_repository'] = original['official_repository']
    methods[-1]['primary_family'] = original['primary_family']
    methods[-1]['cross_labels'] = original['cross_labels']
    if include_reviewed_extensions:
        horizon, t1_methods = reviewed_extensions(root)
        methods[-1]['cohorts'].append(horizon)
        methods.extend(t1_methods)
        methods.extend(reviewed_g1(root))
    result = {
        'schema': 'openmotion.execution_records.v1', 'as_of': as_of,
        'semantics': 'Reviewed execution summaries by method, body, configuration and protocol. Optional hash checking verifies local anchors; it does not rerun physics or probe current runtime availability.',
        'collections_must_not_be_added': True, 'methods': methods,
    }
    if include_reviewed_extensions:
        result['reviewed_extensions'] = ['supermimic_paired_horizons', 't1_common_flat_development', 'g1_common_flat_development']
        # Compare to an immutable pre-extension snapshot, never the output being
        # overwritten. Repeated generation therefore preserves refresh history.
        read,_=verified_reader(root)
        baseline_path=CATALOG_REVIEW+'packaged_execution_records_before.json'
        packaged=read(baseline_path,BASELINE_SHA256)
        proof_path=CATALOG_REVIEW+'ROOT_SOURCE_REFRESH_ACCEPTANCE.json'
        proof=read(proof_path)
        refresh=proof['source_refresh']
        expected_refresh={'path':TERRAIN+'PAPER_EVIDENCE.json',
            'packaged_sha256':'6adddd8a36ab8504cf80d4c74abb20f9f325e8122385a23acdcba8a1e1136402',
            'current_sha256':'a0953d5022e4677f35b8b05f3080aed21435e19cd7f298bbd0b2079cc16f191f'}
        if proof.get('accepted') is not True or refresh!=expected_refresh or proof.get('raw_members_rehashed')!=198:
            raise ValueError('Terrain refresh lacks exact root acceptance')
        refresh_matches=(anchor(refresh['path'])['sha256']==refresh['current_sha256'])
        by_id={r['id']:r for r in terrain['rows']}
        if len(proof['trials'])!=6 or {r['id'] for r in proof['trials']}!=set(by_id):
            raise ValueError('Terrain refresh trial coverage mismatch')
        for row in proof['trials']:
            read(TERRAIN+'qualification/'+row['id']+'.qualification.json',row['unchanged_packaged_qualification_sha256'])
            if row['raw_identities_match'] is not True or (refresh_matches and any(abs(by_id[row['id']][k]-v)>1e-12 for k,v in row['current_compact_measurements_recomputed'].items())):
                raise ValueError('Terrain refresh compact measurements mismatch')
        result['source_snapshot']={'baseline':anchor(baseline_path),
            'accepted_refreshes':([dict(refresh,acceptance=anchor(proof_path),
                original_summary_preimage_available=proof['original_summary_preimage_available'])] if refresh_matches else [])}
        old = {(m['id'], c['id']):c for m in packaged['methods'] for c in m['cohorts']}
        drift = []
        for method in methods:
            for cohort in method['cohorts']:
                prior = old.get((method['id'],cohort['id']))
                if prior is None:
                    continue
                prior_anchors = {a['path']:a['sha256'] for a in prior['evidence']}
                changes = [dict(path=a['path'],packaged_sha256=prior_anchors[a['path']],
                                current_sha256=a['sha256']) for a in cohort['evidence']
                           if a['path'] in prior_anchors and a['sha256'] != prior_anchors[a['path']]]
                if changes:
                    accepted_change=(changes==[expected_refresh])
                    cohort['source_identity_status'] = 'accepted_source_refresh' if accepted_change else 'unaccepted_source_identity_drift'
                    cohort['source_identity_drift'] = changes
                    if accepted_change:
                        cohort['evidence'] += [anchor(baseline_path),anchor(proof_path)]
                    else:
                        drift.append(dict(method=method['id'],cohort=cohort['id'],
                                          status='unaccepted_source_identity_drift',anchors=changes))
        result['source_identity_drift_requires_review'] = drift
        if drift:result['candidate_status']='requires_source_identity_review_before_packaging'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', required=True, type=Path)
    parser.add_argument('--as-of', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--include-reviewed-extensions', action='store_true',
                        help='Include accepted paired horizons and shared-flat T1/G1 development cohorts; default keeps the legacy cohort selection')
    args = parser.parse_args()
    result = build(args.evidence_root.resolve(), args.as_of,
                   include_reviewed_extensions=args.include_reviewed_extensions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Explicit LF bytes keep the snapshot identical on Windows and Linux.
    args.output.write_bytes((json.dumps(result, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print(f'Wrote {len(result["methods"])} method execution records to {args.output}')


if __name__ == '__main__':
    main()
