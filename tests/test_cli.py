"""Contracts for the OpenMotion command line entry points.

The CLI is the framework's front door, so these tests pin the command surface, the
discovery shapes and the dry-run behaviour that keeps the CLI usable without a GPU.
"""
import json

import pytest

from openmotion.cli import main
from openmotion.discovery import KINDS, list_layer
from openmotion.zoo import build_zoo, render_markdown, write_zoo
from openmotion.bench.cohort_contract import audit_cohort_manifest

ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]


def _valid_manifest():
    digest = '0' * 64
    return {
        'schema_version': 1,
        'cohort_id': 'test-cohort',
        'body_id': 'unitree_g1_mjlab',
        'body_profile': 'g1-v1',
        'controller_key': 'test_controller',
        'controller_revision': 'r1',
        'task_id': 'L01',
        'task_version': 'v3',
        'horizon_s': 30,
        'seeds': [1000, 1001],
        'status': 'executed',
        'evidence_state': 'pending_verification',
        'evidence': {
            'protocol_sha256': digest,
            'source_snapshot_sha256': digest,
            'task_geometry_sha256': digest,
        },
        'results': {
            'requested': 2, 'executed': 2, 'completed': 2,
            'success': 0, 'failure': 2, 'timeout': 0,
            'unsupported': 0, 'errors': 0,
        },
    }


def test_doctor_reports_dependencies_and_framework_counts(capsys):
    assert main(['doctor']) in (0, 1)
    output = capsys.readouterr().out
    assert 'numpy' in output and 'mujoco' in output
    assert 'framework:' in output


def test_manifest_contract_accepts_accounted_pending_cohort():
    report = audit_cohort_manifest(_valid_manifest())
    assert report['status'] == 'passed'
    assert report['normalized']['seeds'] == [1000, 1001]


def test_manifest_contract_accepts_level_trial_accounting():
    manifest = _valid_manifest()
    manifest['levels'] = ['L01', 'L02']
    manifest['results'] = {
        'unit': 'level_trial', 'requested': 4, 'executed': 4,
        'completed': 4, 'success': 1, 'failure': 3,
        'timeout': 0, 'unsupported': 0, 'errors': 0,
    }
    report = audit_cohort_manifest(manifest)
    assert report['status'] == 'passed'
    assert report['normalized']['accounting_unit'] == 'level_trial'


def test_manifest_contract_rejects_legacy_state_label():
    manifest = _valid_manifest()
    manifest['evidence_state'] = 'measurement'
    report = audit_cohort_manifest(manifest)
    assert report['status'] == 'failed'
    assert any('canonical state IDs' in error for error in report['errors'])


def test_validate_command_reads_manifest(tmp_path, capsys):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(_valid_manifest()), encoding='utf8')
    assert main(['validate', str(manifest)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'passed'


def test_status_is_a_gpu_free_dry_run(capsys):
    assert main(['status']) == 0
    assert 'build_current_status.py' in capsys.readouterr().out


def test_evidence_index_is_a_source_checkout_dry_run(capsys):
    assert main(['evidence-index']) == 0
    output = capsys.readouterr().out
    assert 'build_evidence_index.py' in output


def test_coverage_is_a_source_checkout_dry_run(capsys):
    assert main(['coverage']) == 0
    output = capsys.readouterr().out
    assert 'build_coverage_graph.py' in output


def test_platform_audit_is_a_source_checkout_dry_run(capsys):
    assert main(['platform-audit']) == 0
    output = capsys.readouterr().out
    assert 'audit_platform_surface.py' in output


def test_program_matrix_is_a_source_checkout_dry_run(capsys):
    assert main(['program-matrix']) == 0
    output = capsys.readouterr().out
    assert 'build_program_matrix.py' in output


def test_release_audit_is_a_source_checkout_dry_run(capsys):
    assert main(['release-audit']) == 0
    output = capsys.readouterr().out
    assert 'audit_release_bundle.py' in output


def test_program_matrix_preserves_project_scope(synthetic_release_tree):
    from tools.build_program_matrix import build
    matrix = build(synthetic_release_tree)
    assert matrix['schema'] == 'openmotion.program_matrix.v1'
    assert matrix['benchmark_claim'] is False
    assert matrix['showcase_projection']['is_project_boundary'] is False
    assert matrix['counts']['robot_profiles'] == 2
    assert matrix['counts']['algorithm_records'] == 3
    assert matrix['counts']['benchmark_eligible_cohorts'] == 0
    assert len(matrix['views']['evidence']['realizations']) == 2


def test_coverage_graph_keeps_catalog_and_evidence_separate(synthetic_release_tree):
    from tools.build_coverage_graph import build_graph
    graph = build_graph(synthetic_release_tree)
    assert graph['schema'] == 'openmotion.coverage_graph.v1'
    assert graph['summary']['catalog_bodies'] == 2
    assert graph['summary']['catalog_algorithms'] == 3
    assert graph['summary']['benchmark_eligible_cohorts'] == 0
    assert all(edge['state'] != 'benchmark' or edge['benchmark_eligible']
               for edge in graph['edges']['realizes'])


def test_doctor_json_marks_required_and_optional_modules(capsys):
    code = main(['doctor', '--json'])
    report = json.loads(capsys.readouterr().out)
    required = {check['module']: check for check in report['checks'] if check['required']}
    assert {'numpy', 'yaml', 'mujoco', 'onnxruntime', 'gymnasium'} <= set(required)
    assert code == int(any(check['status'] != 'ok' for check in required.values()))
    assert report['framework']['bodies'] > 0
    assert report['framework']['controllers'] > 0
    assert report['framework']['tasks'] > 0


def test_doctor_fails_for_missing_declared_environment_dependency(monkeypatch, capsys):
    import builtins

    original = builtins.__import__

    def without_gymnasium(name, *args, **kwargs):
        if name == 'gymnasium':
            raise ModuleNotFoundError('missing dependency fixture')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_gymnasium)
    assert main(['doctor', '--json']) == 1
    report = json.loads(capsys.readouterr().out)
    gymnasium = next(check for check in report['checks'] if check['module'] == 'gymnasium')
    assert gymnasium['required'] is True and gymnasium['status'] == 'missing'


def test_controllers_lists_executable_adapters(capsys):
    assert main(['controllers']) == 0
    output = capsys.readouterr().out
    for key in ('onnx', 'stand', 'cpg'):
        assert key in output


def test_catalog_still_supports_its_original_arguments(capsys):
    assert main(['catalog', 'algorithms', '--json']) == 0
    records = json.loads(capsys.readouterr().out)
    assert isinstance(records, list) and records
    assert main(['catalog', 'robots', '--json']) == 0
    robots = json.loads(capsys.readouterr().out)
    assert isinstance(robots, list) and robots
    first = robots[0]['id']
    assert main(['catalog', 'robots', '--id', first, '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    payload = payload[0] if isinstance(payload, list) else payload
    assert payload['id'] == first
    assert main(['catalog', 'robots', '--id', first]) == 0
    assert first in capsys.readouterr().out, 'the table form must still work'


@pytest.mark.parametrize('kind', KINDS)
def test_every_layer_lists_without_crashing(kind, capsys):
    assert main(['list', kind, '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['kind'] == kind
    assert payload['count'] == len(payload['entries'])
    assert isinstance(payload['notes'], list)


def test_list_rejects_an_unknown_layer():
    with pytest.raises(SystemExit):
        main(['list', 'not_a_layer'])


def test_task_listing_separates_runtime_from_protocol():
    entries = list_layer('tasks')
    statuses = {entry['status'] for entry in entries}
    assert 'benchmark_runtime' in statuses, 'at least the wired tasks must be listed'
    assert len(entries) >= 7


def test_training_listing_records_blocked_bodies_with_reasons():
    entries = list_layer('training')
    blocked = [entry for entry in entries if entry['status'] == 'blocked']
    assert blocked, 'bodies that cannot be trained must be listed, not omitted'
    for entry in blocked:
        assert entry.get('blocker'), f'{entry["id"]} is blocked without a reason'
    trainable = [entry for entry in entries if entry['status'] == 'trainable']
    assert trainable
    for entry in trainable:
        assert entry['gain_source'] in ('mjcf', 'controller', 'mjlab asset_zoo')
        assert entry['trunk_body']


def test_zoo_summary_is_internally_consistent():
    zoo = build_zoo(ROOT)
    summary = zoo['summary']
    assert summary['bodies_catalogued'] == len(zoo['bodies'])
    assert summary['controllers_executable'] == len(zoo['controllers'])
    assert summary['tasks_defined'] == len(zoo['tasks'])
    assert summary['bodies_trainable'] == sum(1 for entry in zoo['training']
                                              if entry['status'] == 'trainable')
    assert summary['cohorts_with_completed_runs'] <= summary['cohorts_recorded']
    assert summary['trials_completed'] == sum(entry['completed'] for entry in zoo['cohorts'])
    assert summary['trials_successful'] <= summary['trials_completed']
    if summary['trials_declared'] is not None:
        assert summary['cohorts_declaring_requested'] > 0


def test_zoo_markdown_states_the_coverage_versus_execution_distinction():
    markdown = render_markdown(build_zoo(ROOT))
    assert '# OpenMotion capability zoo' in markdown
    assert 'presented as a working controller' in markdown
    assert 'Coverage and execution are reported separately' in markdown
    assert '## Executable controllers' in markdown
    assert '## Terrain-policy training' in markdown
    assert '## Recorded cohorts' in markdown


def test_zoo_writes_both_artifacts(tmp_path):
    written = write_zoo(build_zoo(ROOT), tmp_path / 'zoo.json', tmp_path / 'zoo.md')
    assert set(written) == {'json', 'markdown'}
    payload = json.loads((tmp_path / 'zoo.json').read_text(encoding='utf8'))
    assert payload['schema'] == 1
    assert (tmp_path / 'zoo.md').read_text(encoding='utf8').startswith('# OpenMotion capability zoo')


def test_zoo_command_prints_or_writes(capsys, tmp_path):
    assert main(['zoo', '--json']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert 'summary' in payload and 'training' in payload
    assert main(['zoo', '--output', str(tmp_path)]) == 0
    assert (tmp_path / 'zoo.json').is_file() and (tmp_path / 'zoo.md').is_file()


def test_train_is_a_dry_run_by_default(capsys):
    assert main(['train', '--body', 'booster_t1', '--terrain', 'rough',
                 '--iterations', '10']) == 0
    output = capsys.readouterr().out
    assert 'OpenMotion-Booster T1-Rough' in output
    assert 'dry run' in output, 'the CLI must not start a GPU job without --execute'


def test_wheel_training_reports_checkout_requirement_before_backend_import(tmp_path, monkeypatch):
    import openmotion.cli as cli

    def backend_must_not_load(*args):
        pytest.fail('a wheel-only command imported the training backend')

    monkeypatch.setattr(cli, '_training_task_for', backend_must_not_load)
    with pytest.raises(SystemExit, match='source checkout'):
        main(['--root', str(tmp_path), 'train', '--body', 'booster_t1'])


def test_train_rejects_an_unknown_body():
    with pytest.raises(SystemExit):
        main(['train', '--body', 'not_a_body', '--terrain', 'rough'])


def test_train_selects_the_hard_course_task_for_g1(capsys):
    assert main(['train', '--body', 'unitree_g1', '--terrain', 'hard']) == 0
    output = capsys.readouterr().out
    assert 'OpenMotion-G1-HardCourse' in output
    assert '--env.scene.num-envs=4096' in output


def test_hardcourse_is_a_dry_run_and_passes_the_diagnostics(capsys):
    assert main(['hardcourse', '--policy', 'p.onnx', '--levels', '1,2',
                 '--zero-command', '--fake-linear-velocity', '0.5']) == 0
    output = capsys.readouterr().out
    assert 'run_mjlab_hard_course.py' in output
    assert '--zero-command' in output and '--fake-lin-vel=0.5' in output
    assert '--levels=1,2' in output


def test_source_only_commands_report_a_clear_error_when_tools_are_absent(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(['--root', str(tmp_path), 'matrix'])
    assert 'source checkout' in str(error.value)


@pytest.mark.parametrize('builder', ['matrix', 'coverage'])
def test_derived_views_reject_missing_evidence_instead_of_inventing_it(synthetic_release_tree, builder):
    from tools.build_program_matrix import build
    from tools.build_coverage_graph import build_graph
    (synthetic_release_tree / 'evidence/index_v05.json').unlink()
    with pytest.raises(FileNotFoundError, match='index_v05.json'):
        (build if builder == 'matrix' else build_graph)(synthetic_release_tree)
