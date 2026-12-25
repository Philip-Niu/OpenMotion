"""Release-audit unit tests use synthetic temporary files, not historical evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path


def _load():
    path = Path(__file__).parents[1] / 'tools/audit_release_bundle.py'
    spec = importlib.util.spec_from_file_location('openmotion_release_audit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(root):
    tool = _load()
    for name in tool.REQUIRED_FILES:
        if name == 'PACKAGE_MANIFEST_v04_preview.json':
            continue
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic unit fixture only', encoding='utf8')
    values = {
        'evidence/platform_surface_audit.json': {'status': 'passed'},
        'evidence/program_matrix_v1.json': {'schema': 'openmotion.program_matrix.v1',
            'benchmark_claim': False, 'showcase_projection': {'is_project_boundary': False}},
        'evidence/clean_install_smoke_v04.json': {'status': 'passed'},
    }
    for name, value in values.items():
        (root / name).write_text(json.dumps(value), encoding='utf8')
    (root / 'START_HERE.html').write_text('synthetic unit fixture links: ' + ' '.join([
        'evidence/program_matrix_v1.json', 'evidence/clean_install_smoke_v04.json',
        'openmotion/catalog/program_contract_v1.json']), encoding='utf8')
    files = [{'path': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size,
              'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(root.rglob('*')) if p.is_file()]
    manifest = {'files': files, 'file_count': len(files), 'total_bytes': sum(p['bytes'] for p in files),
                'public_release': False, 'release_status': 'synthetic_fixture_only'}
    (root / 'PACKAGE_MANIFEST_v04_preview.json').write_text(json.dumps(manifest), encoding='utf8')
    return tool


def test_synthetic_complete_bundle_checks_hashes_without_benchmark_claim(tmp_path):
    tool = _fixture(tmp_path)
    report = tool.audit(tmp_path)
    assert report['status'] == 'passed'
    assert report['benchmark_claim'] is False
    assert report['manifest']['missing'] == report['manifest']['mismatched'] == 0
    assert report['clean_install_status'] == 'passed'
    assert report['public_release'] is False


def test_tampered_bundle_is_failed(tmp_path):
    tool = _fixture(tmp_path)
    (tmp_path / 'README.md').write_text('changed', encoding='utf8')
    report = tool.audit(tmp_path)
    assert report['status'] == 'failed'
    assert report['manifest']['mismatched'] == 1


def test_missing_historical_smoke_is_reported_missing(tmp_path):
    tool = _fixture(tmp_path)
    (tmp_path / 'evidence/clean_install_smoke_v04.json').unlink()
    report = tool.audit(tmp_path)
    assert report['status'] == 'unavailable'
    assert report['clean_install_status'] == 'missing'
    assert report['manifest']['missing'] == 1
    assert report['input_status']['evidence/clean_install_smoke_v04.json'] == 'missing'


def test_missing_manifest_is_unavailable_without_skip(tmp_path):
    report = _load().audit(tmp_path)
    assert report['status'] == 'unavailable'
    assert report['input_status']['PACKAGE_MANIFEST_v04_preview.json'] == 'missing'
    assert report['benchmark_claim'] is False


def test_malformed_manifest_is_reported_unavailable(tmp_path):
    tool = _fixture(tmp_path)
    (tmp_path / 'PACKAGE_MANIFEST_v04_preview.json').write_text('{invalid', encoding='utf8')
    report = tool.audit(tmp_path)
    assert report['status'] == 'unavailable'
    assert report['input_status']['PACKAGE_MANIFEST_v04_preview.json'] == 'unavailable'
