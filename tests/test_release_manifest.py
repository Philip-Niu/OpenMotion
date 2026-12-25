"""Source inventories must be portable, bounded and preserve contributor code."""
import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / 'tools/build_release_manifest.py'
spec = importlib.util.spec_from_file_location('release_manifest_under_test', MODULE_PATH)
manifest_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest_tool)


def put(root, name, content=b'fixture'):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_inventory_keeps_source_data_and_excludes_generated_private_assets(tmp_path):
    retained = {
        'README.md', 'pyproject.toml', 'openmotion/runtime.py',
        'openmotion/catalog/robots.json', 'openmotion/py.typed',
        'docs/private_adapter.md', 'docs/rebuild-guide.md',
        'tools/rebuild_manifest.sh', 'tests/test_private_controller.py',
        'examples/general/config.yaml', *manifest_tool.SOURCE_EXAMPLE_FILES,
    }
    excluded = {
        '.quality/wheel_run.json', 'build/lib/openmotion/runtime.py',
        'dist/openmotion.whl', 'openmotion.egg-info/PKG-INFO',
        '.pytest_cache/README.md', 'openmotion/__pycache__/module.pyc',
        'openmotion/plugin.egg-info/metadata.json', 'docs/.private/notes.md',
        'docs/secrets/token.txt', 'docs/Secrets/hidden.json', 'examples/credentials.json',
        'docs/CREDENTIALS.JSON', 'docs/.env',
        'openmotion/weights/policy.onnx', 'examples/third_party/robot.xml',
        'examples/meshes/robot.stl', 'docs/unlicensed.png',
        'outputs/report.json', 'unreviewed/data.json',
        'PACKAGE_MANIFEST_v04_preview.json',
    }
    for name in retained | excluded:
        put(tmp_path, name)
    result = manifest_tool.build(tmp_path)
    assert {r['path'] for r in result['files']} == retained
    assert result['root'] == '.'
    assert result['public_release'] is result['redistribution_authorized'] is False
    assert result['excluded_local_artifact_sizes']['.quality'] == {'files': 1, 'bytes': 7}
    assert all(len(r['sha256']) == 64 for r in result['files'])


def test_output_manifest_is_not_self_hashed_and_text_size_is_bounded(tmp_path, monkeypatch):
    keep = put(tmp_path, 'docs/source.json', b'{}')
    output = put(tmp_path, 'docs/custom_inventory.json', b'{}')
    put(tmp_path, 'docs/oversized.json', b'x' * 17)
    monkeypatch.setattr(manifest_tool, 'MAX_TEXT_BYTES', 16)
    result = manifest_tool.build(tmp_path, output)
    assert [r['path'] for r in result['files']] == ['docs/source.json']
    assert result['files'][0]['sha256'] == manifest_tool.sha256(keep)


def test_existing_checkout_contributor_scripts_and_synthetic_models_are_retained():
    root = MODULE_PATH.parents[1]
    result = manifest_tool.build(root)
    paths = {r['path'] for r in result['files']}
    expected_shell = {p.relative_to(root).as_posix() for p in (root / 'tools').glob('*.sh')}
    assert expected_shell <= paths
    assert manifest_tool.SOURCE_EXAMPLE_FILES <= paths
    assert all(not (set(Path(p).parts) & {'.quality', 'build', 'dist', '__pycache__'}) for p in paths)
