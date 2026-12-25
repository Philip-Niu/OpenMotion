"""Native adapter metadata must import before optional asset discovery."""
import dataclasses


def test_native_adapters_import_without_assets():
    from openmotion.policies import playground, agile
    assert dataclasses.is_dataclass(playground._Policy)
    assert playground._SPECS['unitree_g1'].actions == 29
    assert callable(agile.AgileController)


def test_playground_asset_layouts_are_explicit(tmp_path):
    from openmotion.policies.playground import _external_root
    assert _external_root(tmp_path) == tmp_path / '../03_ecosystem/external'
    (tmp_path / 'external').mkdir()
    assert _external_root(tmp_path) == tmp_path / 'external'
