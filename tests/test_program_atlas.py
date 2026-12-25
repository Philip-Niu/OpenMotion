import pytest
from pathlib import Path

from tools.build_program_atlas import build_atlas


ROOT = Path(__file__).resolve().parents[1]


def test_program_atlas_is_project_level_and_offline(synthetic_release_tree):
    page = build_atlas(synthetic_release_tree)
    assert "algorithm × body × task × information privilege × evidence" in page
    assert "biped_10x10" in page
    assert "is_project_boundary" not in page  # implementation detail stays in JSON
    assert "No benchmark claim is currently published." in page
    assert "whole_body_contact" in page
    assert "synthetic_curated" in page and "synthetic_pending" in page
    assert "https://" not in page



def test_atlas_does_not_render_missing_historical_evidence_as_a_pass(synthetic_release_tree):
    (synthetic_release_tree / 'evidence/index_v05.json').unlink()
    with pytest.raises(FileNotFoundError, match='index_v05.json'):
        build_atlas(synthetic_release_tree)
