"""Unit tests for openmotion.recipes and the ``openmotion recipes`` CLI command."""
from __future__ import annotations

import json
import pytest

from openmotion.cli import main
from openmotion.recipes import RECIPE_SCHEMA, get_recipe, list_recipes, validate_recipe


def test_list_and_get_reference_recipes():
    recipes = list_recipes()
    ids = {r["id"] for r in recipes}
    assert "openmotion_locomotion_ref_v1" in ids
    assert "openmotion_supermimic_ref_v1" in ids

    sm = get_recipe("openmotion_supermimic_ref_v1")
    assert sm["schema"] == RECIPE_SCHEMA
    assert sm["hyperparameters"]["policy_horizon"] == 32
    assert sm["known_limitations"]

    loco = get_recipe("openmotion_locomotion_ref_v1")
    assert loco["hyperparameters"]["total_env_steps"] == 98304000
    assert loco["verified_metrics"]["flat__height_aware_heldout_survival"] == 0.975


def test_validate_recipe_catches_missing_fields():
    errs = validate_recipe({"schema": "wrong"})
    assert any("unexpected schema" in e for e in errs)
    assert any("missing required field" in e for e in errs)


def test_cli_recipes_json(capsys):
    rc = main(["recipes", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 2

    rc2 = main(["recipes", "openmotion_locomotion_ref_v1", "--json"])
    assert rc2 == 0
    one = json.loads(capsys.readouterr().out)
    assert one["id"] == "openmotion_locomotion_ref_v1"


def test_unknown_recipe_raises():
    with pytest.raises(KeyError):
        get_recipe("nonexistent_recipe_id")


def test_bundled_wheel_recipes_and_top_level_exports():
    from pathlib import Path
    import openmotion
    import openmotion.recipes as rec_mod

    bundled = Path(rec_mod.__file__).resolve().parent / "catalog" / "recipes"
    assert bundled.is_dir()
    bundled_names = sorted(p.name for p in bundled.glob("*.json"))
    assert "openmotion_locomotion_ref.json" in bundled_names
    assert "openmotion_supermimic_ref.json" in bundled_names
    assert openmotion.list_recipes() == list_recipes()
    assert openmotion.get_recipe("openmotion_locomotion_ref_v1")["id"] == "openmotion_locomotion_ref_v1"
