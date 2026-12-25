"""Safe proposal mode must not import runtime or start training."""
import json,subprocess,sys
from pathlib import Path

def test_next_stage_defaults_to_print_only():
    script=Path(__file__).resolve().parents[1]/"tools/train_supermimic_next_stage.py"
    result=subprocess.run([sys.executable,str(script),"--arm","A"],capture_output=True,text=True,check=True)
    plan=json.loads(result.stdout)
    assert plan["status"]=="authorized bounded development contrast; print-only unless --execute"
    assert plan["wm"]["horizon"]==4 and plan["policy"]["horizon"]==8
    assert "Warp" not in result.stderr


def test_eval_rejects_formal_pool_before_loading_runtime(tmp_path):
    script=Path(__file__).resolve().parents[1]/"tools/evaluate_supermimic_actor.py"
    for seed in (77001,77002,77050):
        result=subprocess.run([sys.executable,str(script),"--checkpoint","missing","--motion","missing","--output",str(tmp_path/str(seed)),"--seeds",str(seed)],capture_output=True,text=True)
        assert result.returncode!=0
        assert "AssertionError" in result.stderr
        assert "Warp" not in result.stderr


def test_arm_b_changes_only_horizon_and_identifier_in_plan():
    script=Path(__file__).resolve().parents[1]/"tools/train_supermimic_next_stage.py"
    plans=[json.loads(subprocess.run([sys.executable,str(script),"--arm",arm],capture_output=True,text=True,check=True).stdout) for arm in ("A","B")]
    assert plans[0].pop("arm")=="A" and plans[1].pop("arm")=="B"
    assert plans[0]["wm"].pop("horizon")==4 and plans[1]["wm"].pop("horizon")==8
    assert plans[0]==plans[1]
