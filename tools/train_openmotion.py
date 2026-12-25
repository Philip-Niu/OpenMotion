#!/usr/bin/env python3
"""Register OpenMotion training tasks and hand over to mjlab's trainer.

Registers both the per-biped velocity tasks and the G1 hard-course terrain task,
then delegates to mjlab's own entry point so its guards still apply.

Examples:

    python tools/train_openmotion.py --list
    python tools/train_openmotion.py "OpenMotion-G1-HardCourse" \\
        --env.scene.num-envs=4096 --agent.max-iterations=15000 \\
        --agent.logger=tensorboard --agent.run-name=g1_hard_cont \\
        --agent.resume=True --agent.load-run=<run dir> \\
        --agent.load-checkpoint=model_3000.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from openmotion.training.mjlab_biped import BIPEDS, register_biped_tasks
    from openmotion.training.mjlab_course_terrain import register_g1_hard_course_task

    registered: list[str] = []
    try:
        registered.append(register_g1_hard_course_task())
    except Exception as exc:  # noqa: BLE001
        print(f'[WARN] hard-course terrain task: {type(exc).__name__}: {exc}', flush=True)
    try:
        # Same feature mix with a larger flat share: velocity tracking degrades as
        # the flat share falls (0.537 on flat only, 0.633 on stock rough, 1.537 on
        # the 8 % mix), so this variant keeps command tracking rewarded.
        registered.append(register_g1_hard_course_task(
            'OpenMotion-G1-HardCourse-Balanced', flat_proportion=0.35))
    except Exception as exc:  # noqa: BLE001
        print(f'[WARN] balanced hard-course task: {type(exc).__name__}: {exc}', flush=True)
    for spec in BIPEDS.values():
        try:
            registered += register_biped_tasks(spec, ROOT)
        except Exception as exc:  # noqa: BLE001 - one bad body must not block the others
            print(f'[WARN] {spec.key}: {type(exc).__name__}: {exc}', flush=True)
    print('registered OpenMotion tasks:', registered, flush=True)

    if len(sys.argv) > 1 and sys.argv[1] in ('--list', 'list'):
        return

    from mjlab.scripts.train import main as mjlab_main
    mjlab_main()


if __name__ == '__main__':
    main()
