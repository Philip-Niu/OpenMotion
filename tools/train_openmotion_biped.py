#!/usr/bin/env python3
"""Train an OpenMotion biped terrain policy with mjlab, without Isaac Sim.

Registers the OpenMotion biped tasks (see ``openmotion/training/mjlab_biped.py``)
and then hands over to mjlab's own training entry point, so every guard mjlab
applies to its built-in tasks also applies here.

Example:

    python tools/train_openmotion_biped.py "OpenMotion-Booster T1-Rough" \\
        --env.scene.num-envs=4096 --agent.max-iterations=3000 \\
        --agent.logger=tensorboard --agent.run-name=t1_rough_4096
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from openmotion.training.mjlab_biped import BIPEDS, register_biped_tasks

    registered: list[str] = []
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
