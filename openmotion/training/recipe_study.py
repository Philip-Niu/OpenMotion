"""Proposed G1 recipe factorial. Configuration preparation never starts simulation."""
from __future__ import annotations
import enum
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path


def canonical(value):
    if dataclasses.is_dataclass(value):
        return {f.name: canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (tuple, list)):
        return [canonical(v) for v in value]
    if isinstance(value, enum.Enum):
        return {'enum': type(value).__module__ + ':' + type(value).__qualname__, 'value': canonical(value.value)}
    if isinstance(value, slice):
        return {'slice': [value.start, value.stop, value.step]}
    if isinstance(value, (set, frozenset)):
        return sorted(canonical(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return {'callable': value.__module__ + ':' + value.__qualname__}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported resolved configuration value: {type(value)}')


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def masked_height_scan(env, sensor_name, **kwargs):
    """Same shape/computation as measured scan, but zero terrain information."""
    from mjlab.envs import mdp
    scan = mdp.height_scan(env, sensor_name=sensor_name, **kwargs)
    return scan.new_zeros(scan.shape)


def build_configs(terrain, perception, seed, spec):
    from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
    from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
    from mjlab.terrains.config import flat
    if terrain not in ('flat', 'mixed') or perception not in ('blind', 'height_aware'):
        raise ValueError('Unknown factorial cell')
    # Always use training configuration: play=True changes commands/termination.
    env = unitree_g1_rough_env_cfg(play=False)
    env.seed = seed
    env.scene.num_envs = spec['num_envs']
    assert env.scene.terrain.terrain_generator is not None
    if terrain == 'flat':
        # Keep generated terrain, bounds, curriculum and sensors; only replace family.
        env.scene.terrain.terrain_generator.sub_terrains = {'flat': flat(proportion=1.0)}
    # Both groups use identical scan shape, scale and normalization/noise rules.
    # Noise is disabled for this term in BOTH groups, so blind is exactly zero.
    actor_scan = env.observations['actor'].terms['height_scan']
    actor_scan.noise = None
    if perception == 'blind':
        actor_scan.func = masked_height_scan
    agent = unitree_g1_ppo_runner_cfg()
    agent.seed = seed
    agent.experiment_name = 'openmotion_recipe_g1_v1'
    agent.run_name = f'{terrain}__{perception}__seed{seed}'
    # The installed rsl_rl requires wandb>=0.19 but the environment's wandb/pydantic
    # pair rejects WandbSummaryWriter's settings. Logging backend is not a study
    # factor; TensorBoard keeps local, dependency-free scalar logs for every cell.
    agent.logger = 'tensorboard'
    steps_per_iteration = env.scene.num_envs * agent.num_steps_per_env
    # Round UP, record actual budget. All cells use the exact same iteration count.
    agent.max_iterations = math.ceil(spec['proposed_env_steps'] / steps_per_iteration)
    agent.resume = False
    return env, agent


def diff_paths(left, right, prefix=''):
    if type(left) is not type(right):
        return [prefix]
    if isinstance(left, dict):
        out = []
        for key in sorted(set(left) | set(right)):
            path = f'{prefix}.{key}' if prefix else key
            out.extend([path] if key not in left or key not in right else diff_paths(left[key], right[key], path))
        return out
    if isinstance(left, list):
        if len(left) != len(right):
            return [prefix]
        return [p for i, (a, b) in enumerate(zip(left, right)) for p in diff_paths(a, b, f'{prefix}[{i}]')]
    return [] if left == right else [prefix]


def model_contract(env, output):
    """CPU compile of the very same learner EntityCfg, including its actuators."""
    import mujoco
    entity = env.scene.entities['robot'].build()
    model = entity.spec.compile()
    xml = entity.spec.to_xml()
    (output / 'learner_robot.xml').write_text(xml, encoding='utf-8')
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    actuators = [{'name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i),
                 'trnid': model.actuator_trnid[i].tolist(), 'gear': model.actuator_gear[i].tolist(),
                 'gainprm': model.actuator_gainprm[i].tolist(), 'biasprm': model.actuator_biasprm[i].tolist(),
                 'ctrlrange': model.actuator_ctrlrange[i].tolist(), 'forcerange': model.actuator_forcerange[i].tolist()}
                for i in range(model.nu)]
    return {'status': 'same learner entity CPU-compiled; runtime deployment parity still required',
            'xml_sha256': hashlib.sha256(xml.encode()).hexdigest(), 'joints': joints,
            'nq': model.nq, 'nv': model.nv, 'nu': model.nu, 'actuators': actuators,
            'entity_cfg_sha256': digest(env.scene.entities['robot']),
            'actions': canonical(env.actions), 'physics': canonical(env.sim), 'decimation': env.decimation,
            'evaluation_contract': 'Rebuild build_configs for the same recipe; load its trained checkpoint, normalization and action mapping. Never substitute native Playground weights.',
            'required_qualification': ['checkpoint provenance and architecture binding', 'observation/action tensor order and normalization parity', 'one-step learner/deployment action parity', 'matched actuator gain/bias/force/clock checks', 'validation before untouched test']}


def dependency_bindings():
    from mjlab.tasks.velocity.config.g1 import env_cfgs, rl_cfg
    from mjlab.tasks.velocity import velocity_env_cfg
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants
    modules = [env_cfgs, rl_cfg, velocity_env_cfg, g1_constants]
    return {m.__name__: hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest() for m in modules}


def prepare(spec_path, output):
    spec_path, output = Path(spec_path), Path(output)
    spec = json.loads(spec_path.read_text(encoding='utf-8-sig'))
    seed_sets = [set(spec[k]) for k in ('training_seeds', 'validation_seeds', 'test_seeds', 'excluded_seen_test_seeds')]
    assert all(not a & b for i, a in enumerate(seed_sets) for b in seed_sets[i+1:]), 'Seed leakage'
    output.mkdir(parents=True, exist_ok=True)
    configs, runs, objects = {}, [], {}
    for terrain in spec['factors']['terrain']:
        for perception in spec['factors']['perception']:
            cell = f'{terrain}__{perception}'
            env, agent = build_configs(terrain, perception, spec['training_seeds'][0], spec)
            objects[cell] = (env, agent)
            configs[cell] = canonical({'env': env, 'agent': agent})
            (output / f'{cell}.resolved.json').write_text(json.dumps(configs[cell], indent=2), encoding='utf-8')
            for seed in spec['training_seeds']:
                runs.append({'cell': cell, 'seed': seed, 'status': 'untrained', 'task_id': f'OpenMotion-Recipe-{terrain}-{perception}',
                             'env_steps': agent.max_iterations * env.scene.num_envs * agent.num_steps_per_env,
                             'iterations': agent.max_iterations})
    base = configs['flat__blind']
    diffs = {cell: diff_paths(base, value) for cell, value in configs.items()}
    allowed = ('env.scene.terrain.terrain_generator.sub_terrains', 'env.observations.actor.terms.height_scan.func', 'agent.run_name')
    unexpected = {c: [p for p in paths if not any(p.startswith(a) for a in allowed)] for c, paths in diffs.items()}
    assert not any(unexpected.values()), unexpected
    env, agent = objects['flat__blind']
    contract = model_contract(env, output)
    (output / 'learner_contract.json').write_text(json.dumps(contract, indent=2), encoding='utf-8')
    manifest = {'schema': 'openmotion.recipe_study_preparation.v1', 'status': spec['status'],
                'trained': False, 'spec': spec, 'spec_sha256': digest(spec),
                'resolved_sha256': {c: digest(v) for c, v in configs.items()}, 'factor_diffs': diffs,
                'factor_isolation_passed': True, 'runs': runs,
                'dependency_source_sha256': dependency_bindings(),
                'contract_sha256': digest(contract), 'mjlab_version': importlib.metadata.version('mjlab'),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'actor_capacity': 'Identical input shape and hidden layers; blind scan is zero; scan noise disabled equally',
                'critic_privilege': 'Unchanged real height_scan and stock privileged terms across all four cells',
                'launch_gate': 'Proposed only. Throughput pilot and main review required before explicit launch; busy GPU refused unless explicit override.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest



