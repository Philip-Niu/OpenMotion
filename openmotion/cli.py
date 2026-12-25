"""OpenMotion command line: one front door for every layer of the framework.

The framework has four kinds of work, and each has exactly one entry point here:

=========================  ==========================================================
Discovery                  ``catalog``, ``controllers``, ``list``, ``zoo``, ``doctor``
Frozen evaluation          ``run`` (declared YAML experiment)
Terrain-policy training    ``train`` (per body and terrain family)
Course evaluation          ``hardcourse`` (terrain-aware policy on the hard course)
Artifacts                  ``matrix``, ``site`` (derived evidence and offline pages)
Contract                   ``validate`` (manifest-only preflight)
Status                     ``status`` (current machine-evidence snapshot)
Evidence                   ``evidence-index`` (provenance index for cohort manifests)
Common task scoring        ``common-score`` (replay and score a recorded native trace)
Coverage                   ``coverage`` (platform-level coverage graph)
Programme matrix          ``program-matrix`` (derived project-wide release view)
Programme atlas           ``program-atlas`` (offline project-level navigation view)
Release audit             ``release-audit`` (lightweight bundle and provenance check)
Platform audit             ``platform-audit`` (catalog/protocol/evidence synchronization)
Matched audit              ``matched-audit`` (cross-body protocol/privilege comparison)
Protocol                   ``protocols`` (versioned benchmark identities and bindings)
Seed policy                ``seed-policies`` (reset/randomization semantics)
Domains                    ``domains`` (general-motion domain map and promotion states)
=========================  ==========================================================

Commands that need the training stack or a GPU print the exact command they would
run and only execute it with ``--execute``/``--run``, so the CLI stays usable on a
machine without those resources. Existing commands keep their behaviour.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

TERRAIN_CHOICES = ('rough', 'flat', 'hard')


def _root(args) -> Path:
    from openmotion.discovery import project_root
    return project_root(getattr(args, 'root', None))


def _tool_command(root: Path, tool: str, argv: list[str]) -> list[str]:
    script = root / 'tools' / tool
    if not script.is_file():
        raise SystemExit(f'{tool} is missing from {script.parent}; this command expects a '
                         f'source checkout of the repository')
    return [sys.executable, str(script), *argv]


def _dispatch(command: list[str], execute: bool, description: str) -> int:
    printable = subprocess.list2cmdline(command) if os.name == 'nt' else shlex.join(command)
    print(f'# {description}')
    print(printable, flush=True)
    if not execute:
        print('# dry run; add --execute to run it', flush=True)
        return 0
    return subprocess.call(command)


def _cmd_catalog(args) -> int:
    from openmotion.catalog import find, load_catalog
    records = [find(args.kind, args.id)] if args.id else load_catalog(args.kind)
    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
    else:
        for row in records:
            status = row.get('local_status', row.get('availability', 'catalog_only'))
            print(f"{row['id']:28s} {row['name']} [{status}]")
        print(f'{len(records)} entries; use controllers to list executable adapters.')
    return 0


def _cmd_methods(args) -> int:
    from openmotion.catalog.method_review import method_review
    try:
        report = method_review(args.scope, args.family, args.id, evidence_root=args.evidence_root)
    except (KeyError, ValueError, OSError) as exc:
        raise SystemExit(str(exc))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(report['scope'])
        for collection, rows in report['collections'].items():
            print(f"[{collection}]")
            for row in rows:
                ident = row.get('id', row.get('catalog_id'))
                print(f"{ident}: family={row.get('primary_family')} role={row.get('role')} stage={row.get('evidence_stage')}")
                print(f"  official_repository={row.get('official_repository')}")
                if 'openmotion_status' in row:
                    print(f"  catalog_status={row['openmotion_status']}")
                for cohort in row.get('cohorts', []):
                    tasks = ','.join(x['task'] for x in cohort.get('outcomes', []))
                    if 'training_seeds' in cohort:
                        units = (f"training_seeds={len(cohort['training_seeds'])} "
                                 f"evaluations={cohort['evaluation_count']} completed={cohort['completion_count']}")
                    else:
                        units = f"trials={cohort['trial_count']} initial_states={cohort['initial_states']}"
                    print(f"  {cohort['id']}: body={cohort['body']} {units} tasks={tasks or cohort['task_scope']}")
                    print(f"    evidence={cohort['evidence_integrity']}; runtime={row['local_runtime_availability']}")
    checked = [cohort for row in report['collections'].get('execution', []) for cohort in row['cohorts']]
    return 1 if args.evidence_root is not None and any(c['evidence_integrity'] != 'matched' for c in checked) else 0


def _cmd_recipes(args) -> int:
    from openmotion.recipes import get_recipe, list_recipes
    root = _root(args)
    if args.id:
        try:
            record = get_recipe(args.id, root=root)
        except KeyError as exc:
            raise SystemExit(str(exc))
        if args.json:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            print(f"{record['id']}: {record['name']}")
            print(f"  generation={record['generation']} family={record['control_family']} body={record['target_body']} status={record['status']}")
            print(f"  hyperparameters={json.dumps(record['hyperparameters'], ensure_ascii=False)}")
            print(f"  verified_metrics={json.dumps(record['verified_metrics'], ensure_ascii=False)}")
        return 0
    records = list_recipes(root=root)
    if args.json:
        print(json.dumps({'count': len(records), 'recipes': records}, ensure_ascii=False, indent=2))
    else:
        for row in records:
            print(f"{row['id']:30s} {row['generation']:36s} [{row['status']}] {row['name']}")
        print(f'{len(records)} reference recipes')
    return 0


def _cmd_controllers(args) -> int:
    from openmotion.discovery import list_controllers
    for entry in list_controllers():
        print(f"{entry['id']:16s} {entry['name']} [{entry.get('implementation', '')}]")
    return 0


def _cmd_result_check(args) -> int:
    from openmotion.bench.external_results import summarize_external_results
    records, input_errors = [], []
    for name in args.records:
        try:
            records.append(json.loads(Path(name).read_text(encoding='utf-8-sig')))
        except (OSError, ValueError) as exc:
            records.append(None)
            input_errors.append({'path': name, 'error': str(exc)})
    report = summarize_external_results(records, args.trace_root)
    report['inputs'] = args.records
    report['input_errors'] = input_errors
    raw = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(raw+'\n', encoding='utf8')
    print(raw)
    return 1 if report['invalid_records'] else 0


def _cmd_common_score(args) -> int:
    from openmotion.bench.score_cli import score_trace
    try:
        destination = Path(args.output) if args.output else None
        if destination is not None:
            if destination.suffix.lower() != '.json':
                raise ValueError('--output must be a new .json file')
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f'output already exists: {destination}')
        report, status = score_trace(args.trace, args.task, args.height,
                                     command_mps=args.command_mps,
                                     require_success=args.require_success)
        raw = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('x', encoding='utf-8') as stream:
                stream.write(raw+'\n')
    except (OSError, ValueError) as exc:
        print(f'common-score: {exc}', file=sys.stderr)
        return 2
    print(raw)
    return status


def _cmd_protocols(args) -> int:
    """Print the frozen protocol registry without touching a simulator."""
    from openmotion.bench.protocol_registry import protocol_manifest, validate_protocol_binding
    manifest = protocol_manifest()
    if args.task:
        command = {}
        for item in args.command:
            if '=' not in item:
                raise SystemExit(f"--command expects FIELD=VALUE, got {item!r}")
            key, raw = item.split('=', 1)
            try:
                value = float(raw)
            except ValueError:
                value = raw
            command[key] = value
        report = validate_protocol_binding(args.task, capabilities=args.capability,
                                           command=command, horizon_s=args.horizon)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['status'] == 'passed' else 1
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    print(f"registry {manifest['registry_sha256']}")
    for row in manifest['protocols']:
        print(f"{row['task_id']:20s} {row['protocol_sha256']} [{row['status']}]")
    return 0


def _cmd_seed_policies(args) -> int:
    """Print the reset-seed policy registry without touching a simulator."""
    from openmotion.bench.seed_policy import (
        get_seed_policy, seed_policy_digest, seed_policy_manifest,
    )
    if args.policy:
        policy = get_seed_policy(args.policy)
        report = dict(policy, policy_id=args.policy, policy_sha256=seed_policy_digest(policy))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    manifest = seed_policy_manifest()
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    print(f"registry {manifest['registry_sha256']}")
    for row in manifest["policies"]:
        print(f"{row['id']:24s} {row['policy_sha256']} [{row['status']}] {row['mode']}")
    return 0


def _cmd_domains(args) -> int:
    """Print the general-motion expansion map without starting a simulator."""
    from openmotion.catalog import load_motion_domains
    manifest = load_motion_domains()
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    print(f"{manifest['schema']} — {manifest['purpose']}")
    for row in manifest['domains']:
        tracks = ', '.join(row.get('task_tracks', []))
        print(f"{row['id']:32s} [{row['status']}] {tracks}")
    print(f"{len(manifest['domains'])} domains; catalog status is not execution evidence")
    return 0


def _cmd_plugin_check(args) -> int:
    """Import explicitly named controller plugins and report their registrations."""
    from openmotion.plugins import load_plugins
    try:
        records = load_plugins(args.paths, root=_root(args))
    except Exception as error:  # noqa: BLE001 - CLI should report a bounded load failure
        print(f"plugin check failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    payload = {"plugins": records}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in records:
            keys = ', '.join(item['registered_controllers']) or '(no new controller)'
            print(f"{item['path']} [{item['sha256'][:12]}] -> {keys}")
    return 0

def _cmd_bundle_export(args) -> int:
    from openmotion.bundles import export_bundle
    try:
        bundle = export_bundle(args.run, args.output, root=getattr(args, 'root', None))
    except Exception as error:  # noqa: BLE001 - bounded CLI failure
        print(f"bundle export failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if (bundle.get("schema") == "openmotion-experiment-bundle"
            and bundle.get("schema_version") == 3):
        print(f"exported {args.output}: contribution schema 3, "
              f"{len(bundle['bodies'])} body requirement(s), "
              f"{len(bundle['plugins'])} captured plugin(s), "
              f"{len(bundle['external_resources']['resources'])} resource requirement(s), "
              f"{len(bundle['inventory'])} hashed file(s)")
    elif bundle.get("schema") == "openmotion-terrain-bundle":
        requirements = bundle["requirements"]
        print(f"exported {args.output}: terrain evidence, "
              f"{len(requirements['resources'])} external resource requirement(s), "
              f"{len(bundle['inventory'])} hashed file(s), "
              f"replayable={'yes' if requirements['replayable'] else 'no'}")
        for reason in requirements["reasons"]:
            print(f"non-replayable: {reason}")
    else:
        print(f"exported {args.output}: {len(bundle['models'])} model requirement(s), "
              f"{len(bundle.get('policies', []))} policy requirement(s), "
              f"{len(bundle['plugins'])} plugin(s), {len(bundle['inventory'])} hashed file(s)")
    return 0

def _cmd_bundle_check(args) -> int:
    from openmotion.bundles import check_bundle
    try:
        report = check_bundle(args.bundle, models=args.model, policies=args.policy,
                              resources=args.resource)
    except Exception as error:  # noqa: BLE001 - bounded CLI failure
        print(f"bundle check failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        integrity = report['integrity']
        resources = report['resources']
        print(f"bundle: {report['bundle']['path']}")
        print(f"integrity: {'ok' if integrity['ok'] else 'invalid'} "
              f"({report['bundle']['files_checked']} files)")
        if 'replayable' in report:
            print(f"replayable: {'yes' if report['replayable'] else 'no'}")
            for reason in report.get('non_replayable_reasons', []):
                print(f"non-replayable: {reason}")
            for entry in resources.get('entries', []):
                print(f"resource {entry['key']}: {entry['status']}")
        else:
            for model in resources['models']:
                print(f"model {model['robot']}: {model['status']}"
                      + (f" ({model['reason']})" if model.get('reason') else ""))
            for policy in resources.get('policies', []):
                print(f"policy {policy['robot']}: {policy['status']}"
                      + (f" ({policy['reason']})" if policy.get('reason') else ""))
            for controller in resources['controllers']:
                print(f"controller {controller['id']}: "
                      f"{'supported' if controller['supported'] else 'unsupported'}"
                      + (f" ({controller['reason']})" if controller.get('reason') else ""))
        print(f"resources: {'ok' if resources['ok'] else 'unresolved'}")
        print(f"ready for preflight: {'yes' if report['ready_for_preflight'] else 'no'}")
        print(f"runtime dependencies: {report['runtime_dependencies']}")
        print(f"compiled model identity: {report['compiled_model_identity']}")
        if report['ready_for_preflight']:
            print("preflight status: not attempted; bundle-check does not certify execution")
        else:
            print("preflight status: blocked by unresolved resources")
    return 0 if report['ready_for_preflight'] else 1

def _cmd_bundle_run(args) -> int:
    from openmotion.bundles import run_bundle
    try:
        summary = run_bundle(args.bundle, models=args.model, policies=args.policy,
                             output=args.output, resources=args.resource,
                             root=getattr(args, 'root', None))
    except Exception as error:  # noqa: BLE001 - bounded CLI failure
        print(f"bundle run failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    groups = summary.get('groups')
    if groups is not None:
        return int(any(group['errors'] for group in groups))
    return 0

def _cmd_compare(args) -> int:
    from openmotion.bench.compare import CompareError, compare_experiments, write_comparison
    try:
        report = compare_experiments(args.experiments, baseline=args.baseline)
        written = write_comparison(report, args.output)
    except CompareError as error:
        print(f'error: {error}', file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"wrote {written['json']}, {written['csv']}, {written['html']}",
              file=sys.stderr)
        return 0
    print(f"baseline: {report['baseline']}")
    print(f"compatible: {'yes' if report['compatible'] else 'no'}")
    for item in report['comparisons']:
        base = item['baseline'] or {}
        candidate = item['candidate']
        delta = ('n/a' if item['success_delta'] is None
                 else f"{item['success_delta']:+d}")
        status = 'compatible' if item['compatible'] else 'incompatible'
        print(f"{item['candidate_experiment']} / {item['robot']} / {item['controller']}: "
              f"{status}, successes {candidate['successes']}/{candidate['requested']} "
              f"(baseline {base.get('successes', 'n/a')}/{base.get('requested', 'n/a')}), "
              f"delta {delta}")
        for reason in item['reasons']:
            print(f"  reason: {reason}")
    print(f"wrote {written['json']}, {written['csv']}, {written['html']}")
    return 0


def _cmd_run(args) -> int:
    from openmotion.experiments import load_config, run_experiment
    result = run_experiment(load_config(args.config), args.output, root=args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(any(group['errors'] for group in result['groups']))


def _cmd_list(args) -> int:
    from openmotion.discovery import list_layer
    kwargs = {'check_files': args.check_files} if args.kind == 'bodies' else {}
    if args.kind == 'training' and args.check_registration:
        kwargs['check_registration'] = True
    entries = list_layer(args.kind, _root(args), **kwargs)
    if args.json:
        print(json.dumps({'kind': args.kind, 'count': len(entries), 'entries': list(entries),
                          'notes': entries.notes}, ensure_ascii=False, indent=2))
        return 0
    for entry in entries:
        extra = entry.get('blocker') or entry.get('arena_profile') or entry.get('implementation') \
            or entry.get('gain_source') or ''
        print(f"{entry['id']:34s} {entry['name'][:36]:38s} [{entry['status']}] {extra}")
    print(f'{len(entries)} {args.kind} entries')
    for note in entries.notes:
        print(f'warning: {note}')
    return 0


def _cmd_zoo(args) -> int:
    from openmotion.zoo import build_zoo, render_markdown, write_zoo
    zoo = build_zoo(_root(args), check_files=args.check_files)
    if args.json:
        print(json.dumps(zoo, ensure_ascii=False, indent=2))
    elif args.output:
        written = write_zoo(zoo, Path(args.output) / 'zoo.json', Path(args.output) / 'zoo.md')
        for kind, path in written.items():
            print(f'{kind}: {path}')
    else:
        print(render_markdown(zoo))
    return 0


def _cmd_doctor(args) -> int:
    root = _root(args)
    report = {'root': str(root), 'python': sys.version.split()[0], 'checks': []}
    required = {'numpy': 'numerics', 'yaml': 'configuration', 'mujoco': 'simulation',
                'gymnasium': 'environment API',
                'onnxruntime': 'policy inference'}
    optional = {'mjlab': 'terrain-policy training', 'mujoco_warp': 'GPU simulation',
                'torch': 'policy training', 'rsl_rl': 'PPO training'}
    failures = 0
    for module, purpose in required.items():
        try:
            imported = __import__(module)
            version = getattr(imported, '__version__', 'unknown')
            report['checks'].append({'module': module, 'purpose': purpose, 'required': True,
                                     'status': 'ok', 'version': version})
        except Exception as exc:  # noqa: BLE001
            failures += 1
            report['checks'].append({'module': module, 'purpose': purpose, 'required': True,
                                     'status': 'missing', 'error': f'{type(exc).__name__}'})
    for module, purpose in optional.items():
        try:
            imported = __import__(module)
            version = getattr(imported, '__version__', 'unknown')
            report['checks'].append({'module': module, 'purpose': purpose, 'required': False,
                                     'status': 'ok', 'version': version})
        except Exception as exc:  # noqa: BLE001
            report['checks'].append({'module': module, 'purpose': purpose, 'required': False,
                                     'status': 'missing', 'error': f'{type(exc).__name__}'})
    from openmotion.discovery import list_bodies, list_controllers, list_tasks
    report['framework'] = {'bodies': len(list_bodies(root)),
                           'controllers': len(list_controllers(root)),
                           'tasks': len(list_tasks(root))}
    tools_present = (root / 'tools').is_dir()
    report['source_checkout'] = tools_present
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for check in report['checks']:
            mark = 'ok' if check['status'] == 'ok' else ('MISSING' if check['required'] else 'absent')
            print(f"{check['status']:>8} {check['module']:<14} {check['purpose']:<24} "
                  f"{check.get('version', check.get('error', ''))}")
        print(f"framework: {report['framework']}")
        print('source checkout with tools/: ' + ('yes' if tools_present else 'no'))
    return 1 if failures else 0


def _training_task_for(body: str, terrain: str, root: Path) -> str:
    if body == 'unitree_g1' and terrain == 'hard':
        return 'OpenMotion-G1-HardCourse'
    if body == 'unitree_g1' and terrain == 'rough':
        return 'Mjlab-Velocity-Rough-Unitree-G1'
    from openmotion.training.mjlab_biped import BIPEDS
    if body not in BIPEDS:
        raise SystemExit(f'Unknown body {body!r} for terrain training; '
                         f'registered: {", ".join(sorted(BIPEDS))}')
    suffix = 'Flat' if terrain == 'flat' else 'Rough'
    return f'OpenMotion-{BIPEDS[body].label}-{suffix}'


def _cmd_train(args) -> int:
    root = _root(args)
    # Reject a wheel-only checkout before importing optional training backends.
    command = _tool_command(root, 'train_openmotion.py', [])
    task = _training_task_for(args.body, args.terrain, root)
    run_name = args.run_name or f'{args.body}_{args.terrain}_{args.iterations}'
    command += [task, f'--env.scene.num-envs={args.envs}',
                             f'--agent.max-iterations={args.iterations}',
                             '--agent.logger=tensorboard', f'--agent.run-name={run_name}']
    if args.resume_from:
        command += ['--agent.resume=True', f'--agent.load-run={args.resume_from}',
                    f'--agent.load-checkpoint={args.checkpoint}']
    return _dispatch(command, args.execute,
                     f'train {args.body} on the {args.terrain} terrain family as {task}')


def _cmd_hardcourse(args) -> int:
    root = _root(args)
    argv = [f'--output=outputs/{args.cohort}', f'--levels={args.levels}',
            f'--duration={args.duration}', f'--speed-scale={args.speed_scale}',
            f'--seed={args.seed}', f'--seed-policy={args.seed_policy}']
    if args.joint_noise_std is not None:
        argv.append(f'--joint-noise-std={args.joint_noise_std}')
    if args.policy:
        argv.append(f'--onnx={args.policy}')
    if args.zero_command:
        argv.append('--zero-command')
    if args.fake_linear_velocity is not None:
        argv.append(f'--fake-lin-vel={args.fake_linear_velocity}')
    return _dispatch(_tool_command(root, 'run_mjlab_hard_course.py', argv), args.execute,
                     'evaluate a terrain-aware policy on the hard course')


def _cmd_matrix(args) -> int:
    root = _root(args)
    command = _tool_command(root, 'build_algorithm_body_task_matrix.py', [])
    return _dispatch(command, args.execute, 'build the algorithm x body x task matrix')


def _cmd_site(args) -> int:
    root = _root(args)
    argv = ['--output', str(args.output)] if args.output else []
    return _dispatch(_tool_command(root, 'build_catalog_site.py', argv), args.execute,
                     'build the offline catalog site')


def _cmd_validate(args) -> int:
    from openmotion.bench.cohort_contract import audit_cohort_manifest
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    report = audit_cohort_manifest(manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'passed' else 1


def _cmd_audit_contract(args) -> int:
    """Static body/terrain/policy contract audit; never starts a simulator."""
    from openmotion.policies.contract_audit import audit_contract
    report = audit_contract(args.body, args.metadata, onnx=args.onnx, scene_xml=args.scene_xml)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(encoded + '\n', encoding='utf-8')
    print(encoded)
    return 1 if report['state'] == 'blocked' else 0


def _cmd_status(args) -> int:
    root = _root(args)
    command = _tool_command(root, 'build_current_status.py', [])
    return _dispatch(command, args.execute, 'build the current machine-evidence status index')


def _cmd_evidence_index(args) -> int:
    root = _root(args)
    argv = ['--output', str(args.output)] if args.output else []
    return _dispatch(_tool_command(root, 'build_evidence_index.py', argv), args.execute,
                     'build the unified evidence provenance index')


def _cmd_coverage(args) -> int:
    root = _root(args)
    argv = []
    if args.json_output:
        argv += ['--json-output', str(args.json_output)]
    if args.markdown_output:
        argv += ['--markdown-output', str(args.markdown_output)]
    return _dispatch(_tool_command(root, 'build_coverage_graph.py', argv), args.execute,
                     'build the platform-level algorithm x body x task coverage graph')


def _cmd_program_matrix(args) -> int:
    root = _root(args)
    argv = []
    if args.output:
        argv += ['--output', str(args.output)]
    if args.markdown:
        argv += ['--markdown', str(args.markdown)]
    return _dispatch(_tool_command(root, 'build_program_matrix.py', argv), args.execute,
                     'build the project-wide programme matrix from canonical registries')


def _cmd_program_atlas(args) -> int:
    root = _root(args)
    command = _tool_command(root, 'build_program_atlas.py', [])
    if args.output:
        command += ['--output', str(args.output)]
    return _dispatch(command, args.execute,
                     'build the offline project-level OpenMotion atlas')


def _cmd_release_audit(args) -> int:
    root = _root(args)
    command = _tool_command(root, 'audit_release_bundle.py', [])
    if args.output:
        command += ['--output', str(args.output)]
    return _dispatch(command, args.execute,
                     'audit the lightweight release bundle and provenance views')


def _cmd_platform_audit(args) -> int:
    root = _root(args)
    command = _tool_command(root, 'audit_platform_surface.py', [])
    if args.output:
        command += ['--output', str(args.output)]
    return _dispatch(command, args.execute,
                     'audit catalog, protocol, evidence and release-view synchronization')


def _cmd_matched_audit(args) -> int:
    root = _root(args)
    command = _tool_command(root, 'audit_matched_cohort.py', [str(args.left), str(args.right)])
    if args.output:
        command += ['--output', str(args.output)]
    return _dispatch(command, args.execute,
                     'compare two cohorts before making a matched cross-body claim')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='openmotion', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', help='repository root; defaults to the package location')
    commands = parser.add_subparsers(dest='command', required=True)

    def add(name, help_text, handler):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    catalog = add('catalog', 'Source-backed robot and method discovery', _cmd_catalog)
    catalog.add_argument('kind', choices=['robots', 'algorithms'])
    catalog.add_argument('--id')
    catalog.add_argument('--json', action='store_true')

    methods = add('methods', 'Method taxonomy, recent candidates and scoped execution records', _cmd_methods)
    methods.add_argument('--scope', choices=['all', 'taxonomy', 'recent', 'execution'], default='all')
    methods.add_argument('--family')
    methods.add_argument('--id')
    methods.add_argument('--json', action='store_true')
    methods.add_argument('--evidence-root', type=Path,
                         help='explicit root for hash-checking execution evidence anchors; no simulator starts')

    add('controllers', 'Only executable controller adapters', _cmd_controllers)

    results = add('result-check', 'Validate external result semantics and artifact hashes offline', _cmd_result_check)
    results.add_argument('records', nargs='+', help='one result JSON object per file')
    results.add_argument('--trace-root', required=True, help='root for portable relative trace paths')
    results.add_argument('--output', help='optional JSON audit report')

    common = add('common-score', 'Replay and score one native six-task trace on CPU', _cmd_common_score)
    common.add_argument('trace', type=Path, help='trace-v2 NPZ with native execution evidence')
    common.add_argument('--task', required=True,
                        choices=['flat_tracking', 'slope_traversal', 'step_traversal',
                                 'rough_traversal', 'stop_go', 'push_recovery'])
    common.add_argument('--height', type=float, required=True, metavar='METRES',
                        help='frozen nominal root height H in metres')
    common.add_argument('--command-mps', type=float,
                        help='expected request speed; defaults to the protocol value 0.12*sqrt(g*H)')
    common.add_argument('--output', type=Path, help='new JSON file; existing files are preserved')
    common.add_argument('--require-success', action='store_true',
                        help='exit 1 for a verified task failure as well as unqualified evidence')

    protocols = add('protocols', 'Versioned benchmark protocol identities and bindings', _cmd_protocols)
    protocols.add_argument('--json', action='store_true')
    protocols.add_argument('--task', help='validate one task binding instead of listing the registry')
    protocols.add_argument('--capability', action='append', default=[],
                           help='declared adapter capability (repeatable)')
    protocols.add_argument('--command', action='append', default=[], metavar='FIELD=VALUE',
                           help='command field used by --task (repeatable)')
    protocols.add_argument('--horizon', type=float)

    seed_policies = add('seed-policies', 'Versioned reset and randomization semantics', _cmd_seed_policies)
    seed_policies.add_argument('--json', action='store_true')
    seed_policies.add_argument('--policy', help='print one policy record and digest')

    domains = add('domains', 'General-motion domain map and promotion states', _cmd_domains)
    domains.add_argument('--json', action='store_true')

    plugin = add('plugin-check', 'Load explicitly named external controller plugins', _cmd_plugin_check)
    plugin.add_argument('paths', nargs='+', help='Python plugin files; relative to --root')
    plugin.add_argument('--json', action='store_true')
    plugin.add_argument('--root', default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    run = add('run', 'Run a frozen YAML experiment', _cmd_run)
    run.add_argument('config')
    run.add_argument('--output', required=True)
    # Accepted here as well as globally so existing invocations keep working;
    # SUPPRESS keeps the global value when the flag is not repeated.
    run.add_argument('--root', default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    bundle_export = add('bundle-export', 'Export validated experiment evidence and plugins',
                       _cmd_bundle_export)
    bundle_export.add_argument('run')
    bundle_export.add_argument('--output', required=True)
    bundle_export.add_argument('--root', default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    bundle_check = add('bundle-check',
                       'Validate bundle integrity and scene bindings without executing plugins',
                       _cmd_bundle_check)
    bundle_check.add_argument('bundle')
    bundle_check.add_argument('--model', action='append', default=[],
                              metavar='ROBOT_ID=PATH', help='external model binding')
    bundle_check.add_argument('--policy', action='append', default=[],
                              metavar='ROBOT_ID=PATH',
                              help='external ONNX policy checkpoint binding')
    bundle_check.add_argument('--resource', action='append', default=[],
                              metavar='KEY=PATH',
                              help='terrain bundle resource binding by exact key')
    bundle_check.add_argument('--json', action='store_true')

    bundle_run = add('bundle-run', 'Preflight and replay a portable experiment bundle',
                     _cmd_bundle_run)
    bundle_run.add_argument('bundle')
    bundle_run.add_argument('--model', action='append', default=[],
                            metavar='ROBOT_ID=PATH', help='external model binding')
    bundle_run.add_argument('--policy', action='append', default=[],
                            metavar='ROBOT_ID=PATH',
                            help='external ONNX policy checkpoint binding')
    bundle_run.add_argument('--resource', action='append', default=[],
                            metavar='KEY=PATH',
                            help='terrain bundle resource binding by exact key')
    bundle_run.add_argument('--output', required=True)
    bundle_run.add_argument('--root', default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    compare = add('compare', 'Compare completed experiment artifacts offline', _cmd_compare)
    compare.add_argument('experiments', nargs='+', help='one or more experiment directories')
    compare.add_argument('--baseline', help='baseline run directory; defaults to the first')
    compare.add_argument('--output', required=True, help='directory for comparison artifacts')
    compare.add_argument('--json', action='store_true', help='print the comparison report')

    listing = add('list', 'Enumerate one framework layer', _cmd_list)
    listing.add_argument('kind', choices=['bodies', 'controllers', 'tasks', 'training',
                                          'cohorts', 'policies'])
    listing.add_argument('--json', action='store_true')
    listing.add_argument('--check-files', action='store_true',
                         help='bodies: resolve each model file instead of trusting the catalog')
    listing.add_argument('--check-registration', action='store_true',
                         help='training: confirm the training stack is importable')

    zoo = add('zoo', 'Capability zoo across every layer', _cmd_zoo)
    zoo.add_argument('--json', action='store_true')
    zoo.add_argument('--output', help='write zoo.json and zoo.md into this directory')
    zoo.add_argument('--check-files', action='store_true')

    doctor = add('doctor', 'Check required and optional dependencies', _cmd_doctor)
    doctor.add_argument('--json', action='store_true')

    train = add('train', 'Train a terrain-aware policy for a body', _cmd_train)
    train.add_argument('--body', required=True)
    train.add_argument('--terrain', choices=TERRAIN_CHOICES, default='rough')
    train.add_argument('--envs', type=int, default=4096)
    train.add_argument('--iterations', type=int, default=3000)
    train.add_argument('--run-name')
    train.add_argument('--resume-from', help='experiment directory holding the checkpoint')
    train.add_argument('--checkpoint', default='model_2999.pt')
    train.add_argument('--execute', action='store_true')

    hard = add('hardcourse', 'Evaluate a policy on the hard course', _cmd_hardcourse)
    hard.add_argument('--policy', help='ONNX policy export; defaults to the tool default')
    hard.add_argument('--cohort', default='hard_course_eval')
    hard.add_argument('--levels', default='1,2,3,4,5,6,7,8,9,10')
    hard.add_argument('--duration', type=float, default=30.)
    hard.add_argument('--speed-scale', type=float, default=.16)
    hard.add_argument('--seed', type=int, default=1000,
                      help='provenance seed for the deterministic reset')
    hard.add_argument('--seed-policy', choices=('deterministic_reset_v1', 'stochastic_reset_v1'),
                      default='deterministic_reset_v1')
    hard.add_argument('--joint-noise-std', type=float, default=None,
                      help='stochastic reset Gaussian joint position noise in radians')
    hard.add_argument('--zero-command', action='store_true')
    hard.add_argument('--fake-linear-velocity', type=float, default=None,
                      help='diagnostic probe injected into the observation')
    hard.add_argument('--execute', action='store_true')

    matrix = add('matrix', 'Print the six-task report matrix', _cmd_matrix)
    matrix.add_argument('--execute', action='store_true')

    site = add('site', 'Build the offline benchmark table', _cmd_site)
    site.add_argument('--output')
    site.add_argument('--execute', action='store_true')

    validate = add('validate', 'Validate a cohort manifest without running a simulator', _cmd_validate)
    validate.add_argument('manifest')

    contract = add('audit-contract', 'Audit a body/terrain/policy contract from static artifacts',
                   _cmd_audit_contract)
    contract.add_argument('--body', required=True)
    contract.add_argument('--metadata', type=Path)
    contract.add_argument('--onnx', type=Path)
    contract.add_argument('--scene-xml', type=Path)
    contract.add_argument('--output')

    status = add('status', 'Build the current machine-evidence status index', _cmd_status)
    status.add_argument('--execute', action='store_true')

    evidence_index = add('evidence-index', 'Build the unified evidence provenance index',
                         _cmd_evidence_index)
    evidence_index.add_argument('--output')
    evidence_index.add_argument('--execute', action='store_true')

    coverage = add('coverage', 'Build the platform coverage graph', _cmd_coverage)
    coverage.add_argument('--json-output')
    coverage.add_argument('--markdown-output')
    coverage.add_argument('--execute', action='store_true')

    program_matrix = add('program-matrix', 'Build the project-wide programme matrix', _cmd_program_matrix)
    program_matrix.add_argument('--output')
    program_matrix.add_argument('--markdown')
    program_matrix.add_argument('--execute', action='store_true')

    program_atlas = add('program-atlas', 'Build the offline project-level atlas', _cmd_program_atlas)
    program_atlas.add_argument('--output')
    program_atlas.add_argument('--execute', action='store_true')

    release_audit = add('release-audit', 'Audit the lightweight release bundle', _cmd_release_audit)
    release_audit.add_argument('--output')
    release_audit.add_argument('--execute', action='store_true')

    platform_audit = add('platform-audit', 'Audit platform surface synchronization', _cmd_platform_audit)
    platform_audit.add_argument('--output')
    platform_audit.add_argument('--execute', action='store_true')

    matched_audit = add('matched-audit', 'Compare two cohort contracts for a matched claim', _cmd_matched_audit)
    matched_audit.add_argument('left', type=Path)
    matched_audit.add_argument('right', type=Path)
    matched_audit.add_argument('--output')
    matched_audit.add_argument('--execute', action='store_true')

    recipes = add('recipes', 'Inspect verified OpenMotion-Ref reference configurations', _cmd_recipes)
    recipes.add_argument('id', nargs='?', help='optional recipe id')
    recipes.add_argument('--json', action='store_true')

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == '__main__':
    raise SystemExit(main())
