# Tools Index

Run scripts from the repository root (`python tools/<script>.py --help`). Most training, GPU, or external-solver scripts require optional dependencies or locally provided third-party models and checkpoints; see [docs/community/network-and-assets.md](../docs/community/network-and-assets.md).

## Training and Reference Recipes

- `train_openmotion.py` / `train_openmotion_biped.py`: Train velocity-tracking biped policies with `mjlab` (no Isaac Sim required).
- `train_supermimic_recipe.py` / `train_supermimic_next_stage.py`: Run controlled SuperMimic ablation and multi-motion recipe training.
- `openmotion_supermimic.py` / `check_supermimic_motion.py` / `convert_supermimic_motion.py` / `supermimic_reset_contract.py`: Convert, validate, and verify motion clips and reset alignment for SuperMimic.
- `smoke_training_registration.py` / `validate_training_export.py` / `rollout_mjlab_policy.py`: Verify task registration, ONNX export, and policy rollouts.

## Evaluation and Benchmarks

- `run_champion_benchmark.py` / `run_figure1_batch.py` / `run_validation_queue.py`: Execute staged six-task evaluation cohorts.
- `run_mjlab_hard_course.py` / `openmotion_external_benchmark.py`: Evaluate terrain policies on the hard course and external benchmarks.
- `run_cassie_native_six_tasks.py` / `run_cassie_native_reference.py` / `run_unitree_h1_six_tasks.py` / `run_unitree_h1_native.py` / `run_native_h1_queue.py` / `run_native_six_queue.py`: Native controller runners and terrain builders (`build_cassie_terrain.py`, `build_h1_terrain.py`).
- `evaluate_supermimic_actor.py` / `evaluate_n1_checkpoint.py`: Evaluate trained tracking and locomotion checkpoints.
- `run_twist2_cpu_smoke.py` / `run_twist2_motion_track.py` / `qualify_twist2_cpu.py` / `analyze_twist2_motion_track.py` / `plot_twist2_track.py`: TWIST2 CPU qualification and motion-tracking evaluation.
- `mpc_openmotion_eval.py` / `mpc_record_stopgo.py` / `postprocess_mpc_native_trace.py`: Centroidal MPC stop-go recording and trace post-processing.

## Command-Response Analysis and Asset Conversion

- `analyze_command_response.py` / `export_command_response_measurements.py` / `verify_command_response_export.py` / `plot_command_response_v2.py`: Analyze, export, and verify command-response studies.
- `convert_cassie_actor.py` / `convert_native_cassie.py`: Convert native Cassie checkpoints to the OpenMotion contract format.
- `qualify_contributor_roundtrip.py`: Verify the bundled contributor plugin round-trip example.

## Catalog, Status, and Audits

- `build_catalog_site.py` / `build_algorithm_body_task_matrix.py` / `build_execution_catalog.py` / `build_coverage_graph.py` / `build_evidence_index.py` / `build_program_matrix.py` / `build_program_atlas.py` / `build_current_status.py` / `build_release_manifest.py`: Generate derived catalog tables, provenance indices, and offline views.
- `audit_platform_surface.py` / `audit_matched_cohort.py` / `audit_release_bundle.py`: Offline contract, cohort, and release integrity audits.
