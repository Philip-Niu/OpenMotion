# OpenMotion capability zoo (legacy historical snapshot)

> **Snapshot status — `legacy_historical_snapshot`.** This report was generated
> on 2026-10-02 from the remote MicroDuck checkout and is retained for
> provenance. It is not the current aggregate evidence index and its totals
> must not be used as present benchmark results. The canonical entry points are
> the root `openmotion` package, `openmotion/catalog/program_inventory_20261003.json`,
> `docs/current_status_20261003.md`, and the current evidence manifests under
> `outputs/` and `evidence/`. Regenerate a fresh report from the root checkout
> with `openmotion zoo --output <dir>` when a release snapshot is required.

Canonical replacement: `openmotion/catalog/program_inventory_20261003.json`
and `evidence/index_v05.json` (when present). The historical rows below are
kept unchanged so that older links and provenance remain auditable.

Historical catalog summary. Use the current registry for local availability.

Coverage and execution are reported separately: a catalogued body or method is not
presented as a working controller until an adapter, a model file, a task and a
recorded trial exist.

| Layer | Count |
| --- | --- |
| Bodies catalogued | 34 |
| Controllers executable | 8 |
| Tasks defined | 13 |
| Bodies trainable for terrain policies | 7 |
| Bodies blocked with a recorded reason | 3 |
| Policy exports on disk | 22 |
| Cohorts recorded (with completed runs) | 32 (31) |
| Trials declared / completed / successful | 67 / 92 / 21 |

Trial totals count recorded trials; the declared column only covers cohorts whose
manifest states a requested count, so the two are not the same denominator.

## Executable controllers

| Key | Description | Implementation |
| --- | --- | --- |
| `stand` | Nominal joint hold with shared ankle/hip balance feedback | legacy_adapter |
| `cpg` | Sinusoidal joint oscillator with shared balance feedback | legacy_adapter |
| `raibert` | Raibert-inspired foot-placement baseline with leg IK | legacy_adapter |
| `dcm` | Capture-point-inspired foot-placement baseline with leg IK | legacy_adapter |
| `onnx` | Learned ONNX policy with a declared observation and action contract | onnxruntime |
| `kinematic_qp` | Bounded kinematic QP with a Raibert-inspired foot reference; requires SciPy | bounded_kinematic_qp |
| `playground` | Robot-specific packaged Playground ONNX; requires its declared native XML deployment profile | mujoco_playground_onnxruntime |
| `agile` | G1 AGILE LEAPP checkpoint; native gain execution requires AgileRobotSession, not a generic session | agile_leapp_onnxruntime |

## Tasks

| Task | Status | Difficulty | Description |
| --- | --- | --- | --- |
| `flat` | benchmark_runtime | L0 | Forward locomotion on a level surface. |
| `ramp` | benchmark_runtime | L1 | Traverse an 8 degree ramp while preserving the common command. |
| `steps` | benchmark_runtime | L2 | Cross a four-step height profile with fixed task geometry. |
| `rough` | benchmark_runtime | L2 | Traverse seeded height variation without a terrain height map. |
| `obstacles` | benchmark_runtime | L2 | Cross repeated low obstacles with the declared body profile. |
| `slippery` | benchmark_runtime | L3 | Track the command on a surface with the frozen low-friction coefficient. |
| `push` | benchmark_runtime | L3 | Recover after a seeded lateral velocity impulse. |
| `stand` | protocol_only | L0 | Maintain an upright pose without counting the result as locomotion. |
| `velocity_track` | protocol_only | L1 | Track a piecewise constant forward and lateral command. |
| `turn_track` | protocol_only | L1 | Track a bounded yaw-rate command while maintaining support. |
| `push_recovery` | protocol_only | L3 | Recover from a sequence of impulses with fixed timing and magnitude. |
| `carry_load` | protocol_only | L3 | Maintain locomotion while carrying a declared mass offset. |
| `foothold` | protocol_only | L4 | Traverse a surface with explicitly constrained support regions. |

## Terrain-policy training

| Body | Status | Gain source | Trunk | Blocker |
| --- | --- | --- | --- | --- |
| `apptronik_apollo` | trainable | mjcf | base_link |  |
| `berkeley_humanoid` | trainable | mjcf | torso |  |
| `berkeley_humanoid_lite` | trainable | controller | imu_2 |  |
| `booster_t1` | trainable | mjcf | Trunk |  |
| `unitree_h1` | trainable | controller | pelvis |  |
| `unitree_h1_2` | trainable | controller | pelvis |  |
| `unitree_g1_hardcourse` | trainable | mjlab asset_zoo | pelvis |  |
| `agility_cassie` | blocked |  |  | closed-loop rod joints make the action space differ from the joint space |
| `microduck` | blocked |  |  | trunk height about 0.12 m needs its own terrain scale |
| `openloong_xbot_l` | blocked |  |  | root is three slides plus a ball joint instead of a free joint |

## Recorded cohorts

| Cohort | Arena | Requested | Completed | Successful |
| --- | --- | --- | --- | --- |
| `biped_showcase_clearance_probe_20261002` | showcase_diagnostic | 5 | 5 | 2 |
| `biped_showcase_microduck_probe_20261002` | showcase_diagnostic | 1 | 1 | 1 |
| `biped_showcase_smoke_20261002` | showcase_diagnostic | 9 | 8 | 3 |
| `biped_showcase_steering_probe_20261002` | showcase_diagnostic | 6 | 6 | 6 |
| `biped_showcase_timestep_probe_20261002` | showcase_diagnostic | 2 | 2 | 0 |
| `hard_course_smoke2_20261003` | hard_course_v3_native_contacts | 2 | 2 | 0 |
| `hard_course_smoke_20261003` | hard_course_v3_native_contacts | 20 | 20 | 0 |
| `microduck_native_bam_20261002_alpha_v016` | native_policy_probe | None | 1 | 0 |
| `microduck_native_bam_20261002_alpha_v030` | native_policy_probe | None | 1 | 0 |
| `microduck_native_bam_20261002_v016` | native_policy_probe | None | 1 | 0 |
| `microduck_native_bam_20261002_v016_velstand` | native_policy_probe | None | 1 | 0 |
| `microduck_native_bam_20261002_velocity_v030` | native_policy_probe | None | 1 | 0 |
| `microduck_native_bam_20261002_velstand_v030` | native_policy_probe | None | 1 | 0 |
| `mjlab_actprobe_ft` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_chanprobe_20261003` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_chanprobe_neg` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_cmdprobe_match` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_course_rough3000` | hard_course_v3_native_contacts | 5 | 5 | 0 |
| `mjlab_dirprobe_neg` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_finetune_probe` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_flat_probe2_20261003` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_flat_probe3_20261003` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_flat_probe_20261003` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_hard_smoke2_20261003` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_hard_smoke_20261003` | hard_course_v3_native_contacts | 1 | 0 | 0 |
| `mjlab_stand_test_20261003` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `mjlab_walk_probe_1950` | hard_course_v3_native_contacts | 1 | 1 | 0 |
| `native_policy_probe_20261002` | native_policy_probe | None | 2 | 2 |
| `native_policy_probe_v2_20261002` | native_policy_probe | None | 3 | 3 |
| `protocol_playground_matrix_20261002` | protocol_cohort | None | 10 | 4 |
| `protocol_turn_track_20261002` | protocol_cohort | None | 5 | 0 |
| `protocol_velocity_track_20260928` | protocol_cohort | 5 | 5 | 0 |

## Policy exports

| Path | Format | Size (bytes) |
| --- | --- | --- |
| `checkpoints/microduck-policies/alpha_ground_pick.onnx` | onnx | 793685 |
| `checkpoints/microduck-policies/alpha_sitstand.onnx` | onnx | 793695 |
| `checkpoints/microduck-policies/alpha_stand.onnx` | onnx | 793705 |
| `checkpoints/microduck-policies/alpha_walking.onnx` | onnx | 793705 |
| `checkpoints/microduck-policies/ball_kick_left.onnx` | onnx | 793685 |
| `checkpoints/microduck-policies/ball_kick_right.onnx` | onnx | 793685 |
| `checkpoints/microduck-policies/roller.onnx` | onnx | 793685 |
| `checkpoints/microduck-policies/roller_crouch.onnx` | onnx | 793685 |
| `checkpoints/microduck-policies/roulade.onnx` | onnx | 793685 |
| `checkpoints/microduck-policies/velstand.onnx` | onnx | 793705 |
| `checkpoints/microduck_rl/ball_balance.onnx` | onnx | 793755 |
| `checkpoints/microduck_rl/velocity_v1.onnx` | onnx | 793768 |
| `checkpoints/openmotion_mjlab/g1_rough_3000.onnx` | onnx | 1264958 |
| `checkpoints/transfer/walk_actor_into_ballwalk.pt` | torch | 4868657 |
| `outputs/mjlab_runs/logs/rsl_rl/berkeley_humanoid_lite_velocity/2026-10-02_19-35-01_bhl_smoke/2026-10-02_19-35-01_bhl_smoke.onnx` | mjlab-onnx | 1150581 |
| `outputs/mjlab_runs/logs/rsl_rl/berkeley_humanoid_lite_velocity/2026-10-02_20-00-08_bhl_trunk_check/2026-10-02_20-00-08_bhl_trunk_check.onnx` | mjlab-onnx | 1150581 |
| `outputs/mjlab_runs/logs/rsl_rl/g1_hard_course/2026-10-02_18-57-18_hardcourse_smoke/2026-10-02_18-57-18_hardcourse_smoke.onnx` | mjlab-onnx | 1264958 |
| `outputs/mjlab_runs/logs/rsl_rl/g1_hard_course/2026-10-02_19-05-36_g1_hardcourse_15000/2026-10-02_19-05-36_g1_hardcourse_15000.onnx` | mjlab-onnx | 1264958 |
| `outputs/mjlab_runs/logs/rsl_rl/g1_hard_course/2026-10-02_19-06-47_g1_hard_cont/2026-10-02_19-06-47_g1_hard_cont.onnx` | mjlab-onnx | 1264958 |
| `outputs/mjlab_runs/logs/rsl_rl/g1_velocity/2026-10-02_18-07-59_g1_rough_4096/2026-10-02_18-07-59_g1_rough_4096.onnx` | mjlab-onnx | 1264958 |
| `outputs/mjlab_runs/logs/rsl_rl/unitree_h1_2_velocity/2026-10-02_19-31-53_h12_smoke/2026-10-02_19-31-53_h12_smoke.onnx` | mjlab-onnx | 1150525 |
| `outputs/mjlab_runs/logs/rsl_rl/unitree_h1_velocity/2026-10-02_19-34-30_h1_smoke/2026-10-02_19-34-30_h1_smoke.onnx` | mjlab-onnx | 1137050 |
