# Physical command journals

An asynchronous controller can update its reference several times while the
simulator clock is paused. OpenMotion records the simulator timestamp and a
global event sequence separately. Requested motion remains the target of the
tracking metric. Filtered or delayed controller inputs describe delivery.

Use `command_event_schema = "openmotion.command_events.ordered.v1"` with
`evaluate_common_task_v3` for this journal format. Traces without this declaration
retain the existing strictly increasing event format and its behavior.

## Record three stages

| Stage | Meaning | Parent |
|---|---|---|
| `requested` | Physical task command in the frozen task frame | None |
| `applied` | Command delivered to the adapter before its native filter | Requested event |
| `consumed` | Actual filtered command entering the controller | Applied event |

For each stage, store these arrays:

- `<stage>_event_time_s`: nondecreasing simulator timestamps.
- `<stage>_event_sequence`: strictly increasing integer IDs from a shared global journal. Gaps are allowed. IDs are unique across stages.
- `<stage>_event_phase`: `preparation` or `task` for each event.
- `<stage>_event_command`: an `N × 3` array of forward velocity, lateral velocity and yaw rate.
- `<stage>_command_unit` and `<stage>_command_frame`: the explicit contract units and frame, currently `m/s,m/s,rad/s` and `initial_heading`.

The `applied_requested_index` and `consumed_applied_index` arrays index the
parent stage's complete event arrays. A parent must occur earlier in the global
sequence and no later in simulator time. Repeated timestamps do not permit a
future parent. Task application must preserve the physical requested vector.
Native filtering may change the consumed vector.

If the controller uses body-frame commands, retain its raw vectors and the
actual orientation or state index used for the conversion. Convert explicitly
before populating the canonical journal. Changing a frame label is not a
conversion. Record the native filter's wall clock separately when applicable.

## Preparation and first delivery

Recorded zero-velocity preparation is allowed at the paused initial simulator
timestamp, before the first task request in global sequence. Preparation applied
events have parent index `-1`. Preparation consumption references the actual
preparation application. Task consumption must reference a task application.

The first actual task application or consumption can occur after the physical
episode begins. Keep that delay. The scorer reports first task-event delay and
counts samples without task delivery. A prepared zero command and a task stop
command retain different phases even though their numeric vectors agree.

## Project events onto the physical trace

### A physical preparation interval

For a controller that really steps physics before the task request, keep the
complete startup-to-end trace and native record. Add
`task_window_schema = "openmotion.task_window.physical_preparation.v1"` and a
scalar `task_start_time_s` on an executed trace/native time-grid point. It must
match the first real requested event marked `task`. Initial state and initial
heading remain those of physical startup; task displacement and the20s horizon
start at the explicit task origin. Stop/go and push offsets are relative to that
origin. Preparation is still fully replayed and cannot hide a fall or reset.

A posture/estimator startup need not have public velocity commands. Before the
first real event, keep availability false and zeros only as masked numeric slots;
do not invent requested/applied/consumed preparation events. If real zero-command
preparation events exist, preserve their actual times and causal parents.
`first_task_event_delay_s` is relative to task start, while
`first_task_event_since_physical_start_s` retains the elapsed startup time.
Without the optional task-window fields, the paused-start behavior above stays
unchanged.

真实物理起步需保留完整trace/native与物理开始初态，使用上述显式任务起点；评分位移从任务起点计算，但heading仍取物理首帧。起步没有公共速度事件时保留availability=false，零值只是占位，不能凑造命令。已有的无可选字段格式维持原语义。

`<stage>_command` is a right-continuous, last-event projection at `time_s`. At an
equal timestamp, select the event with the greatest sequence ID. These arrays
are views of the journal, not independently sampled controller callbacks.

Store a boolean `<stage>_command_available` for every physical sample. It is true
when an event exists at or before that sample, including preparation. Before the
first event, store an explicit zero numeric slot with availability false. Do not
fill this slot with a later event. Optional `<stage>_task_command_available`
distinguishes a held task command from preparation and is checked if present.

Each task request plateau that is active during the episode must have a causal
task-consumption event while that plateau is active. Delivery after a stop
interval has ended does not satisfy the stop request. The physical tracking
score still integrates the original requested schedule over actual elapsed time.

The journal establishes recorded command causality and semantics. Physical task
qualification also requires the independently replayed model, state, contact,
scene and perturbation evidence for that task.
