"""Opt-in task-window binding; physical startup and initial state stay intact."""
import numpy as np

SCHEMA = 'openmotion.task_window.physical_preparation.v1'


def task_window(z, times, native_times=None):
    """Return None for unchanged legacy semantics, otherwise a verified grid index."""
    if 'task_start_time_s' not in z:
        if 'task_window_schema' in z:raise ValueError('task window schema requires task_start_time_s')
        return None
    schema=np.asarray(z['task_window_schema']) if 'task_window_schema' in z else np.asarray('')
    start=np.asarray(z['task_start_time_s'])
    if schema.ndim!=0 or str(schema.item())!=SCHEMA or start.ndim!=0 or start.dtype.kind not in 'fiu':
        raise ValueError('invalid physical preparation task window schema or start')
    value=float(start)
    def index(grid):
        grid=np.asarray(grid,dtype=float)
        found=np.flatnonzero(np.abs(grid-value)<=1e-9)
        if not np.isfinite(value) or len(found)!=1 or found[0]>=len(grid)-1:
            raise ValueError('task_start_time_s must be a unique executed time-grid point before the end')
        return int(found[0])
    result={'schema':SCHEMA,'task_start_time_s':value,'trace_start_index':index(times),
            'physical_start_time_s':float(times[0]),'preparation_duration_s':value-float(times[0]),
            'heading_origin':'physical_startup_root_quaternion','initial_state_origin':'physical_startup'}
    if native_times is not None:result['native_start_index']=index(native_times)
    return result
