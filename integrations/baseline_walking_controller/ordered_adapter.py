"""Faithful ordered-command mapping, keeping velocity inputs and step outputs distinct."""
import csv,json,math
import numpy as np
SCHEMA='openmotion.command_events.ordered.v1'
TASK_WINDOW='openmotion.task_window.physical_preparation.v1'

def initial_heading(q):
 w,x,y,z=np.asarray(q)[3:7]
 return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def project(v,heading):
 x,y,w=v;c,s=math.cos(heading),math.sin(heading)
 return np.array([c*x+s*y,-s*x+c*y,w])
def finish(events,time_s,frame):
 journal=sorted((r['seq'],r['time'])for rows in events.values()for r in rows)
 if len({s for s,t in journal})!=len(journal)or any(b[1]<a[1]-1e-9 for a,b in zip(journal,journal[1:])):raise ValueError('duplicate sequence or reversed global clock')
 out=dict(command_event_schema=np.asarray(SCHEMA),task_window_schema=np.asarray(TASK_WINDOW),task_start_time_s=np.asarray(events['requested'][0]['time']))
 for stage in ['requested','applied','consumed']:
  rows=events[stage];t=np.asarray([r['time']for r in rows]);v=np.asarray([r['value']for r in rows]);s=np.asarray([r['seq']for r in rows],dtype=np.int64)
  if not len(t) or np.any(np.diff(t)<0)or np.any(np.diff(s)<=0):raise ValueError('empty/reversed '+stage+' journal')
  ix=np.searchsorted(t,time_s,side='right')-1;available=ix>=0;sample=np.zeros((len(time_s),3));sample[available]=v[ix[available]]
  out.update({stage+'_event_time_s':t,stage+'_event_command':v,stage+'_event_sequence':s,stage+'_event_phase':np.asarray(['task']*len(t)),stage+'_command':sample,stage+'_command_available':available,stage+'_task_command_available':available.copy(),stage+'_command_frame':np.asarray(frame),stage+'_command_unit':np.asarray('m/s,m/s,rad/s')})
  if stage!='requested':
   parent='requested' if stage=='applied' else 'applied';ids={r['seq']:i for i,r in enumerate(events[parent])}
   try:out[stage+'_'+parent+'_index']=np.asarray([ids[r['parent']]for r in rows],dtype=np.int64)
   except KeyError as ex:raise ValueError('missing actual parent')from ex
 return out

def legacy(text,time_s,step_duration):
 rows=list(csv.reader(text.splitlines()));requests=[r for r in rows if r[3]=='request'];applies=[r for r in rows if r[3]=='apply']
 if len(requests)!=1 or len(applies)!=1:raise ValueError('legacy journal has no explicit parents; only unique single-request lineage can be resolved')
 events={s:[]for s in ['requested','applied','consumed']};steps=[];step_times=[];inputs=[];headings=[];feet=[]
 for r in rows:
  if len(r)!=12:raise ValueError('legacy column count')
  stage={'request':'requested','apply':'applied','consume':'consumed'}[r[3]];v=np.asarray(r[4:7],dtype=float)
  parent=-1 if stage=='requested' else int(requests[0][0])if stage=='applied' else int(applies[0][0]);events[stage].append(dict(time=float(r[1]),seq=int(r[0]),value=v,parent=parent))
  if stage=='consumed':
   steps.append(np.asarray(r[7:10],dtype=float));step_times.append(float(r[1]));inputs.append(v);headings.append(float(r[11]));feet.append(int(r[10]))
 out=finish(events,time_s,'foot_midpose_relative')
 out.update(bwc_command_scope=np.asarray('legacy actual relative inputs; request/apply rotation missing; NOT a public common-frame claim'),bwc_step_output_native_m_rad=np.asarray(steps),bwc_step_output_time_s=np.asarray(step_times),bwc_velocity_input_native_mps_radps=np.asarray(inputs),bwc_logged_native_midpose_yaw_rad=np.asarray(headings),bwc_swing_foot_enum=np.asarray(feet),bwc_raw_delta_derived_from_velocity_and_config=np.asarray(inputs)*step_duration,bwc_step_duration_s=np.asarray(step_duration),bwc_planned_step_average_native_mps_radps=np.asarray(steps)/step_duration)
 return out

def framed(text,time_s,q0,expected_step_duration=None):
 rows=[json.loads(s)for s in text.splitlines()if s.strip()];by={r['seq']:r for r in rows};heading=initial_heading(q0);events={s:[]for s in ['requested','applied','consumed']};step_rows=[]
 if len(by)!=len(rows)or list(by)!=sorted(by):raise ValueError('duplicate/reversed source sequence')
 for r in rows:
  if r['clock_kind']!='live_mujoco':raise ValueError('offline consumption fixture is not a live trace journal')
  stage=r['stage']
  if stage=='requested':
   req=np.asarray(r['requested'],dtype=float);frame=r['requested_frame']
   if frame not in ['world','initial_heading']:raise ValueError('unsupported requested frame')
   if frame=='initial_heading':
    if not math.isclose(r['initial_heading_rad'],heading,rel_tol=0,abs_tol=1e-9):raise ValueError('initial heading differs from actual physical startup')
    c,s=math.cos(heading),math.sin(heading);world=np.array([c*req[0]-s*req[1],s*req[0]+c*req[1],req[2]])
   else:world=req
   if not np.allclose(world,r['requested_world'],rtol=0,atol=1e-9):raise ValueError('request frame transform mismatch')
   events['requested'].append(dict(time=r['physical_s'],seq=r['seq'],value=project(world,heading),parent=-1));continue
  if stage not in ['native_applied','future_step_consumed','online_swing_consumed']:raise ValueError('unknown source stage')
  if r['parent']not in by or r['parent']>=r['seq']or by[r['parent']]['physical_s']>r['physical_s']+1e-9:raise ValueError('noncausal native parent')
  R=np.asarray(r['R_world_to_mid'],dtype=float).reshape(3,3);native=np.asarray(r['velocity_input_native_mps_radps'],dtype=float)
  if native.shape!=(3,)or not np.isfinite(native).all()or not np.isfinite(R).all()or not np.allclose(R@R.T,np.eye(3),rtol=0,atol=1e-9)or not np.isclose(np.linalg.det(R),1.,rtol=0,atol=1e-9):raise ValueError('invalid actual rotation/input')
  if expected_step_duration is not None and not math.isclose(r['step_duration_s'],expected_step_duration,rel_tol=0,abs_tol=1e-12):raise ValueError('native step duration differs from actual configuration')
  world=R.T@np.r_[native[:2],0.];world[2]=native[2]
  if not np.allclose(world,r['velocity_input_world_mps_radps'],rtol=0,atol=1e-9):raise ValueError('actual consumed input frame mismatch')
  target='applied'if stage=='native_applied'else 'consumed';events[target].append(dict(time=r['physical_s'],seq=r['seq'],value=project(world,heading),parent=r['parent']))
  if target=='consumed':
   if not r['has_step_output']:raise ValueError('missing actual step output')
   step_rows.append(r)
 out=finish(events,time_s,'initial_heading')
 for field in ['velocity_input_native_mps_radps','velocity_input_world_mps_radps','step_output_native_m_rad','step_output_world_m_rad','planned_step_average_native_mps_radps','planned_step_average_world_mps_radps','R_world_to_mid']:
  out['bwc_'+field]=np.asarray([r[field]for r in step_rows])
 out['bwc_step_duration_s']=np.asarray([r['step_duration_s']for r in step_rows]);out['bwc_step_output_time_s']=np.asarray([r['physical_s']for r in step_rows]);out['bwc_command_scope']=np.asarray('public consumed command is actual velocity INPUT; clipped planned step is separate OUTPUT, never measured speed')
 return out
