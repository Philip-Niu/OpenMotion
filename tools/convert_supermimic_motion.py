"""Convert a measured native G1 MuJoCo CSV into the official SuperMimic motion schema.
No simulation is executed here; the output is processed reference data, not a new experiment.
"""
from pathlib import Path
import argparse,csv,json,hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def resources(xml):
    """Hash original MJCF and explicitly referenced mesh/texture/include bytes."""
    found={};pending=[Path(xml).resolve()]
    while pending:
        p=pending.pop()
        if str(p) in found:continue
        found[str(p)]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
        root=ET.parse(p).getroot();compiler=root.find('compiler')
        meshdir=compiler.get('meshdir','') if compiler is not None else ''
        texturedir=compiler.get('texturedir','') if compiler is not None else ''
        for element in root.iter():
            file=element.get('file')
            if not file:continue
            sub=p.parent/(meshdir if element.tag=='mesh' else texturedir if element.tag=='texture' else '')/file
            sub=sub.resolve()
            if not sub.is_file():raise FileNotFoundError(sub)
            if element.tag=='include':pending.append(sub)
            else:found[str(sub)]={'path':str(sub),'sha256':sha(sub),'bytes':sub.stat().st_size}
    return list(found.values())

def convert(state_csv,meta_tsv,source_xml,target_xml,output,start=4.,stop=18.,fps=50.):
 import mujoco
 paths=list(map(Path,[state_csv,meta_tsv,source_xml,target_xml]));state_csv,meta_tsv,source_xml,target_xml=paths
 output=Path(output)
 if output.exists() or output.with_suffix('.provenance.json').exists():raise FileExistsError(output)
 source=mujoco.MjModel.from_xml_path(str(source_xml));target=mujoco.MjModel.from_xml_path(str(target_xml))
 data=np.genfromtxt(state_csv,delimiter=',',names=True);t=data['physics_time'];assert np.all(np.diff(t)>0),'Nonincreasing physical time'
 assert 0<=start<stop<=t[-1] and fps>0
 joints=[]
 for line in meta_tsv.read_text().splitlines():
  a=line.split('\t')
  if a[0]=='joint':joints.append(dict(index=int(a[1]),name=a[2],qpos=int(a[3]),qvel=int(a[4])))
 free=[j for j in joints if source.jnt_type[j['index']]==mujoco.mjtJoint.mjJNT_FREE]
 assert len(free)==1 and free[0]['qpos']==0 and free[0]['qvel']==0
 src={j['name']:j for j in joints if j not in free}
 targetids=[i for i in range(target.njnt) if target.jnt_type[i]==mujoco.mjtJoint.mjJNT_HINGE]
 names=[target.joint(i).name for i in targetids]
 assert len(names)==29 and set(names)==set(src),'Joint identity mismatch'
 kin=[]
 for tid,name in zip(targetids,names):
  j=src[name];sid=j['index'];assert source.joint(sid).name==name
  assert int(source.jnt_qposadr[sid])==j['qpos'] and int(source.jnt_dofadr[sid])==j['qvel']
  assert np.allclose(source.jnt_axis[sid],target.jnt_axis[tid],atol=1e-10),'Joint axis mismatch: '+name
  assert np.allclose(source.jnt_pos[sid],target.jnt_pos[tid],atol=1e-10),'Joint anchor mismatch: '+name
  assert abs(source.qpos0[j['qpos']]-target.qpos0[target.jnt_qposadr[tid]])<1e-10,'Joint reference mismatch: '+name
  sb,tb=int(source.jnt_bodyid[sid]),int(target.jnt_bodyid[tid])
  kin.append({'joint':name,'source_qpos_adr':j['qpos'],'source_qvel_adr':j['qvel'],'target_qpos_adr':int(target.jnt_qposadr[tid]),'axis':target.jnt_axis[tid].tolist(),'source_body_pos':source.body_pos[sb].tolist(),'target_body_pos':target.body_pos[tb].tolist(),'body_pos_difference_m':float(np.linalg.norm(source.body_pos[sb]-target.body_pos[tb])),'body_quat_abs_dot':float(abs(source.body_quat[sb]@target.body_quat[tb]))})
 q=np.column_stack([data[f'qpos_{i}'] for i in range(source.nq)]);v=np.column_stack([data[f'qvel_{i}'] for i in range(source.nv)])
 assert np.isfinite(q).all() and np.isfinite(v).all()
 quat=q[:,3:7].copy();normerr=float(np.max(abs(np.linalg.norm(quat,axis=1)-1)));assert normerr<1e-6
 quat/=np.linalg.norm(quat,axis=1)[:,None]
 for i in range(1,len(quat)):
  if quat[i-1]@quat[i]<0:quat[i]*=-1
 rotations=Rotation.from_quat(quat[:,[1,2,3,0]])
 ang_world=rotations.apply(v[:,3:6])
 # Independently confirm the local-free-joint angular-velocity convention.
 check=mujoco.MjData(source);errs=[]
 for k in np.linspace(np.searchsorted(t,start),np.searchsorted(t,stop)-1,12,dtype=int):
  check.qpos[:]=q[k];check.qvel[:]=v[k];mujoco.mj_forward(source,check);vel=np.empty(6)
  mujoco.mj_objectVelocity(source,check,mujoco.mjtObj.mjOBJ_BODY,int(source.jnt_bodyid[free[0]['index']]),vel,0)
  errs.append(float(np.max(abs(vel[:3]-ang_world[k]))))
 assert max(errs)<1e-8,'Free-joint angular-velocity frame validation failed'
 times=start+np.arange(round((stop-start)*fps)+1)/fps
 interp=lambda x:np.column_stack([np.interp(times,t,x[:,i]) for i in range(x.shape[1])])
 qp=interp(np.column_stack([q[:,src[n]['qpos']] for n in names]));qv=interp(np.column_stack([v[:,src[n]['qvel']] for n in names]))
 limits=[]
 for c,tid in enumerate(targetids):
  low,high=target.jnt_range[tid];viol=float(max(0,low-qp[:,c].min(),qp[:,c].max()-high)) if target.jnt_limited[tid] else 0.
  assert viol<=1e-6,'Target hard joint limit violation: '+names[c]
  limits.append({'joint':names[c],'observed_min':float(qp[:,c].min()),'observed_max':float(qp[:,c].max()),'target_range':[float(low),float(high)],'hard_limit_violation':viol,'max_abs_joint_velocity':float(abs(qv[:,c]).max())})
 outquat=Slerp(t,rotations)(times).as_quat()[:,[3,0,1,2]]
 for i in range(1,len(outquat)):
  if outquat[i-1]@outquat[i]<0:outquat[i]*=-1
 result={'root_pos_w':interp(q[:,:3]).astype('float32'),'root_quat_w':outquat.astype('float32'),'root_lin_vel_w':interp(v[:,:3]).astype('float32'),'root_ang_vel_w':interp(ang_world).astype('float32'),'joint_pos':qp.astype('float32'),'joint_vel':qv.astype('float32'),'joint_names':np.asarray(names),'fps':np.asarray(fps,dtype='float64')}
 output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(output,**result)
 provenance={'schema':'openmotion.measured_mpc_to_supermimic_reference.v1','source_model_resources':resources(source_xml),'target_model_resources':resources(target_xml),'sources':[{ 'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in paths],'output_sha256':sha(output),'output_frames':len(times),'fps':fps,'source_interval_s':[start,stop],'output_reference_duration_s':(len(times)-1)/fps,'source_timestamp_intervals_s':[float(np.diff(t).min()),float(np.diff(t).max())],'transformations':['Keep original global root coordinates; no rebasing, pose reset or motion synthesis.',f'Uniform{fps:g}Hz inclusive source{start:g}–{stop:g}s; interpolate scalar positions and measured velocities linearly; quaternion shortest-path SLERP with sign continuity.','MuJoCo free-joint qvel angular part is body-local; rotate each native sample by wxyz root quaternion into world, then interpolate world angular velocity.','Map hinge positions and velocities by exact names and recorded qpos/dof addresses into target model joint order.','Preserve native measured joint velocities; do not replace with finite-difference targets.','Float32 runtime arrays; Unicode joint names; scalar float64 fps.'],'quaternion_norm_max_error_before_normalization':normerr,'world_angular_velocity_mujoco_check_max_error':max(errs),'kinematics':kin,'limits':limits,'semantics':'Processed reference from an existing physical rollout; no new experiment, no trained SuperMimic policy, no performance result.','conversion_source_sha256':sha(__file__)}
 output.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');return provenance

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for a in ['state-csv','meta-tsv','source-xml','target-xml','output']:p.add_argument('--'+a,required=True)
 p.add_argument('--start',type=float,default=4.);p.add_argument('--stop',type=float,default=18.);p.add_argument('--fps',type=float,default=50.)
 a=p.parse_args();print(json.dumps(convert(**vars(a)),indent=2))
if __name__=='__main__':main()
