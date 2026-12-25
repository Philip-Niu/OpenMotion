import importlib.util,json,csv
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip('scipy')
mujoco=pytest.importorskip('mujoco')
SPEC=importlib.util.spec_from_file_location('convert_supermimic_motion',Path(__file__).parents[1]/'tools/convert_supermimic_motion.py')
mod=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(mod)

def fixture_files(tmp_path):
 bodies=''.join(f'<body name="b{i}" pos="0 0 {0.01*i}"><joint name="j{i}" axis="1 0 0" range="-1 1"/><geom type="sphere" size=".01" mass=".1"/></body>' for i in range(29))
 xml='<mujoco><compiler angle="radian"/><worldbody><body name="pelvis" pos="0 0 1"><freejoint name="root"/><geom type="sphere" size=".1" mass="1"/>'+bodies+'</body></worldbody></mujoco>'
 src=tmp_path/'source.xml';dst=tmp_path/'target.xml';src.write_text(xml);dst.write_text(xml);model=mujoco.MjModel.from_xml_path(str(src))
 meta=tmp_path/'meta.tsv';meta.write_text('\n'.join(f'joint\t{i}\t{model.joint(i).name}\t{model.jnt_qposadr[i]}\t{model.jnt_dofadr[i]}' for i in range(model.njnt)))
 data=[]
 for t in [0,.02,.04,.06]:
  q=model.qpos0.copy();q[3:7]=[2**-.5,0,0,2**-.5];v=np.zeros(model.nv);v[3]=1
  data.append([t,*q,*v])
 state=tmp_path/'state.csv'
 with state.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['physics_time']+[f'qpos_{i}' for i in range(model.nq)]+[f'qvel_{i}' for i in range(model.nv)]);w.writerows(data)
 return state,meta,src,dst

def test_physical_free_joint_velocity_is_rotated_into_world_and_unicode_names(tmp_path):
 args=fixture_files(tmp_path);out=tmp_path/'motion.npz';r=mod.convert(*args,out,start=0,stop=.06,fps=50)
 with np.load(out,allow_pickle=False) as x:
  assert x['joint_pos'].shape==(4,29)
  assert np.allclose(x['root_ang_vel_w'],[0,1,0],atol=1e-6)
  assert x['joint_names'].dtype.kind=='U'
  assert np.allclose(x['root_quat_w'],[2**-.5,0,0,2**-.5])
 assert r['world_angular_velocity_mujoco_check_max_error']<1e-8
 with pytest.raises(FileExistsError):mod.convert(*args,out,start=0,stop=.06,fps=50)

def test_incompatible_axis_never_silently_retargets(tmp_path):
 args=fixture_files(tmp_path);args[3].write_text(args[3].read_text().replace('axis="1 0 0"','axis="0 1 0"',1))
 with pytest.raises(AssertionError,match='Joint axis mismatch'):mod.convert(*args,tmp_path/'motion.npz',start=0,stop=.06,fps=50)

def test_duplicate_native_timestamp_rejected(tmp_path):
 args=fixture_files(tmp_path);s=args[0].read_text().splitlines();parts=s[3].split(',');parts[0]='0.02';s[3]=','.join(parts);args[0].write_text('\n'.join(s)+'\n')
 with pytest.raises(AssertionError,match='Nonincreasing'):mod.convert(*args,tmp_path/'motion.npz',start=0,stop=.06,fps=50)
