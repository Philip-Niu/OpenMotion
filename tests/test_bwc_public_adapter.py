from pathlib import Path
import sys,json
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integrations/baseline_walking_controller'))
from ordered_adapter import legacy,framed

def test_legacy_preserves_input_output_and_relative_scope():
 text='0,3.006,3.01,request,.3419005118451857,0,0,0,0,0,-1,0\n1,3.006,3.01,apply,.3419005118451857,0,0,0,0,0,-1,0\n2,3.011,3.015,consume,.3419005118451857,0,0,.15,0,0,1,.00676\n'
 a=legacy(text,np.array([0.,3.006,3.011,23.006]),.8)
 assert str(a['requested_command_frame'])=='foot_midpose_relative'
 assert not a['requested_command_available'][0]
 assert a['consumed_command'][-1,0]==pytest.approx(.3419005118451857)
 assert a['bwc_step_output_native_m_rad'][0,0]==.15
 assert a['bwc_planned_step_average_native_mps_radps'][0,0]==pytest.approx(.1875)

def journal(clock='live_mujoco'):
 c=dict(clock_kind=clock,requested_frame='world',initial_heading_rad=0.,requested=[.1,.04,.17],requested_world=[.1,.04,.17],R_world_to_mid=[0,1,0,-1,0,0,0,0,1],velocity_input_native_mps_radps=[.04,-.1,.17],velocity_input_world_mps_radps=[.1,.04,.17],step_output_native_m_rad=[.032,-.08,.136],step_output_world_m_rad=[.08,.032,.136],planned_step_average_native_mps_radps=[.04,-.1,.17],planned_step_average_world_mps_radps=[.1,.04,.17],has_step_output=True,step_duration_s=.8)
 return [dict(c,seq=0,parent=-1,stage='requested',physical_s=3.),dict(c,seq=1,parent=0,stage='native_applied',physical_s=3.005),dict(c,seq=2,parent=1,stage='future_step_consumed',physical_s=3.005)]
def enc(r):return '\n'.join(json.dumps(x)for x in r)

def test_world_maps_into_physical_startup_heading_with_real_input_not_output():
 a=framed(enc(journal()),np.array([0.,3.,3.005,23.]),np.array([0,0,.8275,2**-.5,0,0,2**-.5]))
 assert np.allclose(a['requested_event_command'][0],[.04,-.1,.17])
 assert np.allclose(a['consumed_event_command'][0],[.04,-.1,.17])
 assert np.array_equal(a['bwc_step_output_native_m_rad'],[[.032,-.08,.136]])

def test_offline_cannot_be_exported_as_live():
 with pytest.raises(ValueError,match='offline'):framed(enc(journal('retained_timestamp_offline_no_physics')),np.array([0.,3.,23.]),np.array([0,0,1,1,0,0,0]))

@pytest.mark.parametrize('bad',['future_parent','rotation','duplicate','nonrotation'])
def test_inconsistent_actual_journal_fails(bad):
 r=journal()
 if bad=='future_parent':r[1]['parent']=2
 if bad=='rotation':r[1]['velocity_input_world_mps_radps']=[9,0,0]
 if bad=='duplicate':r[2]['seq']=1
 if bad=='nonrotation':r[1]['R_world_to_mid']=[0,2,0,-.5,0,0,0,0,1]
 with pytest.raises(ValueError):framed(enc(r),np.array([0.,3.,23.]),np.array([0,0,1,1,0,0,0]))


def test_trace_writer_never_exceeds_cap():
 import io
 from adapt import CappedFile
 file=io.BytesIO()
 with pytest.raises(OSError,match='budget'):np.savez_compressed(CappedFile(file,128),x=np.arange(1000))
 assert len(file.getvalue())<=128


def test_shared_model_resource_is_never_overwritten(tmp_path):
 from native_replay import ensure_model_resource
 path=tmp_path/'model.mjb';ensure_model_resource(path,b'original');stamp=path.stat().st_mtime_ns
 ensure_model_resource(path,b'original');assert path.stat().st_mtime_ns==stamp
 with pytest.raises(ValueError,match='refusing overwrite'):ensure_model_resource(path,b'different')
 assert path.read_bytes()==b'original'


def test_supported_bwc_generators_cover_all_four_compiled_methods():
 from adapt import SUPPORTED_BWC_GENERATORS
 assert set(SUPPORTED_BWC_GENERATORS)=={'PreviewControlZmp','FootGuidedControl','IntrinsicallyStableMpc','DdpZmp'}
