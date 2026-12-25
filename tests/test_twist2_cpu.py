import math
import numpy as np
import pytest
import sys
from types import SimpleNamespace
from openmotion.integrations.twist2.runtime import Replay,euler_wxyz,inverse_xyzw,verify_assets


def test_quaternion_axes_and_inverse():
    q=np.array([math.cos(.3),0,0,math.sin(.3)])
    np.testing.assert_allclose(euler_wxyz(q),[0,0,.6],atol=1e-15)
    np.testing.assert_allclose(inverse_xyzw(q[[1,2,3,0]],np.array([1.,0,0])),[math.cos(.6),-math.sin(.6),0],atol=1e-15)


def test_missing_assets_fail_before_runtime(tmp_path):
    with pytest.raises(FileNotFoundError):verify_assets(tmp_path)


def test_target_required_before_pd():
    replay=object.__new__(Replay);replay.target=None
    with pytest.raises(ValueError,match='policy target required'):replay.torque(np.zeros(36),np.zeros(35))


def test_schedule_phase_without_physics(monkeypatch):
    events=[]
    replay=object.__new__(Replay)
    replay.model=object();replay.data=SimpleNamespace(qpos=np.zeros(36),qvel=np.zeros(35),ctrl=np.zeros(29))
    replay.reset_buffers()
    replay.reference=SimpleNamespace(command=lambda t:events.append(('reference',round(t,3))) or np.zeros(35))
    replay.observation=lambda c,q,v:np.zeros((1,1432),dtype=np.float32)
    replay.infer=lambda obs:events.append(('policy',replay.tick_index))
    replay.torque=lambda q,v:np.zeros(29)
    monkeypatch.setitem(sys.modules,'mujoco',SimpleNamespace(mj_step=lambda m,d:events.append(('fake_step',replay.tick_index))))
    for _ in range(41):replay.tick()
    assert [v for k,v in events if k=='reference']==[0.,.02,.04]
    assert [v for k,v in events if k=='policy']==[0,10,20,30,40]
    assert events[:3]==[('reference',0.),('policy',0),('fake_step',0)]


def test_last_action_is_saved_before_clipping():
    replay=object.__new__(Replay)
    replay.parameters=SimpleNamespace(action_scale=np.full(29,.5),default_dof_pos=np.zeros(29))
    replay.policy=SimpleNamespace(get_inputs=lambda:[SimpleNamespace(name='input')],
                                 run=lambda *args:[np.full((1,29),12.,dtype=np.float32)])
    replay.infer(np.zeros((1,1432),dtype=np.float32))
    np.testing.assert_array_equal(replay.last_action,np.full(29,12.))
    np.testing.assert_array_equal(replay.target,np.full(29,5.))
