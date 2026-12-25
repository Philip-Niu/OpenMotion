"""Model identity must preserve physics/asset distinctions while ignoring paths."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from openmotion.sim.model_identity import semantic_model_sha256

MESH = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"


def model(mesh_name="short.obj"):
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco>
        <option timestep=".002" gravity="0 0 -9.81"/>
        <asset><mesh name="shape" file="{mesh_name}"/>
          <texture name="color" type="2d" builtin="flat" width="4" height="4" rgb1=".3 .5 .7"/>
          <material name="paint" texture="color"/></asset>
        <worldbody><geom name="ground" type="plane" size="2 2 .1"/>
          <body name="base" pos="0 0 1"><freejoint/><geom name="mesh" type="mesh" mesh="shape" material="paint" mass="1"/>
            <body pos="0 0 -.2"><joint name="knee" damping=".1"/><geom name="foot" size=".04" mass=".1"/></body>
          </body></worldbody>
        <contact><pair geom1="ground" geom2="foot" friction=".8 .8 .005 .0001 .0001"/></contact>
        <actuator><position joint="knee" kp="10"/></actuator></mujoco>""",
        assets={mesh_name: MESH},
    )


def raw_digest(m):
    import hashlib
    data = np.zeros(mujoco.mj_sizeModel(m), dtype=np.uint8)
    mujoco.mj_saveModel(m, buffer=data)
    return hashlib.sha256(data.tobytes()).hexdigest()


def test_asset_path_length_changes_raw_storage_but_not_model_identity():
    a, b = model(), model("different_directory/" + "long_name_" * 20 + ".obj")
    assert a.npaths != b.npaths and a.nbuffer != b.nbuffer
    assert raw_digest(a) != raw_digest(b)
    assert semantic_model_sha256(a) == semantic_model_sha256(b)


@pytest.mark.parametrize("field,index", [
    ("body_mass", (1,)),
    ("dof_damping", (6,)),
    ("actuator_gainprm", (0, 0)),
    ("mesh_vert", (0, 0)),
    ("tex_data", (0,)),
    ("pair_friction", (0, 0)),
    ("pair_solref", (0, 0)),
])
def test_physics_and_resource_arrays_change_identity(field, index):
    m = model()
    before = semantic_model_sha256(m)
    getattr(m, field)[index] += 1
    assert semantic_model_sha256(m) != before


@pytest.mark.parametrize("field,value", [
    ("timestep", .004),
    ("iterations", 17),
    ("integrator", 1),
])
def test_nested_solver_options_change_identity(field, value):
    m = model()
    before = semantic_model_sha256(m)
    setattr(m.opt, field, value)
    assert semantic_model_sha256(m) != before


def test_nested_gravity_statistics_and_visual_parameters_change_identity():
    for mutate in [
        lambda m: m.opt.gravity.__setitem__(2, -8.0),
        lambda m: setattr(m.stat, "extent", m.stat.extent + 1),
        lambda m: setattr(m.vis.quality, "shadowsize", m.vis.quality.shadowsize + 1),
    ]:
        m = model()
        before = semantic_model_sha256(m)
        mutate(m)
        assert semantic_model_sha256(m) != before
