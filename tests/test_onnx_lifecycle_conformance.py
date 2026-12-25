"""Real ONNX CPU lifecycle conformance; synthetic weights, no simulator or training."""
from types import SimpleNamespace
import numpy as np
import pytest
from openmotion.policies.onnx import ObservationBlock, OnnxPolicyController, OnnxPolicySpec


@pytest.fixture
def recurrent_spec(tmp_path):
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnx')
    from onnx import TensorProto, helper, numpy_helper, save
    constants = []
    nodes = []
    for name, start, end in [('position', 0, 2), ('previous', 4, 6), ('command', 6, 7)]:
        for suffix, value in [('start', start), ('end', end), ('axis', 1)]:
            constants.append(numpy_helper.from_array(np.array([value], np.int64), name=f'{name}_{suffix}'))
        nodes.append(helper.make_node('Slice', ['obs', f'{name}_start', f'{name}_end', f'{name}_axis'], [name]))
    constants.append(numpy_helper.from_array(np.ones((1, 2), np.float32), name='one'))
    nodes += [helper.make_node('Add', ['position', 'previous'], ['a']),
              helper.make_node('Add', ['a', 'h_in'], ['b']),
              helper.make_node('Add', ['b', 'command'], ['actions']),
              helper.make_node('Add', ['h_in', 'one'], ['h_out'])]
    inputs = [helper.make_tensor_value_info('obs', TensorProto.FLOAT, [1, 7]),
              helper.make_tensor_value_info('h_in', TensorProto.FLOAT, [1, 2])]
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2]) for name in ('actions', 'h_out')]
    model = helper.make_model(helper.make_graph(nodes, 'episode_history', inputs, outputs, initializer=constants),
                              opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 10
    path = tmp_path / 'synthetic_recurrent.onnx'
    save(model, path)
    return OnnxPolicySpec(str(path), ('j2', 'j0'),
        (ObservationBlock('joint_pos_rel_home', 2), ObservationBlock('joint_vel', 2),
         ObservationBlock('last_action', 2), ObservationBlock('command', 1)),
        50, action_scale=.1, command_size=1, initial_command=(.25,),
        state_io=(('h_in', 'h_out'),))


def robot_and_observation():
    home = np.array([.5, .7, .9])
    position = np.array([1., 2., 3.], np.float32)
    velocity = np.array([.1, .2, .3], np.float32)
    # Detect accidental in-place assembly/scaling; preserve caller-owned physical arrays.
    for array in (home, position, velocity):
        array.flags.writeable = False
    return SimpleNamespace(joint_names=('j0', 'j1', 'j2'), home=home, dt=.005), {
        't': 0., 'joint_pos_rel_home': position, 'joint_vel': velocity}


def assert_clean_episode(controller, robot, obs):
    controller.reset(robot)
    packed = controller.assemble_observation(obs)
    np.testing.assert_array_equal(packed, np.array([[3., 1., .3, .1, 0., 0., .25]], np.float32))
    first = controller.act(obs)
    np.testing.assert_allclose(first.offsets, [.125, 0., .325], atol=1e-7)
    assert first.joint_names == robot.joint_names
    frozen = first.offsets.copy()
    first.offsets[:] = 999.  # A consumer must not be able to mutate held state.
    held = controller.act({**obs, 't': .005})
    np.testing.assert_allclose(held.offsets, frozen, atol=1e-7)
    second = controller.act({**obs, 't': .02})
    np.testing.assert_allclose(second.offsets, [.35, 0., .75], atol=1e-7)
    np.testing.assert_allclose(held.offsets, frozen, atol=1e-7)
    return frozen, second.offsets.copy()


def test_real_onnx_episode_reset_clears_state_action_command_and_clock(recurrent_spec):
    robot, obs = robot_and_observation()
    original = {key: value.copy() for key, value in obs.items() if isinstance(value, np.ndarray)}
    home = robot.home.copy()
    controller = OnnxPolicyController(recurrent_spec, providers=('CPUExecutionProvider',))
    first_episode = assert_clean_episode(controller, robot, obs)
    controller.set_command([9.])
    controller.act({**obs, 't': 1.})  # Dirty hidden state,previous action,command and evaluation clock.
    second_episode = assert_clean_episode(controller, robot, obs)
    for before, after in zip(first_episode, second_episode):
        np.testing.assert_array_equal(before, after)
    for key, value in original.items():
        np.testing.assert_array_equal(obs[key], value)
    np.testing.assert_array_equal(robot.home, home)


def test_real_onnx_controller_instances_do_not_share_episode_history(recurrent_spec):
    robot, obs = robot_and_observation()
    left = OnnxPolicyController(recurrent_spec, providers=('CPUExecutionProvider',))
    right = OnnxPolicyController(recurrent_spec, providers=('CPUExecutionProvider',))
    left.reset(robot)
    right.reset(robot)
    baseline = right.act(obs).offsets.copy()
    left.act(obs)
    left.set_command([8.])
    left.act({**obs, 't': .02})
    left.reset(robot)
    # Resetting/advancing another instance must not erase right's last_action or hidden state.
    np.testing.assert_allclose(right.act({**obs, 't': .02}).offsets, [.35, 0., .75], atol=1e-7)
    np.testing.assert_allclose(left.act(obs).offsets, baseline, atol=1e-7)

