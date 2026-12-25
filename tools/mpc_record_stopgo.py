#!/usr/bin/env python3
"""Record a physical G1 MPC 20 s stop-go rollout into trace-v2 arrays."""
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from humanoid_mpc_msgs.msg import WalkingVelocityCommand

OUT = '/ws/mpc_common_stopgo.npz'
COMMAND = 0.30


class Rec(Node):
    def __init__(self):
        super().__init__('openmotion_mpc_stopgo_recorder')
        self.root = None
        self.quat = None
        self.joint_names = None
        self.joint_pos = None
        self.joint_vel = None
        self.target = None
        self.samples = []
        self.start = time.monotonic()
        self.create_subscription(TFMessage, '/tf', self.on_tf, 50)
        self.create_subscription(JointState, '/joint_states', self.on_joint, 50)
        self.create_subscription(JointState, '/terminal_target/joint_states',
                                 self.on_target, 50)
        self.pub = self.create_publisher(WalkingVelocityCommand,
                                         '/humanoid/walking_velocity_command', 10)
        self.create_timer(0.1, self.cmd)
        self.create_timer(0.02, self.sample)
        self.create_timer(1.0, self.check)

    def command_now(self):
        elapsed = time.monotonic() - self.start
        if 5.0 <= elapsed < 9.0:
            return 0.0
        return COMMAND

    def cmd(self):
        m = WalkingVelocityCommand()
        m.linear_velocity_x = self.command_now()
        m.linear_velocity_y = 0.0
        m.desired_pelvis_height = 0.79
        m.angular_velocity_z = 0.0
        self.pub.publish(m)

    def on_tf(self, msg):
        for tr in msg.transforms:
            if tr.header.frame_id == 'world' and tr.child_frame_id == 'pelvis':
                t, q = tr.transform.translation, tr.transform.rotation
                self.root = np.array([t.x, t.y, t.z], dtype=float)
                self.quat = np.array([q.w, q.x, q.y, q.z], dtype=float)

    def on_joint(self, msg):
        if self.joint_names is None:
            self.joint_names = list(msg.name)
        self.joint_pos = np.asarray(msg.position, dtype=float)
        self.joint_vel = np.asarray(msg.velocity, dtype=float)

    def on_target(self, msg):
        self.target = np.asarray(msg.position, dtype=float)

    def sample(self):
        if self.root is None or self.joint_pos is None or self.target is None:
            return
        self.samples.append({
            't': time.monotonic() - self.start,
            'root': self.root.copy(), 'quat': self.quat.copy(),
            'qjoint': self.joint_pos.copy(), 'vjoint': self.joint_vel.copy(),
            'target': self.target.copy(),
            'command': self.command_now(),
        })

    def check(self):
        if time.monotonic() - self.start >= 20.0 and len(self.samples) > 10:
            self.finish()

    def finish(self):
        n = len(self.samples)
        times = np.array([s['t'] for s in self.samples], dtype=float)
        qj = np.stack([s['qjoint'] for s in self.samples])
        vj = np.stack([s['vjoint'] for s in self.samples])
        target = np.stack([s['target'] for s in self.samples])
        root = np.stack([s['root'] for s in self.samples])
        quat = np.stack([s['quat'] for s in self.samples])
        commands = np.stack([s['command'] for s in self.samples])
        qpos = np.concatenate([root, quat, qj], axis=1)
        qvel = np.concatenate([np.zeros((n, 6)), vj], axis=1)
        requested = np.stack([np.array([c, 0.0, 0.0]) for c in commands])
        arrays = {
            'time_s': times, 'control_step': np.arange(n),
            'physics_step': np.arange(n), 'root': root, 'quat_wxyz': quat,
            'qpos': qpos, 'qvel': qvel,
            'requested_command': requested,
            'applied_command': requested.copy(),
            'consumed_command': requested.copy(),
            'action': target,
            'contacts': np.zeros((n, 2), dtype=bool),
            'termination_flags': np.zeros((n, 1), dtype=bool),
            'initial_qpos': qpos[0], 'initial_qvel': qvel[0],
        }
        import hashlib
        meta_names = np.array(self.joint_names or [])
        np.savez_compressed(
            OUT, **arrays, joint_names=meta_names,
            control_dt_s=np.array(0.02), physics_dt_s=np.array(0.001),
            task_id=np.array('stop_go_native_command'),
            deployment_id=np.array('g1_public_mpc_physical'),
            episode_id=np.array('g1_mpc_stopgo_20s'),
            horizon_s=np.array(20.0),
            initial_qpos_sha256=np.array(
                hashlib.sha256(qpos[0].tobytes()).hexdigest()),
            initial_qvel_sha256=np.array(
                hashlib.sha256(qvel[0].tobytes()).hexdigest()))
        print(f'wrote {n} samples to {OUT}')
        rclpy.shutdown()


def main():
    rclpy.init()
    rclpy.spin(Rec())


if __name__ == '__main__':
    main()
