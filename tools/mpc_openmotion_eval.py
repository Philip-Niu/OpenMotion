"""Evaluate the native MPC sim on OpenMotion flat / stop-go schedules.

Runs a rclpy node that subscribes to /tf, records the world->pelvis pose on the simulator
clock, and publishes the MPC normalized velocity command. This is a native-controller
evaluation, not the OpenMotion RobotEnv protocol; all metrics are derived from the raw
recorded samples and saved with them.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage
from humanoid_mpc_msgs.msg import WalkingVelocityCommand

MAX_VEL_X = 2.4  # maxDisplacementVelocityX in the G1 reference config (m/s)
HEIGHT_M = 0.79  # G1 standing pelvis height used for normalization (approximate)


class Evaluator(Node):
    def __init__(self, task: str, normalized_gain: float = 1.0):
        super().__init__('mpc_openmotion_eval')
        self.task = task
        self.normalized_gain = normalized_gain
        self.samples = []
        self.start_stamp = None
        self.pub = self.create_publisher(WalkingVelocityCommand, '/humanoid/walking_velocity_command', 10)
        self.create_subscription(TFMessage, '/tf', self.on_tf, 50)
        self.create_timer(0.05, self.publish_command)

    def on_tf(self, msg: TFMessage):
        for tr in msg.transforms:
            if tr.child_frame_id != 'pelvis' or tr.header.frame_id != 'world':
                continue
            stamp = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
            if self.start_stamp is None:
                self.start_stamp = stamp
            t = stamp - self.start_stamp
            p = tr.transform.translation
            q = tr.transform.rotation
            self.samples.append({
                't': float(t), 'x': float(p.x), 'y': float(p.y), 'z': float(p.z),
                'qx': float(q.x), 'qy': float(q.y), 'qz': float(q.z), 'qw': float(q.w),
            })

    def command_normalized(self, t: float) -> float:
        base = 0.12 * math.sqrt(9.81 * HEIGHT_M) / MAX_VEL_X * self.normalized_gain
        if self.task == 'flat_tracking':
            return base
        if self.task == 'stop_go':
            if t < 5.0:
                return base
            if t < 9.0:
                return 0.0
            return base
        raise ValueError(self.task)

    def publish_command(self):
        if not self.samples:
            return
        t = self.samples[-1]['t']
        msg = WalkingVelocityCommand()
        msg.linear_velocity_x = float(self.command_normalized(t))
        msg.linear_velocity_y = 0.0
        msg.desired_pelvis_height = 0.7925
        msg.angular_velocity_z = 0.0
        self.pub.publish(msg)


def metrics(task: str, samples: list[dict]) -> dict:
    if len(samples) < 10:
        return {'error': 'too_few_samples', 'n': len(samples)}
    import numpy as np
    t = np.array([s['t'] for s in samples])
    x = np.array([s['x'] for s in samples])
    y = np.array([s['y'] for s in samples])
    z = np.array([s['z'] for s in samples])
    qw = np.array([s['qw'] for s in samples])
    tilt = 2 * np.arccos(np.clip(np.abs(qw), -1, 1))
    dt = np.diff(t)
    vx = np.diff(x) / np.where(dt > 0, dt, np.nan)
    command = 0.12 * math.sqrt(9.81 * HEIGHT_M)
    out = {
        'task': task, 'n': int(len(samples)), 'sim_duration_s': float(t[-1] - t[0]),
        'forward_m': float(x[-1] - x[0]), 'forward_heights': float((x[-1] - x[0]) / HEIGHT_M),
        'max_lateral_m': float(np.max(np.abs(y - y[0]))),
        'max_lateral_H': float(np.max(np.abs(y - y[0])) / HEIGHT_M),
        'max_tilt_rad': float(np.max(tilt)), 'min_z_m': float(np.min(z)), 'max_z_m': float(np.max(z)),
        'command_mps': float(command),
        'mean_forward_speed_mps': float((x[-1] - x[0]) / (t[-1] - t[0])),
    }
    if task == 'flat_tracking':
        out['tracking_rmse_mps'] = float(np.sqrt(np.nanmean((vx - command) ** 2)))
    if task == 'stop_go':
        stop = (t[:-1] >= 5.0) & (t[:-1] < 9.0)
        out['stop_window_mean_speed_mps'] = float(np.nanmean(np.abs(vx[stop]))) if stop.any() else None
        restart_start = np.where(t >= 9.0)[0]
        if len(restart_start):
            out['restart_displacement_m'] = float(x[-1] - x[restart_start[0]])
        out['final_speed_error_mps'] = float(abs(np.nanmean(vx[t[:-1] >= t[-1] - 2.0]) - command))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('flat_tracking', 'stop_go'))
    parser.add_argument('--duration', type=float, default=22.0)
    parser.add_argument('--out', required=True)
    parser.add_argument('--normalized-gain', type=float, default=1.0)
    args = parser.parse_args()
    rclpy.init()
    node = Evaluator(args.task, args.normalized_gain)
    while rclpy.ok() and (not node.samples or node.samples[-1]['t'] < args.duration):
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()
    result = metrics(args.task, node.samples)
    result['samples'] = node.samples
    Path(args.out).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'samples'}, indent=2))


if __name__ == '__main__':
    main()
