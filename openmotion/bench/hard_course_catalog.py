"""Bodies with recorded hard-course v3 evidence.

Kept as a literal assignment because the renderer reads this file with
``ast.literal_eval`` instead of importing MuJoCo-dependent code.

``robot_id -> (display name, method key)`` in render order.
"""

ROBOTS = {
    'unitree_g1_mjlab': ('Unitree G1 (mjlab terrain)', 'mjlab_velocity'),
}
