"""Read-only velocity measurement at explicitly bound native command points.

Bindings are intentionally limited to source-audited deployments. Body axes and
inertial principal axes are different objects. All returned arrays are copies.
"""
from __future__ import annotations

import numpy as np


def bind_velocity_point(model, deployment_id, trunk_body_name):
    import mujoco
    sensors = {'pg_unitree_g1': 'local_linvel_pelvis',
               'pg_booster_t1': 'local_linvel'}
    if deployment_id not in (*sensors, 'microduck_velocity_v1'):
        raise ValueError('deployment has no source-audited velocity point')
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trunk_body_name)
    if body <= 0:
        raise ValueError('trunk body missing or world')
    result = dict(deployment_id=deployment_id, body_id=body,
                  body_name=trunk_body_name, axis_frame='trunk_body')
    if deployment_id in sensors:
        name = sensors[deployment_id]
        sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sensor < 0 or model.sensor_type[sensor] != mujoco.mjtSensor.mjSENS_VELOCIMETER:
            raise ValueError('native sensor must be a velocimeter')
        if model.sensor_objtype[sensor] != mujoco.mjtObj.mjOBJ_SITE or model.sensor_dim[sensor] != 3:
            raise ValueError('native velocimeter must reference a 3D site')
        site = int(model.sensor_objid[sensor])
        if model.site_bodyid[site] != body:
            raise ValueError('native sensor site belongs to a different body')
        if not np.allclose(np.abs(model.site_quat[site]), [1., 0., 0., 0.], atol=1e-12, rtol=0):
            raise ValueError('native sensor site axes differ from trunk body axes')
        result.update(kind='site', point_id=site, point_name=model.site(site).name,
                      sensor_name=name, sensor_id=sensor,
                      sensor_adr=int(model.sensor_adr[sensor]),
                      local_offset_m=model.site_pos[site].tolist())
    else:
        joints = list(range(int(model.body_jntadr[body]),
                            int(model.body_jntadr[body]+model.body_jntnum[body])))
        if len(joints) != 1 or model.jnt_type[joints[0]] != mujoco.mjtJoint.mjJNT_FREE or model.body_parentid[body] != 0:
            raise ValueError('native root-origin binding requires one free root joint')
        result.update(kind='body_origin', point_id=body, point_name=trunk_body_name,
                      sensor_name=None, local_offset_m=[0., 0., 0.],
                      root_dof_adr=int(model.jnt_dofadr[joints[0]]))
    return result


def measure_velocity_point(model, data, binding):
    """Measure COM, angular and native-point velocities on refreshed data.

    The independent native value comes from the velocimeter or free-root qvel.
    No forward/step call is made here and live controller state is untouched.
    """
    import mujoco
    body = binding['body_id']
    rotation = data.xmat[body].reshape(3, 3)
    spatial = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, spatial, 0)
    point = (data.site_xpos[binding['point_id']] if binding['kind'] == 'site'
             else data.xpos[body])
    com = data.xipos[body]
    velocity = spatial[3:] + np.cross(spatial[:3], point-com)
    if binding['kind'] == 'site':
        adr = binding['sensor_adr']
        native = data.sensordata[adr:adr+3]
    else:
        adr = binding['root_dof_adr']
        native = rotation.T @ data.qvel[adr:adr+3]
    result = dict(native_velocity_body=rotation.T @ velocity,
                  com_velocity_body=rotation.T @ spatial[3:],
                  angular_velocity_world=spatial[:3], com_velocity_world=spatial[3:],
                  point_world=point, com_world=com, body_rotation_world=rotation,
                  native_sensor_velocity_body=native)
    return {key: np.array(value, copy=True) for key, value in result.items()}
