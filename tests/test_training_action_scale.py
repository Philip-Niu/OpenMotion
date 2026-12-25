from openmotion.training.mjlab_biped import BipedSpec, action_scale


def test_action_scale_uses_effective_manual_stiffness():
    spec = BipedSpec(key='synthetic', label='Synthetic', model='',
                     root_body='base', foot_sites=('left_foot', 'right_foot'),
                     manual_kp={'hip': 100.0}, manual_kd={'hip': 2.0})
    summary = {'actuators': {'hip': {'stiffness': 1.0}},
               'effort': {'hip': 100.0}}
    assert action_scale(spec, summary)['hip'] == 0.25
