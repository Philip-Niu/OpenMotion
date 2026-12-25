from openmotion.bench.basic_qualification import PROTOCOL, evaluate_basic_walk


def test_small_body_forward_is_scaled_by_height():
    report = evaluate_basic_walk(forward_m=0.557, height_m=0.125, max_tilt_rad=0.08,
                                 alternating_support_transfers=8,
                                 command_consumed=True,
                                 requested_speed_mps=0.2, actual_speed_mps=0.028)
    assert report['forward_H'] > 4.0
    assert report['qualified_basic_walking'] is True
    assert report['protocol'] == PROTOCOL['version']


def test_scaled_protocol_still_rejects_standing_or_sliding():
    report = evaluate_basic_walk(forward_m=0.01, height_m=1.0, max_tilt_rad=0.05,
                                 alternating_support_transfers=100,
                                 command_consumed=True,
                                 requested_speed_mps=0.3, actual_speed_mps=0.001)
    assert report['qualified_basic_walking'] is False
    assert report['checks']['forward_progress'] is False


def test_no_alternating_support_or_command_is_not_a_walk():
    report = evaluate_basic_walk(forward_m=4.0, height_m=1.0, max_tilt_rad=0.05,
                                 alternating_support_transfers=0,
                                 command_consumed=False,
                                 requested_speed_mps=0.3, actual_speed_mps=0.2)
    assert report['qualified_basic_walking'] is False
    assert report['checks']['alternating_support'] is False
    assert report['checks']['command_consumed'] is False
