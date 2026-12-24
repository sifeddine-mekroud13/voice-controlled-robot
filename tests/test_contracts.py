import math
import unittest

from pydantic import ValidationError

from voice_robot.contracts import Command, differential_wheel_speeds, ideal_endpoint, validate_command


def C(action, d=None, a=None):
    return Command(action=action, distance_m=d, angle_deg=a, reason="test")


class TestContract(unittest.TestCase):
    def test_extra_field_rejected(self):
        with self.assertRaises(ValidationError):
            Command(action="move", distance_m=0.5, angle_deg=None, reason="x", speed=2.0)

    def test_wrong_type_rejected(self):
        with self.assertRaises(ValidationError):
            Command(action="move", distance_m="0.5", angle_deg=None, reason="x")

    def test_unknown_action_rejected(self):
        with self.assertRaises(ValidationError):
            Command(action="fly", distance_m=None, angle_deg=None, reason="x")

    def test_missing_field_rejected(self):
        with self.assertRaises(ValidationError):
            Command(action="stop", distance_m=None, reason="x")


class TestValidator(unittest.TestCase):
    def test_move_ok_and_duration(self):
        d = validate_command(C("move", 0.5))
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.expected_sim_duration_s, 3.333, places=3)

    def test_backward_ok(self):
        self.assertTrue(validate_command(C("move", -0.2)).allowed)

    def test_bounds(self):
        for d in (5.0, 2.0, -1.5, 0.005, 0.0):
            self.assertFalse(validate_command(C("move", d)).allowed, d)
        self.assertTrue(validate_command(C("move", 1.0)).allowed)      # inclusive
        self.assertTrue(validate_command(C("move", 0.01)).allowed)
        self.assertFalse(validate_command(C("turn", a=270.0)).allowed)
        self.assertFalse(validate_command(C("turn", a=0.5)).allowed)
        self.assertTrue(validate_command(C("turn", a=-180.0)).allowed)

    def test_turn_duration(self):
        self.assertAlmostEqual(validate_command(C("turn", a=90.0)).expected_sim_duration_s, 2.618, places=3)

    def test_field_consistency(self):
        self.assertFalse(validate_command(C("move", 0.5, 90.0)).allowed)
        self.assertFalse(validate_command(C("turn", 0.5, 90.0)).allowed)
        self.assertFalse(validate_command(C("move")).allowed)
        self.assertFalse(validate_command(C("stop", 0.5)).allowed)

    def test_non_finite(self):
        self.assertFalse(validate_command(C("move", float("nan"))).allowed)
        self.assertFalse(validate_command(C("turn", a=float("inf"))).allowed)

    def test_clarify_reject_no_motion(self):
        self.assertFalse(validate_command(C("clarify")).allowed)
        self.assertFalse(validate_command(C("reject")).allowed)
        self.assertTrue(validate_command(C("stop")).allowed)

    def test_none(self):
        self.assertFalse(validate_command(None).allowed)


class TestKinematics(unittest.TestCase):
    def test_wheel_speeds(self):
        l, r = differential_wheel_speeds(0.15, 0.0)
        self.assertAlmostEqual(l, 3.0); self.assertAlmostEqual(r, 3.0)
        l, r = differential_wheel_speeds(0.0, 0.6)
        self.assertAlmostEqual(l, -1.8); self.assertAlmostEqual(r, 1.8)

    def test_endpoint_sequence(self):
        x, y, yaw = ideal_endpoint(0, 0, 0, C("move", 0.5))
        x, y, yaw = ideal_endpoint(x, y, yaw, C("turn", a=90.0))
        x, y, yaw = ideal_endpoint(x, y, yaw, C("move", 0.5))
        self.assertAlmostEqual(x, 0.5); self.assertAlmostEqual(y, 0.5); self.assertAlmostEqual(yaw, 90.0)

    def test_heading_wraps(self):
        self.assertAlmostEqual(ideal_endpoint(0, 0, 170, C("turn", a=20.0))[2], -170.0)


if __name__ == "__main__":
    unittest.main()
