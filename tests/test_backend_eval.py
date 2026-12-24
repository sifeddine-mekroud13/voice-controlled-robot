import math
import unittest

from voice_robot.backend import execute_mock
from voice_robot.contracts import Command, validate_command
from voice_robot.evaluation import evaluate, load_cases, pose_errors, word_error_rate


class TestMock(unittest.TestCase):
    def test_forward_endpoint(self):
        d = validate_command(Command(action="move", distance_m=0.5, angle_deg=None, reason="r"))
        r = execute_mock(d)
        self.assertEqual(r["end"], {"x": 0.5, "y": 0.0, "yaw_deg": 0.0})
        self.assertAlmostEqual(r["expected_sim_duration_s"], 3.333, places=3)

    def test_rejected_not_submitted(self):
        d = validate_command(Command(action="move", distance_m=5.0, angle_deg=None, reason="r"))
        self.assertFalse(execute_mock(d)["submitted"])


class TestEvaluation(unittest.TestCase):
    def test_wer(self):
        self.assertEqual(word_error_rate("move forward fifty centimetres", "Move forward fifty centimetres."), 0.0)
        self.assertEqual(word_error_rate("move forward fifty centimetres", "move forward 50 centimeters"), 0.5)
        self.assertGreater(word_error_rate("stop", "stop stop stop"), 1.0)

    def test_pose_error_wraps(self):
        ep, eth = pose_errors({"x": 0, "y": 0, "yaw_deg": 179}, {"x": 0.003, "y": 0.004, "yaw_deg": -179})
        self.assertAlmostEqual(ep, 0.005); self.assertAlmostEqual(eth, 2.0)

    def test_rules_evaluation_runs(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            s = evaluate("rules", load_cases(), os.path.join(d, "r.csv"))
        self.assertEqual(s["cases"], 26)
        self.assertEqual(s["provider_failures"], 0)


if __name__ == "__main__":
    unittest.main()
