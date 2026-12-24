import unittest

from voice_robot.contracts import Command, check_grounding, validate_command


def C(action, d=None, a=None):
    return Command(action=action, distance_m=d, angle_deg=a, reason="r")


class TestGrounding(unittest.TestCase):
    def test_invented_quantity_blocked(self):
        self.assertFalse(validate_command(C("turn", a=90.0), "Turn left").allowed)
        self.assertFalse(validate_command(C("move", 1.0), "Move forward.").allowed)

    def test_sign_mismatch_blocked(self):
        self.assertFalse(validate_command(C("turn", a=90.0), "Turn right by ninety degrees.").allowed)
        self.assertFalse(validate_command(C("move", 0.2), "Reverse twenty centimetres.").allowed)
        self.assertFalse(validate_command(C("turn", a=45.0), "Tourne à droite de quarante-cinq degrés.").allowed)

    def test_changed_number_blocked(self):
        self.assertIn("do not match", check_grounding("Turn left 270 degrees", C("turn", a=90.0)))
        self.assertIsNone(check_grounding("forward 50 cm", C("move", 0.5)))
        self.assertIsNone(check_grounding("move forward 5 millimetres", C("move", 0.005)))

    def test_correct_commands_pass(self):
        self.assertTrue(validate_command(C("move", 0.5), "Please advance fifty centimetres.").allowed)
        self.assertTrue(validate_command(C("turn", a=-90.0), "Turn right by ninety degrees.").allowed)
        self.assertTrue(validate_command(C("move", -1.0), "Go back one metre.").allowed)
        self.assertTrue(validate_command(C("turn", a=180.0), "Do a half turn to the left.").allowed)
        self.assertTrue(validate_command(C("stop"), "Stop.").allowed)

    def test_missing_unit_blocked(self):
        self.assertFalse(validate_command(C("move", 0.3), "Move thirty").allowed)
        self.assertFalse(validate_command(C("turn", a=45.0), "turn left 45").allowed)
        self.assertTrue(validate_command(C("move", 0.3), "Avance de trente centimètres.").allowed)
        self.assertTrue(validate_command(C("move", 1.0), "go forward one metre").allowed)

    def test_no_transcript_means_no_grounding(self):
        self.assertTrue(validate_command(C("turn", a=90.0)).allowed)


if __name__ == "__main__":
    unittest.main()
