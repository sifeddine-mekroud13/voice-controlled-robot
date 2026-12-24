"""Command contract, execution policy and validator.

The language model may only *propose* a Command. Nothing moves unless
validate_command() allows it; the validator never trusts the model.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

# ---- execution policy -------------------------------------------------------
MIN_DISTANCE_M = 0.01
MAX_DISTANCE_M = 1.0
MIN_ANGLE_DEG = 1.0
MAX_ANGLE_DEG = 180.0
LINEAR_SPEED_MPS = 0.15   # fixed translation speed
YAW_SPEED_RADPS = 0.6     # fixed yaw speed
WORKSPACE_LIMIT_M = 2.5   # the controller keeps |x|, |y| <= 2.5 m
WHEEL_RADIUS_M = 0.05
WHEEL_TRACK_M = 0.30

ACTIONS = ("move", "turn", "stop", "clarify", "reject")


class Command(BaseModel):
    """One robot command. All fields are required; an unused number must be null.

    move: distance_m signed (+ forward, - backward), angle_deg null
    turn: angle_deg signed (+ left / counter-clockwise, - right), distance_m null
    stop, clarify, reject: both null
    """
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["move", "turn", "stop", "clarify", "reject"]
    distance_m: float | None
    angle_deg: float | None
    reason: str


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    command: Command | None
    expected_sim_duration_s: float | None = None

    def as_dict(self) -> dict:
        return {"allowed": self.allowed, "reason": self.reason,
                "command": self.command.model_dump() if self.command else None,
                "expected_sim_duration_s": self.expected_sim_duration_s}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---- transcript grounding (extension) --------------------------------------
# A schema check proves the format, not the meaning. These deterministic checks compare the
# candidate command with the words actually transcribed, to catch the language model
# inventing a quantity, flipping a sign or silently changing a spoken number.
_NUMBER_WORDS = (r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                 r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
                 r"eighty|ninety|hundred|half|quarter|a metre|a meter|"
                 r"un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|quinze|vingt|trente|"
                 r"quarante|cinquante|soixante|cent|demi|quart")
_QUANTITY = re.compile(rf"\d|\b({_NUMBER_WORDS})\b")
_DIST_UNIT = re.compile(r"\d\s*(mm|cm|m)\b|\b(millim\w*|centim\w*|met(er|re)s?|m[eè]tres?|mm|cm)\b")
_ANGLE_UNIT = re.compile(r"°|\b(deg\w*|degr[eé]s?)\b|\b(quarter|half)( a)? turn\b|demi[- ]tour|quart de tour")
_RIGHT, _LEFT = re.compile(r"\b(right|droite)\b"), re.compile(r"\b(left|gauche)\b")
_BACK = re.compile(r"\b(back|backward|backwards|reverse|recule|reculer|arri[eè]re)\b")
_FWD = re.compile(r"\b(forward|forwards|ahead|advance|avance|avancer|avant)\b")
_DIGITS = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|millim\w*|cm|centim\w*|m\b|met\w*|mèt\w*|deg\w*|°)?")


def check_grounding(transcript: str, command: Command) -> str | None:
    """Return a reason if the command is not supported by the transcript, else None."""
    if command.action not in ("move", "turn"):
        return None
    t = transcript.lower()
    if not _QUANTITY.search(t):
        return "no quantity was spoken; the model must not invent one"
    if command.action == "move" and not _DIST_UNIT.search(t):
        return "no distance unit was spoken (m / cm); the model must not assume one"
    if command.action == "turn" and not _ANGLE_UNIT.search(t):
        return "no angle unit was spoken (degrees / turn); the model must not assume one"
    if command.action == "turn":
        if _RIGHT.search(t) and not _LEFT.search(t) and command.angle_deg > 0:
            return "transcript says right but the angle is positive (left)"
        if _LEFT.search(t) and not _RIGHT.search(t) and command.angle_deg < 0:
            return "transcript says left but the angle is negative (right)"
        value = abs(command.angle_deg)
    else:
        if _BACK.search(t) and not _FWD.search(t) and command.distance_m > 0:
            return "transcript says backward but the distance is positive"
        if _FWD.search(t) and not _BACK.search(t) and command.distance_m < 0:
            return "transcript says forward but the distance is negative"
        value = abs(command.distance_m)
    spoken = []
    for num, unit in _DIGITS.findall(t):
        v = float(num.replace(",", "."))
        u = unit or ""
        spoken.append(v / 1000 if u.startswith("mm") or u.startswith("millim") else
                      v / 100 if u.startswith(("cm", "centim")) else v)
    if spoken and not any(abs(v - value) < 1e-6 for v in spoken):
        return f"spoken number(s) {spoken} do not match the command value {value:g}"
    return None


def validate_command(command: Command | None, transcript: str | None = None) -> Decision:
    """Deterministic gate between interpretation and motion.
    With a transcript, the grounding check is applied as well (extension)."""
    d = _validate(command)
    if d.allowed and transcript is not None:
        why = check_grounding(transcript, command)
        if why:
            return Decision(False, f"grounding: {why}", command)
    return d


def _validate(command: Command | None) -> Decision:
    if command is None:
        return Decision(False, "no command", None)
    if not isinstance(command, Command):
        return Decision(False, "not a Command object", None)
    a, d, ang = command.action, command.distance_m, command.angle_deg
    if a not in ACTIONS:
        return Decision(False, f"unknown action {a!r}", command)
    for name, v in (("distance_m", d), ("angle_deg", ang)):
        if v is not None and not _finite(v):
            return Decision(False, f"{name} is not a finite number", command)

    if a == "move":
        if d is None or ang is not None:
            return Decision(False, "move needs distance_m and a null angle_deg", command)
        if not (MIN_DISTANCE_M <= abs(d) <= MAX_DISTANCE_M):
            return Decision(False, f"distance {d:g} m outside [{MIN_DISTANCE_M}, {MAX_DISTANCE_M}] m", command)
        return Decision(True, "move accepted", command, round(abs(d) / LINEAR_SPEED_MPS, 3))
    if a == "turn":
        if ang is None or d is not None:
            return Decision(False, "turn needs angle_deg and a null distance_m", command)
        if not (MIN_ANGLE_DEG <= abs(ang) <= MAX_ANGLE_DEG):
            return Decision(False, f"angle {ang:g} deg outside [{MIN_ANGLE_DEG:g}, {MAX_ANGLE_DEG:g}] deg", command)
        return Decision(True, "turn accepted", command, round(math.radians(abs(ang)) / YAW_SPEED_RADPS, 3))
    if d is not None or ang is not None:
        return Decision(False, f"{a} must have null distance_m and angle_deg", command)
    if a == "stop":
        return Decision(True, "stop accepted", command, 0.0)
    return Decision(False, f"{a}: {command.reason}", command)  # clarify / reject -> no motion


def differential_wheel_speeds(v: float, omega: float, radius: float = WHEEL_RADIUS_M,
                              track: float = WHEEL_TRACK_M) -> tuple[float, float]:
    """Ideal wheel angular speeds (rad/s) for forward speed v (m/s) and yaw rate omega (rad/s)."""
    left = (v - omega * track / 2.0) / radius
    right = (v + omega * track / 2.0) / radius
    return left, right


def ideal_endpoint(x0: float, y0: float, yaw0_deg: float, command: Command) -> tuple[float, float, float]:
    """Target pose in the world frame for a command that starts at (x0, y0, yaw0)."""
    th = math.radians(yaw0_deg)
    if command.action == "move":
        return x0 + command.distance_m * math.cos(th), y0 + command.distance_m * math.sin(th), yaw0_deg
    if command.action == "turn":
        yaw = (yaw0_deg + command.angle_deg + 180.0) % 360.0 - 180.0
        return x0, y0, yaw
    return x0, y0, yaw0_deg
