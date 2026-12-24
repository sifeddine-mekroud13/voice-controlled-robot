"""Command contract, execution policy and validator.

The language model may only *propose* a Command. Nothing moves unless
validate_command() allows it; the validator never trusts the model.
"""
from __future__ import annotations

import math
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


def validate_command(command: Command | None) -> Decision:
    """Deterministic gate between interpretation and motion."""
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
