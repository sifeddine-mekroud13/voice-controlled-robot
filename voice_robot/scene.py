"""Build the teaching scene in a running, STOPPED CoppeliaSim (ZeroMQ remote API).

Creates /VoiceRobot: a blue body, two visual wheels, an orange marker on the +X (forward)
side, and the child simulation script /VoiceRobot/VoiceController. An existing Floor is kept.
The script text is stored in the scene: after editing voice_controller.lua, rebuild in a new
scene (or replace the script content) for the change to take effect.
"""
from __future__ import annotations

from pathlib import Path

from .backend import connect

LUA = Path(__file__).resolve().parents[1] / "coppeliasim" / "voice_controller.lua"
BODY = (0.30, 0.22, 0.08)   # x (forward), y, z  in metres
WHEEL_R, WHEEL_W, TRACK = 0.05, 0.03, 0.30


def _shape(sim, kind, size, color, parent, pos, orient=(0, 0, 0)):
    h = sim.createPrimitiveShape(kind, list(size), 0)
    sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, list(color))
    sim.setObjectInt32Param(h, sim.shapeintparam_static, 1)       # kinematic: not dynamically simulated
    sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 0)
    if parent != -1:
        sim.setObjectParent(h, parent, True)
    sim.setObjectPosition(h, list(pos), parent if parent != -1 else sim.handle_world)
    sim.setObjectOrientation(h, list(orient), parent if parent != -1 else sim.handle_world)
    return h


def build_scene() -> dict:
    _, sim = connect()
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError("stop the simulation before building the scene")
    try:
        sim.getObject("/VoiceRobot")
        raise RuntimeError("/VoiceRobot already exists: use it, or open a new empty scene")
    except Exception as e:
        if "already exists" in str(e):
            raise
    z = WHEEL_R
    body = _shape(sim, sim.primitiveshape_cuboid, BODY, (0.15, 0.35, 0.85), -1, (0, 0, z + 0.01))
    sim.setObjectAlias(body, "VoiceRobot")
    for side, y in (("LeftWheel", TRACK / 2), ("RightWheel", -TRACK / 2)):
        w = _shape(sim, sim.primitiveshape_cylinder, (2 * WHEEL_R, 2 * WHEEL_R, WHEEL_W), (0.1, 0.1, 0.1),
                   body, (0, y, -0.01), (1.5707963, 0, 0))
        sim.setObjectAlias(w, side)
    m = _shape(sim, sim.primitiveshape_cuboid, (0.06, 0.08, 0.02), (1.0, 0.5, 0.0), body,
               (BODY[0] / 2 - 0.03, 0, BODY[2] / 2 + 0.01))
    sim.setObjectAlias(m, "ForwardMarker")

    script = sim.createScript(sim.scripttype_simulation, LUA.read_text(), 0, "lua")
    sim.setObjectParent(script, body, True)
    sim.setObjectAlias(script, "VoiceController")

    realtime = False
    try:
        sim.setBoolProperty(sim.handle_scene, "realtimeSimulation", True)
        realtime = bool(sim.getBoolProperty(sim.handle_scene, "realtimeSimulation"))
    except Exception:
        pass
    return {"robot": sim.getObjectAlias(body, 2), "controller": sim.getObjectAlias(script, 2),
            "realtime_enabled": realtime}
