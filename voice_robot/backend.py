"""Simulator adapter: executes an ACCEPTED Decision.

mock : computes the ideal endpoint in Python (no simulator; every call starts at the origin).
sim  : CoppeliaSim through the ZeroMQ remote API. The blocking client runs in a worker
       process, so the parent can abandon it after a wall-clock deadline. The worker sends
       a heartbeat about every 0.1 s; the Lua controller faults the command if they stop.
A timed-out command is never replayed automatically: read `status` first.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import uuid

from .contracts import Decision, ideal_endpoint

SCRIPT_PATH = "/VoiceRobot/VoiceController"
EXEC_DEADLINE_S = 20.0
HEARTBEAT_PERIOD_S = 0.1


def sim_address() -> tuple[str, int]:
    return os.getenv("COPPELIASIM_HOST", "127.0.0.1"), int(os.getenv("COPPELIASIM_PORT", "23000"))


def connect():
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient
    host, port = sim_address()
    client = RemoteAPIClient(host, port)
    return client, client.require("sim")


def call(sim, fn, *args):
    return sim.callScriptFunction(fn, sim.getObject(SCRIPT_PATH), *args)


# ---- mock ---------------------------------------------------------------------
def execute_mock(decision: Decision) -> dict:
    if not decision.allowed:
        return {"backend": "mock", "submitted": False, "reason": decision.reason}
    c = decision.command
    x, y, yaw = ideal_endpoint(0.0, 0.0, 0.0, c)
    return {"backend": "mock", "submitted": True, "state": "completed",
            "start": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
            "end": {"x": round(x, 6), "y": round(y, 6), "yaw_deg": round(yaw, 6)},
            "expected_sim_duration_s": decision.expected_sim_duration_s}


# ---- sim ----------------------------------------------------------------------
def _worker(cmd: dict, heartbeats: bool, out: mp.Queue) -> None:
    try:
        _, sim = connect()
        if sim.getSimulationState() == sim.simulation_stopped:
            out.put({"error": "simulation is not running: press Play in CoppeliaSim"})
            return
        start = call(sim, "getStatus")
        res = call(sim, "submit", cmd["id"], cmd["action"], cmd["distance_m"], cmd["angle_deg"])
        if not res.get("accepted"):
            out.put({"submitted": False, "reason": res.get("reason"), "start": start, "end": start})
            return
        if cmd["action"] == "stop":
            out.put({"submitted": True, "state": "stopped", "start": start, "end": call(sim, "getStatus")})
            return
        last = 0.0
        while True:
            now = time.monotonic()
            if heartbeats and now - last >= HEARTBEAT_PERIOD_S:
                call(sim, "heartbeat", cmd["id"])
                last = now
            st = call(sim, "getStatus")
            if st.get("id") == cmd["id"] and st["state"] in ("completed", "stopped", "fault"):
                out.put({"submitted": True, "state": st["state"], "reason": st["reason"], "start": start, "end": st})
                return
            time.sleep(0.02)
    except Exception as e:  # connection problems, missing script, ...
        out.put({"error": f"{type(e).__name__}: {e}"})


def _pose(st: dict | None) -> dict | None:
    if not st:
        return None
    return {k: round(float(st[k]), 4) for k in ("x", "y", "yaw_deg") if k in st}


def execute_sim(decision: Decision, heartbeats: bool = True, deadline_s: float = EXEC_DEADLINE_S) -> dict:
    if not decision.allowed:
        return {"backend": "sim", "submitted": False, "reason": decision.reason}
    c = decision.command
    cmd = {"id": uuid.uuid4().hex, "action": c.action, "distance_m": c.distance_m, "angle_deg": c.angle_deg}
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(cmd, heartbeats, q), daemon=True)
    t0 = time.monotonic()
    p.start()
    try:
        res = q.get(timeout=deadline_s)
    except KeyboardInterrupt:
        p.terminate()
        try:
            send_stop()
        finally:
            return {"backend": "sim", "submitted": True, "id": cmd["id"], "state": "interrupted",
                    "reason": "Ctrl+C: stop sent", "execution_wall_s": round(time.monotonic() - t0, 3)}
    except Exception:
        p.terminate()
        return {"backend": "sim", "submitted": None, "id": cmd["id"], "state": "timeout",
                "reason": f"no result within {deadline_s:g} s wall time; inspect status before retrying",
                "execution_wall_s": round(time.monotonic() - t0, 3)}
    p.join(timeout=2)
    res.update(backend="sim", id=cmd["id"], execution_wall_s=round(time.monotonic() - t0, 3),
               expected_sim_duration_s=decision.expected_sim_duration_s)
    if "start" in res:
        res["start"], res["end"] = _pose(res["start"]), _pose(res.get("end"))
        if "end" in res and isinstance(res["end"], dict) and decision.command.action in ("move", "turn"):
            st = res["start"]
            tx, ty, tyaw = ideal_endpoint(st["x"], st["y"], st["yaw_deg"], decision.command)
            res["target"] = {"x": round(tx, 4), "y": round(ty, 4), "yaw_deg": round(tyaw, 4)}
    return res


def get_status() -> dict:
    _, sim = connect()
    st = call(sim, "getStatus")
    st["simulation_running"] = sim.getSimulationState() != sim.simulation_stopped
    return st


def send_stop() -> dict:
    _, sim = connect()
    return call(sim, "stop")


def execute(decision: Decision, backend: str = "mock", **kw) -> dict:
    if backend == "mock":
        return execute_mock(decision)
    if backend == "sim":
        return execute_sim(decision, **kw)
    raise ValueError(f"unknown backend {backend!r}")
