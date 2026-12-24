"""Command-line entry point:  python -m voice_robot <command> ...   (see README.md)"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from . import backend as be                                   # noqa: E402
from .contracts import Command, Decision, validate_command   # noqa: E402
from .understanding import ParseError, llm_settings, parse_command  # noqa: E402

LOG = ROOT / "logs" / "runs.jsonl"


def pj(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def log_run(rec: dict) -> None:
    LOG.parent.mkdir(exist_ok=True)
    rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **rec}
    with LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---- commands -----------------------------------------------------------------
def cmd_doctor(a):
    from .speech import asr_settings, _sounddevice
    import shutil
    deps = {m: importlib.util.find_spec(m) is not None for m in
            ("pydantic", "openai", "dotenv", "numpy", "faster_whisper", "coppeliasim_zmqremoteapi_client")}
    s, asr = llm_settings(), asr_settings()
    pj({"python": sys.version.split()[0], "dependencies": deps,
        "audio_backend": "sounddevice" if _sounddevice() else ("arecord" if shutil.which("arecord") else None),
        "asr": {"backend": asr["backend"], "model": asr["model"]},
        "llm": {"base_url": s["base_url"], "model": s["model"]},
        "api_key_present": bool(s["api_key"]),
        "simulator": dict(zip(("host", "port"), be.sim_address())),
        "note": "api_key_present does not prove the key works; doctor does not call the provider or test the microphone"})


def cmd_devices(a):
    from .speech import list_devices
    print(list_devices())


def cmd_record(a):
    from .speech import record, check_wav
    path = record(a.output, a.seconds, a.device, on_start=lambda: print("Speak now...", flush=True))
    pj({"output": str(path), **check_wav(path)})


def cmd_transcribe(a):
    from .speech import transcribe
    text, dt = transcribe(a.audio, language=a.language)
    if a.output:
        Path(a.output).write_text(text + "\n")
    out = {"transcript": text}
    if a.timing:
        out["asr_latency_s"] = round(dt, 3)
    pj(out)


def cmd_parse(a):
    t0 = time.perf_counter()
    try:
        cmd = parse_command(a.text, parser=a.parser)
    except ParseError as e:
        pj({"error": str(e), "motion": "none"}); sys.exit(2)
    dec = validate_command(cmd, None if a.no_grounding else a.text)
    pj({"command": cmd.model_dump(), "validation": {"allowed": dec.allowed, "reason": dec.reason},
        "semantic_latency_s": round(time.perf_counter() - t0, 3)})


def _review(dec: Decision, yes: bool) -> bool:
    if yes:
        return True
    try:
        return input("Execute this command? [y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def cmd_run(a):
    t_start = time.perf_counter()
    rec = {"backend": a.backend, "parser": a.parser, "source": "text" if a.text else ("mic" if a.mic else "audio")}
    if a.parser == "llm":
        rec["llm_model"] = llm_settings()["model"]
    try:
        if a.text:
            text = a.text
        else:
            from .speech import record, transcribe, asr_settings
            audio = a.audio
            if a.mic:
                audio = record(ROOT / "recordings" / "latest.wav", a.seconds, a.device,
                               on_start=lambda: print("Speak now...", flush=True))
            rec["audio"] = str(audio)
            rec["asr_model"] = asr_settings()["model"]
            text, asr_s = transcribe(audio)
            rec["asr_latency_s"] = round(asr_s, 3)
        rec["transcript"] = text
        print(f"Transcript: {text!r}")
        t0 = time.perf_counter()
        cmd = parse_command(text, parser=a.parser)
        rec["semantic_latency_s"] = round(time.perf_counter() - t0, 3)
    except Exception as e:  # ASR or LLM failure -> no motion
        rec.update(stage_failed="asr" if "transcript" not in rec else "semantic", error=str(e), outcome="no_motion")
        rec["total_wall_s_including_review"] = round(time.perf_counter() - t_start, 3)
        log_run(rec)
        pj({"error": str(e), "motion": "none"})
        sys.exit(2)
    dec = validate_command(cmd, None if a.no_grounding else text)
    rec["grounding"] = not a.no_grounding
    rec["command"], rec["validation"] = cmd.model_dump(), {"allowed": dec.allowed, "reason": dec.reason}
    pj({"command": cmd.model_dump(), "validation": {"allowed": dec.allowed, "reason": dec.reason},
        "expected_sim_duration_s": dec.expected_sim_duration_s})
    if not dec.allowed:
        print("No motion:", dec.reason)
        rec["outcome"] = "no_motion"
    elif not _review(dec, a.yes):
        print("Not approved: no motion submitted.")
        rec["outcome"] = "not_approved"
    else:
        res = be.execute(dec, a.backend)
        rec["execution"] = res
        rec["outcome"] = res.get("state") or ("rejected_by_controller" if res.get("submitted") is False else "error")
        if "execution_wall_s" in res:
            rec["execution_wall_s"] = res["execution_wall_s"]
        pj({"result": res})
    rec["total_wall_s_including_review"] = round(time.perf_counter() - t_start, 3)
    log_run(rec)


def cmd_build_scene(a):
    from .scene import build_scene
    pj(build_scene())


def cmd_status(a):
    pj(be.get_status())


def cmd_stop(a):
    pj(be.send_stop())


def cmd_watchdog(a):
    cmd = Command(action="move", distance_m=1.0, angle_deg=None, reason="Watchdog test: 1 m with no heartbeats.")
    dec = validate_command(cmd)
    print("Requests a 1 m move but sends NO heartbeats; the controller should fault with heartbeat_timeout.")
    if not _review(dec, a.yes):
        print("Not approved."); return
    res = be.execute_sim(dec, heartbeats=False)
    if res.get("start") and res.get("end"):
        s, e = res["start"], res["end"]
        res["measured_displacement_m"] = round(((e["x"] - s["x"]) ** 2 + (e["y"] - s["y"]) ** 2) ** 0.5, 4)
    log_run({"backend": "sim", "source": "watchdog-test", "execution": res, "outcome": res.get("state")})
    pj(res)


def cmd_evaluate(a):
    from .evaluation import evaluate, load_cases
    cases = load_cases(a.cases)
    confirm = None
    if a.parser == "llm" and not a.yes:
        confirm = lambda c: input(f"API call for case {c['id']} ({c['text']!r})? [y/N] ").strip().lower() == "y"
    out = a.output or str(ROOT / "logs" / ("semantic_results.csv" if a.parser == "rules" else "llm_results.csv"))
    summary = evaluate(a.parser, cases, out, confirm=confirm, grounding=not a.no_grounding)
    if a.parser == "llm":
        summary["model"] = llm_settings()["model"]
    summary["date"] = datetime.now().isoformat(timespec="seconds")
    pj(summary)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m voice_robot")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(f=cmd_doctor)
    sub.add_parser("devices").set_defaults(f=cmd_devices)
    r = sub.add_parser("record"); r.add_argument("--output", default="recordings/command.wav")
    r.add_argument("--seconds", type=float, default=4.0); r.add_argument("--device"); r.set_defaults(f=cmd_record)
    t = sub.add_parser("transcribe"); t.add_argument("audio"); t.add_argument("--output")
    t.add_argument("--timing", action="store_true"); t.add_argument("--language"); t.set_defaults(f=cmd_transcribe)
    q = sub.add_parser("parse"); q.add_argument("--text", required=True)
    q.add_argument("--parser", default="llm", choices=["llm", "rules"])
    q.add_argument("--no-grounding", action="store_true"); q.set_defaults(f=cmd_parse)
    u = sub.add_parser("run"); src = u.add_mutually_exclusive_group(required=True)
    src.add_argument("--text"); src.add_argument("--audio"); src.add_argument("--mic", action="store_true")
    u.add_argument("--parser", default="llm", choices=["llm", "rules"])
    u.add_argument("--backend", default="mock", choices=["mock", "sim"])
    u.add_argument("--seconds", type=float, default=4.0); u.add_argument("--device")
    u.add_argument("--yes", action="store_true", help="skip the review prompt (not recommended)")
    u.add_argument("--no-grounding", action="store_true", help="disable the transcript grounding check")
    u.set_defaults(f=cmd_run)
    sub.add_parser("build-scene").set_defaults(f=cmd_build_scene)
    sub.add_parser("status").set_defaults(f=cmd_status)
    sub.add_parser("stop").set_defaults(f=cmd_stop)
    w = sub.add_parser("watchdog-test"); w.add_argument("--yes", action="store_true"); w.set_defaults(f=cmd_watchdog)
    e = sub.add_parser("evaluate"); e.add_argument("--parser", default="rules", choices=["llm", "rules"])
    e.add_argument("--cases", default=str(ROOT / "data" / "semantic_cases.json")); e.add_argument("--output")
    e.add_argument("--yes", action="store_true"); e.add_argument("--no-grounding", action="store_true")
    e.set_defaults(f=cmd_evaluate)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
