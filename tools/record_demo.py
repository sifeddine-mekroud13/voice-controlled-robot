"""Record a demo video of the full pipeline in CoppeliaSim (runs the REAL modules).

Input speech is synthesised with Piper TTS (labelled as such in the video) so the demo is
reproducible; everything after the WAV file is the normal pipeline:
WAV -> faster-whisper -> LLM -> validator -> (auto-approved review) -> sim adapter -> Lua controller.

Needs: CoppeliaSim running (stopped, scene built or empty), Ollama/LLM configured in .env, piper voices.
  python tools/record_demo.py --out demo/voice_robot_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")
from voice_robot import backend as be  # noqa: E402
from voice_robot.contracts import Command, validate_command  # noqa: E402
from voice_robot.speech import transcribe  # noqa: E402
from voice_robot.understanding import llm_settings, parse_command  # noqa: E402

VOICE = Path(os.getenv("PIPER_VOICE", str(Path.home() / "Apps/piper_voices/en_US-lessac-medium.onnx")))
FPS, W, H = 15, 1280, 720
CAM_W, CAM_H = 800, 450

SCRIPT = [
    ("Move forward fifty centimetres.", None),
    ("Turn left ninety degrees.", None),
    ("Reverse twenty centimetres.", None),
    ("Go to the red cup.", None),
    ("Turn right.", None),
    ("Move forward three metres.", None),
    ("Turn right by forty-five degrees.", None),
    ("Move forward one metre.", "stop"),     # local stop sent from a second client after 2.5 s
    ("__watchdog__", None),                   # 1 m move without heartbeats
]


def tts(text: str, path: Path) -> float:
    subprocess.run([sys.executable, "-m", "piper", "-m", str(VOICE), "-f", str(path)],
                   input=text.encode(), check=True, capture_output=True)
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def look_at(eye, target):
    eye, target = np.array(eye, float), np.array(target, float)
    z = target - eye; z /= np.linalg.norm(z)                 # sensor looks along +z
    up = np.array([0, 0, 1.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([-x, y, z])                           # image up = +y
    return [R[0, 0], R[0, 1], R[0, 2], eye[0], R[1, 0], R[1, 1], R[1, 2], eye[1], R[2, 0], R[2, 1], R[2, 2], eye[2]]


class Grabber(threading.Thread):
    def __init__(self, cam):
        super().__init__(daemon=True)
        self.cam, self.frames, self.run_flag = cam, [], True

    def run(self):
        _, sim = be.connect()
        script = sim.getObject(be.SCRIPT_PATH)
        while self.run_flag:
            t = time.time()
            sim.handleVisionSensor(self.cam)
            img, res = sim.getVisionSensorImg(self.cam)
            st = sim.callScriptFunction("getStatus", script)
            a = np.frombuffer(img, np.uint8).reshape(res[1], res[0], 3)
            self.frames.append((t, cv2.flip(cv2.cvtColor(a, cv2.COLOR_RGB2BGR), 1), st))
            time.sleep(max(0.0, 1.0 / FPS - (time.time() - t)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "demo" / "voice_robot_demo.mp4"))
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / "_work"; work.mkdir(exist_ok=True)

    _, sim = be.connect()
    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation(); time.sleep(1)
    try:
        sim.getObject("/VoiceRobot")
    except Exception:
        from voice_robot.scene import build_scene
        build_scene()
    cam = sim.createVisionSensor(1 | 2, [CAM_W, CAM_H, 0, 0], [0.05, 20, math.radians(60), 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0, 0])
    sim.setObjectAlias(cam, "DemoCamera")
    sim.setObjectMatrix(cam, sim.handle_world, look_at([-0.45, -1.25, 0.95], [0.3, 0.05, 0.0]))
    sim.startSimulation(); time.sleep(1.0)

    # warm up ASR + LLM so the first command shows normal latency
    warm = work / "warm.wav"; tts("Stop.", warm); transcribe(warm); parse_command("Stop.", "llm")

    g = Grabber(cam); g.start()
    events, audio = [], []
    t_begin = time.time()
    ev = lambda kind, **kw: events.append({"t": time.time(), "kind": kind, **kw})
    time.sleep(2.0)
    for i, (text, special) in enumerate(SCRIPT):
        if text == "__watchdog__":
            ev("title", text="Watchdog test: 1 m move, NO heartbeats sent")
            dec = validate_command(Command(action="move", distance_m=1.0, angle_deg=None, reason="watchdog test"))
            ev("command", cmd=dec.command.model_dump(), dt=0.0, source="watchdog-test (no LLM)")
            ev("validation", allowed=True, reason=dec.reason)
            res = be.execute_sim(dec, heartbeats=False)
            ev("result", res=res)
            time.sleep(2.5)
            continue
        wav = work / f"cmd{i}.wav"
        dur = tts(text, wav)
        ev("speech", text=text, dur=dur)
        audio.append((time.time(), wav))
        time.sleep(dur)                                   # "speaking" the command
        transcript, asr_s = transcribe(wav)
        ev("transcript", text=transcript, dt=asr_s)
        t0 = time.time()
        try:
            cmd = parse_command(transcript, "llm")
        except Exception as e:
            ev("error", text=str(e)); time.sleep(2); continue
        ev("command", cmd=cmd.model_dump(), dt=time.time() - t0, source=llm_settings()["model"])
        dec = validate_command(cmd, transcript)       # contract checks + transcript grounding
        ev("validation", allowed=dec.allowed, reason=dec.reason)
        if dec.allowed:
            time.sleep(0.8)                               # review: approved (auto in this recording)
            ev("review")
            if special == "stop":
                threading.Timer(2.5, lambda: (ev("stop_sent"), be.send_stop())).start()
            res = be.execute_sim(dec)
            ev("result", res=res)
        time.sleep(2.5)
    time.sleep(1.0)
    g.run_flag = False; g.join()
    sim.stopSimulation(); time.sleep(0.5)
    sim.removeObjects([cam])
    json.dump(events, open(work / "events.json", "w"), indent=1, default=str)
    compose(g.frames, events, audio, t_begin, out, work)


# ---- video composition ----------------------------------------------------------
GREEN, RED, WHITE, GREY, CYAN, YEL = (90, 220, 90), (80, 80, 255), (255, 255, 255), (170, 170, 170), (255, 210, 120), (80, 220, 255)
F = cv2.FONT_HERSHEY_SIMPLEX


def put(img, txt, x, y, s=0.55, c=WHITE, th=1):
    cv2.putText(img, txt, (x, y), F, s, c, th, cv2.LINE_AA)


def wrap(txt, n):
    words, lines, cur = txt.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def panel(events_so_far):
    p = np.full((H - 60, W - CAM_W, 3), 28, np.uint8)
    blocks = []   # current command's steps
    for e in events_so_far:
        if e["kind"] in ("speech", "title"):
            blocks = [e]
        else:
            blocks.append(e)
    y = 30
    for e in blocks:
        k = e["kind"]
        if k == "speech":
            put(p, "1  AUDIO (synthetic voice, Piper TTS)", 14, y, 0.5, CYAN); y += 24
            for l in wrap(f'"{e["text"]}"', 40): put(p, l, 30, y, 0.6, WHITE, 1); y += 24
        elif k == "title":
            put(p, e["text"], 14, y, 0.5, YEL); y += 28
        elif k == "transcript":
            put(p, f"2  SPEECH RECOGNITION (Whisper, {e['dt']:.1f} s)", 14, y + 6, 0.5, CYAN); y += 30
            for l in wrap(f'"{e["text"]}"', 40): put(p, l, 30, y, 0.6); y += 24
        elif k == "command":
            put(p, f"3  INTERPRETATION ({e['source']}, {e['dt']:.1f} s)", 14, y + 6, 0.5, CYAN); y += 30
            c = e["cmd"]
            for kk in ("action", "distance_m", "angle_deg"):
                put(p, f"{kk}: {c[kk]}", 30, y, 0.6); y += 24
            for l in wrap(f"reason: {c['reason']}", 44)[:2]: put(p, l, 30, y, 0.45, GREY); y += 20
        elif k == "validation":
            put(p, "4  VALIDATOR (contract, bounds, transcript grounding)", 14, y + 8, 0.5, CYAN); y += 32
            col = GREEN if e["allowed"] else RED
            put(p, ("ALLOWED: " if e["allowed"] else "NO MOTION: ") , 30, y, 0.6, col, 2); y += 24
            for l in wrap(e["reason"], 44)[:2]: put(p, l, 30, y, 0.5, col); y += 22
        elif k == "review":
            put(p, "5  REVIEW: approved  ->  sent to CoppeliaSim", 14, y + 8, 0.5, CYAN); y += 30
        elif k == "stop_sent":
            put(p, "   LOCAL STOP sent from a second client", 14, y + 4, 0.5, YEL); y += 26
        elif k == "result":
            r = e["res"]
            col = GREEN if r.get("state") == "completed" else YEL
            put(p, f"6  CONTROLLER: {r.get('state')}  ({r.get('reason', '')})", 14, y + 8, 0.5, col); y += 30
            if r.get("start") and r.get("end"):
                s, en = r["start"], r["end"]
                put(p, f"start  x={s['x']:+.3f}  y={s['y']:+.3f}  yaw={s['yaw_deg']:+.1f}", 30, y, 0.48, GREY); y += 20
                if r.get("target"):
                    t = r["target"]
                    put(p, f"target x={t['x']:+.3f}  y={t['y']:+.3f}  yaw={t['yaw_deg']:+.1f}", 30, y, 0.48, GREY); y += 20
                put(p, f"end    x={en['x']:+.3f}  y={en['y']:+.3f}  yaw={en['yaw_deg']:+.1f}", 30, y, 0.48, WHITE); y += 20
    return p


def compose(frames, events, audio, t_begin, out, work):
    t0, t1 = frames[0][0], frames[-1][0]
    n = int((t1 - t0) * FPS)
    tmp = work / "video.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    fi = 0
    for k in range(n):
        t = t0 + k / FPS
        while fi + 1 < len(frames) and frames[fi + 1][0] <= t:
            fi += 1
        _, cam, st = frames[fi]
        img = np.full((H, W, 3), 18, np.uint8)
        img[60:60 + CAM_H, :CAM_W] = cam
        put(img, "Voice-controlled robot in CoppeliaSim  -  speech -> LLM -> validator -> controller", 14, 38, 0.72, WHITE, 2)
        put(img, f"{t - t0:5.1f} s", W - 90, 38, 0.6, GREY)
        img[60:, CAM_W:] = panel([e for e in events if e["t"] <= t])
        # bottom strip under the camera: live controller state
        y0 = 60 + CAM_H
        put(img, "Live controller status (getStatus over ZeroMQ)", 14, y0 + 32, 0.55, CYAN)
        col = GREEN if st["state"] == "running" else (YEL if st["state"] in ("fault", "stopped") else WHITE)
        put(img, f"state: {st['state']}   ({st['reason']})", 14, y0 + 70, 0.7, col, 2)
        put(img, f"x = {st['x']:+.3f} m    y = {st['y']:+.3f} m    yaw = {st['yaw_deg']:+.1f} deg", 14, y0 + 108, 0.7, WHITE, 2)
        put(img, "Blue body, orange marker = forward (+X). Limits: 0.01-1 m, 1-180 deg; 0.15 m/s, 0.6 rad/s.", 14, y0 + 146, 0.5, GREY)
        put(img, "LLM: Qwen2.5-7B-Instruct (local, Ollama, OpenAI-compatible API), slot extraction   ASR: faster-whisper small (local)", 14, y0 + 176, 0.5, GREY)
        put(img, "Review step auto-approved for this recording", 14, y0 + 200, 0.5, GREY)
        vw.write(img)
    vw.release()
    # audio track: each TTS clip placed at the time it was "spoken"
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(tmp)]
    filt = []
    for i, (ta, wav) in enumerate(audio):
        cmd += ["-i", str(wav)]
        filt.append(f"[{i + 1}:a]aresample=48000,adelay={int((ta - t0) * 1000)}:all=1[a{i}]")
    filt.append("".join(f"[a{i}]" for i in range(len(audio))) + f"amix=inputs={len(audio)}:normalize=0,apad[a]")
    cmd += ["-filter_complex", ";".join(filt), "-map", "0:v", "-map", "[a]", "-shortest",
            "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    print(f"{n / FPS:.1f} s -> {out}")


if __name__ == "__main__":
    main()
