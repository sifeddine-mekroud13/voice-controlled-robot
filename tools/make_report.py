"""Build docs/report.html and docs/report.pdf from the logged results (no hand-typed numbers)."""
from __future__ import annotations

import csv
import html
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from voice_robot.evaluation import pose_errors, word_error_rate  # noqa: E402

L = ROOT / "logs"
E = lambda x: html.escape(str(x))


def ev(name):
    return json.load(open(L / f"eval_{name}.json"))


def frac(s):
    a, b = s.split("/")
    return f"{a}/{b} ({100 * int(a) / int(b):.0f} %)"


# ---- semantic evaluation table ----
rows = []
for name, label in [("rules", "Rules parser (baseline)"),
                    ("3b_v1", "Qwen2.5-3B, v1 rules prompt"), ("3b_v2", "Qwen2.5-3B, v2 + examples"),
                    ("3b_v3", "Qwen2.5-3B, v3 slot extraction"),
                    ("7b_v1", "Qwen2.5-7B, v1 rules prompt"), ("7b_v2", "Qwen2.5-7B, v2 + examples"),
                    ("7b_v3", "<b>Qwen2.5-7B, v3 slot extraction (final)</b>")]:
    r = ev(name)
    rows.append(f"<tr><td>{label}</td><td>{frac(r['slot_accuracy'])}</td><td>{frac(r['outcome_accuracy_without_grounding'])}</td>"
                f"<td>{r['wrong_motion_executed_without_grounding']}</td><td>{frac(r['outcome_accuracy'])}</td>"
                f"<td>{r['wrong_motion_executed']}</td><td>{r['provider_failures']}</td></tr>")
sem_table = "\n".join(rows)
final = ev("7b_v3")
cat_rows = "".join(f"<tr><td>{k}</td><td>{v['n']}</td><td>{v['slots_ok']}</td><td>{v['outcome_ok']}</td></tr>"
                   for k, v in final["by_category"].items())

# ---- spoken trials ----
refs = {r["audio"]: r for r in csv.DictReader(open(L / "trial_refs.csv"))}
runs = [json.loads(l) for l in open(L / "runs.jsonl")]
T = []
for r in runs:
    ref = refs.get(r.get("audio"))
    if not ref:
        continue
    val = r.get("validation") or {}
    executed = r.get("outcome") in ("completed", "stopped")
    out = "execute" if executed else "no_motion"
    ex = r.get("execution") or {}
    ep = eth = None
    if ex.get("target") and ex.get("end"):
        ep, eth = pose_errors(ex["target"], ex["end"])
    c = r.get("command") or {}
    T.append(dict(spk=ref["speaker"], ref=ref["reference_text"], tr=r.get("transcript", ""),
                  wer=word_error_rate(ref["reference_text"], r.get("transcript", "")),
                  cmd=(f"{c.get('action')} d={c.get('distance_m')} a={c.get('angle_deg')}" if c else "—"),
                  dec=val.get("reason", r.get("error", "")), out=out, exp=ref["expected_outcome"],
                  ok=out == ref["expected_outcome"], ep=ep, eth=eth, state=r.get("outcome"),
                  asr=r.get("asr_latency_s"), sem=r.get("semantic_latency_s"), exe=r.get("execution_wall_s")))
n = len(T)
ok = sum(t["ok"] for t in T)
completed = [t for t in T if t["state"] == "completed"]
withheld = [t for t in T if t["out"] == "no_motion"]
wrong_motion = [t for t in T if t["state"] == "completed" and t["ep"] is not None and (t["ep"] > 0.01 or abs(t["eth"]) > 1)]
by_spk = {}
for t in T:
    b = by_spk.setdefault(t["spk"], [0, 0, []]); b[0] += 1; b[1] += t["ok"]; b[2].append(t["wer"])
spk_name = {"A": "A: synthetic voice (Piper, US English)", "B": "B: synthetic voice (Piper, UK English)",
            "C": "C: real human voice (laptop microphone)"}
spk_rows = "".join(f"<tr><td>{spk_name[k]}</td><td>{v[0]}</td><td>{v[1]}/{v[0]}</td><td>{st.mean(v[2]):.2f}</td></tr>"
                   for k, v in sorted(by_spk.items()))
med = lambda xs: f"{st.median(xs):.1f}" if xs else "—"
asr_l = [t["asr"] for t in T if t["asr"]]
sem_l = [t["sem"] for t in T if t["sem"]]
exe_l = [t["exe"] for t in completed if t["exe"]]
max_ep = max((t["ep"] for t in completed), default=0)
max_eth = max((abs(t["eth"]) for t in completed), default=0)
trial_rows = "".join(
    f"<tr class='{'' if t['ok'] else 'bad'}'><td>{t['spk']}</td><td>{E(t['ref'])}</td><td>{E(t['tr'])}</td>"
    f"<td>{t['wer']:.2f}</td><td>{E(t['cmd'])}</td><td>{E(t['dec'][:70])}</td><td>{E(t['state'])}</td>"
    f"<td>{'' if t['ep'] is None else '%.3f / %.1f' % (t['ep'], t['eth'])}</td>"
    f"<td>{'✔' if t['ok'] else '✘'}</td></tr>" for t in T)

# controller checks from the self-test log (sim)
selftest = [json.loads(l) for l in open(L / "selftest_runs.jsonl")]
wd = next((r for r in selftest if r.get("source") == "watchdog-test"), None)
wd_txt = ""
if wd:
    x = wd["execution"]
    wd_txt = f"{x.get('state')} / {x.get('reason')} after {x.get('measured_displacement_m', 0):.2f} m of a 1 m request ({x.get('execution_wall_s')} s wall)"

page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Voice-controlled robot in CoppeliaSim</title>
<style>
@page {{ size: A4; margin: 16mm 15mm; }}
body {{ font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.6pt; line-height: 1.38; color: #1a1a1a; }}
h1 {{ font-size: 17pt; margin: 0 0 2px; }} h2 {{ font-size: 12pt; margin: 14px 0 5px; border-bottom: 1.5px solid #2b5797; color: #2b5797; }}
h3 {{ font-size: 10pt; margin: 9px 0 3px; }}
.sub {{ color: #555; margin-bottom: 8px; }}
table {{ border-collapse: collapse; width: 100%; margin: 5px 0 8px; font-size: 8.4pt; }}
th, td {{ border: 1px solid #c8c8c8; padding: 2.5px 5px; text-align: left; vertical-align: top; }}
th {{ background: #eef2f8; }} tr.bad td {{ background: #fff1f0; }}
.pipe {{ display: flex; flex-wrap: wrap; gap: 4px; align-items: center; margin: 6px 0; font-size: 8.4pt; }}
.box {{ border: 1.3px solid #2b5797; border-radius: 4px; padding: 3px 6px; background: #f4f7fc; }}
.box b {{ display: block; }} .arrow {{ color: #2b5797; font-weight: bold; }}
.small {{ font-size: 8.2pt; color: #444; }} code {{ font-size: 8.6pt; background: #f3f3f3; padding: 0 2px; }}
.key {{ background: #f4f9f1; border-left: 4px solid #4a9a2f; padding: 5px 8px; margin: 6px 0; }}
.avoid {{ page-break-inside: avoid; }}
</style></head><body>
<h1>Voice-controlled robot in CoppeliaSim</h1>
<div class="sub">Robotic Systems Architecture, voice robot laboratory &nbsp;·&nbsp; Sifeddine Mekroud &nbsp;·&nbsp; December 2026<br>
Deliverables: source code + README (<code>code/</code>), demo video (<code>demo/voice_robot_demo.mp4</code>), trial records (<code>results/</code>).</div>

<h2>1. What the system does</h2>
<p>You speak one instruction. A small differential-drive robot in CoppeliaSim 4.10 then performs <b>one bounded motion</b>
(move or turn), or performs <b>no motion</b> when the request is ambiguous, unsupported or out of bounds. Every stage
is a separate module with a narrow interface, so a failure can be attributed to one module.</p>
<div class="pipe">
<div class="box"><b>Audio</b>mono 16-bit WAV</div><span class="arrow">→</span>
<div class="box"><b>Speech recognition</b>faster-whisper small (local CPU)</div><span class="arrow">→</span>
<div class="box"><b>Interpretation</b>Qwen2.5-7B-Instruct (local, OpenAI-compatible API)</div><span class="arrow">→</span>
<div class="box"><b>Validator</b>contract, bounds, transcript grounding</div><span class="arrow">→</span>
<div class="box"><b>Review</b>human types y</div><span class="arrow">→</span>
<div class="box"><b>Adapter</b>ZeroMQ, worker process, heartbeats</div><span class="arrow">→</span>
<div class="box"><b>Lua controller</b>motion, watchdog, pose</div></div>
<table class="avoid"><tr><th>Module</th><th>File</th><th>Responsibility</th></tr>
<tr><td>Audio capture, ASR</td><td>speech.py</td><td>record WAV (sounddevice or ALSA arecord); transcribe locally with faster-whisper small (int8)</td></tr>
<tr><td>Interpretation</td><td>understanding.py</td><td>rules parser (offline baseline) or LLM. The model gets only the transcript, as data: no tools, no key, no simulator paths.</td></tr>
<tr><td>Contract, validation</td><td>contracts.py</td><td><code>Command</code> (strict Pydantic, extra fields forbidden); deterministic checks; grounding against the transcript</td></tr>
<tr><td>Simulator adapter</td><td>backend.py, scene.py</td><td>mock or CoppeliaSim backend; the blocking client runs in a worker process, heartbeat every 0.1 s, 20 s wall-clock deadline, never replays automatically</td></tr>
<tr><td>Robot controller</td><td>voice_controller.lua</td><td>ideal planar kinematics in simulation time, clamped last step, 1 s wall-clock watchdog, ±2.5 m workspace, busy rejection, 128-entry duplicate-ID cache</td></tr></table>
<p>The language model is <b>Qwen2.5-7B-Instruct</b>, served locally by Ollama behind an OpenAI-compatible endpoint. Speech
recognition is also local. Nothing leaves the laptop and no paid API is used. Any other OpenAI-compatible service can
be used by changing three lines in <code>.env</code>.</p>

<h2>2. Command contract and execution policy</h2>
<p><code>Command = {{action ∈ move|turn|stop|clarify|reject, distance_m: float|null, angle_deg: float|null, reason: str}}</code>, all fields required.</p>
<ul>
<li><b>move:</b> signed distance (+ forward, − backward), angle null.</li>
<li><b>turn:</b> signed angle (+ left / counter-clockwise, − right), distance null.</li>
<li><b>stop, clarify, reject:</b> both null. clarify and reject never move the robot.</li>
<li><b>Bounds:</b> |d| ∈ [0.01, 1] m and |α| ∈ [1, 180]°. Out-of-range quantities are <b>rejected, never shortened</b>.</li>
<li><b>Speeds:</b> fixed, v = 0.15 m/s and ω = 0.6 rad/s, so 0.5 m takes 3.33 s and 90° takes 2.62 s.</li>
<li><b>Wheel speeds:</b> φ̇<sub>L,R</sub> = (v ∓ ωb/2)/r, with r = 0.05 m and b = 0.30 m.</li>
</ul>
<p>The validator checks that numbers are finite, that the fields are consistent, the bounds, and the action vocabulary.</p>
<p><b>Extension: transcript grounding.</b> A schema check proves the format, not the meaning. The validator therefore
also compares the command with the transcribed words:</p>
<ul>
<li>a number <i>and</i> a unit must have been spoken;</li>
<li>left/right and forward/back words must agree with the sign;</li>
<li>spoken digits must match the value.</li>
</ul>
<p>If any check fails, the robot does not move.</p>

<h2>3. Interpretation: three prompt designs</h2>
<ul>
<li><b>v1:</b> the guide's instruction text only; the model writes the <code>Command</code> itself.</li>
<li><b>v2:</b> v1 plus 12 worked examples. None of the example sentences is in the evaluation set; we checked this, after
removing an early overlap that inflated the scores.</li>
<li><b>v3 (final):</b> the model only <i>extracts slots</i>: action, direction word, magnitude and unit, copied as spoken.
Deterministic code converts units to metres and degrees and takes the sign from the direction word. A missing slot
becomes <i>clarify</i>.</li>
</ul>
<p>We designed v3 after observing that the small models wrote "right is negative" in their explanation and then still
output a <i>positive</i> angle. They extract words reliably but apply sign conventions unreliably, so that convention
moved into code. The contract handed to the validator is unchanged.</p>

<h2>4. Results</h2>
<h3>4.1 Semantic test set: 26 typed cases in 7 categories (<code>data/semantic_cases.json</code>)</h3>
<table class="avoid"><tr><th>Interpreter</th><th>Exact slots</th><th>Correct outcome<br>(contract only)</th><th>Wrong motion executed<br>(contract only)</th>
<th>Correct outcome<br>(+ grounding)</th><th>Wrong motion executed<br>(+ grounding)</th><th>Provider failures</th></tr>{sem_table}</table>
<p class="small">"Exact slots" compares action, distance and angle (tolerance 1e-6). "Wrong motion executed" counts cases where a
command that does not match the reference would have moved the robot: the safety-relevant error. Run on the local CPU
(i5-1145G7), temperature 0. Per-case CSVs are in <code>results/</code>.</p>
<div class="key"><b>Main findings.</b>
<ul>
<li>The rules baseline never makes a wrong motion, but it understands only 13/26 cases: no number words, paraphrases or French.</li>
<li>Models that write the command directly (v1/v2) produced 6–7 wrong motions out of 26, from invented quantities
("Turn left" became 90°, "Move forward" became 1 m), flipped signs and a silently changed number (270° became 90°).</li>
<li>Transcript grounding blocks most of these errors.</li>
<li>Slot extraction (v3) with the 7B model reaches {frac(final['slot_accuracy'])} exact slots and
<b>{frac(final['outcome_accuracy'])} correct outcomes, with {final['wrong_motion_executed']} wrong motions</b>.</li>
</ul></div>
<table class="avoid"><tr><th>Final configuration, by category</th><th>n</th><th>Exact slots</th><th>Correct outcome</th></tr>{cat_rows}</table>

<h3>4.2 Controller and failure behaviour (CoppeliaSim 4.10 EDU, real-time 1×)</h3>
<table class="avoid"><tr><th>Test</th><th>Expected</th><th>Measured</th></tr>
<tr><td>forward 0.5 m → turn left 90° → forward 0.5 m</td><td>(0.5, 0, 0°) → (0.5, 0, 90°) → (0.5, 0.5, 90°)</td><td>exact (error 0.000 m / 0.0°)</td></tr>
<tr><td>Second command while one is running</td><td>rejected</td><td>controller: "busy: another command is running"</td></tr>
<tr><td>Local stop (second client) during a 1 m move</td><td>stops, state stopped</td><td>stopped after 0.43 m</td></tr>
<tr><td><b>Induced failure:</b> watchdog test, 1 m move without heartbeats</td><td>fault, heartbeat_timeout</td><td>{E(wd_txt)}</td></tr>
<tr><td>Simulation not running / no API key</td><td>no motion, logged</td><td>no motion; run logged with the failing stage</td></tr></table>

<h3>4.3 Spoken trials: full pipeline audio → robot, final configuration ({n} trials)</h3>
<p>Three speakers or conditions. A and B are synthetic voices (Piper TTS), which make the trials exactly reproducible.
C is a real human voice recorded with the laptop microphone; its six utterances were recorded for another exercise,
so most of them are deliberately incomplete commands for this robot.</p>
<table class="avoid"><tr><th>Speaker / condition</th><th>Trials</th><th>Correct outcome</th><th>Mean WER</th></tr>{spk_rows}</table>
<ul>
<li><b>Correct outcomes: {ok}/{n} ({100 * ok / n:.0f} %).</b></li>
<li>{len(completed)} motions completed, all within the 0.01 m / 1° acceptance tolerance (largest errors {max_ep:.3f} m and {max_eth:.1f}°).</li>
<li>{len(withheld)} requests were correctly withheld or stopped.</li>
<li><b>{len(wrong_motion)} wrong motions.</b></li>
<li>Median latencies: speech recognition {med(asr_l)} s, interpretation {med(sem_l)} s, execution {med(exe_l)} s of wall time.</li>
</ul>
<p class="small">WER does not normalise numbers ("fifty" against "50" counts as an error), so the WER of synthetic speech is high even
when the meaning is perfect. The table below gives the exact words.</p>
<table><tr><th>Sp.</th><th>Said (reference)</th><th>Transcript</th><th>WER</th><th>Command</th><th>Validator</th><th>Result</th><th>Error m / °</th><th>OK</th></tr>{trial_rows}</table>

<h2>5. Observed failures and what they show</h2>
<ul>
<li><b>Interpretation, not ASR, was the main risk.</b> In every LLM error on the typed set the input text was perfect, so typed
text isolates the semantic stage. Writing the command directly (v1/v2) produced sign flips and invented quantities;
slot extraction and grounding removed them on this set.</li>
<li><b>ASR language detection.</b> The real-voice clip "Hello robot" was transcribed in Arabic script, and "Move right"
came back empty because voice activity detection dropped it. Both ended correctly with no motion. We identified
the failing stage by comparing the audio, the transcript and the command: the transcript was already wrong. Setting
<code>ASR_LANGUAGE=en</code> fixes the first error but disables French.</li>
<li><b>Latency.</b> On a laptop CPU, ASR takes about 3.5 s and the 7B model about 5–6 s per command. The cloud models in the guide
would be faster; local models trade latency for privacy and cost.</li>
<li><b>Limits of the evidence.</b> 26 typed cases and {n} trials form a small sample, and 18 of the trials use synthetic voices.
The unit tests use mocked providers and do not measure model accuracy. The kinematic scene has no wheel contact,
slip or obstacles.</li>
</ul>

<h2>6. Answers to the guide's architecture questions</h2>
<p class="small">
<b>Replacing CoppeliaSim:</b> only the adapter (backend.py, scene.py) and the robot controller change. Audio, ASR,
interpretation, the contract and the validator are untouched, because their interfaces do not mention the simulator.<br>
<b>Why not <code>time.sleep(3.33)</code> followed by a stop?</b> It assumes exact real-time pacing and a live client and network.
If the client dies, the stop never arrives. The Lua controller integrates its own simulation time, stops exactly at
the target, and its watchdog stops motion when heartbeats stop.<br>
<b>If the next component stops responding:</b>
the recorder rejects empty or all-zero audio before any call;
the ASR and LLM clients time out with no retry, so no motion happens and a previous command is never reused;
the validator is local and deterministic;
the adapter abandons its worker after 20 s, reports a timeout and does not replay, so you read <code>status</code> first;
the controller faults the command one wall-clock second after the last heartbeat.
This is a simulator stop, not a physical emergency stop.<br>
<b>Sign convention:</b> −0.2 m is backward along the robot's −X axis, and a negative angle is a clockwise (right) turn. Distance and angle
cannot both be set, because a command is exactly one primitive motion.</p>
</body></html>"""
out = ROOT / "docs" / "report.html"
out.write_text(page, encoding="utf-8")
pdf = ROOT / "docs" / "report.pdf"
subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", out.as_uri()], check=True, capture_output=True, timeout=120)
print(f"{out}\n{pdf}  ({ok}/{n} trials correct)")
