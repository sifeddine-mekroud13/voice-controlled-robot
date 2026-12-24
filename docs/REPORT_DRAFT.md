# Voice-controlled robot in CoppeliaSim: report (DRAFT)

*Authors: [name 1], [name 2]. Date: [date]. Target length: 3-5 pages.*

> Draft status: sections 1-3 and the answers in section 6 are written. **Sections 4-5 need your own spoken trials and the live Aristote run.** Replace every `[...]` with measured values. Never report a number you did not measure.

## 1. Architecture

The system is a chain of modules with narrow interfaces. Each module can be tested and replaced on its own.

| Module | Input → output | File | Implementation |
|---|---|---|---|
| Audio capture | microphone, duration → mono 16-bit WAV | `speech.py` | sounddevice or ALSA `arecord`, 16 kHz |
| Speech recognition | WAV → transcript | `speech.py` | faster-whisper small, int8, local CPU |
| Semantic interpretation | transcript → candidate `Command` | `understanding.py` | Aristote `qwen-3.6-35b-instruct` (OpenAI-compatible); rules baseline |
| Validation | `Command` → `Decision` (allowed, reason) | `contracts.py` | deterministic checks |
| Review | decision → approve / refuse | `__main__.py` | the human types `y` |
| Simulator adapter | accepted decision → submission, status | `backend.py` | ZeroMQ remote API in a worker process, heartbeats, 20 s deadline |
| Robot controller | bounded action → motion, pose, state | `voice_controller.lua` | kinematic, simulation time, watchdog in wall time |

The LLM gets the transcript only as user data. It has no key, no object paths, no tools and no code execution. The program dispatches only the actions in the contract.

**Deviations from the guide:**
- **LLM:** Aristote replaces the OpenAI model, because it is free for French universities. It is reached through `chat.completions`, with a JSON schema, JSON mode or plain-text fallback, and the output is always validated by the strict Pydantic model.
- **ASR:** runs locally, because Aristote has no transcription endpoint.
- **Project:** rebuilt from the guide, because the reference ZIP was not available.

## 2. Command contract and execution policy

```python
class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["move", "turn", "stop", "clarify", "reject"]
    distance_m: float | None    # move only: + forward, - backward
    angle_deg: float | None     # turn only: + left (counter-clockwise), - right
    reason: str
```

The execution policy:
- |distance| must be in [0.01, 1.0] m and |angle| in [1, 180]°, inclusive.
- Speeds are fixed: 0.15 m/s and 0.6 rad/s.
- Exactly one command per request.
- Quantities beyond the bounds are **rejected, never shortened**.

The validator checks:
- that numbers are finite
- field consistency: move has only a distance, turn only an angle, and the other actions have neither
- the bounds
- that the action is in the vocabulary

`clarify` and `reject` never move the robot.

**Kinematics:**
- Wheel speeds: φ̇L = (v − ωb/2)/r and φ̇R = (v + ωb/2)/r, with r = 0.05 m and b = 0.30 m. 0.15 m/s gives 3 rad/s per wheel; a 0.6 rad/s left turn gives −1.8 / +1.8 rad/s.
- Nominal durations: 0.5 m takes 3.33 s, and 90° takes 2.62 s.
- Target pose: x* = x0 + d cos θ0 and y* = y0 + d sin θ0.
- Heading error: wrapped with atan2(sin Δθ, cos Δθ).

## 3. Controller behaviour (measured in CoppeliaSim 4.10 EDU, real-time 1×)

| Event | Expected | Measured |
|---|---|---|
| forward 0.5 m from (0, 0, 0°) | (0.5, 0, 0°), completed | (0.500, 0.000, 0.0°); wall 3.64 s (nominal 3.33 s) |
| turn left 90° | (0.5, 0, 90°) | (0.500, 0.000, 90.0°); wall 2.92 s (nominal 2.62 s) |
| forward 0.5 m | (0.5, 0.5, 90°) | (0.500, 0.500, 90.0°); wall 3.70 s |
| forward 5 m | no motion (validator) | no motion |
| second command while running | rejected, busy | `busy: another command is running` |
| local stop during back 1 m | stopped | stopped after 0.43 m |
| no heartbeats (watchdog test, 1 m) | fault, heartbeat_timeout | fault after **0.15 m**, 1.35 s wall |
| simulation not running | no motion | "simulation is not running" |
| no API key | no motion | `stage_failed: semantic`, logged |

The wall time is about 0.3 s above nominal. That covers process start, connection and polling: `execution_wall_s` includes adapter overhead.

## 4. Evaluation (TO COMPLETE with your measurements)

**Setup:**
- Laptop: i5-1145G7 CPU, Ubuntu 24.04, Python 3.11.18
- CoppeliaSim 4.10.0 rev0 EDU
- faster-whisper 1.2.1 (small, int8)
- openai 3.76.1, pydantic 2.14.4
- LLM: Aristote `qwen-3.6-35b-instruct`, run on [date]

### 4.1 Semantic test set (typed text, 26 cases)

| Parser | Exact slots | Correct outcome | Provider failures |
|---|---|---|---|
| rules | 13/26 (50 %) | 19/26 (73 %) | 0 |
| LLM (Aristote) | [ ] | [ ] | [ ] |

Per-category results are in `logs/semantic_results.csv` and `logs/llm_results.csv`. Comment on which categories fail, in particular bounds (does the model keep 2 m, or shorten it?), negation and injection.

### 4.2 Speech recognition (≥ 6 recordings, 2 speakers or 2 conditions)

| # | Speaker / condition | Reference | Transcript | WER | ASR s |
|---|---|---|---|---|---|
| 1 | [ ] | Move forward fifty centimetres. | [ ] | [ ] | [ ] |

WER does not normalise numbers: "fifty centimetres" and "50 centimeters" give a WER of 0.5 even though the meaning is the same.

### 4.3 Full pipeline (≥ 20 spoken trials, ≥ 6 completed motions, ≥ 4 refused requests)

| Outcome | Count | % |
|---|---|---|
| Correct execution | [ ] | |
| Correct no-motion (clarify / reject / bounds) | [ ] | |
| Wrong because of ASR | [ ] | |
| Wrong because of interpretation | [ ] | |
| Technical failure (API / simulator) | [ ] | |

Position and heading errors of the completed motions are in `logs/trials.csv`. The acceptance tolerance is 0.01 m / 1°.

### 4.4 Induced failure

[Describe one deliberate failure, for example the watchdog test, a missing key, or the simulator stopped. Give the logged evidence and how you located the failing module.]

## 5. Observed failures and reflection

[For each observed failure: which module failed, what evidence shows it, and what change would fix it.]

## 6. Answers to the guide's questions

**Checkpoint 0.** The rules parser and the mock backend use no microphone, no ASR and no LLM, so they say nothing about recognition quality or language understanding. They do test the parts that must be right no matter which model is used: the contract types, the validator's bounds and field rules, the computation of the ideal endpoint, and the fact that a rejected command produces no motion.

**Exercise 1 (sampling).**
- *Sampling rate* (16 kHz here) is the number of samples per second. It sets the highest frequency that can be represented, half the rate, so 8 kHz, which is enough for speech.
- *Channels* (1, mono): speech recognition needs one signal, and stereo would double the data with no gain.
- *Sample width* (16-bit PCM) sets the amplitude resolution: about 96 dB of dynamic range.

**Checkpoint 2A.** The sign carries the direction in a single number:
- `distance_m = -0.2` means move along the robot's −X axis, so backward.
- A negative `angle_deg` means a clockwise rotation seen from above, so a right turn, because positive yaw is counter-clockwise.

Distance and angle cannot both be set, because a command is exactly one primitive motion: a translation or a rotation. Allowing both would leave the order and the combination undefined, so the validator rejects it.

**Architecture question (replace CoppeliaSim).** Only the adapter (`backend.py`, plus `scene.py`) and the robot controller change. Audio, ASR, interpretation, the contract and the validator stay the same, because their interfaces do not mention the simulator.

**time.sleep(3.33) versus a simulator-side completion condition.** A Python timer assumes the simulator runs exactly in real time, and that the Python process and the network stay alive. If the client crashes or the link drops after the start, the stop command never arrives and the robot keeps moving. If the simulator runs slower or faster, the distance is wrong. The Lua controller instead integrates its own simulation time, stops exactly at the target (the last increment is clamped), and its watchdog stops motion when heartbeats stop.

**Final architecture question (if the next component stops responding):**
- **Recorder:** a device error or an all-zero signal raises an error before any network call, so nothing is submitted.
- **ASR or LLM client:** a 20 s timeout and no retries raise `ParseError`. The run is logged with `stage_failed`, the robot does not move, and a previous command is never reused.
- **Validator:** it is local and deterministic, and it rejects anything that is not a valid `Command`.
- **Adapter:** the blocking client runs in a worker process. After the 20 s deadline the parent abandons it and reports a timeout. It does not replay automatically, because the simulator may have received the command, so you read `status` first.
- **Controller:** if the adapter dies mid-motion, heartbeats stop and the command faults after 1 s of wall time. If the simulator freezes, nothing moves at all. Stopping still depends on communication with the simulator, so this is not a physical emergency stop.
