# Voice-controlled robot in CoppeliaSim

Speak an instruction and a small differential-drive robot in CoppeliaSim performs **one bounded movement**:

```
microphone ─► WAV ─► speech recognition ─► transcript ─► LLM ─► candidate Command ─► validator ─┬─► no motion (clarify / reject / out of bounds)
                     (faster-whisper,                  (Aristote,                  (types, units, └─► review (y/N) ─► adapter ─► Lua controller in CoppeliaSim
                      local CPU)                        qwen-3.6-35b-instruct)      bounds)                             (ZeroMQ)     (motion, watchdog, pose feedback)
```

This project implements the course guide *Voice Controlled Robots in CoppeliaSim* (Robotic Systems Architecture). The module and file names follow the guide.

## What differs from the guide, and why

| Guide | Here | Reason |
|---|---|---|
| Supplied reference ZIP | Rebuilt from the guide's specification | The reference project was not available to us |
| `gpt-6-luna` via OpenAI `responses.parse` | **Aristote** `qwen-3.6-35b-instruct` via `chat.completions` | Free OpenAI-compatible service for French higher education, recommended by the instructor. It documents only chat completions, so the parser asks for a JSON schema, falls back to JSON mode, then to plain text. In every case the output is checked against the strict `Command` model. |
| `gpt-transcribe` (cloud ASR) | **faster-whisper small**, run locally on the CPU | Aristote has no speech-to-text endpoint. An OpenAI-compatible ASR can be switched on in `.env` (`ASR_BACKEND=openai`). |
| `sounddevice` recorder | `sounddevice` when PortAudio exists, otherwise ALSA `arecord` | Installing PortAudio on Linux needs root. Both write mono 16-bit WAV files. |

Everything else follows the guide:
- the command contract and execution policy
- the deterministic validator and the human review step
- the mock and sim backends, with a worker process, 0.1 s heartbeats and a 20 s deadline
- the Lua controller: simulation-time kinematics, 1 s wall-clock watchdog, ±2.5 m workspace limit, busy rejection, 128-entry duplicate-ID cache
- the semantic evaluation, word error rate (WER) and the trial log

## Project layout

| Path | Purpose |
|---|---|
| `voice_robot/speech.py` | Recording (WAV) and transcription |
| `voice_robot/understanding.py` | `INSTRUCTIONS`, the rules parser (offline baseline), the LLM parser |
| `voice_robot/contracts.py` | `Command`, execution policy, `validate_command`, `differential_wheel_speeds`, `ideal_endpoint` |
| `voice_robot/backend.py` | Mock and CoppeliaSim adapters, heartbeat, deadline, status, stop |
| `voice_robot/scene.py` | Builds the teaching scene: `/VoiceRobot` and `/VoiceRobot/VoiceController` |
| `coppeliasim/voice_controller.lua` | Robot controller that runs inside the simulator |
| `voice_robot/evaluation.py` | Word error rate, semantic test-set scoring, pose errors |
| `data/semantic_cases.json` | 26 labelled cases in 8 categories: accepted, multilingual, bounds, ambiguity, negation, unsupported, injection |
| `data/trial_log_template.csv` | Trial worksheet columns |
| `tests/` | 39 offline tests: contract, validator, kinematics, rules, mocked LLM, mock backend, evaluation |
| `tools/` | CoppeliaSim launcher, Whisper download, `runs.jsonl` → trial CSV converter |
| `docs/` | Report draft and the 5-minute demo script |

## Setup (Linux; tested on Ubuntu 24.04, Python 3.11)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env            # then put YOUR Aristote key in .env (never share it)
bash tools/get_whisper.sh       # local speech model, ~480 MB
python -m voice_robot doctor
```

- **Aristote key:** log in at https://aristote.education/llm-access/ with university credentials. The key and the list of allowed models arrive by email.
- **CoppeliaSim 4.10 EDU:** extract it and set `COPPELIASIM_ROOT`, or use the default path in `tools/start_coppeliasim.sh`. The ZeroMQ remote API server starts automatically on port 23000.

## Reproduce each experiment

| Step | Command |
|---|---|
| Offline tests (no key, no simulator) | `python -m unittest discover -s tests -v` |
| Exercise 0: rules + mock | `python -m voice_robot run --text "forward 0.5 m" --parser rules` |
| Failures with no motion | `... --text "forward 5 m"`, `"turn left"`, `"do not move"` (with `--parser rules`) |
| List microphones | `python -m voice_robot devices` |
| Record (4 s) | `python -m voice_robot record --output recordings/command.wav` |
| Transcribe | `python -m voice_robot transcribe recordings/command.wav --timing` |
| LLM interpretation | `python -m voice_robot parse --text "Please advance fifty centimetres."` |
| Build the scene (CoppeliaSim open, new scene, stopped) | `tools/start_coppeliasim.sh &` then `python -m voice_robot build-scene` |
| Press Play, read the pose | `python -m voice_robot status` |
| Motions with known text | `python -m voice_robot run --text "forward 0.5 m" --parser rules --backend sim` |
| Full voice pipeline | `python -m voice_robot run --mic --backend sim` (or `--audio file.wav`) |
| Local stop (second terminal) | `python -m voice_robot stop` |
| Watchdog | `python -m voice_robot watchdog-test` |
| Semantic evaluation | `python -m voice_robot evaluate --parser rules` and `... --parser llm --output logs/llm_results.csv` |
| Trial worksheet | `python tools/trials_to_csv.py --output logs/trials.csv` |

Every `run` appends one record to `logs/runs.jsonl`. It contains the transcript, the command, the validation result, the outcome, the start/target/end pose, and four timings: `asr_latency_s`, `semantic_latency_s`, `execution_wall_s` and `total_wall_s_including_review`. Failed stages are recorded with their error.

## Verified so far (CoppeliaSim 4.10 EDU, before any spoken trials)

| Check | Result |
|---|---|
| Offline tests | 39/39 pass |
| Rules baseline on the 26 semantic cases | exact slots 13/26, correct outcome 19/26. It misses number words, paraphrases and French, as the guide expects. |
| forward 0.5 m → turn left 90° → forward 0.5 m | (0.5, 0, 0°) → (0.5, 0, 90°) → (0.5, 0.5, 90°). Error 0.000 m / 0.0°; wall time 3.6 s / 2.9 s / 3.7 s against 3.33 s / 2.62 s / 3.33 s nominal. |
| "forward 5 m" | blocked by the validator, no motion |
| Second command while one runs | refused by the controller: `busy` |
| Local stop during a 1 m move | stopped after 0.43 m, state `stopped` |
| Watchdog (1 m move, no heartbeats) | `fault` / `heartbeat_timeout` after 0.15 m; 1.35 s wall |
| Simulation stopped | no motion: "simulation is not running" |
| No API key | no motion, failure logged with `stage_failed: semantic` |
| Audio → transcript | "Step forward" correctly transcribed (2.5 s on CPU). The rules parser answers *clarify* because no distance was given. |

The LLM stage has not been tested live yet: it needs your Aristote key. All the measurements above used the rules parser or a mocked provider.

## Safety boundaries

- The model receives only the transcript, as user data. It has no key, no simulator path, no tools and cannot execute code.
- A schema check proves the format, not the meaning. That is why the transcript and the command are shown for review before anything moves.
- Out-of-range quantities are rejected, never shortened.
- The controller enforces the bounds itself as well, so a buggy client cannot exceed them.
- `stop` and the watchdog do not depend on the LLM or on the network. This is still a simulator, not a physical emergency stop.
