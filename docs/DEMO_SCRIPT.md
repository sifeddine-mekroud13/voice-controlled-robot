# 5-minute demonstration script

Before starting:
- CoppeliaSim is open with the scene built (`python -m voice_robot build-scene`), in real-time mode, and Play is pressed.
- There are two terminals in the project folder, with the virtual environment active.

| # | Guide item | Do | Say |
|---|---|---|---|
| 1 | Initial state + pipeline | `python -m voice_robot status`, then show the README diagram | "Microphone → local Whisper → Aristote LLM → strict contract → validator → my review → Lua controller." |
| 2 | Spoken bounded move | `python -m voice_robot run --mic --backend sim`, say **"Move forward fifty centimetres"**, check, type `y` | Point at the transcript, then `distance_m: 0.5`, then the pose (0.5, 0). |
| 3 | Spoken turn | same command, say **"Turn left ninety degrees"** | `angle_deg: +90` (positive = left); the heading becomes 90°. |
| 4 | Unsupported / ambiguous request | say **"Go to the red cup"**, then **"Turn left"** | reject / clarify → "No motion". The validator blocks it, not the model. |
| 5 | Stop / watchdog | `run --text "back 1 m" --parser rules --backend sim`, and in terminal 2 run `python -m voice_robot stop`; or `python -m voice_robot watchdog-test` | The controller stops; the watchdog faults with heartbeat_timeout after about 1 s. |
| 6 | A logged failure | open `logs/runs.jsonl` at a failed trial | "The transcript was correct, so ASR is fine; the command was wrong, so interpretation failed." (or the reverse) |
