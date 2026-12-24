"""Convert logs/runs.jsonl into the trial worksheet (data/trial_log_template.csv columns).

  python tools/trials_to_csv.py --output logs/trials.csv [--refs refs.csv]
refs.csv (optional): two columns `audio,reference_text` (or `transcript,reference_text`) giving the
sentence you actually said, used for WER. Fill `speaker_or_condition`, `correct`, `notes` by hand.
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from voice_robot.evaluation import pose_errors, word_error_rate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default=str(ROOT / "logs" / "runs.jsonl"))
ap.add_argument("--output", default=str(ROOT / "logs" / "trials.csv"))
ap.add_argument("--refs")
a = ap.parse_args()
cols = open(ROOT / "data" / "trial_log_template.csv").readline().strip().split(",")
refs = {}
if a.refs:
    for r in csv.DictReader(open(a.refs)):
        refs[r.get("audio") or r.get("transcript")] = r["reference_text"]
rows = []
for i, line in enumerate(open(a.log), 1):
    r = json.loads(line)
    c, ex = r.get("command") or {}, r.get("execution") or {}
    row = dict.fromkeys(cols, "")
    row.update(trial_id=i, date=r.get("time", ""), input_type=r.get("source", ""),
               transcript=r.get("transcript", ""), candidate_action=c.get("action", ""),
               candidate_distance_m=c.get("distance_m"), candidate_angle_deg=c.get("angle_deg"),
               validation=(r.get("validation") or {}).get("reason", r.get("error", "")),
               outcome_category=r.get("outcome", ""), asr_latency_s=r.get("asr_latency_s", ""),
               semantic_latency_s=r.get("semantic_latency_s", ""), execution_wall_s=r.get("execution_wall_s", ""))
    ref = refs.get(r.get("audio")) or refs.get(r.get("transcript"))
    if ref:
        row["reference_text"] = ref
        if r.get("transcript") is not None:
            row["wer"] = round(word_error_rate(ref, r["transcript"]), 3)
    for key, pre in (("start", "start_"), ("target", "target_"), ("end", "end_")):
        if isinstance(ex.get(key), dict):
            for k in ("x", "y", "yaw_deg"):
                row[pre + k] = ex[key].get(k, "")
    if isinstance(ex.get("target"), dict) and isinstance(ex.get("end"), dict):
        ep, eth = pose_errors(ex["target"], ex["end"])
        row["position_error_m"], row["heading_error_deg"] = round(ep, 4), round(eth, 3)
    rows.append(row)
with open(a.output, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} trials -> {a.output}")
