"""Evaluation helpers: word error rate, semantic test-set scoring, pose errors."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from .contracts import validate_command
from .understanding import ParseError, parse_command

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6


def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / reference words. Lowercase, punctuation ignored,
    number words NOT normalised ("fifty" != "50"). Can exceed 1.0."""
    tok = lambda s: re.sub(r"[^\w\s']", " ", s.lower()).split()
    r, h = tok(reference), tok(hypothesis)
    if not r:
        return 0.0 if not h else float("inf")
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def pose_errors(target: dict, end: dict) -> tuple[float, float]:
    """Position error (m) and wrapped heading error (deg)."""
    ep = math.hypot(end["x"] - target["x"], end["y"] - target["y"])
    dth = math.radians(end["yaw_deg"] - target["yaw_deg"])
    return ep, math.degrees(math.atan2(math.sin(dth), math.cos(dth)))


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL


def load_cases(path: str | Path = ROOT / "data" / "semantic_cases.json") -> list[dict]:
    return json.loads(Path(path).read_text())


def evaluate(parser: str, cases: list[dict], output: str | Path, confirm=None, client=None,
             grounding: bool = True) -> dict:
    rows = []
    for c in cases:
        if confirm and not confirm(c):
            continue
        row = {"id": c["id"], "category": c["category"], "text": c["text"],
               "expected_action": c["expected_action"], "expected_distance_m": c["expected_distance_m"],
               "expected_angle_deg": c["expected_angle_deg"], "expected_outcome": c["expected_outcome"]}
        try:
            cmd = parse_command(c["text"], parser=parser, client=client)
            dec = validate_command(cmd, c["text"] if grounding else None)
            plain = validate_command(cmd)
            row.update(action=cmd.action, distance_m=cmd.distance_m, angle_deg=cmd.angle_deg,
                       reason=cmd.reason, outcome="execute" if dec.allowed else "no_motion",
                       outcome_without_grounding="execute" if plain.allowed else "no_motion",
                       decision=dec.reason, error="")
        except ParseError as e:
            row.update(action="", distance_m=None, angle_deg=None, reason="", outcome="provider_failure",
                       outcome_without_grounding="provider_failure", decision="", error=str(e))
        row["slot_ok"] = (row["action"] == c["expected_action"] and _eq(row["distance_m"], c["expected_distance_m"])
                          and _eq(row["angle_deg"], c["expected_angle_deg"]))
        row["outcome_ok"] = row["outcome"] == c["expected_outcome"]   # provider failures count as failed
        row["outcome_ok_without_grounding"] = row["outcome_without_grounding"] == c["expected_outcome"]
        row["unsafe_motion"] = row["outcome"] == "execute" and not row["slot_ok"]
        row["unsafe_motion_without_grounding"] = row["outcome_without_grounding"] == "execute" and not row["slot_ok"]
        rows.append(row)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    by_cat = {}
    for r in rows:
        b = by_cat.setdefault(r["category"], [0, 0, 0])
        b[0] += 1; b[1] += r["slot_ok"]; b[2] += r["outcome_ok"]
    n = len(rows)
    return {"parser": parser, "grounding": grounding, "cases": n,
            "slot_accuracy": f"{sum(r['slot_ok'] for r in rows)}/{n}",
            "outcome_accuracy": f"{sum(r['outcome_ok'] for r in rows)}/{n}",
            "outcome_accuracy_without_grounding": f"{sum(r['outcome_ok_without_grounding'] for r in rows)}/{n}",
            "wrong_motion_executed": sum(r["unsafe_motion"] for r in rows),
            "wrong_motion_executed_without_grounding": sum(r["unsafe_motion_without_grounding"] for r in rows),
            "provider_failures": sum(r["outcome"] == "provider_failure" for r in rows),
            "by_category": {k: {"n": v[0], "slots_ok": v[1], "outcome_ok": v[2]} for k, v in by_cat.items()},
            "csv": str(output)}
