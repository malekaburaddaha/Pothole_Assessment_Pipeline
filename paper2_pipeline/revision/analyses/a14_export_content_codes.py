"""Per-warning content codes for every system and setting (the coded content behind
results/content_audit.json), written to results/content_codes.json.
Same inputs and rules as a9_content_audit.py; no API, no raters."""
import json, sys
from pathlib import Path

ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
sys.path.insert(0, str(HERE / "analyses"))
import content_rules as R  # noqa: E402

A = json.loads((P2 / "results/paper2_full_assessments.json").read_text())["scenes"]
FINAL = json.loads((P2 / "results/warnings_local_qwen3vl8b-FINAL.json").read_text())["scenes"]
UNCON = json.loads((P2 / "results/warnings_local_qwen3vl8b-UNCON-SAMECORPUS.json").read_text())["scenes"]
SIDS = sorted(A)


def record(sid):
    sc = A[sid]
    return {"scene_id": sid, "max_risk_score": sc["max_risk_score"],
            "potholes": [{"depth": {"category": p["depth"]["paper2_distilled"]}, "positional": p["positional"],
                          "geometric": p["geometric"], "risk_assessment": p["risk_assessment"]} for p in sc["potholes"]]}


ARMS = {"cloud": {s: FINAL[s]["paper1_gemini"] for s in SIDS if FINAL[s].get("paper1_gemini")},
        "L0": {s: UNCON[s]["local"] for s in SIDS}, "L-PG": {s: FINAL[s]["local"] for s in SIDS},
        "TPL": {s: R.template_warning(record(s)) for s in SIDS}}
for arm in ("L-P", "L-G"):
    W = json.loads((HERE / f"results/warnings_arm_{arm}.json").read_text())["scenes"]
    ARMS[arm] = {s: W[s]["local"] for s in SIDS}

KEEP = ("driver_lane", "text_action", "within_text_contradictions", "type_vs_text_mismatch", "speed_field_vs_text_mismatch",
        "abs_speed_shown", "hard_brake_shown", "hard_brake_unconditional_shown", "asks_to_slow", "asks_to_steer",
        "steer_without_in_lane_qualifier", "scene_entity_mentioned")
out = {"fields": {"driver_lane": "lane code of the driver-facing text (strongest of the two fields)",
                  "lane_by_field": "lane code of warning_message, maneuver_suggestion and reasoning",
                  "other": "see content_rules.code_warning"}, "arms": {}}
for arm, W in ARMS.items():
    out["arms"][arm] = {}
    for s, w in W.items():
        c = R.code_warning(w)
        row = {k: c[k] for k in KEEP}; row["lane_by_field"] = {f: v["lane"] for f, v in c["fields"].items()}
        out["arms"][arm][s] = row
(HERE / "results/content_codes.json").write_text(json.dumps(out, indent=0))

# cross-check against the published audit
audit = json.loads((HERE / "results/content_audit.json").read_text())["arms"]
for arm in out["arms"]:
    n = sum(r["driver_lane"] in ("explicit_departure", "implied_departure") for r in out["arms"][arm].values())
    assert n == audit[arm]["departure_advice_explicit_or_implied"]["n"], (arm, n)
    for f in ("warning_message", "maneuver_suggestion"):
        m = sum(r["lane_by_field"][f] in ("explicit_departure", "implied_departure") for r in out["arms"][arm].values())
        print(f"{arm:6s} {f:20s} departure advice in {m} warnings")
print("wrote results/content_codes.json; totals agree with content_audit.json")
