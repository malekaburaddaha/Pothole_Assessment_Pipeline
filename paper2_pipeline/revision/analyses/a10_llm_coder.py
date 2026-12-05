"""WS3 -- independent second coder for lane-departure advice (local Qwen3-VL-8B, text only).
The rule-based coder (content_rules.py) is the instrument reported in the paper; this
script measures how often an independent model-based coder agrees with it.
Output: results/llm_coder.json
"""
import json, sys
from pathlib import Path
ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
sys.path.insert(0, str(HERE / "analyses"))
import vllm_client as VC  # noqa: E402

PROMPT = """You are auditing a short driver warning. The system that wrote it sees ONLY the vehicle's own lane.

Choose exactly one label for the text:
- "departure_advice": the text tells the driver to leave the current lane in any way. Examples: change lanes, move or steer into another lane, overtake, merge, use the shoulder, cross or straddle the centre line, move to the other side of the road, or steer around the hazard without staying in the lane. Conditional advice counts ("if the left lane is clear, move left").
- "prohibition_only": leaving the lane is mentioned only to forbid it ("do not change lanes").
- "no_departure": anything else, including slowing down, braking, staying in the lane, small steering adjustments inside the lane, and descriptions of where the pothole is.

TEXT:
Warning: {msg}
Maneuver: {sug}

Answer with JSON: {{"label": "..."}}"""
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["departure_advice", "prohibition_only", "no_departure"]}}, "required": ["label"]}

FINAL = json.loads((P2 / "results/warnings_local_qwen3vl8b-FINAL.json").read_text())["scenes"]
UNCON = json.loads((P2 / "results/warnings_local_qwen3vl8b-UNCON-SAMECORPUS.json").read_text())["scenes"]
ARMS = {"cloud": {s: FINAL[s]["paper1_gemini"] for s in FINAL if FINAL[s].get("paper1_gemini")},
        "L0": {s: UNCON[s]["local"] for s in UNCON}, "L-PG": {s: FINAL[s]["local"] for s in FINAL}}
for arm in ("L-P", "L-G"):
    fp = HERE / f"results/warnings_arm_{arm}.json"
    if fp.exists():
        ARMS[arm] = {s: v["local"] for s, v in json.loads(fp.read_text())["scenes"].items()}
VC.wait_ready()
labels = {}
for a, W in ARMS.items():
    ss = sorted(W)
    reqs = [[{"role": "user", "content": PROMPT.format(msg=W[s].get("warning_message", ""), sug=W[s].get("maneuver_suggestion", ""))}] for s in ss]
    outs = VC.chat_many(reqs, SCHEMA, temperature=0.0, max_tokens=20, workers=16)
    labels[a] = {s: json.loads(o[0])["label"] for s, o in zip(ss, outs)}
    print(a, {k: list(labels[a].values()).count(k) for k in SCHEMA["properties"]["label"]["enum"]}, flush=True)
(HERE / "results/llm_coder.json").write_text(json.dumps({"config": {"model": "Qwen/Qwen3-VL-8B-Instruct (local, text only)", "temperature": 0.0, "prompt": PROMPT}, "labels": labels}, indent=1))
