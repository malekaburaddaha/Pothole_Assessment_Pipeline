"""Round 2, R1-1: matched warnings for the 50 scenes of the original human preference study.

    python paper1_pipeline/revision_analyses/round2/generate_matched_warnings.py --probe
    python paper1_pipeline/revision_analyses/round2/generate_matched_warnings.py

The two warnings of the original study came from two separate runs that differed in temperature,
output schema and prompt content (Sec. IV-C). Here both warnings of every scene come from ONE run
under ONE generation configuration: the six-arm ablation's code (m4_prompt_ablation_gemini.py) is
imported unchanged, so the prompts, the JSON schema with the urgency enum, the API-default sampling,
the safety settings, the model (gemini-2.5-pro) and the retry rule are identical to Table 15.

  arm image_only   the published image-only prompt, verbatim    (ablation arm 1)
  arm hybrid_full  the published hybrid prompt, verbatim        (ablation arm 6)

All 100 calls are made fresh, including the 18 scenes that are also in the 300-scene ablation, so
that the study uses a single run; those 18 give a run-to-run check against the ablation.
Failed calls are retried and otherwise recorded as failed; nothing is filled in.

Output: paper1_pipeline/revision_analyses/round2/results/matched_warnings.json
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
# private inputs (full ENPAD imagery, SAM outputs): the authors' local layout, see README.md
ROOT = Path(os.environ.get("POTHOLE_ROOT", REPO))
sys.path.insert(0, str(HERE.parent))
import m4_prompt_ablation_gemini as m4  # noqa: E402  (prompts, model config, call(): unchanged)

RATINGS = REPO / "data/human_studies/warning_study_ratings.csv"
OUT = HERE / "results/matched_warnings.json"
CKPT = OUT.with_suffix(".checkpoint.json")
ARMS = ["image_only", "hybrid_full"]
MODEL = "gemini-2.5-pro"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="one call, printed, not saved")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    sids = sorted(set(pd.read_csv(RATINGS).scene_id))
    assert len(sids) == 50
    assess = json.loads(m4.ASSESS.read_text())
    scenes = {s: assess[s] for s in sids}
    imgs = {s: m4.IMAGES / s / f"{s}.JPG" for s in sids}
    assert all(p.exists() for p in imgs.values())
    model = m4.make_model(MODEL)

    if a.probe:
        s = sids[0]
        out = m4.call(model, m4.build_prompt("hybrid_full", scenes[s]), imgs[s], tries=2)
        print(s, json.dumps(out, indent=1))
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(CKPT.read_text()) if CKPT.exists() else {arm: {} for arm in ARMS}
    todo = [(arm, s) for arm in ARMS for s in sids if s not in results[arm] or results[arm][s].get("failed")]
    print(f"scenes={len(sids)} calls to make: {len(todo)}", flush=True)
    lock, t0 = threading.Lock(), time.time()

    def job(arm, s):
        return arm, s, m4.call(model, m4.build_prompt(arm, scenes[s]), imgs[s])

    with ThreadPoolExecutor(a.workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(job, arm, s) for arm, s in todo]), 1):
            arm, s, out = f.result()
            with lock:
                results[arm][s] = out
                CKPT.write_text(json.dumps(results))
            if k % 10 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} calls, {time.time() - t0:.0f}s", flush=True)

    failed = {arm: sorted(s for s, v in results[arm].items() if v.get("failed")) for arm in ARMS}
    out = {"config": {"backend": "gemini", "model": MODEL, "arms": ARMS, "n_scenes": len(sids),
                      "scenes": sids, "source_of_scenes": str(RATINGS),
                      "generation": "m4_prompt_ablation_gemini.py imported unchanged: published hybrid "
                                    "configuration (urgency-enum JSON schema, API-default sampling) for both arms",
                      "date": time.strftime("%Y-%m-%d")},
           "failed": failed,
           "max_risk_score": {s: scenes[s]["max_risk_score"] for s in sids},
           "rubric_urgency": {s: m4.rubric_urgency(scenes[s]["max_risk_score"]) for s in sids},
           "num_potholes": {s: scenes[s]["num_potholes"] for s in sids},
           "results": results}
    OUT.write_text(json.dumps(out, indent=1))
    print("failed:", {k: len(v) for k, v in failed.items()}, "saved", OUT)


if __name__ == "__main__":
    main()
