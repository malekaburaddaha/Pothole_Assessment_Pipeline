"""Anonymised ratings of the round-2 human warning study (one row per rater, scene and system).
Rater labels: R1 and R2 are the two researchers, R3 is the everyday driver. No names or initials are kept.
Output: results/human_ratings_round2_anonymised.csv
"""
import json
from pathlib import Path
import pandas as pd
ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"; KIT = P2 / "human_eval_kit_v2"
KEY = json.loads((KIT / "assignment_key_DO_NOT_SHARE.json").read_text())["key"]
rows = []
for label, f in (("R1", "R1"), ("R2", "R2"), ("R3", "R3")):
    df = pd.read_excel(KIT / f"Results/Warning_Evaluation_{f}.xlsx", sheet_name="Ratings")
    for _, x in df.iterrows():
        sid = x["Scene_ID"]; m = KEY[sid]
        p = str(x["Preference (A/B/Tie)"]).strip().upper()
        pref = "tie" if p == "TIE" else ("local" if m[p] == "local" else "cloud")
        for side in "AB":
            rows.append({"rater": label, "scene": sid, "system": "local" if m[side] == "local" else "cloud", "shown_as": side,
                         "clarity": int(x[f"Clarity_{side} (1-5)"]), "safety_appropriateness": int(x[f"Safety_{side} (1-5)"]), "preferred_system": pref})
d = pd.DataFrame(rows); assert len(d) == 300
d.to_csv(HERE / "results/human_ratings_round2_anonymised.csv", index=False)
print(d.groupby("system")[["clarity", "safety_appropriateness"]].mean().round(3))
