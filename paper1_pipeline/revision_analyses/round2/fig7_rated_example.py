"""Fig. 7: a matched-study scene that all three raters preferred for the hybrid warning, warnings verbatim.

    python paper1_pipeline/revision_analyses/round2/fig7_rated_example.py

Selection rule (fixed, stated in the caption): among the 50 matched-study scenes, keep those on which all three
raters preferred the hybrid warning; take the one with the largest mean (clarity + safety) margin of hybrid over
image-only; break ties by the clarity margin. The two warnings shown are the matched-configuration outputs the
raters rated (results/r2a_matched_warnings.json), verbatim. Layout as Fig. 8 (r2g_example_figures.compose).
"""
import json
import sys
from pathlib import Path

import pandas as pd

AN = Path(__file__).resolve().parent
sys.path.insert(0, str(AN))
import example_figures as r2g  # noqa: E402

RATINGS = AN.parents[2] / "data/human_studies/warning_study_matched_ratings.csv"
GEN = AN / "results/matched_warnings.json"
OUT = AN / "results/fig7_example.json"


def main():
    r = pd.read_csv(RATINGS)
    h = r.method_A == "hybrid"
    r["vote"] = [0 if p == "TIE" else (1 if (p == "A") == a else -1) for p, a in zip(r.preference, h)]
    for c in ("clarity", "safety"):
        r[f"{c}_m"] = r[f"{c}_A"].where(h, r[f"{c}_B"]) - r[f"{c}_B"].where(h, r[f"{c}_A"])
    g = r.groupby("scene_id").agg(votes=("vote", "sum"), clarity=("clarity_m", "mean"), safety=("safety_m", "mean"))
    g["margin"] = g.clarity + g.safety
    cand = g[g.votes == 3].sort_values(["margin", "clarity"], ascending=False)
    s = cand.index[0]
    W = json.loads(GEN.read_text())
    im, hy = W["results"]["image_only"][s], W["results"]["hybrid_full"][s]
    r2g.compose(s, im, hy, r2g.FIG / "warning_example1_r2.png")
    flat = json.loads((r2g.REPO / "risk_scores_flat.json").read_text())
    pots = [v for v in flat.values() if v["scene_id"] == s]
    gv = max(pots, key=lambda v: v["risk_assessment"]["composite_score"])
    meta = {"scene": s, "rule": "all three raters preferred hybrid; max mean clarity+safety margin; tie -> clarity margin",
            "n_unanimous_hybrid_scenes": int(len(cand)), "ratings": g.loc[s].round(3).to_dict(),
            "n_potholes": len(pots),
            "governing": {"severity": gv["depth"]["category"], "zone": gv["positional"]["Lateral_Position"],
                          "distance": gv["positional"]["Distance_Category"],
                          "risk_index": gv["risk_assessment"]["composite_score"],
                          "risk_category": gv["risk_assessment"]["severity_level"]},
            "rubric_urgency": W["rubric_urgency"][s], "image_only": im, "hybrid": hy}
    OUT.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("scene", "n_unanimous_hybrid_scenes", "ratings", "n_potholes", "governing", "rubric_urgency")}, indent=1))


if __name__ == "__main__":
    main()
