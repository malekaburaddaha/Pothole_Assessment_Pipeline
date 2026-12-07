"""Round 2, R1-1 (no raters): how much the generation configuration alone changed the image-only warnings.

    python paper1_pipeline/revision_analyses/round2/config_effect_image_only.py

Same prompt (the published image-only prompt, verbatim), two configurations, same 300 scenes (seed 5):
  published   : T = 0.3, loose schema (data/enpad/warnings_image_only.json)
  matched     : the ablation's single configuration (m4_ablation_gemini.json, arm image_only)
and the same comparison for the hybrid prompt (published hybrid run vs ablation arm hybrid_full).
Reports urgency distributions, paired Stuart-Maxwell test, exact urgency agreement, warning length,
and the share of warnings that name a side or wheel path. Output: results/r2i_config_effect.json
"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "paper1_pipeline/revision_analyses"))
import warning_analysis as wa  # noqa: E402

HERE = Path(__file__).resolve().parent
URG = ["low", "medium", "high", "critical"]
SIDE = re.compile(r"\b(left|right|wheel path|wheel-path|between (?:the|your) wheels)\b", re.I)


def describe(ws):
    u = Counter(w["urgency_level"].lower() for w in ws)
    n = len(ws)
    txt = [f"{w['warning_message']} {w['maneuver_suggestion']}" for w in ws]
    return {"n": n, "urgency": {k: u[k] for k in URG}, "pct_high_or_critical": round(100 * (u["high"] + u["critical"]) / n, 1),
            "mean_words": round(float(np.mean([len(t.split()) for t in txt])), 1),
            "pct_naming_side_or_wheel_path": round(100 * float(np.mean([bool(SIDE.search(t)) for t in txt])), 1)}


def main():
    ab = json.loads((REPO / "paper1_pipeline/revision_analyses/results/m4_ablation_gemini.json").read_text())["results"]
    out = {}
    for arm, pub_file in (("image_only", "warnings_image_only.json"), ("hybrid_full", "warnings_hybrid.json")):
        pub = json.loads((REPO / "data/enpad" / pub_file).read_text())
        ids = sorted(s for s, v in ab[arm].items() if not v.get("failed") and s in pub)
        P = [pub[s]["warning"] for s in ids]
        M = [ab[arm][s] for s in ids]
        a = [URG.index(w["urgency_level"].lower()) for w in P]
        b = [URG.index(w["urgency_level"].lower()) for w in M]
        try:
            chi2, p, _ = wa.stuart_maxwell(a, b, 4)
        except np.linalg.LinAlgError:   # no off-diagonal mass in some category: marginals identical there
            chi2, p = float("nan"), float("nan")
        out[arm] = {"published_config": describe(P), "matched_config": describe(M),
                    "exact_urgency_agreement_pct": round(100 * float(np.mean(np.array(a) == np.array(b))), 1),
                    "stuart_maxwell_chi2": round(chi2, 2), "p": p}
    dst = HERE / "results/config_effect.json"
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
