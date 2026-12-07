"""Round 2, R1-2: how severity-classification errors propagate into the risk categories.

    python paper1_pipeline/revision_analyses/round2/risk_error_propagation.py

Runs from the released files only (public repo):
  data/enpad/risk_scores_flat.json           R and its components for all 3,092 ENPAD potholes
  data/human_studies/depth_panel2.csv        prediction-free panel (102 potholes, 3 raters)
  paper1_pipeline/revision_analyses/results/m1_vlm_vs_metric.json   PothRGBD: predicted vs measured class

R = 0.5 S_d + 0.3 S_a + 0.2 S_p, S_d = 20/60/100 for low/medium/high; categories Low < 40 <= Medium
< 60 <= High < 80 <= Critical. A one-class change of the severity moves S_d by 40 and R by exactly
20, the width of one category, so the category index is clip(floor(R/20) - 1, 0, 3) and a one-class
error moves the category by exactly one step unless the pothole is already in the end category.

Parts
  1. analytic propagation, verified on every ENPAD pothole by shifting its class by -2..+2;
  2. reachable R and category by severity class (analytic and observed), ENPAD category x class;
  3. share of the variance of R carried by the severity term;
  4. prediction-free panel: the category recomputed with the human consensus class in place of the
     pipeline's (area and position held fixed), raw and post-stratified to ENPAD prevalence of the
     pipeline label (the 60 new panel items were drawn 20/20/20 by pipeline label), with a bootstrap
     that resamples items within pipeline-label strata (5,000, seed 23);
  5. PothRGBD: the class error against measured depth, expressed as the shift in R and category.
Output: paper1_pipeline/revision_analyses/round2/results/risk_error_propagation.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results/risk_error_propagation.json"
CLS = ["low", "medium", "high"]
SD = {"low": 20.0, "medium": 60.0, "high": 100.0}
TIERS = ["Low", "Medium", "High", "Critical"]


def tier(R):
    R = np.asarray(R, dtype=float)
    return np.where(R >= 80, 3, np.where(R >= 60, 2, np.where(R >= 40, 1, 0)))


def main():
    out = {}
    flat = json.loads((REPO / "data/enpad/risk_scores_flat.json").read_text())
    df = pd.DataFrame([{"pid": k, "cls": v["depth"]["category"].lower(), "R": v["risk_assessment"]["composite_score"],
                        "s_d": v["risk_assessment"]["component_scores"]["s_depth"],
                        "s_a": v["risk_assessment"]["component_scores"]["s_area"],
                        "s_p": v["risk_assessment"]["component_scores"]["s_pos"],
                        "released_tier": v["risk_assessment"]["severity_level"]} for k, v in flat.items()])
    df["R_formula"] = 0.5 * df.s_d + 0.3 * df.s_a + 0.2 * df.s_p
    assert (df.s_d == df.cls.map(SD)).all()
    df["t"] = tier(df.R_formula)
    out["n_potholes"] = int(len(df))
    out["formula_reproduces_released_category_pct"] = round(100 * float((np.array(TIERS)[df.t] == df.released_tier).mean()), 2)
    out["max_abs_R_formula_minus_released"] = round(float((df.R_formula - df.R).abs().max()), 3)

    # 1. propagation, verified per pothole
    ci = df.cls.map(CLS.index).to_numpy()
    prop = {}
    for shift in (-2, -1, 1, 2):
        ok = (ci + shift >= 0) & (ci + shift <= 2)
        Rn = df.R_formula[ok] + 20.0 * shift
        dt = tier(Rn) - df.t[ok]
        prop[f"{shift:+d}_class"] = {"n_potholes_shiftable": int(ok.sum()), "R_change": 20 * shift,
                                     "category_change_counts": {str(int(k)): int(v) for k, v in Counter(dt).items()},
                                     "pct_moved_by_exactly_shift": round(100 * float((dt == shift).mean()), 2),
                                     "not_moved_because_already_in_end_category": int((dt == 0).sum())}
    out["propagation"] = prop

    # 2. reachability and composition
    reach, comp = {}, {}
    for c in CLS:
        g = df[df.cls == c]
        lo = 0.5 * SD[c] + 0.3 * 0 + 0.2 * 70
        hi = 0.5 * SD[c] + 0.3 * 100 + 0.2 * 100
        reach[c] = {"analytic_R_range_in_ENPAD_zones": [lo, hi], "analytic_categories": sorted({TIERS[int(tier(lo))], TIERS[int(tier(hi))]} | {TIERS[int(t)] for t in tier(np.arange(lo, hi + 0.01, 0.5))}, key=TIERS.index),
                    "observed_R_range": [round(float(g.R_formula.min()), 1), round(float(g.R_formula.max()), 1)],
                    "n": int(len(g))}
        comp[c] = {TIERS[t]: int((g.t == t).sum()) for t in range(4)}
    out["reachability"] = reach
    out["category_by_class"] = comp
    out["category_composition"] = {TIERS[t]: {c: int(((df.t == t) & (df.cls == c)).sum()) for c in CLS} for t in range(4)}
    crit_med = df[(df.t == 3) & (df.cls == "medium")]
    out["critical_medium_need_max_area_and_in_path"] = {"n": int(len(crit_med)), "all_s_a_100": bool((crit_med.s_a >= 99.999).all()),
                                                        "all_in_path": bool((crit_med.s_p == 100).all())}

    # 3. variance share of the severity term
    v = df[["s_d", "s_a", "s_p"]].mul([0.5, 0.3, 0.2]).rename(columns=lambda c: c + "_w")
    out["variance_of_R"] = {"var_R": round(float(df.R_formula.var()), 2),
                            "eta2_R_on_severity_class": round(float(df.groupby("cls").R_formula.transform("mean").var() / df.R_formula.var()), 3),
                            "eta2_category_index_on_severity_class": round(float(df.groupby("cls").t.transform("mean").var() / df.t.var()), 3),
                            "var_components": {k: round(float(v[k].var()), 2) for k in v},
                            "spearman_category_vs_class": round(float(pd.Series(df.t).corr(pd.Series(ci), method="spearman")), 3)}

    # 4. prediction-free panel: category with the human consensus class
    p = pd.read_csv(REPO / "data/human_studies/depth_panel2.csv")
    raters = ["R1", "R2", "R3"]
    p["cons"] = [Counter(r[x] for x in raters).most_common(1)[0][0] if Counter(r[x] for x in raters).most_common(1)[0][1] >= 2 else None
                 for _, r in p.iterrows()]
    p = p.dropna(subset=["cons"]).merge(df, left_on="pothole_id", right_on="pid")
    p["R_h"] = p.R_formula + 0.5 * (p.cons.map(SD) - p.s_d)
    p["t_h"] = tier(p.R_h)
    p["dt"] = p.t - p.t_h            # pipeline category minus human-severity category
    prev = df.cls.value_counts(normalize=True).to_dict()

    def stats_of(q, weighted):
        w = q.cls.map(lambda c: prev[c] / (q.cls == c).mean()) if weighted else pd.Series(1.0, index=q.index)
        w = w / w.sum()
        crit = q.t_h == 3
        res = {"exact_category_agreement_pct": 100 * float((w * (q.dt == 0)).sum()),
               "pipeline_lower_pct": 100 * float((w * (q.dt < 0)).sum()),
               "pipeline_higher_pct": 100 * float((w * (q.dt > 0)).sum()),
               "two_or_more_categories_apart_pct": 100 * float((w * (q.dt.abs() >= 2)).sum()),
               "severity_class_agreement_pct": 100 * float((w * (q.cons == q.cls)).sum())}
        res["human_critical_recovered_pct"] = 100 * float((w[crit] * (q.t[crit] == 3)).sum() / w[crit].sum()) if crit.any() else float("nan")
        res["human_critical_share_pct"] = 100 * float(w[crit].sum())
        return res

    rng = np.random.default_rng(23)
    strata = {c: p.index[p.cls == c].to_numpy() for c in CLS}
    boots = {"raw": [], "weighted": []}
    for _ in range(5000):
        idx = np.concatenate([rng.choice(v, len(v)) for v in strata.values()])
        q = p.loc[idx].reset_index(drop=True)
        boots["raw"].append(stats_of(q, False)); boots["weighted"].append(stats_of(q, True))
    panel = {"n_consensus_items": int(len(p)), "pipeline_label_counts": dict(Counter(p.cls)),
             "enpad_prevalence": {c: round(100 * prev[c], 1) for c in CLS},
             "confusion_rows_human_category_cols_pipeline_category": [[int(((p.t_h == r) & (p.t == c)).sum()) for c in range(4)] for r in range(4)],
             "human_critical_items": {"n": int((p.t_h == 3).sum()),
                                      "pipeline_category_counts": {TIERS[t]: int(((p.t_h == 3) & (p.t == t)).sum()) for t in range(4)}}}
    for mode in ("raw", "weighted"):
        point = stats_of(p, mode == "weighted")
        B = pd.DataFrame(boots[mode])
        panel[mode] = {k: {"value": round(v, 1), "ci95": [round(float(np.nanpercentile(B[k], 2.5)), 1), round(float(np.nanpercentile(B[k], 97.5)), 1)]}
                       for k, v in point.items()}
    out["prediction_free_panel"] = panel

    # 5. PothRGBD: class error vs measured depth -> shift in R and category
    m = json.loads((REPO / "paper1_pipeline/revision_analyses/results/m1_vlm_vs_metric.json").read_text())["predictions"]
    e = pd.DataFrame([{"meas": r["metric_category"], "pred": r["vlm_category"]} for r in m])
    e["d"] = e.pred.map(CLS.index) - e.meas.map(CLS.index)
    rg = {}
    for c in CLS:
        g = e[e.meas == c]
        rg[c] = {"n": int(len(g)), "R_shift_counts": {f"{20 * int(k):+d}": int(v) for k, v in sorted(Counter(g.d).items())},
                 "pct_lower": round(100 * float((g.d < 0).mean()), 1), "pct_higher": round(100 * float((g.d > 0).mean()), 1)}
    out["pothrgbd"] = {"by_measured_class": rg, "n": int(len(e)),
                       "pct_any_class_error": round(100 * float((e.d != 0).mean()), 1),
                       "pct_two_class_error": round(100 * float((e.d.abs() == 2).mean()), 1)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
