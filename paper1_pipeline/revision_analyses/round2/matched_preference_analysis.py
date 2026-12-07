"""Matched-configuration warning study (paper Sec. VI-C, Table 16, Fig. 6), from the released ratings.

    python paper1_pipeline/revision_analyses/round2/matched_preference_analysis.py

Inputs (released):
  data/human_studies/warning_study_ratings.csv           original study, 50 scenes x 3 raters
  data/human_studies/warning_study_matched_ratings.csv   matched study, same 50 scenes, 3 raters
The analysis is the one of Sec. IV-D, fixed before the matched ratings were seen: clarity and safety
differences averaged over raters within a scene (n = 50), scene-level Wilcoxon test, scene bootstrap
95% CI (5,000, seed 7); Fleiss kappa per method x criterion; vote counts, hybrid:image-only ratio with
a scene bootstrap CI (10,000), scenes won and an exact binomial test on untied scenes; plus the
per-scene change between the two studies (seed 11) and the result by sampling stratum.
Output: results/matched_preference_analysis.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
HS = REPO / "data/human_studies"
OUT = Path(__file__).resolve().parent / "results/matched_preference_analysis.json"


def load(name):
    r = pd.read_csv(HS / name)
    r["A_is_hybrid"] = r.method_A == "hybrid"
    r["pref_raw"] = r.preference
    return decode(r)

def fleiss(table):
    n = table.sum(axis=1)[0]
    p = table.sum(axis=0) / table.sum()
    P = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    return float((P.mean() - (p ** 2).sum()) / (1 - (p ** 2).sum()))


def decode(r):
    """r: scene_id, rater, A_is_hybrid (bool), pref_raw (A/B/TIE), clarity_A.. -> method-aligned columns."""
    r = r.copy()
    A_h = r.A_is_hybrid.astype(bool)
    for c in ("clarity", "safety"):
        r[f"{c}_hybrid"] = np.where(A_h, r[f"{c}_A"], r[f"{c}_B"])
        r[f"{c}_image_only"] = np.where(A_h, r[f"{c}_B"], r[f"{c}_A"])
        r[f"{c}_diff"] = r[f"{c}_hybrid"] - r[f"{c}_image_only"]
    r["vote"] = np.where(r.pref_raw == "TIE", 0, np.where((r.pref_raw == "A") == A_h, 1, -1))
    return r


def analyse(r, seed=7):
    """The Sec. IV-D analysis, verbatim in method (see warning_analysis.py)."""
    rng = np.random.default_rng(seed)
    out = {"n_ratings": int(len(r)), "n_scenes": int(r.scene_id.nunique()), "raters": sorted(r.rater.unique())}
    for crit in ("clarity", "safety"):
        sc = r.groupby("scene_id")[f"{crit}_diff"].mean()
        scenes = sc.index.to_numpy()
        boots = [sc.loc[rng.choice(scenes, size=len(scenes), replace=True)].mean() for _ in range(5000)]
        nz = sc[sc != 0]
        out[crit] = {"hybrid_mean_sd": [round(float(r[f"{crit}_hybrid"].mean()), 2), round(float(r[f"{crit}_hybrid"].std()), 2)],
                     "image_only_mean_sd": [round(float(r[f"{crit}_image_only"].mean()), 2), round(float(r[f"{crit}_image_only"].std()), 2)],
                     "mean_difference": round(float(r[f"{crit}_diff"].mean()), 3),
                     "scene_bootstrap_ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
                     "scene_level_wilcoxon_p": float(stats.wilcoxon(sc, zero_method="wilcox").pvalue) if len(nz) else 1.0,
                     "per_rater": {k: {"mean_difference": round(float(g[f"{crit}_diff"].mean()), 2),
                                       "wilcoxon_p": float(stats.wilcoxon(g[f"{crit}_diff"], zero_method="wilcox").pvalue)
                                       if (g[f"{crit}_diff"] != 0).any() else 1.0}
                                   for k, g in r.groupby("rater")}}
    irr = {}
    if r.rater.nunique() == 3:
        for meth in ("image_only", "hybrid"):
            for crit in ("clarity", "safety"):
                w = r.pivot(index="scene_id", columns="rater", values=f"{crit}_{meth}")
                table = np.stack([np.bincount(w.loc[s].astype(int).clip(1, 6), minlength=7)[1:] for s in w.index])
                irr[f"{meth}_{crit}"] = round(fleiss(table), 3)
        w = r.pivot(index="scene_id", columns="rater", values="vote")
        irr["preference"] = round(fleiss(np.stack([np.bincount(w.loc[s].astype(int) + 1, minlength=3) for s in w.index])), 3)
    out["fleiss_kappa"] = irr
    votes = Counter(r.vote)
    per_scene = r.groupby("scene_id")["vote"].sum()
    win, lose = int((per_scene > 0).sum()), int((per_scene < 0).sum())
    g = {k: v.vote.values for k, v in r.groupby("scene_id")}
    keys = list(g)
    ratios = []
    for _ in range(10000):
        b = np.concatenate([g[k] for k in rng.choice(keys, len(keys))])
        ratios.append((b == 1).sum() / max(1, (b == -1).sum()))
    out["preference"] = {"hybrid": int(votes[1]), "image_only": int(votes[-1]), "tie": int(votes[0]),
                         "ratio": round(votes[1] / votes[-1], 2) if votes[-1] else None,
                         "ratio_scene_bootstrap_ci95": [round(float(np.percentile(ratios, 2.5)), 1), round(float(np.percentile(ratios, 97.5)), 1)],
                         "scenes_hybrid_more": win, "scenes_image_only_more": lose, "scenes_tied": int((per_scene == 0).sum()),
                         "scene_binomial_p": float(stats.binomtest(win, win + lose, 0.5).pvalue) if win + lose else 1.0,
                         "per_rater": {k: [int((v.vote == 1).sum()), int((v.vote == -1).sum()), int((v.vote == 0).sum())]
                                       for k, v in r.groupby("rater")}}
    return out


def compare(r1, r2, seed=11):
    """Original (round 1) vs matched (round 2) on the same scenes: per-scene paired changes."""
    rng = np.random.default_rng(seed)
    res = {}
    for name, col in (("hybrid_vote_margin", "vote"), ("clarity_diff", "clarity_diff"), ("safety_diff", "safety_diff")):
        a = r1.groupby("scene_id")[col].mean()
        b = r2.groupby("scene_id")[col].mean()
        common = a.index.intersection(b.index)
        d = (b.loc[common] - a.loc[common])
        boots = [d.iloc[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        res[name] = {"round1_mean": round(float(a.loc[common].mean()), 3), "round2_mean": round(float(b.loc[common].mean()), 3),
                     "change_mean": round(float(d.mean()), 3),
                     "change_scene_bootstrap_ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                     "wilcoxon_p": float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if (d != 0).any() else 1.0,
                     "n_scenes": int(len(common))}
    sh1 = (r1.vote == 1).sum() / max(1, (r1.vote != 0).sum())
    sh2 = (r2.vote == 1).sum() / max(1, (r2.vote != 0).sum())
    res["hybrid_share_of_non_tie_votes"] = {"round1": round(float(sh1), 3), "round2": round(float(sh2), 3)}
    return res


def by_stratum(r, strata):
    out = {}
    for st in ("agree", "high_to_medium", "hybrid_critical", "random"):
        g = r[r.scene_id.map(strata) == st]
        out[st] = {"n_scenes": int(g.scene_id.nunique()), "hybrid": int((g.vote == 1).sum()),
                   "image_only": int((g.vote == -1).sum()), "tie": int((g.vote == 0).sum()),
                   "clarity_diff": round(float(g.clarity_diff.mean()), 2), "safety_diff": round(float(g.safety_diff.mean()), 2)}
    return out


def main():
    r1 = load("warning_study_ratings.csv")
    r2 = load("warning_study_matched_ratings.csv")
    strata = dict(zip(r2.scene_id, r2.stratum))
    res = {"matched": analyse(r2), "original_same_scenes": analyse(r1), "original_vs_matched": compare(r1, r2),
           "matched_by_stratum": by_stratum(r2, strata), "original_by_stratum": by_stratum(r1, strata)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    m = res["matched"]
    print(f"matched: votes H/I/T {m['preference']['hybrid']}/{m['preference']['image_only']}/{m['preference']['tie']}, "
          f"ratio {m['preference']['ratio']} {m['preference']['ratio_scene_bootstrap_ci95']}, "
          f"clarity {m['clarity']['mean_difference']}, safety {m['safety']['mean_difference']}")


if __name__ == "__main__":
    main()
