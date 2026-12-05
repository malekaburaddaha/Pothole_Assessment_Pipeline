"""WS4 -- re-analysis of the round-2 human study at the scene level, and the paired
comparison of the automated judges with the human raters on the same 50 scenes.
Output: results/human_round2_reanalysis.json
"""
import json, random
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"; KIT = P2 / "human_eval_kit_v2"
KEY = json.loads((KIT / "assignment_key_DO_NOT_SHARE.json").read_text())["key"]
A = json.loads((P2 / "results/paper2_full_assessments.json").read_text())["scenes"]
rng = np.random.default_rng(2026)
RATERS = ["R1", "R2", "R3"]

rows = []
for r in RATERS:
    df = pd.read_excel(KIT / f"Results/Warning_Evaluation_{r}.xlsx", sheet_name="Ratings")
    for _, x in df.iterrows():
        sid = x["Scene_ID"]; m = KEY[sid]
        p = str(x["Preference (A/B/Tie)"]).strip().upper()
        pref = 0 if p == "TIE" else (1 if m[p] == "local" else -1)
        for side in "AB":
            rows.append({"scene": sid, "rater": r, "system": "local" if m[side] == "local" else "cloud",
                         "clarity": int(x[f"Clarity_{side} (1-5)"]), "safety": int(x[f"Safety_{side} (1-5)"]), "pref": pref,
                         "position": side})
d = pd.DataFrame(rows)
assert len(d) == 300 and d.scene.nunique() == 50
scenes = sorted(KEY)


def ci(x, n=100000):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def flip_p(x, n=100000):
    x = np.asarray(x, float); obs = abs(x.mean())
    s = rng.choice([-1, 1], size=(n, len(x)))
    return float((np.abs((s * x).mean(1)) >= obs - 1e-12).mean())


def paired(metric, mask=None):
    s = d.pivot_table(index="scene", columns="system", values=metric, aggfunc="mean").loc[scenes]
    if mask is not None:
        s = s[mask]
    diff = (s["local"] - s["cloud"]).to_numpy()
    return {"n_scenes": int(len(diff)), "local": round(float(s["local"].mean()), 3), "cloud": round(float(s["cloud"].mean()), 3),
            "diff": round(float(diff.mean()), 3), "ci95": ci(diff), "wilcoxon_p": float(stats.wilcoxon(diff).pvalue),
            "dz": round(float(diff.mean() / diff.std(ddof=1)), 3),
            "local_higher": int((diff > 0).sum()), "cloud_higher": int((diff < 0).sum()), "equal": int((diff == 0).sum())}


out = {"unit_of_analysis": "scene (n = 50); ratings averaged over the three raters within a scene"}
out["safety"] = paired("safety"); out["clarity"] = paired("clarity")

# ---- preference -----------------------------------------------------------
pr = d.drop_duplicates(["scene", "rater"]).pivot(index="scene", columns="rater", values="pref").loc[scenes]
score = pr.mean(1).to_numpy()
maj = []
for v in pr.to_numpy():
    c = Counter(v); top, n = c.most_common(1)[0]
    maj.append({1: "local", -1: "cloud", 0: "tie"}[top] if n >= 2 else "no_majority")
mc = Counter(maj)
out["preference"] = {
    "primary_scene_score": {"definition": "+1 local, -1 cloud, 0 tie; mean of the three raters per scene; tested against 0",
                            "mean": round(float(score.mean()), 3), "ci95": ci(score),
                            "wilcoxon_p": float(stats.wilcoxon(score[score != 0]).pvalue), "sign_flip_permutation_p": flip_p(score),
                            "scenes_positive": int((score > 0).sum()), "scenes_negative": int((score < 0).sum()), "scenes_zero": int((score == 0).sum()),
                            "sign_test_p": float(stats.binomtest(int((score > 0).sum()), int((score != 0).sum())).pvalue)},
    "secondary_scene_majority": {**{k: int(mc[k]) for k in ("local", "cloud", "tie", "no_majority")},
                                 "binomial_p_local_vs_cloud": float(stats.binomtest(mc["local"], mc["local"] + mc["cloud"]).pvalue)},
    "descriptive_pooled_150": {k: int(v) for k, v in zip(("local", "cloud", "tie"), [(pr.to_numpy() == 1).sum(), (pr.to_numpy() == -1).sum(), (pr.to_numpy() == 0).sum()])},
    "per_rater": {r: {"local": int((pr[r] == 1).sum()), "cloud": int((pr[r] == -1).sum()), "tie": int((pr[r] == 0).sum())} for r in RATERS}}

# ---- identical vs differing severity inputs --------------------------------
differ = np.array([any(p["depth"]["paper2_distilled"] != p["depth"]["paper1_gemini"] for p in A[s]["potholes"]) for s in scenes])
npot = sum(len(A[s]["potholes"]) for s in scenes)
ndiff = sum(p["depth"]["paper2_distilled"] != p["depth"]["paper1_gemini"] for s in scenes for p in A[s]["potholes"])
out["severity_input_subsets"] = {
    "potholes_in_study": npot, "potholes_with_different_severity": int(ndiff),
    "identical_inputs": {m: paired(m, ~differ) for m in ("safety", "clarity")},
    "differing_inputs": {m: paired(m, differ) for m in ("safety", "clarity")},
    "preference_score_identical": {"mean": round(float(score[~differ].mean()), 3), "ci95": ci(score[~differ]),
                                   "wilcoxon_p": float(stats.wilcoxon(score[~differ][score[~differ] != 0]).pvalue)},
    "preference_score_differing": {"mean": round(float(score[differ].mean()), 3), "ci95": ci(score[differ]),
                                   "wilcoxon_p": float(stats.wilcoxon(score[differ][score[differ] != 0]).pvalue)}}

# ---- training overlap of the study scenes (v1 students) --------------------
GEM = json.loads((ROOT / "Main_Work/final_assessments/Json_and_Log_Files/gemini-2_5-pro_full_dataset.json").read_text())
held = {p.rsplit("_bbox", 1)[0] for p in json.loads((P2 / "results/human_depth_eval_set.json").read_text())["records"]}
trainable = sorted({r["scene"] for r in GEM.values()} - held)
val = {}
for seed in (42, 43, 44):
    random.seed(seed); sc = list(trainable); random.shuffle(sc); val[seed] = set(sc[: max(1, int(0.15 * len(sc)))])
ntr = Counter(2 * sum(s not in val[sd] for sd in val) for s in scenes)   # two variants share each seed's split
out["v1_training_overlap_of_study_scenes"] = {"students_that_trained_on_scene -> n_scenes": {str(k): int(v) for k, v in sorted(ntr.items())}}

# ---- judges ----------------------------------------------------------------
hs = d.pivot_table(index="scene", columns="system", values=["safety", "clarity"], aggfunc="mean").loc[scenes]
hmaj = np.array(maj)
out["judges"] = {}
for name in ("gemini", "qwen"):
    fp = HERE / f"results/judge_human50_{name}.json"
    if not fp.exists():
        continue
    J = json.loads(fp.read_text()); R = J["rows"]
    ok = [s for s in scenes if s in R and "fwd" in R[s] and "rev" in R[s]]
    g = {}
    for m in ("clarity", "safety"):
        g[m, "cloud"] = np.array([(R[s]["fwd"][f"{m}_a"] + R[s]["rev"][f"{m}_b"]) / 2 for s in ok])
        g[m, "local"] = np.array([(R[s]["fwd"][f"{m}_b"] + R[s]["rev"][f"{m}_a"]) / 2 for s in ok])
    fsys = [{"a": "cloud", "b": "local"}.get(R[s]["fwd"]["preference"].lower(), "tie") for s in ok]
    rsys = [{"a": "local", "b": "cloud"}.get(R[s]["rev"]["preference"].lower(), "tie") for s in ok]
    cons = [f if f == r else "inconsistent" for f, r in zip(fsys, rsys)]
    cc = Counter(cons)
    letters = Counter([R[s]["fwd"]["preference"].upper() for s in ok] + [R[s]["rev"]["preference"].upper() for s in ok])
    res = {"judge": J["config"]["judge"], "n_scenes": len(ok)}
    hidx = [scenes.index(s) for s in ok]
    for m in ("safety", "clarity"):
        jd = g[m, "local"] - g[m, "cloud"]; hd = (hs[m]["local"] - hs[m]["cloud"]).to_numpy()[hidx]
        jall = np.concatenate([g[m, "local"], g[m, "cloud"]]); hall = np.concatenate([hs[m]["local"].to_numpy()[hidx], hs[m]["cloud"].to_numpy()[hidx]])
        both = (np.sign(jd) != 0) & (np.sign(hd) != 0)
        res[m] = {"judge_local": round(float(g[m, "local"].mean()), 3), "judge_cloud": round(float(g[m, "cloud"].mean()), 3),
                  "judge_diff_local_minus_cloud": round(float(jd.mean()), 3), "judge_diff_ci95": ci(jd),
                  "judge_wilcoxon_p": float(stats.wilcoxon(jd[jd != 0]).pvalue) if (jd != 0).any() else None,
                  "human_diff": round(float(hd.mean()), 3),
                  "judge_minus_human_on_local": round(float((g[m, "local"] - hs[m]["local"].to_numpy()[hidx]).mean()), 3),
                  "judge_minus_human_on_cloud": round(float((g[m, "cloud"] - hs[m]["cloud"].to_numpy()[hidx]).mean()), 3),
                  "spearman_scene_diffs_judge_vs_human": [round(float(v), 3) for v in stats.spearmanr(jd, hd)],
                  "spearman_100_warning_scores_judge_vs_human": [round(float(v), 3) for v in stats.spearmanr(jall, hall)],
                  "sign_agreement_of_scene_diffs": {"agree": int((np.sign(jd) == np.sign(hd))[both].sum()), "of_scenes_where_both_nonzero": int(both.sum())},
                  "mean_abs_gap_between_the_two_orders": round(float(np.mean([abs(R[s]["fwd"][f"{m}_a"] - R[s]["rev"][f"{m}_b"]) for s in ok]
                                                                           + [abs(R[s]["fwd"][f"{m}_b"] - R[s]["rev"][f"{m}_a"]) for s in ok])), 3),
                  "exact_score_agreement_across_orders": round(float(np.mean([R[s]["fwd"][f"{m}_a"] == R[s]["rev"][f"{m}_b"] for s in ok]
                                                                           + [R[s]["fwd"][f"{m}_b"] == R[s]["rev"][f"{m}_a"] for s in ok])), 3),
                  "mean_score_as_A": round(float(np.mean([R[s][o][f"{m}_a"] for s in ok for o in ("fwd", "rev")])), 3),
                  "mean_score_as_B": round(float(np.mean([R[s][o][f"{m}_b"] for s in ok for o in ("fwd", "rev")])), 3)}
    hm = hmaj[hidx]
    dec = [(c, h) for c, h in zip(cons, hm) if c in ("cloud", "local") and h in ("cloud", "local")]
    three = [(c if c != "inconsistent" else "tie", h if h != "no_majority" else "tie") for c, h in zip(cons, hm)]
    res["preference"] = {"order_consistent": {k: int(cc[k]) for k in ("cloud", "local", "tie")}, "order_inconsistent": int(cc["inconsistent"]),
                         "order_consistency_rate": round(1 - cc["inconsistent"] / len(ok), 3),
                         "binomial_p_cloud_vs_local": float(stats.binomtest(cc["local"], cc["local"] + cc["cloud"]).pvalue) if cc["local"] + cc["cloud"] else None,
                         "letter_chosen_over_100_calls": dict(letters),
                         "vs_human_majority_decisive_pairs": {"n": len(dec), "agree": int(sum(c == h for c, h in dec))},
                         "cohen_kappa_3class_vs_human_majority": round(float(cohen_kappa_score([a for a, _ in three], [b for _, b in three], labels=["cloud", "local", "tie"])), 3)}
    out["judges"][name] = res

# human position effect for symmetry with the judges
out["human_position_effect"] = {m: {"mean_as_A": round(float(d[d.position == "A"][m].mean()), 3), "mean_as_B": round(float(d[d.position == "B"][m].mean()), 3)} for m in ("safety", "clarity")}
(HERE / "results/human_round2_reanalysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("preference", "v1_training_overlap_of_study_scenes", "judges")}, indent=1))
