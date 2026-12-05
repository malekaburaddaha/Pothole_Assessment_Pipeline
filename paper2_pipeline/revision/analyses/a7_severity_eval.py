"""WS1 -- severity evaluation: (A) the deployed v1 students on their own partitions,
(B) leak-free cross-fitted v2 students on held-out road segments, (C) both human
panels with cluster-bootstrap intervals, (D) severity-to-urgency sensitivity.

Output: results/severity_heldout_eval.json
"""
import json, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
C = ["low", "medium", "high"]
GEM = json.loads((ROOT / "Main_Work/final_assessments/Json_and_Log_Files/gemini-2_5-pro_full_dataset.json").read_text())
A = json.loads((P2 / "results/paper2_full_assessments.json").read_text())["scenes"]
POT = {p["pothole_id"]: p for s in A.values() for p in s["potholes"]}
MAN = json.loads((HERE / "manifest/splits_v2.json").read_text())
SC = MAN["scene"]
pids = sorted(GEM)
scene_of = {p: GEM[p]["scene"] for p in pids}
y_t = np.array([C.index(GEM[p]["depth_category"]) for p in pids])
idx = {p: i for i, p in enumerate(pids)}
rng = np.random.default_rng(2026)
B = 5000


def vote(preds):
    """Majority vote exactly as the pipeline: argmax of vote counts (ties -> lower class)."""
    v = np.zeros((preds.shape[1], 3), int)
    for row in preds:
        v[np.arange(len(row)), row] += 1
    return v.argmax(1)


def agree(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"n": int(len(y)), "raw_agreement": round(float((y == p).mean()), 6),
            "kappa": round(float(cohen_kappa_score(y, p, labels=[0, 1, 2])), 4),
            "weighted_kappa_quadratic": round(float(cohen_kappa_score(y, p, labels=[0, 1, 2], weights="quadratic")), 4)}


def cluster_boot(fn, clusters, n=B):
    """Percentile CI of fn(indices) when whole clusters are resampled with replacement."""
    groups = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    keys = list(groups); vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        ii = np.concatenate([groups[keys[k]] for k in pick])
        try:
            vals.append(fn(ii))
        except Exception:  # noqa: BLE001
            pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


out = {}
# ============================================================ (A) v1 as deployed
V1 = json.loads((HERE / "results/v1_per_student_probs.json").read_text())
assert V1["pids"] == pids
v1pred = {k: np.array(v).argmax(1) for k, v in V1["probs"].items()}
held12 = {p.rsplit("_bbox", 1)[0] for p in json.loads((P2 / "results/human_depth_eval_set.json").read_text())["records"]}
trainable = sorted({scene_of[p] for p in pids} - held12)
v1val = {}
for seed in range(42, 51):
    random.seed(seed); sc = list(trainable); random.shuffle(sc); v1val[seed] = set(sc[: max(1, int(0.15 * len(sc)))])
part_of = lambda seed, s: "excluded_12_panel_scenes" if s in held12 else ("validation_used_for_epoch_selection" if s in v1val[seed] else "training")
A_out = {"split_rule": "per seed: 12 human-panel scenes excluded; 15% of the remaining scenes (random.shuffle with the model seed) "
                       "form the validation set, which selects the best of 12 epochs; image and two-tower students of a seed share the split",
         "deployed_students": {}}
for variant in ("image", "twotower"):
    for seed in (42, 43, 44):
        parts = np.array([part_of(seed, scene_of[p]) for p in pids]); res = {}
        for part in ("training", "validation_used_for_epoch_selection", "excluded_12_panel_scenes"):
            m = parts == part
            res[part] = {"scenes": len({scene_of[p] for p, k in zip(pids, m) if k}), **agree(y_t[m], v1pred[f"{variant}_s{seed}"][m])}
        A_out["deployed_students"][f"{variant}_s{seed}"] = res
ens_v1 = vote(np.stack([v1pred[f"{v}_s{s}"] for v in ("image", "twotower") for s in (42, 43, 44)]))
pipe = np.array([C.index(POT[p]["depth"]["paper2_distilled"]) for p in pids])
A_out["ensemble_recomputed_matches_released_labels"] = round(float((ens_v1 == pipe).mean()), 4)
ntrain = np.array([2 * sum(part_of(sd, scene_of[p]) == "training" for sd in (42, 43, 44)) for p in pids])
A_out["deployed_ensemble_teacher_agreement"] = {
    "all_3092_potholes (as reported in the submitted manuscript)": agree(y_t, pipe),
    "by_number_of_students_that_trained_on_the_pothole": {str(k): agree(y_t[ntrain == k], pipe[ntrain == k]) for k in sorted(set(ntrain))},
    "class_counts_student": dict(Counter(C[i] for i in pipe)), "class_counts_teacher": dict(Counter(C[i] for i in y_t))}
unseen = sorted({scene_of[p] for p, k in zip(pids, ntrain) if k == 0} - held12)
A_out["scenes_unseen_in_training_by_all_six"] = {"excluded_panel_scenes": 12, "other_scenes": len(unseen)}
out["A_v1_deployed"] = A_out

# ============================================================ (B) v2 cross-fitted
oof = {}
for variant in ("image", "twotower"):
    for seed in range(42, 51):
        fs = [HERE / f"results/v2_oof/oof_{variant}_s{seed}_f{f}.json" for f in range(5)]
        if not all(f.exists() for f in fs):
            continue
        P = np.full((len(pids), 3), np.nan); meta = []
        for f in fs:
            j = json.loads(f.read_text()); meta.append(j)
            for p, pr in j["test_probs"].items():
                P[idx[p]] = pr
        assert not np.isnan(P).any()
        oof[f"{variant}_s{seed}"] = {"pred": P.argmax(1), "best_epochs": [m["best_epoch"] for m in meta],
                                     "fold_kappa": [m["test_kappa_vs_teacher"] for m in meta], "n": [m["n"] for m in meta]}
seg5 = np.array([SC[scene_of[p]]["segment_k5"] for p in pids])
k20 = np.array([SC[scene_of[p]]["k20_clean"] for p in pids])
B_out = {"design": "grouped 5-fold cross-fitting by road segment (frame gap <= 5); epoch chosen on an inner validation set against "
                   "teacher labels; every prediction below comes from a model that never saw the pothole's road segment",
         "partition_counts_per_fold": MAN["summary"]["folds"], "n_segments": MAN["summary"]["n_segments"], "students": {}, "ensembles": {}}
for k, o in oof.items():
    a = agree(y_t, o["pred"])
    a["kappa_ci95_segment_bootstrap"] = cluster_boot(lambda ii: cohen_kappa_score(y_t[ii], o["pred"][ii], labels=[0, 1, 2]), seg5, 1000)
    a["kappa_per_fold"] = o["fold_kappa"]; a["best_epoch_per_fold"] = o["best_epochs"]
    a["k20_clean_subset"] = agree(y_t[k20], o["pred"][k20])
    B_out["students"][k] = a
ENS = {}
for name, seeds in (("E1_seeds_42_44", (42, 43, 44)), ("E2_seeds_45_47", (45, 46, 47)), ("E3_seeds_48_50", (48, 49, 50))):
    keys = [f"{v}_s{s}" for v in ("image", "twotower") for s in seeds]
    if all(k in oof for k in keys):
        ENS[name] = vote(np.stack([oof[k]["pred"] for k in keys]))
        a = agree(y_t, ENS[name])
        a["kappa_ci95_segment_bootstrap"] = cluster_boot(lambda ii, e=ENS[name]: cohen_kappa_score(y_t[ii], e[ii], labels=[0, 1, 2]), seg5, 2000)
        a["raw_agreement_ci95_segment_bootstrap"] = cluster_boot(lambda ii, e=ENS[name]: float((y_t[ii] == e[ii]).mean()), seg5, 2000)
        a["class_counts"] = dict(Counter(C[i] for i in ENS[name]))
        a["k20_clean_subset"] = agree(y_t[k20], ENS[name][k20])
        a["confusion_rows_teacher_cols_student"] = confusion_matrix(y_t, ENS[name], labels=[0, 1, 2]).tolist()
        B_out["ensembles"][name] = a
if ENS:
    for m in ("raw_agreement", "kappa", "weighted_kappa_quadratic"):
        v = [B_out["ensembles"][e][m] for e in ENS]
        B_out.setdefault("ensemble_mean_sd_over_independent_ensembles", {})[m] = [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None]
    sv = [B_out["students"][k]["kappa"] for k in B_out["students"]]
    B_out["single_student_kappa_mean_sd"] = [round(float(np.mean(sv)), 4), round(float(np.std(sv, ddof=1)), 4), len(sv)]
    sr = [B_out["students"][k]["raw_agreement"] for k in B_out["students"]]
    B_out["single_student_raw_agreement_mean_sd"] = [round(float(np.mean(sr)), 4), round(float(np.std(sr, ddof=1)), 4), len(sr)]
out["B_v2_crossfitted"] = B_out

# ============================================================ (C) human panels
p1 = {k: v["human_consensus"] for k, v in json.loads((P2 / "results/human_depth_eval_set.json").read_text())["records"].items() if v.get("human_consensus")}
p2 = {k: v for k, v in json.loads((ROOT / "Human_Annotations/Annotations_Results/v1_paper1_consensus.json").read_text())["consensus"].items() if v in C}
cloud = y_t
C_out = {}
for pname, pan in (("panel_1_38_items", p1), ("panel_2_101_items", p2)):
    ids = [p for p in sorted(pan) if p in idx]
    ii = np.array([idx[p] for p in ids]); yh = np.array([C.index(pan[p]) for p in ids])
    seg = np.array([SC[scene_of[p]]["segment_k5"] for p in ids]); scn = np.array([scene_of[p] for p in ids])

    def block(pred):
        cm = confusion_matrix(yh, pred, labels=[0, 1, 2])
        return {**agree(yh, pred), "kappa_ci95_segment_bootstrap": cluster_boot(lambda j: cohen_kappa_score(yh[j], pred[j], labels=[0, 1, 2]), seg),
                "kappa_ci95_scene_bootstrap": cluster_boot(lambda j: cohen_kappa_score(yh[j], pred[j], labels=[0, 1, 2]), scn),
                "confusion_rows_human_cols_grader": cm.tolist(),
                "recall_per_class": {C[k]: [int(cm[k, k]), int(cm[k].sum())] for k in range(3)},
                "predicted_class_counts": {C[k]: int(cm[:, k].sum()) for k in range(3)}}
    res = {"n_items": len(ids), "n_scenes": len(set(scn)), "n_segments": len(set(seg)),
           "human_class_counts": {C[k]: int((yh == k).sum()) for k in range(3)},
           "cloud_released_labels": block(cloud[ii]),
           "v1_deployed_ensemble (panel-1 scenes excluded from training; other items in-sample)": block(pipe[ii]),
           "v2_crossfitted": {}}
    sk = [float(cohen_kappa_score(yh, o["pred"][ii], labels=[0, 1, 2])) for o in oof.values()]
    if sk:
        res["v2_single_student_kappa_mean_sd_n"] = [round(float(np.mean(sk)), 4), round(float(np.std(sk, ddof=1)), 4) if len(sk) > 1 else None, len(sk)]
    ks, ds = [], []
    for e, pred in ENS.items():
        b = block(pred[ii]); res["v2_crossfitted"][e] = b; ks.append(b["kappa"])
        ds.append(b["kappa"] - res["cloud_released_labels"]["kappa"])
    if ENS:
        res["v2_kappa_mean_sd_over_ensembles"] = [round(float(np.mean(ks)), 4), round(float(np.std(ks, ddof=1)), 4) if len(ks) > 1 else None]
        res["v2_agreement_mean_over_ensembles"] = round(float(np.mean([res["v2_crossfitted"][e]["raw_agreement"] for e in ENS])), 4)
        # paired difference: resample clusters (test uncertainty) AND draw an ensemble (training uncertainty)
        E = list(ENS.values())
        for cname, cl in (("segment", seg), ("scene", scn)):
            groups = defaultdict(list)
            for i, c in enumerate(cl):
                groups[c].append(i)
            keys = list(groups); dv, dv_fixed, kv = [], [], []
            for _ in range(B):
                j = np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
                e = E[rng.integers(0, len(E))]
                kc = cohen_kappa_score(yh[j], cloud[ii][j], labels=[0, 1, 2])
                ke = cohen_kappa_score(yh[j], e[ii][j], labels=[0, 1, 2]); kv.append(ke)
                dv.append(ke - kc)
                dv_fixed.append(np.mean([cohen_kappa_score(yh[j], x[ii][j], labels=[0, 1, 2]) for x in E]) - kc)
            dv = np.array(dv)[np.isfinite(dv)]; dv_fixed = np.array(dv_fixed)[np.isfinite(dv_fixed)]
            kv = np.array(kv)[np.isfinite(kv)]
            res[f"v2_kappa_ci95_test_and_training_{cname}_bootstrap"] = [round(float(np.percentile(kv, 2.5)), 3), round(float(np.percentile(kv, 97.5)), 3)]
            res[f"paired_delta_kappa_student_minus_cloud_{cname}_bootstrap"] = {
                "point_mean_over_ensembles": round(float(np.mean(ds)), 4),
                "ci95_test_and_training_uncertainty": [round(float(np.percentile(dv, 2.5)), 3), round(float(np.percentile(dv, 97.5)), 3)],
                "ci95_test_uncertainty_only_(mean of ensembles)": [round(float(np.percentile(dv_fixed, 2.5)), 3), round(float(np.percentile(dv_fixed, 97.5)), 3)]}
    C_out[pname] = res
C_out["human_pairwise_kappa"] = {"panel_1": 0.453, "panel_2": 0.605}
out["C_human_panels"] = C_out

# ============================================================ (D) severity -> urgency sensitivity
SD = {0: 20, 1: 60, 2: 100}
cat = lambda r: 3 if r >= 80 else 2 if r >= 60 else 1 if r >= 40 else 0
def base_wo_sev(p):
    c = POT[p]["risk_assessment"]["component_scores"]; return 0.3 * c["s_area"] + 0.2 * c["s_pos"]
D_out = {"analytic": "R = 0.5 S_d + 0.3 S_a + 0.2 S_p with S_d in {20, 60, 100}: a one-class severity error changes R by exactly 20 points, "
                     "the width of one risk category, so the pothole's own category always moves by one level"}
# corpus: single one-class shifts
tot = up = dn = 0
for s in A.values():
    rs = [p["risk_assessment"]["composite_score"] for p in s["potholes"]]; b = cat(max(rs))
    for j, p in enumerate(s["potholes"]):
        k = C.index(p["depth"]["paper2_distilled"])
        for nk in (k - 1, k + 1):
            if 0 <= nk < 3:
                r2 = list(rs); r2[j] = rs[j] + 0.5 * (SD[nk] - SD[k]); tot += 1
                c2 = cat(max(r2)); up += c2 > b; dn += c2 < b
D_out["corpus_single_one_class_shift"] = {"n_shifts": tot, "scene_urgency_raised": int(up), "scene_urgency_lowered": int(dn),
                                           "scene_urgency_changed_share": round((up + dn) / tot, 4)}
# pothole-level risk category on the human panels: human severity vs each grader
stud = next(iter(ENS.values())) if ENS else pipe
for pname, pan in (("panel_1_38_items", p1), ("panel_2_101_items", p2)):
    ids = [p for p in sorted(pan) if p in idx]; r = {}
    for gname, pred in (("student", stud), ("cloud", cloud)):
        ch = np.array([cat(round(0.5 * SD[C.index(pan[p])] + base_wo_sev(p), 1)) for p in ids])
        cg = np.array([cat(round(0.5 * SD[int(pred[idx[p]])] + base_wo_sev(p), 1)) for p in ids])
        r[gname] = {"n": len(ids), "same_risk_category": int((cg == ch).sum()), "under_rated_vs_human": int((cg < ch).sum()),
                    "over_rated_vs_human": int((cg > ch).sum()), "off_by_two_or_more": int((abs(cg - ch) >= 2).sum())}
    D_out[f"pothole_risk_category_vs_human_severity_{pname}"] = r
D_out["note"] = ("the panels are not random samples of the corpus, so panel error rates are reported for the panels only "
                 "and are not extrapolated to corpus-level urgency error rates")
out["D_sensitivity"] = D_out
out["_status"] = {"v2_students_complete": len(oof), "v2_ensembles_complete": len(ENS)}
(HERE / "results/severity_heldout_eval.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["_status"]))
