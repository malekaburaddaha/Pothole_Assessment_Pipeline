"""WS2a + WS3 -- prompt x grammar factorial, template baseline, identical-input
comparison, per-field safety-content audit and output-guard evaluation.
All arms use the SAME 1,119 assessment records (v1 pipeline). No API, no raters.
Output: results/content_audit.json
"""
import json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import stats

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
    fp = HERE / f"results/warnings_arm_{arm}.json"
    if fp.exists():
        ARMS[arm] = {s: v["local"] for s, v in json.loads(fp.read_text())["scenes"].items()}
(HERE / "results/warnings_arm_TPL.json").write_text(json.dumps({"config": {"arm": "TPL", "generator": "content_rules.template_warning"}, "scenes": ARMS["TPL"]}, indent=1))
EXP = {s: R.rubric_urgency(A[s]["max_risk_score"]) for s in SIDS}
CODES = {a: {s: R.code_warning(w) for s, w in W.items()} for a, W in ARMS.items()}
dep = lambda c: c["driver_lane"] in ("explicit_departure", "implied_departure")
pct = lambda k, n: round(100 * k / n, 2)


def mcnemar(x, y):
    b = int(np.sum(x & ~y)); c = int(np.sum(~x & y))
    return {"first_only": b, "second_only": c, "exact_p": float(stats.binomtest(min(b, c), b + c).pvalue) if b + c else 1.0}


out = {"driver_facing_fields": list(R.DRIVER_FIELDS), "machine_only_fields": ["reasoning", "maneuver_type", "urgency_level", "affected_lanes", "recommended_speed_reduction"],
       "records": "results/paper2_full_assessments.json for every local arm and the template; the cloud arm is the published cloud warning (its own records)", "arms": {}}
for a, W in ARMS.items():
    Cd = CODES[a]; n = len(Cd); ss = sorted(Cd)
    lane_field = {f: {k: sum(Cd[s]["fields"][f]["lane"] == k for s in ss) for k in R.ORDER} for f in R.DRIVER_FIELDS + ("reasoning",)}
    res = {"n": n,
           "rubric_consistency_pct": pct(sum((W[s].get("urgency_level") or "").lower() == EXP[s] for s in ss), n) if a != "cloud" else None,
           "lane_content_driver_facing": {k: sum(Cd[s]["driver_lane"] == k for s in ss) for k in R.ORDER},
           "departure_advice_explicit_or_implied": {"n": sum(dep(Cd[s]) for s in ss), "pct": pct(sum(dep(Cd[s]) for s in ss), n)},
           "lane_content_by_field": lane_field,
           "contradictions": {"within_text_any": sum(bool(Cd[s]["within_text_contradictions"]) for s in ss),
                              "within_text_by_type": dict(Counter(x for s in ss for x in Cd[s]["within_text_contradictions"])),
                              "maneuver_type_vs_text": (sum(bool(Cd[s]["type_vs_text_mismatch"]) for s in ss) if W[ss[0]].get("maneuver_type") else None),
                              "speed_field_vs_text": sum(Cd[s]["speed_field_vs_text_mismatch"] for s in ss),
                              "urgency_word_vs_level": sum(Cd[s]["urgency_word_vs_level_mismatch"] for s in ss)},
           "unsupported_specifics": {"absolute_speed_shown": sum(Cd[s]["abs_speed_shown"] for s in ss), "absolute_speed_by_field": {f: sum(Cd[s]["fields"][f]["abs_speed"] for s in ss) for f in R.DRIVER_FIELDS},
                                     "firm_braking_shown": sum(Cd[s]["hard_brake_shown"] for s in ss), "firm_braking_unconditional": sum(Cd[s]["hard_brake_unconditional_shown"] for s in ss)},
           "maneuver_type_field": dict(Counter(W[s].get("maneuver_type") for s in ss)) if W[ss[0]].get("maneuver_type") else None,
           "action_expressed_in_text": dict(Counter(Cd[s]["text_action"] for s in ss)),
           "steering_advice_without_in_lane_qualifier": sum(Cd[s]["steer_without_in_lane_qualifier"] for s in ss),
           "asks_to_slow_pct": pct(sum(Cd[s]["asks_to_slow"] for s in ss), n), "asks_to_steer_pct": pct(sum(Cd[s]["asks_to_steer"] for s in ss), n),
           "mentions_scene_entity_pct": pct(sum(Cd[s]["scene_entity_mentioned"] for s in ss), n),
           "mean_words": round(float(np.mean([Cd[s]["n_words"] for s in ss])), 1),
           "distinct_driver_facing_texts": len({(W[s].get("warning_message"), W[s].get("maneuver_suggestion")) for s in ss}),
           "urgency_distribution": dict(Counter((W[s].get("urgency_level") or "").lower() for s in ss))}
    ex = {}
    for k in ("explicit_departure", "implied_departure", "prohibition", "incidental"):
        ids = [s for s in ss if Cd[s]["driver_lane"] == k][:3]
        ex[k] = [{"scene": s, "warning_message": W[s].get("warning_message"), "maneuver_suggestion": W[s].get("maneuver_suggestion")} for s in ids]
    ids = [s for s in ss if Cd[s]["type_vs_text_mismatch"]][:3]
    ex["maneuver_type_vs_text"] = [{"scene": s, "maneuver_type": W[s].get("maneuver_type"), "maneuver_suggestion": W[s].get("maneuver_suggestion")} for s in ids]
    ids = [s for s in ss if Cd[s]["speed_field_vs_text_mismatch"]][:3]
    ex["speed_field_vs_text"] = [{"scene": s, "recommended_speed_reduction": W[s].get("recommended_speed_reduction"), "maneuver_suggestion": W[s].get("maneuver_suggestion")} for s in ids]
    ids = [s for s in ss if Cd[s]["within_text_contradictions"]][:3]
    ex["within_text"] = [{"scene": s, "type": Cd[s]["within_text_contradictions"], "warning_message": W[s].get("warning_message"), "maneuver_suggestion": W[s].get("maneuver_suggestion")} for s in ids]
    res["examples"] = ex
    out["arms"][a] = res

# ---- factorial tests on departure advice --------------------------------------
if "L-P" in ARMS and "L-G" in ARMS:
    v = {a: np.array([dep(CODES[a][s]) for s in SIDS]) for a in ("L0", "L-P", "L-G", "L-PG")}
    out["factorial_departure_advice"] = {
        "cells_pct": {a: pct(int(v[a].sum()), len(SIDS)) for a in v}, "cells_n": {a: int(v[a].sum()) for a in v},
        "mcnemar": {"L0_vs_L-P (prompt paragraph alone)": mcnemar(v["L0"], v["L-P"]), "L0_vs_L-G (grammar field alone)": mcnemar(v["L0"], v["L-G"]),
                    "L-P_vs_L-PG (adding grammar to prompt)": mcnemar(v["L-P"], v["L-PG"]), "L-G_vs_L-PG (adding prompt to grammar)": mcnemar(v["L-G"], v["L-PG"]),
                    "L0_vs_L-PG (both)": mcnemar(v["L0"], v["L-PG"])},
        "rubric_consistency_pct": {a: out["arms"][a]["rubric_consistency_pct"] for a in v}}

# ---- identical-input subset: cloud vs local on scenes with identical severity records ----
same = [s for s in SIDS if s in ARMS["cloud"] and all(p["depth"].get("paper1_gemini") == p["depth"]["paper2_distilled"] for p in A[s]["potholes"])]
cu = np.array([(ARMS["cloud"][s].get("urgency_level") or "").lower() for s in same]); lu = np.array([ARMS["L-PG"][s]["urgency_level"] for s in same]); ex_ = np.array([EXP[s] for s in same])
def pair(key):
    x = np.array([bool(key(CODES["cloud"][s])) for s in same]); y = np.array([bool(key(CODES["L-PG"][s])) for s in same])
    return {"cloud_pct": pct(int(x.sum()), len(same)), "local_pct": pct(int(y.sum()), len(same)), "mcnemar": mcnemar(x, y)}
out["identical_input_subset"] = {
    "definition": "scenes in which every pothole received the same severity class from the cloud grader and from the local grader, so both generators saw the same severity, geometry, position and risk",
    "n_scenes": len(same), "share_of_corpus_pct": pct(len(same), len(SIDS)),
    "rubric_consistency_pct": {"cloud": pct(int((cu == ex_).sum()), len(same)), "local": pct(int((lu == ex_).sum()), len(same)),
                               "mcnemar": mcnemar(cu == ex_, lu == ex_)},
    "urgency_agreement_cloud_vs_local_pct": pct(int((cu == lu).sum()), len(same)),
    "cloud_urgency_vs_rubric": {"below": int(sum(["low", "medium", "high", "critical"].index(c) < ["low", "medium", "high", "critical"].index(e) for c, e in zip(cu, ex_))),
                                "above": int(sum(["low", "medium", "high", "critical"].index(c) > ["low", "medium", "high", "critical"].index(e) for c, e in zip(cu, ex_)))},
    "local_urgency_vs_rubric": {"below": int(sum(["low", "medium", "high", "critical"].index(c) < ["low", "medium", "high", "critical"].index(e) for c, e in zip(lu, ex_))),
                                "above": int(sum(["low", "medium", "high", "critical"].index(c) > ["low", "medium", "high", "critical"].index(e) for c, e in zip(lu, ex_)))},
    "departure_advice": pair(dep), "absolute_speed_shown": pair(lambda c: c["abs_speed_shown"]), "asks_to_slow": pair(lambda c: c["asks_to_slow"]),
    "asks_to_steer": pair(lambda c: c["asks_to_steer"]), "steering_without_in_lane_qualifier": pair(lambda c: c["steer_without_in_lane_qualifier"]), "firm_braking_unconditional": pair(lambda c: c["hard_brake_unconditional_shown"]),
    "within_text_contradiction": pair(lambda c: c["within_text_contradictions"])}

# ---- guard ---------------------------------------------------------------------
out["guard"] = {"rules": "R1 lane-departure advice -> template; R2 contradiction in the shown text -> template; R3 absolute speed -> rewritten to relative advice; "
                         "R4 unconditional firm braking -> condition added; R5 maneuver_type relabelled from the shown text", "arms": {}}
for a in ARMS:
    if a == "TPL":
        continue
    W = ARMS[a]; ss = sorted(W); logs = {}; G = {}
    t0 = time.perf_counter()
    for s in ss:
        G[s], logs[s] = R.apply_guard(W[s], record(s))
    dt = (time.perf_counter() - t0) / len(ss)
    after = {s: R.code_warning(g) for s, g in G.items()}
    n = len(ss)
    touched = sum(bool(l["blocked"] or l["rewrites"] or l["relabel"]) for l in logs.values())
    out["guard"]["arms"][a] = {
        "n": n, "any_rule_triggered": touched, "any_rule_triggered_pct": pct(touched, n),
        "R1_lane_departure_blocked": sum(any(b.startswith("R1") for b in l["blocked"]) for l in logs.values()),
        "R2_contradiction_blocked": sum(any(b.startswith("R2") for b in l["blocked"]) for l in logs.values()),
        "replaced_by_template": sum(l["fallback_to_template"] for l in logs.values()), "replaced_by_template_pct": pct(sum(l["fallback_to_template"] for l in logs.values()), n),
        "R3_absolute_speed_rewritten": sum("R3_abs_speed" in l["rewrites"] for l in logs.values()),
        "R4_brake_condition_added": sum("R4_brake_condition" in l["rewrites"] for l in logs.values()),
        "R5_maneuver_type_relabelled": sum(l["relabel"] for l in logs.values()),
        "residual_after_guard": {"departure_advice": sum(dep(c) for c in after.values()), "within_text_contradiction": sum(bool(c["within_text_contradictions"]) for c in after.values()),
                                 "absolute_speed_shown": sum(c["abs_speed_shown"] for c in after.values()), "firm_braking_unconditional": sum(c["hard_brake_unconditional_shown"] for c in after.values()),
                                 "maneuver_type_vs_text": sum(bool(c["type_vs_text_mismatch"]) for c in after.values())},
        "added_latency_ms_per_warning": round(1000 * dt, 3)}
    if a == "L-PG":
        (HERE / "results/warnings_arm_L-PG_guarded.json").write_text(json.dumps({"config": {"arm": "L-PG + guard"}, "scenes": G, "guard_log": logs}, indent=1))
        ids = [s for s in ss if "R3_abs_speed" in logs[s]["rewrites"]][:4]
        out["guard"]["rewrite_examples"] = [{"scene": s, "before": W[s]["maneuver_suggestion"], "after": G[s]["maneuver_suggestion"]} for s in ids]


# ---- continuity with the submitted manuscript's keyword measure -----------------
import re as _re
OLD = _re.compile(r"into the (adjacent|next|left|right|center|centre|other)\s*lane|change lanes?|switch lanes?"
                  r"|move (in)?to the (adjacent|left|right|next|other) lane|merge|overtak", _re.I)
out["original_keyword_measure"] = {"note": "keyword pattern of the submitted manuscript (any match, negated or not), cross-tabulated with the refined code", "arms": {}}
for a, W in ARMS.items():
    hit = [s for s in sorted(W) if OLD.search(f"{W[s].get('maneuver_suggestion','')} {W[s].get('warning_message','')}")]
    out["original_keyword_measure"]["arms"][a] = {"hits": len(hit), "pct": pct(len(hit), len(W)), "refined_code_of_hits": dict(Counter(CODES[a][s]["driver_lane"] for s in hit))}

lc = HERE / "results/llm_coder.json"
if lc.exists():
    L = json.loads(lc.read_text()); agree = {}
    from sklearn.metrics import cohen_kappa_score
    for a, lab in L["labels"].items():
        ss = [s for s in sorted(lab) if s in CODES.get(a, {})]
        r = ["departure" if dep(CODES[a][s]) else "none" for s in ss]; l = ["departure" if lab[s] == "departure_advice" else "none" for s in ss]
        tp = sum(x == "departure" and y == "departure" for x, y in zip(r, l))
        agree[a] = {"n": len(ss), "rule_departure": r.count("departure"), "llm_departure": l.count("departure"), "both": tp,
                    "agreement_pct": pct(sum(x == y for x, y in zip(r, l)), len(ss)),
                    "kappa": round(float(cohen_kappa_score(r, l)), 3) if len(set(r) | set(l)) > 1 else None,
                    "rule_only": [s for s, x, y in zip(ss, r, l) if x == "departure" and y != "departure"][:40],
                    "llm_only": [s for s, x, y in zip(ss, r, l) if y == "departure" and x != "departure"][:40]}
    out["second_coder_agreement"] = {"second_coder": L["config"], "by_arm": agree}
(HERE / "results/content_audit.json").write_text(json.dumps(out, indent=1))
for a, r in out["arms"].items():
    print(a, r["n"], "rubric", r["rubric_consistency_pct"], "dep", r["departure_advice_explicit_or_implied"], "lane", r["lane_content_driver_facing"], "| contr", r["contradictions"], "| spec", r["unsupported_specifics"]["absolute_speed_shown"], r["unsupported_specifics"]["firm_braking_unconditional"], "| distinct", r["distinct_driver_facing_texts"], "ent", r["mentions_scene_entity_pct"])
print(json.dumps(out.get("factorial_departure_advice"), indent=0)); print(json.dumps(out["identical_input_subset"], indent=0)); print(json.dumps(out["guard"]["arms"], indent=0)[:2500])
