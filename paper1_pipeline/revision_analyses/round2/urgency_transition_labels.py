"""Round 2, R1-4: describe the urgency transitions by the pipeline's own labels, not by inspection.

    python paper1_pipeline/revision_analyses/round2/urgency_transition_labels.py

For every scene, the governing pothole is the one with the highest risk index (the scene-level rule of
Sec. III-D). For the scenes the hybrid run moves from high to medium (299) and from high to critical
(110), and for the scenes both runs call high, this tabulates the governing pothole's Stage-4
severity class, lateral zone, distance band and risk category, and the scene's pothole count.
These are pipeline labels: they say what the hybrid urgency follows, not whether it is correct.
Released files only. Output: results/r2e_urgency_transition_labels.json
"""
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3] / "data/enpad"
OUT = Path(__file__).resolve().parent / "results/urgency_transition_labels.json"


def cat(R):
    return "Critical" if R >= 80 else "High" if R >= 60 else "Medium" if R >= 40 else "Low"


def main():
    flat = json.loads((REPO / "risk_scores_flat.json").read_text())
    h = json.loads((REPO / "warnings_hybrid.json").read_text())
    im = json.loads((REPO / "warnings_image_only.json").read_text())
    by_scene = {}
    for v in flat.values():
        by_scene.setdefault(v["scene_id"], []).append(v)
    gov = {s: max(v, key=lambda x: x["risk_assessment"]["composite_score"]) for s, v in by_scene.items()}
    u = lambda w, s: w[s]["warning"]["urgency_level"].lower()   # noqa: E731
    ids = sorted(set(h) & set(im) & set(gov))
    groups = {"high_to_medium": [s for s in ids if u(im, s) == "high" and u(h, s) == "medium"],
              "high_to_critical": [s for s in ids if u(im, s) == "high" and u(h, s) == "critical"],
              "high_to_high": [s for s in ids if u(im, s) == "high" and u(h, s) == "high"],
              "all_scenes": ids}
    out = {}
    for name, ss in groups.items():
        g = [gov[s] for s in ss]
        sev = Counter(x["depth"]["category"].lower() for x in g)
        zone = Counter(x["positional"]["Lateral_Position"] for x in g)
        dist = Counter(x["positional"]["Distance_Category"] for x in g)
        rc = Counter(cat(x["risk_assessment"]["composite_score"]) for x in g)
        inpath = sum(z.startswith("in_path") for z in (x["positional"]["Lateral_Position"] for x in g))
        out[name] = {"n_scenes": len(ss), "governing_severity": dict(sev), "governing_zone": dict(zone),
                     "governing_distance": dict(dist), "governing_risk_category": dict(rc),
                     "governing_in_path": inpath,
                     "governing_high_in_path_near": sum(x["depth"]["category"].lower() == "high"
                                                        and x["positional"]["Lateral_Position"].startswith("in_path")
                                                        and x["positional"]["Distance_Category"] == "Near" for x in g),
                     "mean_potholes_per_scene": round(sum(len(by_scene[s]) for s in ss) / max(1, len(ss)), 2),
                     "hybrid_urgency_equals_rubric_category_pct":
                         round(100 * sum(u(h, s) == cat(gov[s]["risk_assessment"]["composite_score"]).lower() for s in ss) / max(1, len(ss)), 1)}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
