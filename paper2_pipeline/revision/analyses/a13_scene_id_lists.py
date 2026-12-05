"""Scene-identifier lists of every evaluation in the paper, and the exact partitions of the
deployed (v1) students. Output: manifest/evaluated_scene_ids.json, manifest/v1_deployed_partitions.json
"""
import json, random
from pathlib import Path
ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
GEM = json.loads((ROOT / "Main_Work/final_assessments/Json_and_Log_Files/gemini-2_5-pro_full_dataset.json").read_text())
ev = json.loads((P2 / "results/human_depth_eval_set.json").read_text())["records"]
p2 = json.loads((ROOT / "Human_Annotations/Annotations_Results/v1_paper1_consensus.json").read_text())["consensus"]
seg = json.loads((P2 / "results/bench_stage2_baseline.json").read_text())["per_scene"]
seg_ids = sorted(s["scene"] if isinstance(s, dict) else s for s in (seg.values() if isinstance(seg, dict) else seg)) if not (isinstance(seg, dict) and all(isinstance(k, str) and k.startswith("G") for k in seg)) else sorted(seg)
judge150 = sorted(r["scene"] for r in json.loads((P2 / "results/llm_judge_warnings_constrained.json").read_text())["rows"])
bench = json.loads((HERE / "results/benchmark_clean.json").read_text())["scenes"]["ids"]
study = sorted(json.loads((P2 / "human_eval_kit_v2/assignment_key_DO_NOT_SHARE.json").read_text())["key"])
out = {"segmentation_benchmark_50_scenes": seg_ids,
       "human_panel_1": {"scenes": sorted({p.rsplit('_bbox', 1)[0] for p in ev}), "potholes_with_consensus": {p: v["human_consensus"] for p, v in sorted(ev.items()) if v.get("human_consensus")},
                         "potholes_without_consensus": sorted(p for p, v in ev.items() if not v.get("human_consensus"))},
       "human_panel_2": {"scenes": sorted({p.rsplit('_bbox', 1)[0] for p in p2}), "potholes_with_consensus": {p: v for p, v in sorted(p2.items()) if v}},
       "human_warning_study_round2_50_scenes": study, "judge_run_august_2026_150_scenes": judge150,
       "judge_runs_december_2026": "the 50 scenes of the human warning study", "timing_benchmark_200_scenes": bench,
       "potholes_without_cloud_label": ["G0024754_bbox0", "G0024754_bbox4", "G0027271_bbox2", "G0027271_bbox7", "G0030676_bbox3"]}
(HERE / "manifest/evaluated_scene_ids.json").write_text(json.dumps(out, indent=1))
held = {p.rsplit("_bbox", 1)[0] for p in ev}
trainable = sorted({r["scene"] for r in GEM.values()} - held)
v1 = {"rule": "random.seed(seed); shuffle the sorted trainable scenes; the first 15% are the validation scenes (they select the epoch); "
              "image-only and two-tower students of one seed share the split; the 12 first-panel scenes are excluded",
      "excluded_panel_scenes": sorted(held), "deployed_seeds": [42, 43, 44], "validation_scenes_by_seed": {}}
for seed in range(42, 51):
    random.seed(seed); sc = list(trainable); random.shuffle(sc)
    v1["validation_scenes_by_seed"][str(seed)] = sorted(sc[: max(1, int(0.15 * len(sc)))])
(HERE / "manifest/v1_deployed_partitions.json").write_text(json.dumps(v1, indent=1))
print({k: (len(v) if isinstance(v, list) else (len(v.get("scenes", [])) if isinstance(v, dict) else v)) for k, v in out.items()})
