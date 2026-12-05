"""WS1 step 1 -- road-segment groups and the locked grouped 5-fold manifest.

A road segment is a maximal run of scenes whose GoPro frame numbers are at most K
frames apart (K = 5 primary; K = 1 and 20 recorded for sensitivity). Consecutive
time-lapse frames show the same stretch of road, so they must not be split between
training and evaluation. Folds are assigned by segment (StratifiedGroupKFold on the
teacher label, fixed seed). Inside each training part, 15% of segments are set aside
(fixed seed per fold) for epoch selection against TEACHER labels only.

Output: manifest/splits_v2.json   (written once; hash printed)
"""
import hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("/path/to/Pothole_Assessment_Pipeline")
P2 = ROOT / "Paper2_Improvements"
OUT = P2 / "paper_writing/Sensors_Resubmission/manifest/splits_v2.json"
GEM = json.loads((ROOT / "Main_Work/final_assessments/Json_and_Log_Files/gemini-2_5-pro_full_dataset.json").read_text())
A = json.loads((P2 / "results/paper2_full_assessments.json").read_text())["scenes"]
CLASSES = ["low", "medium", "high"]
SEED = 2026

scenes = sorted(A)                                   # all 1119 scenes
num = {s: int(re.sub(r"\D", "", s)) for s in scenes}

def segments(k):
    order = sorted(scenes, key=num.get)
    seg, cur = {}, 0
    for i, s in enumerate(order):
        if i and num[s] - num[order[i - 1]] > k:
            cur += 1
        seg[s] = cur
    return seg

seg = {k: segments(k) for k in (1, 5, 20)}
pids = sorted(GEM)                                   # 3092 teacher-labelled potholes
y = [CLASSES.index(GEM[p]["depth_category"]) for p in pids]
g = [seg[5][GEM[p]["scene"]] for p in pids]
fold_of_seg = {}
for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(pids, y, g)):
    for i in te:
        fold_of_seg[g[i]] = f
# scenes whose potholes all lack a teacher label still need a fold (none expected)
for s in scenes:
    fold_of_seg.setdefault(seg[5][s], 0)
fold = {s: fold_of_seg[seg[5][s]] for s in scenes}

inner_val = {}
for f in range(5):
    segs = sorted({seg[5][s] for s in scenes if fold[s] != f})
    random.Random(SEED + f).shuffle(segs)
    vs = set(segs[: max(1, int(0.15 * len(segs)))])
    inner_val[f] = sorted(s for s in scenes if fold[s] != f and seg[5][s] in vs)

# sensitivity flag: a scene is "k20-clean" if no scene of ANOTHER fold lies within 20 frames
arr = sorted(scenes, key=num.get)
k20_clean = {}
for i, s in enumerate(arr):
    ok = True
    for j in (i - 1, i + 1):
        while 0 <= j < len(arr) and abs(num[arr[j]] - num[s]) <= 20:
            if fold[arr[j]] != fold[s]:
                ok = False
            j += -1 if j < i else 1
    k20_clean[s] = ok

ev = json.loads((P2 / "results/human_depth_eval_set.json").read_text())["records"]
p1_scenes = sorted({p.rsplit("_bbox", 1)[0] for p in ev})
p2c = json.loads((ROOT / "Human_Annotations/Annotations_Results/v1_paper1_consensus.json").read_text())["consensus"]
p2_scenes = sorted({p.rsplit("_bbox", 1)[0] for p in p2c})
study = sorted(json.loads((P2 / "human_eval_kit_v2/assignment_key_DO_NOT_SHARE.json").read_text())["key"])

npot = Counter(GEM[p]["scene"] for p in pids)
summary = {"n_scenes": len(scenes), "n_potholes_teacher_labelled": len(pids),
           "n_segments": {str(k): len(set(seg[k].values())) for k in seg},
           "folds": {str(f): {"test_scenes": sum(fold[s] == f for s in scenes),
                              "test_segments": len({seg[5][s] for s in scenes if fold[s] == f}),
                              "test_potholes": sum(npot[s] for s in scenes if fold[s] == f),
                              "inner_val_scenes": len(inner_val[f]),
                              "train_scenes": sum(fold[s] != f for s in scenes) - len(inner_val[f]),
                              "test_class_counts": dict(Counter(CLASSES[y[i]] for i, p in enumerate(pids) if fold[GEM[p]["scene"]] == f))}
                     for f in range(5)},
           "k20_clean_scenes": sum(k20_clean.values())}
man = {"description": "Paper 2 revision: road-segment grouped 5-fold cross-fitting manifest (v2)",
       "rule": "segment = run of scenes with GoPro frame gap <= K; folds by K=5 segment; seed 2026",
       "summary": summary,
       "scene": {s: {"frame": num[s], "segment_k1": seg[1][s], "segment_k5": seg[5][s], "segment_k20": seg[20][s],
                     "fold": fold[s], "k20_clean": k20_clean[s]} for s in scenes},
       "inner_val_scenes": {str(f): inner_val[f] for f in range(5)},
       "evaluated_scene_sets": {"human_panel_1_scenes": p1_scenes, "human_panel_2_scenes": p2_scenes,
                                "human_warning_study_round2_scenes": study}}
OUT.write_text(json.dumps(man, indent=1))
print(json.dumps(summary, indent=1))
print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
