"""WS1 -- per-student predictions of the 18 ORIGINAL (v1) checkpoints on all 3,092
teacher-labelled potholes, so that teacher agreement can be reported per student and
per v1 partition (training / validation-used-for-epoch-selection / 12 excluded scenes).
Output: results/v1_per_student_probs.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
sys.path.insert(0, str(P2 / "stage4_5_local_vlm"))
import train_depth_distilled as TD  # noqa: E402
GEM = json.loads(TD.GEMINI.read_text())
pids = sorted(GEM)
items = []
for p in pids:
    r = GEM[p]; s = r["scene"]
    items.append((TD.PATCHES / s / f"{s}_mask{r['bbox_id']}.jpg",
                  TD.geo_vector(r.get("geometric_features", {}), r.get("positional_features", {})),
                  TD.CLASSES.index(r["depth_category"])))
dl = DataLoader(TD.CropDataset(items, False), batch_size=128, shuffle=False, num_workers=8)
out = {"pids": pids, "probs": {}}
for variant in ("image", "twotower"):
    for seed in range(42, 51):
        m = TD.TwoTower("convnext_tiny", use_geo=(variant == "twotower"))
        m.load_state_dict(torch.load(TD.CKPT_DIR / f"distill_convnext_tiny_{variant}_s{seed}.pt", map_location="cpu"))
        m.cuda().eval(); P = []
        with torch.no_grad():
            for x, g, _ in dl:
                P.append(torch.softmax(m(x.cuda(), g.cuda()), 1).cpu().numpy())
        out["probs"][f"{variant}_s{seed}"] = np.round(np.concatenate(P), 5).tolist()
        print(variant, seed, flush=True)
(HERE / "results/v1_per_student_probs.json").write_text(json.dumps(out))
