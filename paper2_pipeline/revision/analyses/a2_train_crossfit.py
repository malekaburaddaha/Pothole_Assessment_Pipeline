"""WS1 step 2 -- leak-free (v2) cross-fitted severity students.

Same recipe as the deployed (v1) students: ConvNeXt-Tiny, image-only and two-tower,
AdamW 3e-4, wd 1e-4, cosine, 12 epochs, batch 64, class-weighted CE with label
smoothing 0.05, deterministic. The ONLY change is the data partition: folds are
road-segment groups (manifest/splits_v2.json), the epoch is selected on an inner
validation set against TEACHER labels, and each model predicts only the potholes of
its held-out fold. No checkpoint ever sees a pothole (or a neighbouring frame of a
pothole) that it is later scored on.

  python a2_train_crossfit.py --shard 0 --nshards 3      (CUDA_VISIBLE_DEVICES picks the GPU)
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score

ROOT = Path("/path/to/Pothole_Assessment_Pipeline")
P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
sys.path.insert(0, str(P2 / "stage4_5_local_vlm"))
import train_depth_distilled as TD  # noqa: E402  (CropDataset, TwoTower, geo_vector)

MAN = json.loads((HERE / "manifest/splits_v2.json").read_text())
GEM = json.loads(TD.GEMINI.read_text())
OUT = HERE / "results/v2_oof"
EPOCHS, LR, BATCH = 12, 3e-4, 64
SEEDS = list(range(42, 51))
JOBS = [(v, s, f) for s in SEEDS for v in ("image", "twotower") for f in range(5)]


def items_for(scene_set):
    out = []
    for pid in sorted(GEM):
        rec = GEM[pid]
        s = rec["scene"]
        if s in scene_set:
            crop = TD.PATCHES / s / f"{s}_mask{rec['bbox_id']}.jpg"
            geo = TD.geo_vector(rec.get("geometric_features", {}), rec.get("positional_features", {}))
            out.append((pid, crop, geo, TD.CLASSES.index(rec["depth_category"])))
    return out


def run(variant, seed, fold, device="cuda:0"):
    out = OUT / f"oof_{variant}_s{seed}_f{fold}.json"
    if out.exists():
        return
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    sc = MAN["scene"]
    val_sc = set(MAN["inner_val_scenes"][str(fold)])
    test_sc = {s for s in sc if sc[s]["fold"] == fold}
    train_sc = {s for s in sc if sc[s]["fold"] != fold and s not in val_sc}
    assert not (train_sc & test_sc) and not (val_sc & test_sc)
    tr, va, te = items_for(train_sc), items_for(val_sc), items_for(test_sc)
    strip = lambda L: [(c, g, y) for _, c, g, y in L]
    model = TD.TwoTower("convnext_tiny", use_geo=(variant == "twotower")).to(device)
    counts = np.bincount([y for *_, y in tr], minlength=3)
    w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    g = torch.Generator(); g.manual_seed(seed)
    def _wi(wid):
        np.random.seed(seed + wid); random.seed(seed + wid)
    dl_tr = DataLoader(TD.CropDataset(strip(tr), True), batch_size=BATCH, shuffle=True, num_workers=8,
                       pin_memory=True, generator=g, worker_init_fn=_wi)
    dl_va = DataLoader(TD.CropDataset(strip(va), False), batch_size=BATCH, shuffle=False, num_workers=8)
    dl_te = DataLoader(TD.CropDataset(strip(te), False), batch_size=BATCH, shuffle=False, num_workers=8)

    def predict(dl):
        model.eval(); P, Y = [], []
        with torch.no_grad():
            for x, gg, yy in dl:
                P.append(torch.softmax(model(x.to(device), gg.to(device)), 1).cpu().numpy()); Y.extend(yy.tolist())
        return np.concatenate(P), np.array(Y)

    best, best_state, hist = -1, None, []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        model.train()
        for x, gg, yy in dl_tr:
            opt.zero_grad(); loss = crit(model(x.to(device), gg.to(device)), yy.to(device)); loss.backward(); opt.step()
        sched.step()
        P, Y = predict(dl_va)
        k = float(cohen_kappa_score(Y, P.argmax(1)))
        hist.append(round(k, 4))
        if k > best:
            best, best_ep = k, ep + 1
            best_state = {a: b.cpu().clone() for a, b in model.state_dict().items()}
    model.load_state_dict(best_state)
    P, Y = predict(dl_te)
    res = {"config": {"variant": variant, "seed": seed, "fold": fold, "epochs": EPOCHS, "lr": LR, "batch": BATCH,
                      "label_smoothing": 0.05, "selection": "best inner-val kappa vs teacher"},
           "n": {"train_potholes": len(tr), "val_potholes": len(va), "test_potholes": len(te),
                 "train_scenes": len(train_sc), "val_scenes": len(val_sc), "test_scenes": len(test_sc)},
           "val_kappa_by_epoch": hist, "best_epoch": best_ep, "train_seconds": round(time.perf_counter() - t0, 1),
           "test_kappa_vs_teacher": round(float(cohen_kappa_score(Y, P.argmax(1))), 4),
           "test_probs": {pid: [round(float(v), 5) for v in p] for (pid, *_), p in zip(te, P)}}
    out.write_text(json.dumps(res))
    print(f"{variant} s{seed} f{fold}: best_ep {best_ep} val_k {best:.3f} test_k {res['test_kappa_vs_teacher']:.3f} "
          f"({res['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="work through the job list from the end (a second worker on another GPU)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [j for i, j in enumerate(JOBS) if i % a.nshards == a.shard]
    for v, s, f in (reversed(jobs) if a.reverse else jobs):
        run(v, s, f)
