"""WS6 -- clean end-to-end runtime benchmark on ONE unshared GPU.

Everything runs on GPU 0: Stages 2-4 in this process, Stage 5 in a local vLLM server.
TIMED PATH (per scene): perspective-corrected JPEG on disk -> decoded image -> SAM
(fp16 encoder + torch.compile) for every annotated box -> geometric / positional
features -> six-student severity vote -> risk score -> prompt assembly, image resize
(<=1536 px) and JPEG/base64 encoding -> constrained generation -> JSON parsing.
NOT TIMED: pothole detection (annotated boxes are given), the Stage-1 perspective
transform (applied when the dataset was built), model loading, torch.compile
(one-off, reported separately) and writing results to disk.

Two regimes on the same scenes:
  latency    : one scene at a time, single request stream (median / p95 / max)
  throughput : Stages 2-4 sequential, warning requests issued 16 at a time (s/scene amortised)

  CUDA_VISIBLE_DEVICES=0 conda run -n paper2 python a8_benchmark.py
"""
import base64, io, json, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image

ROOT = Path("/path/to/Pothole_Assessment_Pipeline"); P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
sys.path.insert(0, str(P2 / "pipeline")); sys.path.insert(0, str(P2 / "stage4_5_local_vlm")); sys.path.insert(0, str(HERE / "analyses"))
import paper2_pipeline as PP  # noqa: E402
import generate_warnings_local as G  # noqa: E402  (constrained prompt + schema = reported system)
import vllm_client as VC  # noqa: E402

N, WARM = 200, 8
scenes_all = sorted(p.stem for p in PP.IMAGES_DIR.glob("*.JPG") if PP.load_bboxes(p.stem))
random.Random(2026).shuffle(scenes_all)
WARM_SC, SCENES = scenes_all[:WARM], scenes_all[WARM:WARM + N]

gpu_peak = {"mib": 0, "stop": False}
def _poll():
    while not gpu_peak["stop"]:
        try:
            v = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"]).split()[0])
            gpu_peak["mib"] = max(gpu_peak["mib"], v)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)


def assess(scene, predictor, models, T):
    t = time.perf_counter(); boxes = PP.load_bboxes(scene)
    rgb = cv2.cvtColor(cv2.imread(str(PP.IMAGES_DIR / f"{scene}.JPG")), cv2.COLOR_BGR2RGB)
    T["load"] = time.perf_counter() - t; t = time.perf_counter()
    predictor.set_image(rgb); masks = []
    for b in boxes:
        m, s, _ = predictor.predict(box=np.array(b)[None, :], multimask_output=True)
        masks.append(m[int(np.argmax(s))])
    torch.cuda.synchronize(); T["segmentation"] = time.perf_counter() - t; t = time.perf_counter()
    feats = [PP.stage3_features(m) for m in masks]; poss = [PP.positional(b) for b in boxes]
    T["features"] = time.perf_counter() - t; t = time.perf_counter()
    crops = [rgb[b[1]:b[3], b[0]:b[2]] for b in boxes]
    depths, votes = PP.ensemble_depth(models, crops, [PP.geo_vector(f, p) for f, p in zip(feats, poss)])
    torch.cuda.synchronize(); T["severity"] = time.perf_counter() - t; t = time.perf_counter()
    pots = []
    for f, p, d, v in zip(feats, poss, depths, votes):
        score, sev, comp = PP.risk(d, f["area"], p["Lateral_Position"]); top = max(v)
        pots.append({"depth": {"category": d, "confidence": "high" if top >= 5 else "medium" if top == 4 else "low"},
                     "geometric": f, "positional": p, "risk_assessment": {"composite_score": score, "severity_level": sev}})
    rec = {"scene_id": scene, "potholes": pots, "num_potholes": len(pots), "max_risk_score": max(p["risk_assessment"]["composite_score"] for p in pots)}
    T["risk"] = time.perf_counter() - t; t = time.perf_counter()
    im = Image.fromarray(rgb); w, h = im.size
    if max(w, h) > 1536:
        s = 1536 / max(w, h); im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=95)
    st, dy = G.split_prompt(rec)
    msgs = [{"role": "user", "content": [{"type": "text", "text": st},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
                                         {"type": "text", "text": dy}]}]
    T["prompt_and_image_encoding"] = time.perf_counter() - t
    return rec, msgs, len(boxes)


def generate(msgs, T):
    t = time.perf_counter(); txt, usage, _ = VC.chat(msgs, G.WARN_SCHEMA, 0.3, 450)
    T["generation"] = time.perf_counter() - t; t = time.perf_counter()
    w = json.loads(txt); T["parse"] = time.perf_counter() - t
    T["completion_tokens"] = usage.get("completion_tokens"); T["prompt_tokens"] = usage.get("prompt_tokens")
    return w


def main():
    VC.wait_ready()
    threading.Thread(target=_poll, daemon=True).start()
    t = time.perf_counter()
    sam = PP.sam_model_registry["vit_h"](checkpoint=str(PP.SAM_CKPT)); sam.to(PP.DEVICE).eval()
    sam.image_encoder = torch.compile(sam.image_encoder)
    predictor = PP.AutocastEncoderPredictor(sam); models = PP.load_ensemble()
    load_s = time.perf_counter() - t
    first = {}
    t = time.perf_counter(); rec, msgs, _ = assess(WARM_SC[0], predictor, models, first); generate(msgs, first)
    first_scene_s = time.perf_counter() - t           # includes torch.compile and a cold prefix cache
    for s in WARM_SC[1:]:
        T = {}; _, m, _ = assess(s, predictor, models, T); generate(m, T)
    torch.cuda.reset_peak_memory_stats()

    # ---- latency: single stream ----
    rows = []
    for s in SCENES:
        T = {}; t0 = time.perf_counter()
        rec, msgs, nb = assess(s, predictor, models, T); generate(msgs, T)
        T["total"] = time.perf_counter() - t0; T["scene"] = s; T["n_potholes"] = nb; rows.append(T)
    stages = ["load", "segmentation", "features", "severity", "risk", "prompt_and_image_encoding", "generation", "parse", "total"]
    def stat(k):
        x = np.array([r[k] for r in rows]); return {"mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4),
                                                    "p95": round(float(np.percentile(x, 95)), 4), "max": round(float(x.max()), 4)}
    latency = {k: stat(k) for k in stages}
    latency["assessment_stages_2_to_4"] = (lambda x: {"mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4), "p95": round(float(np.percentile(x, 95)), 4)})(
        np.array([r["load"] + r["segmentation"] + r["features"] + r["severity"] + r["risk"] for r in rows]))
    latency["completion_tokens"] = stat("completion_tokens")
    latency["tokens_per_second_single_stream"] = round(float(np.mean([r["completion_tokens"] / r["generation"] for r in rows])), 1)

    # ---- throughput: 16 concurrent warning requests ----
    t0 = time.perf_counter(); futs = []; ta = 0.0
    with ThreadPoolExecutor(16) as ex:
        for s in SCENES:
            T = {}; t1 = time.perf_counter(); rec, msgs, _ = assess(s, predictor, models, T); ta += time.perf_counter() - t1
            futs.append(ex.submit(generate, msgs, {}))
        for f in futs:
            f.result()
    wall = time.perf_counter() - t0
    gpu_peak["stop"] = True
    out = {"hardware": {"gpu": torch.cuda.get_device_name(0), "note": "one GPU, used only by this benchmark (Stages 2-4 process + vLLM server)"},
           "software": {"torch_client": torch.__version__, "vllm": "0.11.0", "vllm_gpu_memory_utilization": 0.70, "vllm_max_num_seqs": 16,
                        "prefix_caching": True, "vllm_cuda_graphs": "enabled (default)", "sam": "ViT-H, fp16 autocast encoder, torch.compile(default mode)"},
           "scenes": {"n_timed": N, "n_warmup_excluded": WARM, "selection": "random.Random(2026) shuffle of the 1,119 scenes", "ids": SCENES,
                      "mean_potholes_per_scene": round(float(np.mean([r["n_potholes"] for r in rows])), 2)},
           "one_off_costs_not_in_timings": {"model_loading_s": round(load_s, 1), "first_scene_incl_compile_and_cold_cache_s": round(first_scene_s, 1)},
           "latency_single_stream_s": latency,
           "throughput_16_concurrent": {"wall_s": round(wall, 1), "s_per_scene": round(wall / N, 4), "assessment_s_per_scene": round(ta / N, 4)},
           "peak_gpu_memory": {"client_torch_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20), "client_torch_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                               "whole_gpu_nvidia_smi_peak_mib": gpu_peak["mib"], "note": "the whole-GPU figure includes vLLM's pre-allocated pool (0.70 of 49 GB)"},
           "per_scene_rows": rows}
    (HERE / "results/benchmark_clean.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_scene_rows", "scenes")}, indent=1))


if __name__ == "__main__":
    main()
