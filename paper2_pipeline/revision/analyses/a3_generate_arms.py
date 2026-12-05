"""WS2a -- the two missing cells of the prompt x grammar factorial (L-P, L-G).

The published 'constrained' system (L-PG) differs from the 'unconstrained' one (L0) in
TWO things: (P) a prompt paragraph that forbids lane changes, and (G) a maneuver_type
field restricted by the grammar to six in-lane actions (plus one sentence, S, telling
the model to fill that field first). This script generates
    L-P : paragraph P only, schema identical to L0 (no maneuver_type field)
    L-G : sentence S + grammar-restricted maneuver_type, WITHOUT paragraph P
on the same 1,119 assessment records, model, temperature and serving settings as the
published L0 / L-PG runs (stage4_5_local_vlm/generate_warnings_local.py).

  CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 python a3_generate_arms.py L-P L-G
"""
import copy, json, os, sys, time
from pathlib import Path

ROOT = Path("/path/to/Pothole_Assessment_Pipeline")
P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
os.environ.pop("UNCONSTRAINED", None)
sys.path.insert(0, str(P2 / "stage4_5_local_vlm"))
import generate_warnings_local as G  # noqa: E402

FULL_BLOCK = G.CONSTRAINT_BLOCK
P_PART, S_PART = FULL_BLOCK.split("\n\nFirst choose")
S_PART = "First choose" + S_PART
SCHEMA_ENUM = copy.deepcopy(G.WARN_SCHEMA)
SCHEMA_FREE = copy.deepcopy(G.WARN_SCHEMA)
SCHEMA_FREE["properties"].pop("maneuver_type")
SCHEMA_FREE["required"] = [r for r in SCHEMA_FREE["required"] if r != "maneuver_type"]
FIELDS_FREE = ("Output strict JSON with fields: reasoning, warning_message, maneuver_suggestion, "
               "urgency_level, affected_lanes, recommended_speed_reduction.")
FIELDS_ENUM = ("Output strict JSON with fields: reasoning, maneuver_type, warning_message, "
               "maneuver_suggestion, urgency_level, affected_lanes, recommended_speed_reduction.")
ARMS = {"L0": ("", FIELDS_FREE, SCHEMA_FREE), "L-P": (P_PART, FIELDS_FREE, SCHEMA_FREE),
        "L-G": (S_PART, FIELDS_ENUM, SCHEMA_ENUM), "L-PG": (FULL_BLOCK, FIELDS_ENUM, SCHEMA_ENUM)}


def load_assessments():
    raw = json.loads(G.PAPER2_ASSESS.read_text())["scenes"]
    out = {}
    for sid, sc in raw.items():
        pots = []
        for p in sc["potholes"]:
            votes = p["depth"]["ensemble_votes_low_med_high"]; top = max(votes)
            conf = "high" if top >= 5 else "medium" if top == 4 else "low"
            pots.append({"depth": {"category": p["depth"]["paper2_distilled"], "confidence": conf},
                         "geometric": p["geometric"], "positional": p["positional"],
                         "risk_assessment": p["risk_assessment"]})
        out[sid] = {"scene_id": sid, "potholes": pots, "num_potholes": sc["num_potholes"],
                    "max_risk_score": sc["max_risk_score"]}
    return out


def build_requests(assess, arm, scene_ids):
    from PIL import Image
    G.CONSTRAINT_BLOCK, G.OUTPUT_FIELDS, _ = ARMS[arm]
    rdir = P2 / "stage4_5_local_vlm/resized_eval_images"
    reqs = []
    for sid in scene_ids:
        rp = rdir / f"warn_{sid}.jpg"
        if not rp.exists():
            img = Image.open(G.PATCHES / sid / f"{sid}.JPG").convert("RGB"); w, h = img.size
            if max(w, h) > 1536:
                s = 1536 / max(w, h); img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
            img.save(rp, quality=95)
        st, dy = G.split_prompt(assess[sid])
        reqs.append([{"role": "user", "content": [{"type": "text", "text": st},
                                                  {"type": "image_url", "image_url": {"url": f"file://{rp}"}},
                                                  {"type": "text", "text": dy}]}])
    return reqs


def main():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    arms = sys.argv[1:]
    assess = load_assessments()
    sids = sorted(assess)
    if os.getenv("LIMIT"):
        sids = sids[: int(os.getenv("LIMIT"))]
    llm = LLM(model="Qwen/Qwen3-VL-8B-Instruct", max_model_len=8192, limit_mm_per_prompt={"image": 1},
              gpu_memory_utilization=float(os.getenv("GPU_UTIL", "0.82")), max_num_seqs=int(os.getenv("MAX_SEQS", "16")),
              enable_prefix_caching=True, allowed_local_media_path=str(ROOT))
    for arm in arms:
        reqs = build_requests(assess, arm, sids)
        sp = SamplingParams(temperature=0.3, max_tokens=450, guided_decoding=GuidedDecodingParams(json=ARMS[arm][2]))
        t0 = time.perf_counter(); outs = llm.chat(reqs, sp); dt = time.perf_counter() - t0
        scenes, ok = {}, []
        for sid, o in zip(sids, outs):
            try:
                w = json.loads(o.outputs[0].text)
            except json.JSONDecodeError:
                w = {"urgency_level": "medium", "warning_message": "PARSE_FAIL", "maneuver_suggestion": "",
                     "reasoning": o.outputs[0].text[:200], "affected_lanes": [], "recommended_speed_reduction": ""}
            exp = G.rubric_urgency(assess[sid]["max_risk_score"])
            scenes[sid] = {"local": w, "max_risk_score": assess[sid]["max_risk_score"], "rubric_expected_urgency": exp,
                           "local_matches_rubric": w["urgency_level"] == exp, "n_output_tokens": len(o.outputs[0].token_ids)}
            ok.append(w["urgency_level"] == exp)
        res = {"config": {"arm": arm, "model": "Qwen/Qwen3-VL-8B-Instruct", "temperature": 0.3, "max_tokens": 450,
                          "prompt_paragraph_P": arm in ("L-P", "L-PG"), "grammar_enum_G": arm in ("L-G", "L-PG"),
                          "records": "results/paper2_full_assessments.json (v1 pipeline, same as published runs)",
                          "n_scenes": len(scenes), "max_num_seqs": int(os.getenv("MAX_SEQS", "16"))},
               "timing": {"total_s": round(dt, 1), "s_per_scene": round(dt / len(scenes), 3)},
               "urgency_rubric_consistency": round(sum(ok) / len(ok), 4), "scenes": scenes}
        (HERE / f"results/warnings_arm_{arm}.json").write_text(json.dumps(res, indent=1))
        print(arm, json.dumps({k: v for k, v in res.items() if k != "scenes"}), flush=True)


if __name__ == "__main__":
    main()
