"""WS4 -- paired automated judges on the EXACT 50 scenes of the human study (round 2).

Two judges, same rubric, same images (<=1024 px), temperature 0, both A/B orders:
  gemini : Gemini 2.5 Flash  (same model family as the CLOUD generator)
  qwen   : Qwen3-VL-8B       (the LOCAL generator's own model; run locally, no API)
The rubric and the text layout are imported unchanged from the original judge script
(benchmarks/llm_judge_warnings.py). Raw per-order scores are stored so that agreement
across presentation orders and item-level agreement with the human raters can be computed.

  conda run -n Pothole python a4_judges.py gemini
  CUDA_VISIBLE_DEVICES=0 conda run -n vllm python a4_judges.py qwen
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path("/path/to/Pothole_Assessment_Pipeline")
P2 = ROOT / "Paper2_Improvements"
HERE = P2 / "paper_writing/Sensors_Resubmission"
sys.path.insert(0, str(P2 / "benchmarks"))
from llm_judge_warnings import RUBRIC, IMGS, J  # noqa: E402

KEY = json.loads((P2 / "human_eval_kit_v2/assignment_key_DO_NOT_SHARE.json").read_text())["key"]
SCENES = sorted(KEY)
W_CLOUD = json.loads((J / "scene_warnings_multimodal_hybrid.json").read_text())
W_LOCAL = json.loads((P2 / "results/warnings_local_qwen3vl8b-FINAL.json").read_text())["scenes"]
SCHEMA = {"type": "object", "properties": {
    "clarity_a": {"type": "integer", "enum": [1, 2, 3, 4, 5]}, "safety_a": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    "clarity_b": {"type": "integer", "enum": [1, 2, 3, 4, 5]}, "safety_b": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    "preference": {"type": "string", "enum": ["A", "B", "tie"]}, "justification": {"type": "string"}},
    "required": ["clarity_a", "safety_a", "clarity_b", "safety_b", "preference", "justification"]}


def text(wa, wb):
    return (RUBRIC + f"\n\nWARNING A:\n{wa['warning_message']}\nManeuver: {wa['maneuver_suggestion']}\n\n"
            f"WARNING B:\n{wb['warning_message']}\nManeuver: {wb['maneuver_suggestion']}\n")


def pairs():
    for sid in SCENES:
        c, l = W_CLOUD[sid]["warning"], W_LOCAL[sid]["local"]
        yield sid, "fwd", text(c, l)      # A = cloud, B = local
        yield sid, "rev", text(l, c)      # A = local, B = cloud


def save(name, model, raw, extra):
    rows = {}
    for (sid, order), r in raw.items():
        rows.setdefault(sid, {})[order] = r
    out = {"STUDY_TYPE": "AUTOMATED LLM-JUDGE EVALUATION - NOT A HUMAN STUDY",
           "config": {"judge": model, "temperature": 0.0, "n_scenes": len(rows), "scenes": "the 50 human-study scenes",
                      "local_source": "results/warnings_local_qwen3vl8b-FINAL.json", "orders": "fwd: A=cloud,B=local; rev: A=local,B=cloud",
                      **extra}, "rows": rows}
    (HERE / f"results/judge_human50_{name}.json").write_text(json.dumps(out, indent=1))
    print("saved", name, len(rows), extra)


def run_gemini():
    import google.generativeai as genai
    from PIL import Image
    from dotenv import load_dotenv
    load_dotenv(ROOT / "Code_Files/VLM_Code/.env")
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    safety = [{"category": c, "threshold": "BLOCK_NONE"} for c in
              ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT"]]
    judge = genai.GenerativeModel("gemini-2.5-flash", safety_settings=safety,
                                  generation_config={"temperature": 0.0, "response_mime_type": "application/json"})
    raw, fails, calls = {}, [], 0
    for sid, order, txt in pairs():
        im = Image.open(IMGS / sid / f"{sid}.JPG").convert("RGB"); im.thumbnail((1024, 1024))
        for attempt in range(3):
            try:
                calls += 1
                raw[(sid, order)] = json.loads(judge.generate_content([txt, im]).text); break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:160]}"
                if attempt == 2:
                    fails.append([sid, order, err]); print("FAIL", sid, order, err, flush=True)
                time.sleep(3)
        if len(fails) >= 6 and not raw:
            print("aborting: API unavailable"); break
    save("gemini", "gemini-2.5-flash", raw, {"api_calls": calls, "failures": fails})


def run_qwen():
    """Local judge through the local vLLM server (same model as the local generator)."""
    from PIL import Image
    sys.path.insert(0, str(HERE / "analyses"))
    import vllm_client as VC
    VC.wait_ready()
    tmp = HERE / "results/_judge_imgs"; tmp.mkdir(exist_ok=True)
    reqs, meta = [], []
    for sid, order, txt in pairs():
        ip = tmp / f"{sid}.jpg"
        if not ip.exists():
            im = Image.open(IMGS / sid / f"{sid}.JPG").convert("RGB"); im.thumbnail((1024, 1024)); im.save(ip, quality=95)
        reqs.append([{"role": "user", "content": [{"type": "text", "text": txt},
                                                  {"type": "image_url", "image_url": {"url": f"file://{ip}"}}]}])
        meta.append((sid, order))
    outs = VC.chat_many(reqs, SCHEMA, temperature=0.0, max_tokens=300, workers=8)
    raw = {m: json.loads(o[0]) for m, o in zip(meta, outs)}
    save("qwen", "Qwen/Qwen3-VL-8B-Instruct (local)", raw, {"decoding": "JSON-schema constrained", "serving": "local vLLM 0.11.0"})


if __name__ == "__main__":
    {"gemini": run_gemini, "qwen": run_qwen}[sys.argv[1]]()
