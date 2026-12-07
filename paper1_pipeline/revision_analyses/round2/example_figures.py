"""Round 2, R1-4: Figs. 7 and 8 rebuilt from the released outputs, verbatim.

    python paper1_pipeline/revision_analyses/round2/example_figures.py

The first-submission composites did not reproduce the released warnings: the Fig. 8 hybrid text
read "shift slightly right" where the released output says "left" and added a "Risk score: 20/100"
that is not in the output (and is below the lowest reachable index, 24), and the Fig. 7 texts appear
in no output file. They are replaced by two scenes drawn at random (random.Random(20261120).choice
over the sorted scene IDs) from the two transitions the text discusses:
  Fig. 7: the 110 scenes the hybrid run moves from high to critical urgency;
  Fig. 8: the 299 scenes it moves from high to medium.
Each panel prints the urgency level, warning_message and maneuver_suggestion exactly as released
(data/enpad/warnings_*.json); boxes are the dataset annotations drawn on the raw frame.
Output: manuscript/Figures/warning_example{1,2}_r2.png, and results/r2g_example_scenes.json
"""
import json
import os
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
# private inputs (full ENPAD imagery, SAM outputs): the authors' local layout, see README.md
ROOT = Path(os.environ.get("POTHOLE_ROOT", "."))
REPO = Path(__file__).resolve().parents[3] / "data/enpad"
RAW = ROOT / "Dataset/Original_dataset/Train"
FIG = HERE / "results/figures"
OUT = HERE / "results/example_scenes.json"
F_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
F_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
W = 1400


def boxes(scene):
    lab = RAW / "Training_labels" / f"{scene}.txt"
    out = []
    for line in lab.read_text().split("\n"):
        p = line.split()
        if len(p) == 5:
            xc, yc, w, h = map(float, p[1:])
            out.append((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    return out


def panel(draw, y, title, color, body, font_t, font_b):
    lines = textwrap.wrap(body, width=88)
    h = 22 + 44 + 38 * len(lines) + 18
    draw.rounded_rectangle([2, y, W - 3, y + h], radius=12, fill="#f4f5f7", outline="#b9bcc2", width=2)
    draw.text((22, y + 14), title, font=font_t, fill=color)
    for i, ln in enumerate(lines):
        draw.text((22, y + 66 + 38 * i), ln, font=font_b, fill="#1f1f1e")
    return y + h


def compose(scene, im_w, hy_w, dst):
    img = Image.open(RAW / "Training_images" / f"{scene}.JPG").convert("RGB")
    H0 = img.height
    bx = boxes(scene)
    d = ImageDraw.Draw(img)
    for b in bx:
        d.rectangle([b[0] - 8, b[1] - 8, b[2] + 8, b[3] + 8], outline="#e00000", width=7)
    top = int(max(0, min(0.40 * H0, min(b[1] for b in bx) - 0.10 * H0)))
    img = img.crop((0, top, img.width, H0))
    img = img.resize((W - 4, int(img.height * (W - 4) / img.width)))
    font_t, font_b = ImageFont.truetype(F_BOLD, 34), ImageFont.truetype(F_REG, 30)
    texts = [f"Urgency: {w['urgency_level'].lower()}. {w['warning_message'].strip()} {w['maneuver_suggestion'].strip()}"
             for w in (im_w, hy_w)]
    est = sum(22 + 44 + 38 * len(textwrap.wrap(t, 88)) + 18 for t in texts) + 2 * 24
    canvas = Image.new("RGB", (W, img.height + 4 + est + 4), "white")
    canvas.paste(img, (2, 2))
    cd = ImageDraw.Draw(canvas)
    cd.rectangle([1, 1, W - 2, img.height + 2], outline="#b9bcc2", width=2)
    y = img.height + 24
    y = panel(cd, y, "Image-Only Baseline", "#9b1c1c", texts[0], font_t, font_b) + 22
    panel(cd, y, "Multimodal Hybrid", "#1c5f73", texts[1], font_t, font_b)
    canvas.save(dst, dpi=(300, 300))


def main():
    h = json.loads((REPO / "warnings_hybrid.json").read_text())
    im = json.loads((REPO / "warnings_image_only.json").read_text())
    flat = json.loads((REPO / "risk_scores_flat.json").read_text())
    u = lambda d, s: d[s]["warning"]["urgency_level"].lower()   # noqa: E731
    ids = sorted(set(h) & set(im))
    hc = [s for s in ids if u(im, s) == "high" and u(h, s) == "critical"]
    hm = [s for s in ids if u(im, s) == "high" and u(h, s) == "medium"]
    rng = random.Random(20261120)
    picks = {"fig7_high_to_critical": rng.choice(hc), "fig8_high_to_medium": rng.choice(hm)}
    meta = {}
    for (name, s), dst in zip(picks.items(), ("warning_example1_r2.png", "warning_example2_r2.png")):
        compose(s, im[s]["warning"], h[s]["warning"], FIG / dst)
        pots = [v for v in flat.values() if v["scene_id"] == s]
        g = max(pots, key=lambda v: v["risk_assessment"]["composite_score"])
        meta[name] = {"scene": s, "file": dst, "n_potholes": len(pots),
                      "governing": {"severity": g["depth"]["category"], "zone": g["positional"]["Lateral_Position"],
                                    "distance": g["positional"]["Distance_Category"],
                                    "risk_index": g["risk_assessment"]["composite_score"],
                                    "risk_category": g["risk_assessment"]["severity_level"]},
                      "image_only": im[s]["warning"], "hybrid": h[s]["warning"]}
    OUT.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("scene", "n_potholes", "governing")} for k, v in meta.items()}, indent=1))


if __name__ == "__main__":
    main()
