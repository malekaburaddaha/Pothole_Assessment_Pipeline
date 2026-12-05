"""Revision figures, generated from the result JSONs.
  fig_safety.pdf     (a) departure advice by system, (b) judges vs humans, same 50 scenes
  fig_confusion.pdf  severity confusion matrices on both human panels (cloud, held-out students)
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

HERE = Path("/path/to/Pothole_Assessment_Pipeline/Paper2_Improvements/paper_writing/Sensors_Resubmission")
RES, OUT = HERE / "results", HERE / "revised_manuscript/figures"
for _w in ("Regular", "Medium", "Bold", "Italic"):
    fm.fontManager.addfont(f"/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-{_w}.ttf")
plt.rcParams.update({"font.family": "Roboto", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def safety():
    c = json.loads((RES / "content_audit.json").read_text())["arms"]
    h = json.loads((RES / "human_round2_reanalysis.json").read_text())
    old = json.loads((HERE.parents[1] / "results/llm_judge_warnings_constrained.json").read_text())["differences_local_minus_cloud"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.05, 1]})
    arms = [("cloud", "Cloud\n(prior work)", "#c0392b"), ("L0", "Local\nneither", "#e67e22"), ("L-G", "Local\nG only", "#d4a017"),
            ("L-P", "Local\nP only", "#7fb069"), ("L-PG", "Local\nP and G", "#27ae60")]
    vals = [c[a]["departure_advice_explicit_or_implied"]["pct"] for a, _, _ in arms]
    ax = axes[0]
    ax.bar(range(len(arms)), vals, color=[x[2] for x in arms], width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([x[1] for x in arms], fontsize=7.6)
    ax.set_ylabel("Scenes with lane-departure advice (%)"); ax.set_ylim(0, max(vals) * 1.22 + 4)
    ax.set_title("(a) Advice to leave the lane in the driver-facing text", fontsize=9.2); ax.grid(axis="y", alpha=0.25, ls=":")
    ax = axes[1]
    rows = [("Human raters", h["safety"]["diff"], h["safety"]["ci95"], h["clarity"]["diff"], h["clarity"]["ci95"], True),
            ("Gemini judge", h["judges"]["gemini"]["safety"]["judge_diff_local_minus_cloud"], h["judges"]["gemini"]["safety"]["judge_diff_ci95"],
             h["judges"]["gemini"]["clarity"]["judge_diff_local_minus_cloud"], h["judges"]["gemini"]["clarity"]["judge_diff_ci95"], True),
            ("Qwen judge", h["judges"]["qwen"]["safety"]["judge_diff_local_minus_cloud"], h["judges"]["qwen"]["safety"]["judge_diff_ci95"],
             h["judges"]["qwen"]["clarity"]["judge_diff_local_minus_cloud"], h["judges"]["qwen"]["clarity"]["judge_diff_ci95"], True),
            ("Gemini judge,\n150 other scenes", old["safety"]["mean"], old["safety"]["bootstrap_CI95"], old["clarity"]["mean"], old["clarity"]["bootstrap_CI95"], False)]
    for i, (lab, s, sci, cl, cci, solid) in enumerate(rows):
        for val, ci_, col, off, name in ((s, sci, "#27ae60", 0.13, "Safety"), (cl, cci, "#1d6fb8", -0.13, "Clarity")):
            ax.errorbar(val, i + off, xerr=[[val - ci_[0]], [ci_[1] - val]], fmt="o", color=col, ms=5.5, capsize=3, lw=1.3,
                        mfc=col if solid else "white", label=name if i == 0 else None)
    ax.axvline(0, color="#555", lw=0.8); ax.axhline(2.5, color="#bbb", lw=0.6, ls=":")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.8); ax.invert_yaxis()
    ax.set_xlabel("Local minus cloud (rating points)"); ax.set_title("(b) Humans and judges, same 50 scenes", fontsize=9.2)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left"); ax.grid(axis="x", alpha=0.25, ls=":")
    fig.tight_layout(); fig.savefig(OUT / "fig_safety.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_safety.png", dpi=300, bbox_inches="tight")
    print("wrote fig_safety")


def confusion():
    d = json.loads((RES / "severity_heldout_eval.json").read_text())["C_human_panels"]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.35))
    k = 0
    for pname, ptitle in (("panel_1_38_items", "Panel 1 (38)"), ("panel_2_101_items", "Panel 2 (101)")):
        P = d[pname]; e = sorted(P["v2_crossfitted"])[0]
        for who, cm in (("Cloud", P["cloud_released_labels"]["confusion_rows_human_cols_grader"]),
                        ("Held-out students", P["v2_crossfitted"][e]["confusion_rows_human_cols_grader"])):
            cm = np.array(cm); ax = axes[k]; k += 1
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9, color="white" if cm[i, j] > cm.max() * 0.6 else "#222",
                            fontweight="bold" if i == j else "normal")
            ax.set_xticks(range(3)); ax.set_xticklabels(["low", "med.", "high"], fontsize=7.4); ax.set_yticks(range(3))
            ax.set_yticklabels(["low", "med.", "high"] if k in (1, 3) else [], fontsize=7.4)
            ax.set_title(f"{ptitle}\n{who}", fontsize=8.2); ax.set_xlabel("Grader", fontsize=7.6)
            if k in (1, 3):
                ax.set_ylabel("Human consensus", fontsize=7.6)
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_confusion.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_confusion.png", dpi=300, bbox_inches="tight")
    print("wrote fig_confusion")


def frontier():
    """Quality-cost plane on the first panel, with HELD-OUT (cross-fitted) distilled students."""
    P = json.loads((RES / "severity_heldout_eval.json").read_text())["C_human_panels"]["panel_1_38_items"]
    P2R = HERE.parents[1] / "results"
    vlm = lambda tag: json.loads((P2R / f"depth_eval_{tag}.json").read_text())["metrics"]["kappa_vs_human_consensus"]
    sm, ssd, _ = P["v2_single_student_kappa_mean_sd_n"]; em, esd = P["v2_kappa_mean_sd_over_ensembles"]
    pts = [("Gemini 2.5 Pro (cloud)", 4800, P["cloud_released_labels"]["kappa"], None, "#c0392b", "o", (-12, 12), "right"),
           ("Qwen3-VL-8B", 14000, vlm("qwen3vl8b-resized-rf"), None, "#7f8c8d", "s", (-12, 8), "right"),
           ("Qwen3-VL-30B-A3B FP8", 13000, vlm("qwen3vl30b-fp8-resized-rf"), None, "#95a5a6", "s", (-12, -12), "right"),
           ("Distilled single\n(held out)", 4.4, sm, ssd, "#2980b9", "^", (0, -26), "center"),
           ("Distilled ensemble\n(held out)", 28, em, esd, "#1a5490", "*", (14, 4), "left")]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.axhline(0.453, ls="--", lw=1, color="#7f8c8d", zorder=1)
    ax.text(2.6, 0.462, "mean pairwise human agreement", fontsize=7.2, color="#7f8c8d", va="bottom")
    for name, ms, k, err, c, m, off, ha in pts:
        if err:
            ax.errorbar(ms, k, yerr=err, fmt="none", ecolor=c, elinewidth=1.2, capsize=3, zorder=2)
        ax.scatter(ms, k, s=260 if m == "*" else 85, c=c, marker=m, zorder=3, edgecolors="white", linewidths=1.2)
        ax.annotate(name, (ms, k), textcoords="offset points", xytext=off, ha=ha, va="center", fontsize=7.6, color=c, zorder=4)
    ax.set_xscale("log"); ax.set_xlabel("Latency per pothole (ms, log scale)")
    ax.set_ylabel(r"Agreement with human consensus ($\kappa$)"); ax.set_ylim(0.0, 0.55); ax.set_xlim(2, 60000)
    ax.set_title("Severity graders: agreement against cost (first panel, 38 potholes)", fontsize=9.6, pad=8); ax.grid(alpha=0.22, ls=":")
    fig.text(0.5, -0.03, "Error bars: standard deviation across independent training runs (3 ensembles, 18 models).", ha="center", fontsize=6.8, color="#555555")
    fig.tight_layout(); fig.savefig(OUT / "fig_frontier.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_frontier.png", dpi=300, bbox_inches="tight")
    print("wrote fig_frontier")


if __name__ == "__main__":
    import sys
    for f in (sys.argv[1:] or ["safety", "confusion", "frontier"]):
        globals()[f]()
