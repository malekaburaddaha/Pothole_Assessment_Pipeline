"""Round 2, R2-1: Figs. 5 and 6 regenerated from the released data, with the paper's own statistics.

    python paper1_pipeline/revision_analyses/round2/figures_5_6.py

Fig. 5 (urgency distribution, 1,119 scenes): the inset now reports the paired Stuart-Maxwell test of
  Table IX (chi2 = 260.1, df = 3, p = 4.2e-56). The old inset ("chi2 = 256.09, Cramer's V") came
  from a test of independence, which does not apply to paired labels.
Fig. 6 (preference): the old pie chart said "p < 0.001, chi2 test". The new figure reports the
  scene-level exact binomial test and the scene-bootstrap ratio of Table XIII, for the original
  runs and, once r2c_matched_analysis.json exists, for the matched-configuration study.
Every number in both figures is computed here from the released files (repo warning_analysis.py
functions); nothing is typed in by hand. Output: manuscript/Figures/*_r2.pdf (vector).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "paper1_pipeline/revision_analyses"))
import warning_analysis as wa  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "results/figures"
MATCHED = HERE / "results/matched_preference_analysis.json"
URG = ["low", "medium", "high", "critical"]
C_IMG, C_HYB, C_TIE = "#eb6834", "#2a78d6", "#b9b8b2"
INK, INK2 = "#1f1f1e", "#5f5e58"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 9, "mathtext.fontset": "stix", "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def sci(p):
    m, e = f"{p:.1e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def fig5():
    h = json.loads((REPO / "data/enpad/warnings_hybrid.json").read_text())
    im = json.loads((REPO / "data/enpad/warnings_image_only.json").read_text())
    ids = sorted(set(h) & set(im))
    a = [URG.index(im[s]["warning"]["urgency_level"].lower()) for s in ids]
    b = [URG.index(h[s]["warning"]["urgency_level"].lower()) for s in ids]
    chi2, p, _ = wa.stuart_maxwell(a, b, 4)
    ca = [a.count(i) for i in range(4)]
    cb = [b.count(i) for i in range(4)]
    n = len(ids)
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    x = range(4)
    w = 0.38
    for off, cnt, col, lab in ((-w / 2 - 0.01, ca, C_IMG, "Image-only"), (w / 2 + 0.01, cb, C_HYB, "Hybrid")):
        bars = ax.bar([i + off for i in x], cnt, w, color=col, label=lab, linewidth=0, zorder=3)
        for bar, c in zip(bars, cnt):
            ax.text(bar.get_x() + bar.get_width() / 2, c + 12, f"{c}\n({100 * c / n:.1f}%)", ha="center", va="bottom",
                    fontsize=6.3, color=INK, linespacing=0.95)
    ax.set_xticks(list(x))
    ax.set_xticklabels([u.capitalize() for u in URG])
    ax.set_xlabel("Warning urgency level")
    ax.set_ylabel(f"Scenes (n = {n:,})")
    ax.set_ylim(0, max(ca + cb) * 1.5)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
    ax.tick_params(length=2)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.2, borderaxespad=0.2)
    ax.text(0.99, 0.985, "Stuart–Maxwell test (paired)\n" + rf"$\chi^2 = {chi2:.1f}$, df $= 3$" + "\n" + rf"$p = {sci(p)}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f3ef", edgecolor="#d6d5cf", linewidth=0.6))
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "urgency_distribution_r2.pdf")
    plt.close(fig)
    return {"chi2": round(chi2, 1), "p": p, "image_only": ca, "hybrid": cb}


def fig6():
    rows = []
    o = json.loads((REPO / "paper1_pipeline/revision_analyses/results/warning_analysis.json").read_text())["preference"]
    rows.append(("Original runs\n(Sec. V-C)", o))
    if MATCHED.exists():
        m = json.loads(MATCHED.read_text())["matched"]["preference"]
        rows.append(("Matched configuration\n(Sec. VI-C)", m))
    fig, ax = plt.subplots(figsize=(3.45, 0.62 + 0.62 * len(rows)))
    for i, (lab, d) in enumerate(rows[::-1]):
        tot = d["hybrid"] + d["tie"] + d["image_only"]
        left = 0
        for key, col, name in (("hybrid", C_HYB, "Hybrid preferred"), ("tie", C_TIE, "Tie"),
                               ("image_only", C_IMG, "Image-only preferred")):
            v = 100 * d[key] / tot
            ax.barh(i, v - 0.4, left=left + 0.2, height=0.5, color=col, linewidth=0, label=name if i == 0 else None)
            if v >= 7:
                ax.text(left + v / 2, i, f"{d[key]}\n({v:.0f}%)", ha="center", va="center", fontsize=6.5,
                        color="white" if key != "tie" else INK, linespacing=0.9)
            left += v
        ratio = d["hybrid"] / d["image_only"] if d["image_only"] else float("inf")
        ci = d["ratio_scene_bootstrap_ci95"]
        ax.text(0, i - 0.36, rf"ratio ${ratio:.1f}\times$ [{ci[0]}, {ci[1]}]; scenes {d['scenes_hybrid_more']} vs "
                rf"{d['scenes_image_only_more']}; binomial $p = {sci(d['scene_binomial_p'])}$",
                ha="left", va="top", fontsize=6.4, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.75, len(rows) - 0.45)
    ax.set_xlabel("Share of the 150 rater–scene votes (%)", fontsize=7.5)
    ax.tick_params(length=2, labelsize=7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=7, handlelength=1.0,
              columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "annotator_preference_r2.pdf")
    plt.close(fig)
    return [r[0] for r in rows]


if __name__ == "__main__":
    print("Fig. 5:", fig5())
    print("Fig. 6 rows:", fig6())
