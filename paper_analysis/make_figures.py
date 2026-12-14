"""Figures for the ICMLT 2027 draft. Values come from the thesis-project results
(article draft rev 80, advisor deck, fair_nested_check_2026_11_26)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
BLUE, ORANGE, GREY = "#2B6CB0", "#D9822B", "#7A8594"

# ---------- Fig. 1: test nRMSE per model, EM and mechanical in separate panels ----------
em = [("Two-regime (nested)", 0.106, "x"), ("Gaussian process", 0.185, "c"),
      ("Ridge", 0.193, "c"), ("Percolation curve", 0.210, "x"),
      ("Percolation + NN", 0.262, "x"), ("Best NNs E1-E3", 0.268, "c")]
mech = [("Multiplicative (nested)", 0.495, "x"), ("M5 pooled ridge", 0.529, "x"),
        ("M4 ridge + DFT", 0.533, "x"), ("M3 Halpin-Tsai + NN", 0.534, "x"),
        ("M2 linear path + NN", 0.581, "c"), ("Ridge", 0.652, "c"), ("M1 plain NN", 0.697, "c")]
# 95 % bootstrap intervals over the four test samples (analysis/test_uncertainty.py)
ci = pd.read_csv(Path(__file__).resolve().parent / "analysis" / "test_score_intervals.csv")
ci_of = {r.Model: (r["Boot_2.5"], r["Boot_97.5"]) for _, r in ci.iterrows()}
e12 = ci[ci.Model.str.startswith(("E1", "E2"))]
CI_KEY = {"Two-regime (nested)": "Two-regime (nested)", "Gaussian process": "Gaussian process",
          "Percolation curve": "Percolation curve", "Multiplicative (nested)": "Multiplicative (nested)",
          "M5 pooled ridge": "M5 pooled ridge", "M4 ridge + DFT": "M4 ridge + DFT",
          "M3 Halpin-Tsai + NN": "M3 Halpin-Tsai + NN", "M2 linear path + NN": "M2 linear path + NN",
          "M1 plain NN": "M1 plain NN"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1))
for ax, rows, title, grp in [(axes[0], em, "(a) Electromagnetic", "Electromagnetic"),
                             (axes[1], mech, "(b) Mechanical", "Mechanical")]:
    names = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    kinds = [r[2] for r in rows][::-1]
    ax.barh(names, vals, color=[BLUE if k == "c" else "white" for k in kinds],
            edgecolor=[BLUE if k == "c" else ORANGE for k in kinds],
            hatch=[None if k == "c" else "////" for k in kinds], linewidth=0.8, height=0.65)
    top = max(vals)
    for y, (n, v) in enumerate(zip(names, vals)):
        if n == "Ridge":
            lo, hi = ci[(ci.Group == grp) & (ci.Model == "Ridge regression")][["Boot_2.5", "Boot_97.5"]].values[0]
        elif n.startswith("Best NNs"):
            lo, hi = e12["Boot_2.5"].min(), e12["Boot_97.5"].max()
        elif n in CI_KEY:
            lo, hi = ci_of[CI_KEY[n]]
        else:
            lo = hi = None
        if lo is not None:
            ax.plot([lo, hi], [y, y], color="#14213D", lw=0.8)
            ax.plot([lo, lo], [y - 0.15, y + 0.15], color="#14213D", lw=0.8)
            ax.plot([hi, hi], [y - 0.15, y + 0.15], color="#14213D", lw=0.8)
            top = max(top, hi)
        ax.text((hi if lo is not None else v) + 0.02 * max(vals), y, f"{v:.3f}", va="center", fontsize=7)
    vals = [top]
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("7 wt% test nRMSE (lower is better)")
    ax.set_xlim(0, max(vals) * 1.22)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_test_errors.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- Fig. 2: validation score vs 7 wt% test, 17 families x 3 input sets ----------
# From analysis/screen_17_families.py (selection = mean of Scheme A and B, test nRMSE).
scr = pd.read_csv(Path(__file__).resolve().parent / "analysis" / "screen_17_families.csv")
style = {"linear": (BLUE, "Linear (7 families)"),
         "kernel": (ORANGE, "Kernel and GP (5 families)"),
         "tree": (GREY, "Trees and neighbours (5 families)")}
fig, ax = plt.subplots(figsize=(3.4, 3.3))
for key, (col, lab) in style.items():
    d = scr[scr.Kind == key]
    ax.scatter(d.Selection, d.Test, s=14, color=col, alpha=0.85, label=lab, linewidths=0)
ax.scatter([1.376 * 0.5 + 0.5878 * 0.5], [0.533], s=60, facecolors="none", edgecolors="#14213D",
           linewidths=1.0, label="M4 ridge + DFT")
ax.scatter([0.548], [0.529], marker="s", s=22, color="#14213D", label="M5 pooled ridge (nested)")
ax.scatter([0.406], [0.495], marker="D", s=22, color="#14213D", label="Multiplicative (nested)")
ax.set_xlabel("Validation score, mean of Schemes A and B")
ax.set_ylabel("7 wt% test nRMSE")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2,
          columnspacing=0.8, handletextpad=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_val_vs_test.png", dpi=300)
plt.close(fig)

# Fig. 2 (fig_mech_curves.png, predicted mechanical curves) is shipped ready-made in figures/.
print("figures written to", OUT)
