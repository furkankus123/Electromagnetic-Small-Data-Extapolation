"""Fig. 2 (mechanical predictions along Fe 1 wt% + CNT 1 wt% + graphene) with the paper's
model names M1-M4, from the saved 0-10 wt% prediction curves of each run. CPU only, no retraining."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "composite_extrapolation" / "results_extrapolation"
DATA = HERE.parent / "composite_extrapolation" / "composite_dataset_extended.csv"
SERIES = "Fe-1CNT-xGraphene"
MODELS = [  # (label, run folder, colour, line style, draw band)
    ("M1 plain NN", "model_4_three_seeds_2026-10-24_02-52-23", "#257de0", "-", True),
    ("M2 linear path + NN", "model_5_mech_linear_skip_2026-10-24_07-07-00", "#f47230", "--", True),
    ("M3 Halpin–Tsai + NN", "model_8_mech_halpin_tsai_2026-10-24_10-13-19", "#00b894", "-.", True),
    ("M4 ridge + DFT", "dft_multifidelity", "#f2a600", ":", False),
]
TARGETS = [("ElasticModulus_GPa", "$E$ (GPa)"), ("ImpactEnergy_kJm2", "Impact (kJ/m$^2$)"),
           ("StorageModulus_GPa", "$E'$ (GPa)"), ("LossModulus_MPa", "$E''$ (MPa)"), ("Tg_C", "$T_g$ (°C)")]

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
data = pd.read_csv(DATA)
meas = data[(data.Fe_wt == 1) & (data.CNT_wt == 1)].sort_values("Graphene_wt")

fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.75))
for ax, (col, ylabel) in zip(axes, TARGETS):
    ax.axvspan(7, 10, color="0.92", lw=0, zorder=0)
    for label, run, c, ls, band in MODELS:
        q = pd.read_csv(RES / run / "predictions_0_to_10_curves.csv")
        q = q[(q.Series == SERIES) & (q.Group == "Mechanical") & (q.Model == "P1") & (q.Target == col)]
        q = q.sort_values("Loading_wt")
        if band:
            ax.fill_between(q.Loading_wt, q.Lower, q.Upper, color=c, alpha=0.12, lw=0)
        ax.plot(q.Loading_wt, q.Mean, ls, color=c, lw=1.4, label=label)
    ax.scatter(meas.Graphene_wt, meas[col], s=10, color="black", zorder=5, clip_on=False, label="Measured")
    ax.set_title(ylabel, fontsize=7, pad=3)
    ax.set_xlim(0, 10)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis="y", color="0.88", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, pad=1.5)
fig.supxlabel("Graphene (wt%)", fontsize=7, y=0.13)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, handlelength=2.4,
           bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(left=0.04, right=0.985, top=0.88, bottom=0.33, wspace=0.38)
fig.savefig(HERE / "figures" / "fig_mech_curves.png", dpi=300)
print("saved")
