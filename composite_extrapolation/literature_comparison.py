"""
Mechanical properties of our samples and of our 7-10 wt% predictions compared with published
epoxy/CNT and epoxy/graphene data (values extracted from the papers; see LITERATURE below).

Every series is shown RELATIVE TO ITS OWN UNFILLED MATERIAL (property / value without carbon
filler; Tg as a change in degC), because every study uses a different epoxy, curing and test.
Ours: unfilled = Epoxy-1Fe (sample #1). Predictions: model 5 (linear + network, main) and
model 8 (Halpin-Tsai + network, upper estimate), Pair 1, along Fe + CNT and Fe + graphene.

  py -3.12 literature_comparison.py   -> results_extrapolation/literature_comparison/
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_extrapolation")
OUT = os.path.join(RES, "literature_comparison")

# phr -> wt%: x phr in 100 parts resin = 100 x / (100 + x)
PHR = lambda x: 100 * x / (100 + x)

LITERATURE = [
    # (property, label, filler kind, [(wt%, value)], unit, note, citation)
    ("modulus", "Patsidis 2014: exfoliated graphite NP, flexural", "graphene",
     [(0, 1.59), (PHR(3), 2.20), (PHR(5), 2.49), (PHR(7), 2.49), (PHR(10), 2.59)], "GPa",
     "neat value read from Fig. 3; others also in MaterialsMine",
     "Patsidis, Kalaitzidou, Psarras, J. Therm. Anal. Calorim. 116 (2014), doi:10.1007/s10973-014-3704-8"),
    ("modulus", "Prolongo 2015: graphene NP, tensile", "graphene",
     [(0, 2.50), (1, 2.74), (5, 3.20)], "GPa", "Table 4",
     "Prolongo et al., J. Therm. Anal. Calorim. (2015), 'Influence of graphene nanoplatelets on curing and "
     "mechanical properties of graphene/epoxy nanocomposites'"),
    ("modulus", "Graphite flakes (IOP): flexural", "graphene",
     [(0, 1.110), (2, 1.523), (4, 2.578), (6, 2.175)], "GPa", "Table 1",
     "'The effect of graphite flakes (GFs) and hybrid graphene nanoplatelets (GNPs) particles to the "
     "mechanical properties of epoxy composites', IOP Conf. Ser.: Mater. Sci. Eng."),
    ("modulus", "Graphite flakes + graphene NP (IOP): flexural", "graphene",
     [(0, 1.110), (2, 1.410), (4, 1.573), (6, 1.367)], "GPa", "Table 1", "same as above"),
    ("modulus", "Singh 2013: MWCNT, tensile (high loading)", "CNT",
     [(0, 1.99), (4.2, 2.50), (15.1, 3.04), (20.4, 3.20)], "GPa", "text + Fig. 3a (4.2 and 15.1 wt% read off)",
     "Singh et al., J. Nanopart. Res. 15 (2013) 1554, doi:10.1007/s11051-013-1554-0"),
    ("modulus", "Allaoui 2002: MWCNT, tensile (soft epoxy, 0.12 GPa)", "CNT",
     [(0, 0.118), (1, 0.236), (4, 0.465)], "GPa", "Table 1; very soft matrix exaggerates the gain",
     "Allaoui, Bai, Cheng, Bai, Compos. Sci. Technol. 62 (2002) 1993-1998"),
    ("impact", "Graphite flakes (IOP): Charpy", "graphene",
     [(0, 10.29), (2, 19.53), (4, 28.65), (6, 17.13)], "J/m", "Table 2", "same IOP paper"),
    ("impact", "Graphite flakes + graphene NP (IOP): Charpy", "graphene",
     [(0, 10.29), (2, 11.25), (4, 12.42), (6, 11.13)], "J/m", "Table 2", "same IOP paper"),
    ("tg", "Patsidis 2014: exfoliated graphite NP (DSC)", "graphene",
     [(0, 118.0), (PHR(3), 118.5), (PHR(5), 118.0), (PHR(7), 119.0), (PHR(10), 118.5)], "°C", "Table 1",
     "Patsidis 2014"),
    ("tg", "Prolongo 2015: graphene NP (DSC, oven cured)", "graphene",
     [(0, 162), (1, 162), (5, 158)], "°C", "Table 2", "Prolongo 2015"),
]
OURS = {"modulus": "ElasticModulus_GPa", "impact": "ImpactEnergy_kJm2", "tg": "Tg_C"}
TITLE = {"modulus": "Stiffness (elastic or flexural modulus)", "impact": "Impact energy",
         "tg": "Glass transition temperature"}
YLAB = {"modulus": "Modulus ÷ modulus without carbon filler", "impact": "Impact energy ÷ value without carbon filler",
        "tg": "Tg change vs. no carbon filler (°C)"}
SERIES = {"Fe-xCNT": ("CNT_wt", "Graphene_wt", "CNT"), "Fe-xGraphene": ("Graphene_wt", "CNT_wt", "graphene")}
KIND_COLOR = {"CNT": "#2a7f8f", "graphene": "#d6872b"}
LIT_MARK = ["s", "^", "v", "D", "P", "X"]


def run_of(name):
    """Run folder of a model: from the queue state (the current training), else the newest folder."""
    import json
    try:
        with open(os.path.join(RES, "queue_state.json"), encoding="utf-8") as f:
            st = json.load(f).get(name, {})
        if st.get("status") == "done" and os.path.isdir(st.get("run", "")):
            return st["run"]
    except (OSError, ValueError):
        pass
    g = sorted(glob.glob(os.path.join(RES, name + "_*")), key=os.path.getmtime)
    return g[-1] if g else None


def rel(prop, base, v):
    return v - base if prop == "tg" else v / base


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(HERE, "composite_dataset_extended.csv"))
    fe = df[(df["Fe_wt"] == 1)]
    base_row = fe[(fe["CNT_wt"] == 0) & (fe["Graphene_wt"] == 0)].iloc[0]
    preds = {}
    for name, label in (("model_5_mech_linear_skip", "model 5 (linear + network)"),
                        ("model_8_mech_halpin_tsai", "model 8 (Halpin–Tsai + network)")):
        rd = run_of(name)
        if rd:
            s = pd.read_csv(os.path.join(rd, "predictions_7_to_10_every_0.5wt.csv"))
            preds[label] = s[s["Model"] == "P1"]

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 8.2))
    for ax, prop in zip(axes, ["modulus", "impact", "tg"]):
        col = OURS[prop]
        base = base_row[col]
        ax.axvspan(7, 10, color="0.94", zorder=0)
        # literature
        k = 0
        for p_, lab, kind, pts, unit, note, cite in LITERATURE:
            if p_ != prop:
                continue
            x = np.array([a for a, _ in pts])
            v = np.array([b for _, b in pts])
            y = rel(prop, v[0], v)
            ax.plot(x, y, "--", marker=LIT_MARK[k % 6], ms=6, lw=1.1, color=KIND_COLOR[kind], alpha=0.75,
                    mfc="white", label=f"{lab}")
            k += 1
            for a, b, c in zip(x, v, y):
                rows.append({"Property": TITLE[prop], "Source": lab, "Filler": kind, "wt%": round(a, 2),
                             "Value": b, "Unit": unit, "Relative to unfilled": round(c, 3), "Where": note})
        # ours, measured
        for sid, (sw, other, kind) in SERIES.items():
            m = fe[fe[other] == 0].sort_values(sw)
            x, v = m[sw].values, m[col].values
            ax.plot(x, rel(prop, base, v), "-o", color=KIND_COLOR[kind], lw=2.2, ms=7, mec="black", mew=0.6,
                    zorder=5, label=f"Ours, measured: Fe 1 wt% + {kind}")
            for a, b in zip(x, v):
                rows.append({"Property": TITLE[prop], "Source": f"Ours, measured (Fe + {kind})", "Filler": kind,
                             "wt%": a, "Value": b, "Unit": "", "Relative to unfilled": round(rel(prop, base, b), 3),
                             "Where": "composite_dataset_extended.csv"})
            # ours, predicted 7-10 wt%
            for (mlab, s), ls in zip(preds.items(), ["-", ":"]):
                q = s[(s["Series"] == sid) & (s["Target"] == col)].sort_values("Loading_wt")
                ax.plot(q["Loading_wt"], rel(prop, base, q["Mean"].values), ls, color=KIND_COLOR[kind], lw=2.0,
                        zorder=4, label=f"Ours, predicted 7–10 wt%: {mlab}, {kind}")
                end = q.iloc[-1]
                rows.append({"Property": TITLE[prop], "Source": f"Ours, predicted, {mlab} (Fe + {kind})",
                             "Filler": kind, "wt%": 10.0, "Value": round(end["Mean"], 3), "Unit": "",
                             "Relative to unfilled": round(rel(prop, base, end["Mean"]), 3),
                             "Where": "predictions_7_to_10_every_0.5wt.csv"})
        ax.axhline(0 if prop == "tg" else 1, color="0.5", lw=0.8)
        ax.set_xlim(-0.3, 21 if prop == "modulus" else 10.3)
        ax.set_xlabel("Carbon filler content (wt%)")
        ax.set_ylabel(YLAB[prop])
        ax.set_title(TITLE[prop], fontsize=11)
        ax.grid(color="0.92", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=7.4, frameon=False, ncol=1)
    fig.suptitle("Our epoxy + Fe + CNT/graphene samples and 7–10 wt% predictions vs. published epoxy/carbon data "
                 "(each relative to its own unfilled material)", fontsize=12)
    fig.text(0.5, 0.005, "Teal = CNT, orange = graphene/graphite. Thick solid lines with dots: our measured samples; "
             "solid/dotted lines in the grey band: our predictions (model 5 / model 8). Dashed lines with open "
             "markers: published studies (different epoxies, curing and tests).", ha="center", fontsize=7.5,
             color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT, "mechanical_vs_literature.png"), dpi=200)
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "mechanical_vs_literature.csv"), index=False)
    with open(os.path.join(OUT, "sources.md"), "w", encoding="utf-8") as f:
        f.write("# Literature values used\n\n")
        for p_, lab, kind, pts, unit, note, cite in LITERATURE:
            f.write(f"- **{lab}** ({unit}; {note}): " + ", ".join(f"{a:.1f} wt% → {b}" for a, b in pts)
                    + f". {cite}\n")
    print("written to", OUT)


# ---------------------------------------------------------------------------
# Electromagnetic: total shielding effectiveness (dB) in the X-band, read at ~10 GHz.
# Our S21 attenuation is compared with it (closest equivalent of total shielding).
# ---------------------------------------------------------------------------
EM_LIT = [
    ("Liang 2009: graphene/epoxy", "graphene",
     [(0.1, 2.1), (0.5, 3.2), (1, 3.5), (3, 8.1), (5, 8.1), (7, 12.6), (10, 15.8), (15, 20.6)],
     "Fig. 5 at 10 GHz; thickness not stated", "Liang et al., Carbon 47 (2009) 922-925"),
    ("Huang 2007: long SWCNT/epoxy, 2 mm", "CNT",
     [(0.01, 1.8), (0.1, 2.2), (0.5, 4.4), (1, 6.7), (3, 10.6), (5, 13.1), (7, 15.2), (10, 16.3), (15, 24.6)],
     "Fig. 4a at 10 GHz", "Huang et al., Carbon 45 (2007) 1614-1621"),
    ("Huang 2007: annealed SWCNT/epoxy, 2 mm", "CNT",
     [(1, 5.7), (3, 9.8), (5, 11.6), (7, 13.2), (10, 15.9), (15, 21.0)], "Fig. 4a at 10 GHz", "Huang 2007"),
    ("Huang 2007: short SWCNT/epoxy, 2 mm", "CNT",
     [(1, 5.0), (3, 9.4), (5, 10.7), (7, 11.6), (10, 13.5), (15, 16.2)], "Fig. 4a at 10 GHz", "Huang 2007"),
    ("Singh 2013: MWCNT (with Fe catalyst)/epoxy, 0.35 mm", "CNT",
     [(0, 0.3), (4.2, 10.2), (15.1, 15.9), (20.4, 18.1)], "text + Fig. 7a at 10 GHz",
     "Singh et al., J. Nanopart. Res. 15 (2013) 1554"),
]


def _em_predictions(df):
    """Our 7-10 wt% S21 predictions: ridge regression (refit here), plain Gaussian process and percolation
    curve (model 13)."""
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("ablation", os.path.join(HERE, "pytorch_ablation_study.py"))
    ab = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ablation", ab)
    spec.loader.exec_module(ab)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(float))
    y = df["Attenuation_S21_dB"].values
    s = StandardScaler().fit(X)
    r = Ridge(alpha=1.0).fit(s.transform(X), y)
    out = {}
    lv = np.arange(7, 10.01, 0.5)
    for sid, (sw, other, kind) in SERIES.items():
        rows = []
        for v in lv:
            row = dict.fromkeys(ab.BASE_INPUT_COLS, 0.0)
            row["Fe_wt"], row[sw] = 1.0, v
            row["Epoxy_wt"] = 100 - 1 - v
            rows.append([row[c] for c in ab.BASE_INPUT_COLS])
        out[("ridge regression", sid)] = (lv, r.predict(s.transform(ab.with_physics_features(np.array(rows)))))
    g = run_of("model_13_gp_physics")
    if g:
        st = pd.read_csv(os.path.join(g, "predictions_7_to_10_every_0.5wt.csv"))
        ex = pd.read_csv(os.path.join(g, "predictions_extra_ranks.csv"))
        ex = ex[ex["Kind"] == "steps"]
        for lab, src, mid in (("plain Gaussian process", st, "P2"), ("percolation curve", ex, "P3")):
            for sid in SERIES:
                q = src[(src["Model"] == mid) & (src["Series"] == sid) & (src["Target"] == "Attenuation_S21_dB")]
                q = q.sort_values("Loading_wt")
                out[(lab, sid)] = (q["Loading_wt"].values, q["Mean"].values)
    return out


def em_figure():
    df = pd.read_csv(os.path.join(HERE, "composite_dataset_extended.csv"))
    fe = df[df["Fe_wt"] == 1]
    preds = _em_predictions(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    rows = []
    for ax, norm in zip(axes, (False, True)):
        ax.axvspan(7, 10, color="0.94", zorder=0)
        for k, (lab, kind, pts, note, cite) in enumerate(EM_LIT):
            x = np.array([a for a, _ in pts])
            v = np.array([b for _, b in pts])
            ref = np.interp(5.0, x, v) if norm else 1.0
            ax.plot(x, v / ref, "--", marker=LIT_MARK[k % 6], ms=6, lw=1.1, color=KIND_COLOR[kind], alpha=0.75,
                    mfc="white", label=lab)
            if not norm:
                rows += [{"Source": lab, "Filler": kind, "wt%": a, "Total shielding (dB)": b, "Where": note,
                          "Citation": cite} for a, b in pts]
        for sid, (sw, other, kind) in SERIES.items():
            m = fe[fe[other] == 0].sort_values(sw)
            ref = float(m[m[sw] == 5]["Attenuation_S21_dB"].iloc[0]) if norm else 1.0
            ax.plot(m[sw], m["Attenuation_S21_dB"] / ref, "-o", color=KIND_COLOR[kind], lw=2.2, ms=7, mec="black",
                    mew=0.6, zorder=5, label=f"Ours, measured S21: Fe 1 wt% + {kind}")
            for (plab, psid), (px, py) in preds.items():
                if psid != sid:
                    continue
                ls = {"ridge regression": "-", "plain Gaussian process": "--", "percolation curve": ":"}[plab]
                ax.plot(px, py / ref, ls, color=KIND_COLOR[kind], lw=2.0, zorder=4,
                        label=f"Ours, predicted 7–10 wt%: {plab}, {kind}")
        if not norm:
            s8 = df[(df["Fe_wt"] + df["FeMnSi_wt"] + df["FeNiCo_wt"] == 0) & (df["CNT_wt"] + df["Graphene_wt"] > 0)]
            ax.scatter(s8["CNT_wt"] + s8["Graphene_wt"], s8["Attenuation_S21_dB"], marker="*", s=220, color="0.3",
                       edgecolor="black", zorder=6, label="Ours #8: 1 CNT + 1 graphene, NO magnetic phase")
        ax.set_xlim(-0.3, 21)
        ax.set_xlabel("Carbon filler content (wt%)")
        ax.set_ylabel("Shielding ÷ value at 5 wt% of the same series" if norm else
                      "Total shielding / S21 attenuation (dB)")
        ax.set_title("Growth beyond 5 wt% (each series ÷ its own value at 5 wt%)" if norm else
                     "Absolute values (thickness differs between studies)", fontsize=11)
        if norm:
            ax.axhline(1, color="0.5", lw=0.8)
        ax.grid(color="0.92", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.4, frameon=False, ncol=1)
    fig.suptitle("Electromagnetic shielding: our epoxy + Fe + CNT/graphene vs. published epoxy/carbon composites "
                 "(X-band, ~10 GHz)", fontsize=12)
    fig.text(0.5, 0.005, "Teal = CNT, orange = graphene. Literature: total shielding effectiveness; ours: S21 "
             "attenuation. Grey band: beyond our tested range. Singh's MWCNTs contain ~10 wt% Fe catalyst. "
             "Singh at 4.2 wt% is interpolated to 5 wt% for the right panel.", ha="center", fontsize=7.5, color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT, "electromagnetic_vs_literature.png"), dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "electromagnetic_literature_values.csv"), index=False)


if __name__ == "__main__":
    main()
    em_figure()
    print("electromagnetic figure written")
