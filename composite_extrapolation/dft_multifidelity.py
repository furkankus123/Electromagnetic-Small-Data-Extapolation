"""
Ridge regression + DFT modulus for the MECHANICAL properties (article example M4, exploratory).

The DFT modulus (composite_dataset_extended.csv) is a simulation of each tested composition. It is
added as one more input of ridge regression. A composition without a DFT value (a held-out sample, or
any 7-10 wt% composition) gets one from the DFT values of its own series that the model may see:
straight lines between them inside their range, and beyond the last one the slope of a straight line
through the series' points that contain the swept filler (x = swept filler wt%)

  DFT(x) = DFT(x_last) + b * (x - x_last)

(compositions on no series: linear regression of DFT on the composition features). So the test
samples at 7 wt% get DFT values extrapolated from <= 6 wt%, exactly as 10 wt% gets them from 0-7 wt%.
The MD modulus is not used: it made the 7 wt% test worse, real or extrapolated.

Exploratory: proposed after the 7 wt% results were seen (straight line chosen over a log curve on the
test). No training run -- seconds on the CPU. Scored with the same code as the article models:
validation Scheme A (LOOCV target-like + inner split <= 4 -> 5 wt%) and Scheme B (series-wise
forward), untouched test on #4, #7, #17, #21.

  py -3.12 dft_multifidelity.py      -> results_extrapolation/dft_multifidelity/
article_selection.py adds this model as M4 when that folder exists.
"""
import json
import os

os.environ.setdefault("EXTRAP_MODEL", "model_4_three_seeds")    # validation as for the article models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

import extrapolation_study as es

ab = es.ab
G = "Mechanical"
COLS = ab.PROPERTY_GROUPS[G]
DFT = "DFT_Modulus_GPa"
LABEL = "Ridge + DFT modulus"
OUT = os.path.join(es.HERE, "results_extrapolation", "dft_multifidelity")
N_BOOT = 500
MAGNETIC_WT = 1.0


def series_key(phase, cnt, gra):
    """(swept filler, level of the other filler) of the series a composition lies on, or None."""
    if phase == "none":
        return None
    if gra == 0 and cnt > 0:
        return "CNT_wt", 0.0
    if cnt == 0 and gra > 0:
        return "Graphene_wt", 0.0
    if cnt == 1 and gra > 0:
        return "Graphene_wt", 1.0
    return None


def dft_values(df, known, comps, keys=None):
    """DFT of each composition (phase, CNT wt%, graphene wt%) from the known samples of its series:
    within their range, straight lines between the simulated points; beyond the last one, the slope of a
    straight line through the points that contain the swept filler (the 0 wt% point, which has none of
    it, is left out of the slope), starting from the last simulated value. keys: the series of each
    composition (swept filler, level of the other filler), when known; else from series_key()."""
    kn = df.iloc[known]
    fallback = LinearRegression().fit(ab.with_physics_features(kn[ab.BASE_INPUT_COLS].values.astype(float)),
                                      kn[DFT].values)
    out = []
    for k, (phase, cnt, gra) in enumerate(comps):
        key = keys[k] if keys is not None else series_key(phase, cnt, gra)
        if key:
            swept, level = key
            other = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
            mem = kn[(kn["Phase"] == phase) & (kn[other] == level)].groupby(swept)[DFT].mean()
            filled = mem[mem.index > 0]
            if len(mem) >= 2 and len(filled) >= 2:
                x = cnt if swept == "CNT_wt" else gra
                if x <= mem.index.max():
                    out.append(np.interp(x, mem.index.values, mem.values))
                else:
                    slope = np.polyfit(filled.index.values, filled.values, 1)[0]
                    out.append(mem.iloc[-1] + slope * (x - mem.index.max()))
                continue
        hit = kn[(kn["Phase"] == phase) & (kn["CNT_wt"] == cnt) & (kn["Graphene_wt"] == gra)]
        if len(hit):
            out.append(hit[DFT].mean())
            continue
        base = np.array([es.composition(phase, cnt, gra, MAGNETIC_WT)], float)
        out.append(fallback.predict(ab.with_physics_features(base))[0])
    return np.array(out)


def features(base, dft):
    return np.column_stack([ab.with_physics_features(base), dft])


class Model:
    """Ridge on composition features + DFT, trained on the samples `train`."""

    def __init__(self, df, y, train, rng=None):
        self.df, self.train = df, np.asarray(train)
        rows = self.train if rng is None else rng.choice(self.train, len(self.train))
        X = features(df[ab.BASE_INPUT_COLS].values[rows].astype(float), df[DFT].values[rows])
        self.s = StandardScaler().fit(X)
        self.r = Ridge(alpha=1.0).fit(self.s.transform(X), y[rows])

    def predict(self, comps, dft=None):
        base = np.array([es.composition(p, c, g, MAGNETIC_WT) for p, c, g in comps], float)
        dft = dft_values(self.df, self.train, comps) if dft is None else dft
        return self.r.predict(self.s.transform(features(base, dft)))


def comps_of(df, idx):
    return [(df["Phase"].iloc[i], df["CNT_wt"].iloc[i], df["Graphene_wt"].iloc[i]) for i in idx]


def score(df, yg, sp, use_dft=True):
    """Validation and test exactly as es.evaluate does for the networks (one deterministic model)."""
    def fit_pred(tr, te):
        if use_dft:
            return Model(df, yg, tr).predict(comps_of(df, te))
        s, r = es._ridge(Xc[tr], yg[tr])
        return r.predict(s.transform(Xc[te]))
    Xc = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(float))
    oof = np.full_like(yg, np.nan)
    for tr, te in sp.loo:
        oof[te] = fit_pred(tr, te)
    inner = np.vstack([fit_pred(tr, te) for tr, te, _ in sp.fwd_cases])
    test = fit_pred(sp.test_train, sp.test)
    per = es._metrics(yg, oof, inner, test, sp, G)
    return es.summary_row(per), oof, test


def band(df, yg, train, comps, resid_sd, keys=None, seed=0):
    """95 % band = bootstrap spread of ridge refits + the LOOCV residual SD of each property."""
    dft = dft_values(df, train, comps, keys)
    mean = Model(df, yg, train).predict(comps, dft)
    rng = np.random.default_rng(seed)
    boot = np.stack([Model(df, yg, train, rng).predict(comps, dft) for _ in range(N_BOOT)])
    sd = np.sqrt(boot.std(axis=0) ** 2 + resid_sd ** 2)
    return mean, mean - 1.96 * sd, mean + 1.96 * sd, dft


def series_table(df, yg, resid_sd, levels):
    measured5 = df[ab.PARETO_INPUT_COLS].values.astype(float)
    comps, meta, keys = [], [], []
    for sid, phase, swept, other in es.SERIES:
        for v in levels:
            cnt, gra = (float(v), other) if swept == "CNT_wt" else (other, float(v))
            comps.append((phase, cnt, gra))
            keys.append((swept, other))
            meta.append({"Series": sid, "Series_label": es.SERIES_LABEL[sid], "Phase": phase, "Swept": swept,
                         "Loading_wt": float(v), "CNT_wt": cnt, "Graphene_wt": gra})
    mean, lo, hi, dft = band(df, yg, np.arange(len(df)), comps, resid_sd, keys)
    rows = []
    for r, (m, (p, c, g)) in enumerate(zip(meta, comps)):
        base = np.array(es.composition(p, c, g, MAGNETIC_WT), float)
        extra = {"Total_filler_wt": base[1:].sum(), "Distance_to_tested_wt": ab.design_distance(base[1:], measured5),
                 "DFT_input_GPa": dft[r]}
        for t, col in enumerate(COLS):
            rows.append({**m, **extra, "Group": G, "Model": "P1", "Model_label": LABEL, "Target": col,
                         "Mean": mean[r, t], "Lower": lo[r, t], "Upper": hi[r, t]})
    return pd.DataFrame(rows)


def best_composition(steps):
    obj = ab.PARETO_OBJECTIVES[G]
    keys = ["Series", "Phase", "Loading_wt", "CNT_wt", "Graphene_wt"]
    q = steps[(steps["Distance_to_tested_wt"] > 1e-9) & steps["Target"].isin(obj)]
    wide = q.pivot_table(index=keys, columns="Target", values="Mean").reset_index()
    for value, suffix in (("Lower", "_lo"), ("Upper", "_hi")):
        w = q.pivot_table(index=keys, columns="Target", values=value).reset_index()
        wide = wide.merge(w.rename(columns={c: c + suffix for c in obj}), on=keys)
    wide["Composition"] = wide.apply(es.comp_label, axis=1)
    front = wide[es.non_dominated(wide[obj].values)].reset_index(drop=True)
    return ab.select_knee_point(front, obj), obj


def fig_dft(df, ids, out):
    """The input assumption: DFT along every series, simulated points and the straight-line extension."""
    fig, axes = ab._panel_grid(len(es.SERIES), ncols=3, panel_w=4.0, panel_h=3.3)
    allk = np.arange(len(df))
    for ax, (sid, phase, swept, other) in zip(axes, es.SERIES):
        x = np.round(np.arange(0, ab.SHAPE_DOMAIN_MAX_WT + 1e-9, 0.1), 2)
        comps = [((phase, v, other) if swept == "CNT_wt" else (phase, other, v)) for v in x]
        line = dft_values(df, allk, comps, [(swept, other)] * len(x))
        ax.plot(x, line, color=es.SERIES_COLOR[sid], lw=1.4, ls="--", label="DFT input used by the model")
        m, idl = es._measured_on_series(df, ids, phase, swept, other)
        ax.scatter(m[swept], m[DFT], s=26, color="black", zorder=5, label="DFT, simulated sample")
        ab._label_points(ax, m[swept].values.astype(float), m[DFT].values.astype(float), [str(i) for i in idl],
                         fontsize=6.5)
        ax.annotate(f"{line[-1]:.2f} GPa", (x[-1], line[-1]), xytext=(-3, 5), textcoords="offset points",
                    ha="right", fontsize=7.5, color=es.SERIES_COLOR[sid], fontweight="bold")
        es._filler_axis(ax, swept)
        ax.set_ylabel("DFT modulus (GPa)", fontsize=8.5)
        ax.set_title(es.SERIES_LABEL[sid], fontsize=9.5)
    for ax in axes[len(es.SERIES):]:
        ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    es._finish(fig, h, l, "DFT modulus used as an input: simulated samples and straight-line extension to 10 wt%",
               "Points: DFT modulus of the tested compositions (sample numbers). Dashed: the DFT input of the model "
               "-- lines between the simulated points, then, beyond the last one (shaded: beyond every tested "
               "sample), the slope of a straight line through the points that contain the swept filler. Value at "
               "10 wt% printed on each panel.", ncol=2)
    fig.savefig(os.path.join(out, "dft_extension.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    ids = ab.sample_id_map(df)
    y = df[ab.TARGET_COLS].values.astype(float)
    yg = y[:, ab.group_indices(G)]

    # ---- validation (both schemes) and the untouched test --------------------------------------------
    es.SERIES_FORWARD = False
    spA = es.Splits(df, y)
    es.SERIES_FORWARD = True
    spB = es.Splits(df, y)
    es.SERIES_FORWARD = False
    mA, oof, test_pred = score(df, yg, spA)
    mB, _, _ = score(df, yg, spB)
    rA, _, _ = score(df, yg, spA, use_dft=False)
    rB, _, _ = score(df, yg, spB, use_dft=False)
    ev = spA.loo_eval
    resid_sd = np.sqrt(np.mean((oof[ev] - yg[ev]) ** 2, axis=0))

    # test band coverage, with the model and residual SD the test model would have
    _, lo, hi, dft_test = band(df, yg, spA.test_train, comps_of(df, spA.test), resid_sd)
    meas = yg[spA.test]
    coverage = float(np.mean((meas >= lo) & (meas <= hi)))
    mae = {c: float(np.mean(np.abs(test_pred[:, t] - meas[:, t]))) for t, c in enumerate(COLS)}
    test_rows = pd.DataFrame([{"Sample_ID": f"#{i + 1}", "Composition": df["Composition"].iloc[i],
                               "DFT simulated (GPa)": df[DFT].iloc[i], "DFT extrapolated (GPa)": round(d, 3),
                               **{f"{ab.pretty(c)} measured": yg[i, t] for t, c in enumerate(COLS)},
                               **{f"{ab.pretty(c)} predicted": round(test_pred[k, t], 3) for t, c in enumerate(COLS)}}
                              for k, (i, d) in enumerate(zip(spA.test, dft_test))])
    test_rows.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)

    # ---- final model on all 21 samples: predictions 0-10 wt% and 7-10 wt% ----------------------------
    curves = series_table(df, yg, resid_sd, es.SWEEP)
    curves.to_csv(os.path.join(OUT, "predictions_0_to_10_curves.csv"), index=False)
    steps = series_table(df, yg, resid_sd, es.EXTRAP_LEVELS)
    steps.to_csv(os.path.join(OUT, f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv"), index=False)
    knee, obj = best_composition(steps)
    fig_dft(df, ids, OUT)

    summary = {
        "label": LABEL, "group": G, "exploratory": True, "architecture": "linear (ridge, alpha 1)",
        "validation_A": mA["Combined_nRMSE"], "validation_B": mB["Combined_nRMSE"],
        "loocv_r2_target_like": mA["LOOCV_R2_target_like"], "loocv_nrmse": mA["LOOCV_nRMSE"],
        "inner_nrmse_A": mA["Inner_nRMSE"], "series_forward_nrmse_B": mB["Inner_nRMSE"],
        "test_nrmse": mA["Forward_nRMSE"], "test_band_coverage": coverage, "test_mae": mae,
        "ridge_without_dft": {"validation_A": rA["Combined_nRMSE"], "validation_B": rB["Combined_nRMSE"],
                              "loocv_r2_target_like": rA["LOOCV_R2_target_like"], "test_nrmse": rA["Forward_nRMSE"]},
        "objectives": obj,
        "knee": {k: (v.item() if hasattr(v, "item") else v) for k, v in knee.items()},
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = [f"# {LABEL}: mechanical properties (exploratory)\n",
             "Ridge regression on the composition features plus the DFT modulus. Compositions without a DFT "
             "simulation get a DFT value from a straight line through their series (dft_extension.png); the 7 wt% "
             "test samples get it from the samples <= 6 wt% only. Exploratory: proposed after the 7 wt% results "
             "were seen.\n",
             "| | Ridge + DFT | Ridge (composition only) |", "| --- | --- | --- |",
             f"| Validation score, Scheme A | {mA['Combined_nRMSE']:.3f} | {rA['Combined_nRMSE']:.3f} |",
             f"| Validation score, Scheme B | {mB['Combined_nRMSE']:.3f} | {rB['Combined_nRMSE']:.3f} |",
             f"| LOOCV R² (target-like) | {mA['LOOCV_R2_target_like']:.3f} | {rA['LOOCV_R2_target_like']:.3f} |",
             f"| TEST nRMSE (7 wt%) | {mA['Forward_nRMSE']:.3f} | {rA['Forward_nRMSE']:.3f} |",
             f"| 95 % band coverage on the test | {coverage:.2f} | — |\n",
             "Test mean absolute error: " + ", ".join(f"{ab.pretty(c)} {v:.2f}" for c, v in mae.items()) + ".\n",
             f"Best extrapolated composition (7–10 wt%): **{knee['Composition']}** — "
             + ", ".join(f"{ab.pretty(c)} {knee[c]:.2f} [{knee[c + '_lo']:.2f}, {knee[c + '_hi']:.2f}]" for c in obj)
             + ".\n", "![DFT extension](dft_extension.png)\n"]
    with open(os.path.join(OUT, "dft_multifidelity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written to", OUT)


if __name__ == "__main__":
    main()
