"""
The models shown in the article: 3 electromagnetic and 3 mechanical examples
(model_configs.ARTICLE), side by side with the reference models, per property group.

  Electromagnetic: the three best activation x loss pairs of model 4, ranked by VALIDATION only.
  Mechanical:      Pair 1 of model 4 (plain network), model 5 (+ linear path) and model 8 (+ Halpin-Tsai
                   base curve): what each addition to the network changes. Model 8's test is exploratory.
  Reference:       ridge regression.

For every example: validation score, TEST error (the four 7 wt% samples, never used for any
selection) with its SD over 3 seeds, test error per property in real units, and the best
extrapolated composition (7-10 wt%) with its predicted values.

  py -3.12 article_selection.py --state results_extrapolation/queue_state.json
Writes results_extrapolation/article_selection/.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import extrapolation_study as es
from model_configs import ARTICLE, MODEL_CONFIGS

ab = es.ab
SHORT = {"model_4_three_seeds": "Model 4 (plain network)","model_5_mech_linear_skip": "Model 5 (linear + network)",
         "model_6_mech_per_property": "Model 6 (one network per property)",
         "model_7_mech_ridge_average": "Model 7 (network–ridge average)",
         "model_8_mech_halpin_tsai": "Model 8 (Halpin–Tsai + network)",
         "model_9_em_series_forward": "Model 9 (network)", "model_10_em_percolation": "Model 10 (percolation + network)",
         "model_11_mech_series_forward": "Model 11 (linear + network)",
         "model_12_mech_halpin_tsai": "Model 12 (Halpin–Tsai + network)",
         "model_13_gp_physics": "Model 13"}
COLORS = ["#2a7f8f", "#f28e2b", "#7b4fa0", "#5b8e3e"]
RIDGE = "Baseline: ridge regression"
DFT_DIR = os.path.join(es.HERE, "results_extrapolation", "dft_multifidelity")   # dft_multifidelity.py -> M4


def dft_example():
    """M4 (ridge + DFT modulus, mechanical) from dft_multifidelity.py, shaped like example(); None if not run."""
    f = os.path.join(DFT_DIR, "summary.json")
    if not os.path.isfile(f):
        return None
    with open(f, encoding="utf-8") as fh:
        s = json.load(fh)
    return {"name": "dft_multifidelity", "rank": 1, "run": DFT_DIR, "mid": "P1",
            "label": "Ridge regression + DFT modulus", "short": "Ridge + DFT modulus · linear",
            "arch": "linear (ridge)", "act": "—", "loss": "—", "exploratory": True,
            "val": s["validation_A"], "val_sd": np.nan, "r2_tl": s["loocv_r2_target_like"],
            "test": s["test_nrmse"], "test_sd": np.nan, "mae": s["test_mae"], "knee": s["knee"],
            "objectives": s["objectives"], "curves": pd.read_csv(os.path.join(DFT_DIR, "predictions_0_to_10_curves.csv"))}


def predictions(run_dir, mid, kind):
    """kind 'steps' (7-10 wt% every 0.5) or 'curves' (0-10 wt%) for pair P1/P2 or an extra rank."""
    if mid in ("P1", "P2"):
        f = (f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv" if kind == "steps"
             else "predictions_0_to_10_curves.csv")
        p = pd.read_csv(os.path.join(run_dir, f))
    else:
        p = pd.read_csv(os.path.join(run_dir, "predictions_extra_ranks.csv"))
        p = p[p["Kind"] == kind]
    return p[p["Model"] == mid]


def example(state, name, rank, g, y, sd21, df):
    run_dir = state[name]["run"]
    s1 = pd.read_csv(os.path.join(run_dir, "stage1_architecture_activation.csv"))
    s2 = pd.read_csv(os.path.join(run_dir, "stage2_every_function_pair.csv"))
    r = s2[(s2["Group"] == g) & (s2["Rank"] == rank)].iloc[0]
    arch = r["Architecture"] if "Architecture" in r.index and isinstance(r["Architecture"], str) else         s1[s1["Group"] == g].sort_values("Combined_nRMSE").iloc[0]["Architecture"]
    cols = ab.PROPERTY_GROUPS[g]
    log = pd.read_csv(os.path.join(run_dir, "validation_and_test_predictions.csv"))
    t = log[(log["Stage"] == 2) & (log["Group"] == g) & (log["Activation"] == r["Activation"])
            & (log["Loss"] == r["Loss"]) & (log["Split"] == "Test (7 wt%)")]
    t = t.groupby(["Sample_ID", "Target"], as_index=False)[["Measured", "Predicted"]].mean()
    mae = {c: float(np.mean(np.abs(q["Predicted"] - q["Measured"]))) for c, q in t.groupby("Target")}
    mid = f"P{rank}"
    steps = pd.read_csv(os.path.join(run_dir, f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv"))
    if mid not in ("P1", "P2"):          # best_compositions also needs the run's GP rows
        steps = pd.concat([steps, predictions(run_dir, mid, "steps").drop(columns="Kind")], ignore_index=True)
    steps = steps[steps["Distance_to_tested_wt"] > 1e-9]
    best = es.best_compositions(steps, ["Series", "Phase", "Loading_wt", "CNT_wt", "Graphene_wt"], [mid])[(mid, g)]
    k = best["knee"]
    return {"name": name, "rank": rank, "run": run_dir, "mid": mid,
            "label": f"{SHORT.get(name, name)}, pair {rank}: {r['Activation']} + {r['Loss']}",
            "short": f"{SHORT.get(name, name).split(' (')[0]} · {r['Activation']} + {r['Loss']}",
            "arch": arch, "act": r["Activation"], "loss": r["Loss"],
            "exploratory": bool(MODEL_CONFIGS.get(name, {}).get("exploratory_test")),
            "val": r["Combined_nRMSE"], "val_sd": r.get("Combined_nRMSE_SD", np.nan),
            "r2_tl": r.get("LOOCV_R2", np.nan), "test": r["Forward_nRMSE"], "test_sd": r.get("Forward_nRMSE_SD", np.nan),
            "mae": mae, "knee": k, "objectives": best["objectives"], "curves": predictions(run_dir, mid, "curves")}


def reference_ridge(state, g, sd21):
    run_dir = state["model_4_three_seeds"]["run"]
    f = pd.read_csv(os.path.join(run_dir, "forward_split_predictions.csv"))
    f = f[(f["Group"] == g) & (f["Model"] == RIDGE)]
    err = f.assign(E=f["Predicted"] - f["Measured"]).groupby("Target")["E"]
    nrmse = float(np.mean([np.sqrt(np.mean(e ** 2)) / sd21[c] for c, e in err]))
    return nrmse, {c: float(np.mean(np.abs(e))) for c, e in err}


def fig_test(examples, g, ridge, ref, out):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(examples))
    vals = [e["test"] for e in examples]
    sds = [0 if np.isnan(e["test_sd"]) else e["test_sd"] for e in examples]
    bars = ax.bar(x, vals, 0.55, color=COLORS[:len(examples)], edgecolor="black", lw=0.6, zorder=3)
    for b, e in zip(bars, examples):
        if e.get("exploratory"):
            b.set_hatch("//")
    ax.errorbar(x, vals, yerr=sds, fmt="none", ecolor="black", capsize=4, lw=0.9, zorder=4)
    for b, v, s in zip(bars, vals, sds):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.012 * max(vals), f"{v:.3f}" + (f" ± {s:.3f}" if s else ""), ha="center",
                va="bottom", fontsize=8, zorder=5, bbox=dict(fc="white", ec="none", pad=1.0))
    ax.axhline(ridge, color="0.35", ls="--", lw=1.2, zorder=2, label=f"Ridge regression: {ridge:.3f}")
    if ref is not None:
        ax.axhline(ref, color="#c0504d", ls=":", lw=1.4, zorder=2, label=f"Model 4 network (reference): {ref:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels([e["short"].replace(" · ", "\n") + ("\n(exploratory test)" if e.get("exploratory") else "")
                        for e in examples], fontsize=8.5)
    ax.set_ylabel("Test error, nRMSE (lower is better)")
    ax.set_ylim(0, max(vals + [ridge] + ([ref] if ref else [])) * 1.25)
    ab._clean_axes(ax, grid_axis="y")
    es._finish(fig, *ax.get_legend_handles_labels(),
               f"Article examples — test error on the four 7 wt% samples: {g.lower()} properties",
               "Test = trained on the samples ≤ 6 wt%, predicting #4, #7, #17, #21, which no selection step ever "
               "used; RMSE / SD of the 21 samples, averaged over the group's properties. Whiskers: SD over 3 "
               "training seeds." + (" Hatched: model designed after the 7 wt% results were seen (exploratory "
                                    "test, an optimistic estimate)." if any(e.get("exploratory") for e in examples)
                                   else ""), ncol=2)
    fig.savefig(os.path.join(out, f"test_error_{ab.group_tag(g)}.png"), dpi=200)
    plt.close(fig)


def fig_curves(examples, g, df, ids, out):
    """Each property along the series of the best extrapolated compositions: the three examples'
    curves 0-10 wt%, measured points, each example's best composition starred."""
    cols = ab.PROPERTY_GROUPS[g]
    series = pd.Series([e["knee"]["Series"] for e in examples]).mode()[0]
    sid, phase, swept, other = next(s for s in es.SERIES if s[0] == series)
    fig, axes = ab._panel_grid(len(cols), ncols=min(3, len(cols)), panel_w=4.3, panel_h=3.5)
    m, idl = es._measured_on_series(df, ids, phase, swept, other)
    for ax, col in zip(axes, cols):
        for e, c, ls in zip(examples, COLORS, ["-", "--", "-.", ":"]):
            q = e["curves"][(e["curves"]["Series"] == sid) & (e["curves"]["Target"] == col)].sort_values("Loading_wt")
            ax.fill_between(q["Loading_wt"], q["Lower"], q["Upper"], color=c, alpha=0.10, lw=0)
            ax.plot(q["Loading_wt"], q["Mean"], ls, color=c, lw=1.6, label=e["label"])
            if e["knee"]["Series"] == sid:
                p = q.iloc[(q["Loading_wt"] - e["knee"]["Loading_wt"]).abs().argmin()]
                ax.scatter([p["Loading_wt"]], [p["Mean"]], marker="*", s=170, color=c, edgecolor="black", lw=0.7,
                           zorder=6, clip_on=False)
        ax.scatter(m[swept], m[col], s=26, color="black", zorder=5, label="Measured sample")
        es._filler_axis(ax, swept)
        ax.set_ylabel(ab.pretty(col), fontsize=9)
        ax.set_title(ab.short(col), fontsize=10)
    for ax in axes[len(cols):]:
        ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    es._finish(fig, h, l, f"Article examples — predicted {g.lower()} properties along {es.SERIES_LABEL[sid]}",
               "Lines: ensemble means; bands: 95 %; stars: each example's best extrapolated composition (7–10 wt%). "
               "Shaded region: beyond every tested sample. Black points: measured samples "
               f"({', '.join('#' + str(i) for i in idl)}).", ncol=1)
    for ax, col in zip(axes, cols):
        ab._label_points(ax, m[swept].values.astype(float), m[col].values.astype(float), [str(i) for i in idl],
                         fontsize=6.5)
    fig.savefig(os.path.join(out, f"predictions_{ab.group_tag(g)}.png"), dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", default=os.path.join(es.HERE, "results_extrapolation", "queue_state.json"))
    a = p.parse_args()
    with open(a.state, encoding="utf-8") as fh:
        state = json.load(fh)
    out = os.path.join(es.HERE, "results_extrapolation", "article_selection" + ("_quick" if "quick" in os.path.basename(a.state) else ""))
    os.makedirs(out, exist_ok=True)
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    ids = ab.sample_id_map(df)
    sd21 = df[ab.TARGET_COLS].std(axis=0, ddof=0).to_dict()
    y = df[ab.TARGET_COLS].values

    lines = ["# Models for the article: 3 electromagnetic and 3 mechanical examples\n",
             "- **Electromagnetic:** the three best activation × loss pairs of model 4, ranked by validation only "
             "(LOOCV on the target-like samples ≤ 6 wt% + inner forward split ≤ 4 → 5 wt%, 3 seeds).",
             "- **Mechanical:** one addition to the network at a time, pair 1 of each: M1 = model 4 (plain "
             "network), M2 = model 5 (linear path + network), M3 = model 8 (Halpin–Tsai base curve for the "
             "elastic and storage modulus + linear path + network). Same validation scheme as the "
             "electromagnetic examples. M2 is the main mechanical model; M3 was designed after the 7 wt% "
             "results were seen, so its test is exploratory (an optimistic estimate). M4 (if "
             "dft_multifidelity.py was run) = ridge regression with the DFT modulus as an extra input, DFT "
             "extrapolated along each series where no simulation exists; deterministic (no seed SD), "
             "exploratory.",
             "- **Mechanical validation scores rank opposite to the test.** The within-range fit (LOOCV) is "
             "the same for M1–M3; the difference is the inner forward split (trained ≤ 4 wt% → 5 wt%). CNT was "
             "tested only at 0, 1, 5 and 7 wt%, so that split learns CNT from 0–1 wt% alone and must jump to "
             "5 wt% — which penalises the linear path and the Halpin–Tsai curve most, although they extrapolate "
             "best to 7 wt%. This is why series-wise forward validation was added (series_forward_selection).",
             "- **Test error:** the four 7 wt% samples (#4, #7, #17, #21), predicted by models trained on the "
             "samples ≤ 6 wt% and never used by any selection step. nRMSE = RMSE / SD of the 21 samples, averaged "
             "over the group; ± = SD over 3 training seeds. Lower is better.",
             "- **Ridge regression** is the reference every example is compared with.\n"]
    rows = []
    for g, picks in ARTICLE.items():
        ok = [(n, r) for n, r in picks if state.get(n, {}).get("status") == "done"]
        if len(ok) < len(picks):
            lines.append(f"\n## {g}: waiting for {', '.join(n for n, _ in picks if (n, _) not in ok)}\n")
        if not ok:
            continue
        ex = [example(state, n, r, g, y, sd21, df) for n, r in ok]
        if g == "Mechanical" and dft_example() is not None:
            ex.append(dft_example())
        ridge, ridge_mae = reference_ridge(state, g, sd21)
        ref = None
        if g == "Mechanical" and "model_4_three_seeds" not in [n for n, _ in ok]:
            s2 = pd.read_csv(os.path.join(state["model_4_three_seeds"]["run"], "stage2_every_function_pair.csv"))
            ref = float(s2[(s2["Group"] == g) & (s2["Rank"] == 1)]["Forward_nRMSE"].iloc[0])
        fig_test(ex, g, ridge, ref, out)
        fig_curves(ex, g, df, ids, out)
        cols = ab.PROPERTY_GROUPS[g]
        lines.append(f"\n## {g} properties\n")
        t = []
        for k, e in enumerate(ex, 1):
            kn = e["knee"]
            t.append({"Example": f"{g[0]}{k}", "Model": e["label"], "Architecture": e["arch"],
                      "Validation score ± SD": f"{e['val']:.3f}" + ("" if np.isnan(e["val_sd"]) else f" ± {e['val_sd']:.3f}"),
                      "Validation LOOCV R² (target-like)": f"{e['r2_tl']:.3f}",
                      "TEST nRMSE ± SD": f"{e['test']:.3f}" + ("" if np.isnan(e["test_sd"]) else f" ± {e['test_sd']:.3f}"),
                      "Test status": "exploratory" if e["exploratory"] else "clean",
                      "Beats ridge on test?": "yes" if e["test"] < ridge else "no",
                      "Best extrapolated composition": kn["Composition"]})
            rows.append({"Group": g, **t[-1], **{f"Test MAE {ab.pretty(c)}": e["mae"].get(c) for c in cols},
                         **{f"Predicted {ab.pretty(c)}": kn[c] for c in e["objectives"]}})
        t.append({"Example": "ref", "Model": "Ridge regression", "Architecture": "linear",
                  "Validation score ± SD": "—", "Validation LOOCV R² (target-like)": "—",
                  "TEST nRMSE ± SD": f"{ridge:.3f}", "Test status": "clean", "Beats ridge on test?": "—",
                  "Best extrapolated composition": "—"})
        lines.append(ab.df_to_markdown(pd.DataFrame(t)))
        lines.append(f"\n\n![Test error](test_error_{ab.group_tag(g)}.png)\n")
        mt = pd.DataFrame([{"Property": ab.pretty(c), **{f"{g[0]}{k}": round(e["mae"][c], 2)
                                                        for k, e in enumerate(ex, 1)},
                            "Ridge": round(ridge_mae[c], 2)} for c in cols])
        lines.append("Test mean absolute error per property (real units):\n")
        lines.append(ab.df_to_markdown(mt))
        bt = pd.DataFrame([{"Example": f"{g[0]}{k}", "Best extrapolated composition": e["knee"]["Composition"],
                            **{ab.pretty(c): f"{e['knee'][c]:.2f} [{e['knee'][c + '_lo']:.2f}, "
                                             f"{e['knee'][c + '_hi']:.2f}]" for c in e["objectives"]}}
                           for k, e in enumerate(ex, 1)])
        lines.append("\n\nBest extrapolated composition of each example (7–10 wt%, predicted mean [95 %]):\n")
        lines.append(ab.df_to_markdown(bt))
        lines.append(f"\n\n![Predictions](predictions_{ab.group_tag(g)}.png)\n")
    pd.DataFrame(rows).to_csv(os.path.join(out, "article_models.csv"), index=False)
    with open(os.path.join(out, "article_models.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("written to", out)


if __name__ == "__main__":
    main()
