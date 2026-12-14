"""
Every candidate scored with the SAME series-wise forward validation (models 9-13 and ridge
regression), and the new top 3 per property group chosen by validation only.

  * table of every candidate: validation (LOOCV on target-like samples <= 6 wt% + series-wise
    forward), selection score, TEST on the untouched 7 wt% samples (exploratory where the model was
    proposed after the 7 wt% results were seen), band coverage for the Gaussian-process models
  * does the new validation predict the test? rank correlation over every candidate, per group
  * top 3 per group by validation (among candidates with final predictions), with test error, test
    error per property, best extrapolated composition and predicted curves

  py -3.12 series_forward_report.py --state results_extrapolation/queue_state.json
Writes results_extrapolation/series_forward_selection/.
"""
import argparse
import json
import os

os.environ.setdefault("EXTRAP_MODEL", "model_13_gp_physics")   # series-wise forward splits, both groups

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import article_selection as art
import extrapolation_study as es
from model_configs import MODEL_CONFIGS

ab = es.ab
MODELS = [m for m, c in MODEL_CONFIGS.items() if c.get("selection") == "series_forward"]


def ridge_row(df, X, y, sp, g):
    cols = ab.PROPERTY_GROUPS[g]
    yg = y[:, ab.group_indices(g)]
    fit = lambda tr, te: (lambda s_r: s_r[1].predict(s_r[0].transform(X[te])))(es._ridge(X[tr], yg[tr]))
    oof = np.full_like(yg, np.nan)
    for tr, te in sp.loo:
        oof[te] = fit(tr, te)
    inner = np.vstack([fit(tr, va) for tr, va, _ in sp.fwd_cases])
    test = fit(sp.test_train, sp.test)
    return {"Group": g, "Model": "Ridge regression (reference)", "name": None, "rank": None,
            **es.summary_row(es._metrics(yg, oof, inner, test, sp, g)), "exploratory": False, "final": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", default=os.path.join(es.HERE, "results_extrapolation", "queue_state.json"))
    a = p.parse_args()
    with open(a.state, encoding="utf-8") as fh:
        state = json.load(fh)
    out = os.path.join(es.HERE, "results_extrapolation", "series_forward_selection" + ("_quick" if "quick" in os.path.basename(a.state) else ""))
    os.makedirs(out, exist_ok=True)
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    ids = ab.sample_id_map(df)
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(np.float64))
    y = df[ab.TARGET_COLS].values.astype(np.float64)
    sp = es.Splits(df, y)
    sd21 = df[ab.TARGET_COLS].std(axis=0, ddof=0).to_dict()

    rows = []
    for name in MODELS:
        st = state.get(name, {})
        if st.get("status") != "done":
            continue
        s2 = pd.read_csv(os.path.join(st["run"], "stage2_every_function_pair.csv"))
        cov = os.path.join(st["run"], "band_coverage.csv")
        cov = pd.read_csv(cov) if os.path.isfile(cov) else None
        n_final = 3 if MODEL_CONFIGS[name].get("script") else 2
        for _, r in s2.iterrows():
            label = f"{art.SHORT.get(name, name)}: {r['Activation']} + {r['Loss']}"
            c = None
            if cov is not None:
                q = cov[(cov["Group"] == r["Group"]) & (cov["Split"] == "Test (7 wt%)")
                        & cov["Model"].str.endswith(f"{r['Activation']} + {r['Loss']}")]
                c = float(q["Coverage of 95 % band"].iloc[0]) if len(q) else None
            rows.append({"Group": r["Group"], "Model": label, "name": name, "rank": int(r["Rank"]),
                         **{k: r.get(k, np.nan) for k in ("LOOCV_nRMSE", "Inner_nRMSE", "Combined_nRMSE",
                                                          "Combined_nRMSE_SD", "Forward_nRMSE", "Forward_nRMSE_SD",
                                                          "LOOCV_R2")},
                         "Test band coverage": c, "exploratory": bool(MODEL_CONFIGS[name].get("exploratory_test")),
                         "final": int(r["Rank"]) <= n_final})
    for g in ab.PROPERTY_GROUPS:
        rows.append(ridge_row(df, X, y, sp, g))
    cand = pd.DataFrame(rows)
    cand.drop(columns=["name", "rank"]).to_csv(os.path.join(out, "every_candidate.csv"), index=False)

    lines = ["# Series-wise forward validation: every candidate and the new top 3\n"]
    lines += [f"- {l}" for l in sp.describe(df)]
    lines += ["- **Selection score** = mean of the LOOCV and series-wise forward errors (nRMSE with the SD of the "
              "target-like samples). Lower is better. Only validation decides the ranking.",
              "- **TEST** = the four 7 wt% samples, nRMSE with the SD of all 21 samples (comparable with every "
              "earlier model). Marked *exploratory* for models proposed after the 7 wt% results were seen.",
              "- **Test band coverage** (Gaussian-process models): share of the 7 wt% values inside the 95 % band "
              "(ideal 0.95).\n"]
    for g in ab.PROPERTY_GROUPS:
        t = cand[cand["Group"] == g].sort_values("Combined_nRMSE").reset_index(drop=True)
        if t.empty:
            continue
        ok = t["Forward_nRMSE"].notna() & t["Combined_nRMSE"].notna()
        rho = t.loc[ok, "Combined_nRMSE"].corr(t.loc[ok, "Forward_nRMSE"], method="spearman")
        # scatter: does validation predict the test?
        fig, ax = plt.subplots(figsize=(7.6, 5.4))
        for _, r in t.iterrows():
            ref = r["Model"].startswith("Ridge")
            ax.scatter(r["Combined_nRMSE"], r["Forward_nRMSE"], s=60 if ref else 34,
                       marker="D" if ref else "o", facecolor="none" if r["exploratory"] else
                       ("0.3" if ref else "#2a7f8f"), edgecolor="black" if ref else "#2a7f8f", lw=1.0, zorder=3)
        top = t[t["final"] & ~t["Model"].str.startswith("Ridge")].head(3)
        for k, (_, r) in enumerate(top.iterrows(), 1):
            ax.annotate(f"{g[0]}{k}", (r["Combined_nRMSE"], r["Forward_nRMSE"]), xytext=(5, 4),
                        textcoords="offset points", fontsize=8, fontweight="bold")
        rr = t[t["Model"].str.startswith("Ridge")].iloc[0]
        ax.annotate("ridge", (rr["Combined_nRMSE"], rr["Forward_nRMSE"]), xytext=(5, -10),
                    textcoords="offset points", fontsize=8)
        ax.set_xlabel("Validation: selection score (lower is better)")
        ax.set_ylabel("TEST: 7 wt% samples, nRMSE (lower is better)")
        ab._clean_axes(ax)
        h = [plt.Line2D([], [], marker="o", ls="", color="#2a7f8f", label="Candidate (filled: clean test)"),
             plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#2a7f8f", label="Candidate, exploratory test"),
             plt.Line2D([], [], marker="D", ls="", color="0.3", label="Ridge regression")]
        es._finish(fig, h, [x.get_label() for x in h],
                   f"Does validation predict the test? {g.lower()} properties — rank correlation {rho:+.2f}",
                   "Every activation × loss pair of models 9–13 and ridge regression, all scored with the same "
                   "series-wise forward validation. A positive rank correlation means a better validation score "
                   f"goes with a better test. {g[0]}1–{g[0]}3: the top 3 chosen by validation.", ncol=3)
        fig.savefig(os.path.join(out, f"validation_vs_test_{ab.group_tag(g)}.png"), dpi=200)
        plt.close(fig)

        lines.append(f"\n## {g} properties\n")
        lines.append(f"Rank correlation between validation score and test, over all {int(ok.sum())} candidates: "
                     f"**{rho:+.2f}** (with the earlier inner-split validation, model 4: electromagnetic −0.68, "
                     "mechanical +0.83).\n")
        show = t.assign(**{"Test used for design": np.where(t["exploratory"], "exploratory", "clean")})
        show = show[["Model", "LOOCV_nRMSE", "Inner_nRMSE", "Combined_nRMSE", "Combined_nRMSE_SD", "Forward_nRMSE",
                     "Forward_nRMSE_SD", "LOOCV_R2", "Test band coverage", "Test used for design"]].rename(columns={
            "LOOCV_nRMSE": "Validation LOOCV", "Inner_nRMSE": "Validation series-wise forward",
            "Combined_nRMSE": "Selection score", "Combined_nRMSE_SD": "± SD (seeds)", "Forward_nRMSE": "TEST",
            "Forward_nRMSE_SD": "TEST ± SD", "LOOCV_R2": "LOOCV R² (target-like)"})
        lines.append(ab.df_to_markdown(show.round(3).fillna("—")))
        lines.append(f"\n\n![Validation vs test](validation_vs_test_{ab.group_tag(g)}.png)\n")

        # top 3 by validation (candidates with final predictions)
        ex = [art.example(state, r["name"], int(r["rank"]), g, y, sd21, df) for _, r in top.iterrows()]
        if ex:
            ridge = float(rr["Forward_nRMSE"])
            art.fig_test(ex, g, ridge, None, out)
            art.fig_curves(ex, g, df, ids, out)
            lines.append(f"\n### New top 3 by validation — {g.lower()}\n")
            tt = [{"Example": f"{g[0]}{k}", "Model": e["label"], "Selection score": f"{e['val']:.3f}",
                   "TEST": f"{e['test']:.3f}" + ("" if np.isnan(e["test_sd"]) else f" ± {e['test_sd']:.3f}"),
                   "Beats ridge on test?": "yes" if e["test"] < ridge else "no",
                   "Exploratory test": "yes" if MODEL_CONFIGS[e["name"]].get("exploratory_test") else "no",
                   "Best extrapolated composition": e["knee"]["Composition"],
                   **{ab.pretty(c): f"{e['knee'][c]:.2f} [{e['knee'][c + '_lo']:.2f}, {e['knee'][c + '_hi']:.2f}]"
                      for c in e["objectives"]}} for k, e in enumerate(ex, 1)]
            lines.append(ab.df_to_markdown(pd.DataFrame(tt)))
            mt = pd.DataFrame([{"Property": ab.pretty(c), **{f"{g[0]}{k}": round(e["mae"][c], 2)
                                                            for k, e in enumerate(ex, 1)}}
                               for c in ab.PROPERTY_GROUPS[g]])
            lines.append("\n\nTest mean absolute error per property (real units):\n")
            lines.append(ab.df_to_markdown(mt))
            lines.append(f"\n\n![Test error](test_error_{ab.group_tag(g)}.png)\n\n"
                         f"![Predictions](predictions_{ab.group_tag(g)}.png)\n")
    with open(os.path.join(out, "series_forward_selection.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("written to", out)


if __name__ == "__main__":
    main()
