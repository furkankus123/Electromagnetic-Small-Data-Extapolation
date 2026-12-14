"""
Compares the model versions of the extrapolation study (model_configs.py), per property
group: the selected architecture and the two best function pairs, their validation and
TEST errors, ridge regression on the same test, and the best compositions.

The TEST error is the same quantity for every model (train on the samples <= 6 wt%, predict
the four 7 wt% samples, RMSE divided by the 21-sample SD, averaged over the group), so it can
be compared across models. In model 0 these samples were also used to SELECT the model, so
its test error is optimistic; from model 1 on they never are.

  py -3.12 compare_models.py --state results_extrapolation/queue_state.json
Writes results_extrapolation/model_comparison/.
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
from model_configs import MODEL_CONFIGS

ab = es.ab
RIDGE = "Baseline: ridge regression"
COL_P1, COL_P2, COL_RIDGE = "#2a7f8f", "#f28e2b", "0.55"


def test_errors(run_dir, sd21):
    """Test nRMSE (group mean) and MAE per property, for every model in the run's forward split."""
    f = pd.read_csv(os.path.join(run_dir, "forward_split_predictions.csv"))
    f["Err"] = f["Predicted"] - f["Measured"]
    per = f.groupby(["Group", "Model", "Target"])["Err"].agg(
        RMSE=lambda e: float(np.sqrt(np.mean(e ** 2))), MAE=lambda e: float(np.mean(np.abs(e)))).reset_index()
    per["nRMSE"] = per["RMSE"] / per["Target"].map(sd21)
    return per


def best_pick(run_dir, g, label):
    path = os.path.join(run_dir, "real_vs_extrapolation", f"2_extrapolation_nondominated_{ab.group_tag(g)}.csv")
    if not os.path.isfile(path):
        return "—"
    t = pd.read_csv(path)
    t = t[(t["Model"] == label) & (t["Best"].fillna("").str.contains("best"))]
    return t["Composition"].iloc[0] if len(t) else "—"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", default=os.path.join(es.HERE, "results_extrapolation", "queue_state.json"))
    a = p.parse_args()
    with open(a.state, encoding="utf-8") as fh:
        state = json.load(fh)
    quick = "quick" in os.path.basename(a.state)
    out = os.path.join(es.HERE, "results_extrapolation", "model_comparison" + ("_quick" if quick else ""))
    os.makedirs(out, exist_ok=True)
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    sd21 = df[ab.TARGET_COLS].std(axis=0, ddof=0).to_dict()

    rows, per_prop = [], []
    for name, cfg in MODEL_CONFIGS.items():
        st = state.get(name, {})
        run_dir = st.get("run")
        if st.get("status") != "done" or not run_dir or not os.path.isdir(run_dir):
            rows.append({"Model": name, "Status": st.get("status", "not run")})
            continue
        s1 = pd.read_csv(os.path.join(run_dir, "stage1_architecture_activation.csv"))
        s2 = pd.read_csv(os.path.join(run_dir, "stage2_every_function_pair.csv"))
        te = test_errors(run_dir, sd21)
        for g in ab.PROPERTY_GROUPS:
            if not (s2["Group"] == g).any():            # this model did not train this group
                continue
            arch = s1[s1["Group"] == g].sort_values("Combined_nRMSE").iloc[0]["Architecture"]
            top = s2[s2["Group"] == g].sort_values("Rank").iloc[:2]
            labels = [f"Pair {k + 1}: {r.Activation} + {r.Loss}" for k, (_, r) in enumerate(top.iterrows())]
            tg = te[te["Group"] == g]
            test = tg.groupby("Model")["nRMSE"].mean()
            r1 = top.iloc[0]
            row = {"Model": name, "Status": "done", "Group": g, "Fix": cfg["fix"], "Architecture": arch,
                   "Pair 1": labels[0].split(": ", 1)[1], "Pair 2": labels[1].split(": ", 1)[1],
                   "Selection score, Pair 1": r1["Combined_nRMSE"],
                   "Validation LOOCV nRMSE, Pair 1": r1["LOOCV_nRMSE"],
                   "Validation inner split nRMSE, Pair 1": r1.get("Inner_nRMSE", np.nan),
                   "Validation LOOCV R², target-like, Pair 1": r1.get("LOOCV_R2_target_like", np.nan),
                   "Test nRMSE, Pair 1": test.get(labels[0], np.nan),
                   "Test nRMSE, Pair 2": test.get(labels[1], np.nan),
                   "Test nRMSE, ridge regression": test.get(RIDGE, np.nan),
                   "Test nRMSE SD over seeds, Pair 1": r1.get("Forward_nRMSE_SD", np.nan),
                   "Test used for selection": ("yes" if cfg["selection"] == "combined_7wt" else
                                               "no, but design informed by it (exploratory)" if cfg.get("exploratory_test") else "no"),
                   "Best extrapolated, Pair 1": best_pick(run_dir, g, labels[0]),
                   "Run": os.path.basename(run_dir)}
            rows.append(row)
            for _, q in tg[tg["Model"].isin(labels + [RIDGE])].iterrows():
                per_prop.append({"Model": name, "Group": g, "Predictor": "ridge regression" if q["Model"] == RIDGE
                                 else q["Model"].split(":")[0], "Property": ab.pretty(q["Target"]),
                                 "Test MAE": q["MAE"], "Test RMSE": q["RMSE"]})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "model_comparison.csv"), index=False)
    pp = pd.DataFrame(per_prop)
    pp.to_csv(os.path.join(out, "test_error_per_property.csv"), index=False)
    done = table[table["Status"] == "done"]

    # ---- figures: one per group ----
    for g in ab.PROPERTY_GROUPS:
        t = done[done["Group"] == g].reset_index(drop=True)
        if t.empty:
            continue
        fig, ax = plt.subplots(figsize=(max(7.5, 1.9 * len(t) + 2), 4.8))
        x = np.arange(len(t))
        for k, (col, c, lab) in enumerate((("Test nRMSE, Pair 1", COL_P1, "Pair 1"),
                                           ("Test nRMSE, Pair 2", COL_P2, "Pair 2"),
                                           ("Test nRMSE, ridge regression", COL_RIDGE, "Ridge regression"))):
            b = ax.bar(x + (k - 1) * 0.26, t[col], 0.25, color=c, edgecolor="black", lw=0.5, label=lab, zorder=3)
            lift = t["Test nRMSE SD over seeds, Pair 1"].fillna(0).values if k == 0 else np.zeros(len(t))
            for bar, v, up in zip(b, t[col], lift):        # value above the bar (and above its whisker)
                ax.text(bar.get_x() + bar.get_width() / 2, v + up, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7, color="0.2")
        sdv = t["Test nRMSE SD over seeds, Pair 1"]
        ok = sdv.notna()
        if ok.any():
            ax.errorbar(x[ok] - 0.26, t.loc[ok, "Test nRMSE, Pair 1"], yerr=sdv[ok], fmt="none", ecolor="black",
                        capsize=3, lw=0.9, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Model {m.split('_')[1]}\n"
                            f"{r['Pair 1']}\n{r['Pair 2']}" for m, (_, r) in zip(t["Model"], t.iterrows())],
                           fontsize=7.5)
        ax.set_ylabel("Test error, nRMSE (lower is better)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ab._clean_axes(ax, grid_axis="y")
        es._finish(fig, *ax.get_legend_handles_labels(),
                   f"Test error on the four 7 wt% samples, every model version: {g.lower()} properties",
                   "Test = models trained on the samples ≤ 6 wt% predict #4, #7, #17, #21; RMSE / SD of the 21 "
                   "samples, averaged over the group's properties. Model 0 also used these samples to select its "
                   "model, so its bars are optimistic; models 1–4 never see them before the test. Under each "
                   "model: its Pair 1 and Pair 2. Whiskers: SD over training seeds (model 4).", ncol=3)
        fig.savefig(os.path.join(out, f"test_error_by_model_{ab.group_tag(g)}.png"), dpi=200)
        plt.close(fig)

    # ---- report ----
    md = ab.df_to_markdown
    with open(os.path.join(out, "model_comparison.md"), "w", encoding="utf-8") as f:
        f.write("# Model versions compared\n\n")
        f.write("Each model adds one fix to the one before it:\n\n")
        for name, cfg in MODEL_CONFIGS.items():
            st = state.get(name, {})
            f.write(f"- **{name}** — {cfg['fix']} Status: {st.get('status', 'not run')}"
                    + (f", {st['minutes']} min" if "minutes" in st else "")
                    + (f", run `{os.path.basename(st['run'])}`" if st.get("run") else "") + ".\n")
        f.write("\n**Test error** = models trained on the samples ≤ 6 wt% predict the four 7 wt% samples (#4, #7, "
                "#17, #21); RMSE divided by the 21-sample SD, averaged over the group (lower is better). It is the "
                "same quantity in every model. Model 0 also selected its model on these samples, so its test "
                "error is optimistic. The validation and selection scores are NOT comparable across models: "
                "they are measured on different samples.\n")
        for g in ab.PROPERTY_GROUPS:
            t = done[done["Group"] == g]
            if t.empty:
                continue
            f.write(f"\n## {g} properties\n\n")
            cols = ["Model", "Architecture", "Pair 1", "Pair 2", "Test used for selection", "Test nRMSE, Pair 1",
                    "Test nRMSE, Pair 2", "Test nRMSE, ridge regression", "Test nRMSE SD over seeds, Pair 1",
                    "Selection score, Pair 1", "Validation LOOCV nRMSE, Pair 1",
                    "Validation inner split nRMSE, Pair 1", "Validation LOOCV R², target-like, Pair 1",
                    "Best extrapolated, Pair 1"]
            f.write(md(t[cols].round(3).fillna("—")))
            f.write(f"\n\n![Test error by model](test_error_by_model_{ab.group_tag(g)}.png)\n\n")
            q = pp[pp["Group"] == g]
            if not q.empty:
                piv = q.pivot_table(index=["Property"], columns=["Model", "Predictor"], values="Test MAE").round(2)
                piv.columns = [f"{m.split('_')[1]} {p_}" for m, p_ in piv.columns]
                f.write("Test mean absolute error per property (real units; model number and predictor):\n\n")
                f.write(md(piv.reset_index()))
                f.write("\n")
    print("written to", out)


if __name__ == "__main__":
    main()
