"""
Score and fault table of every model, per property group, to decide which models the article
should suggest. Only quantities that mean the same thing for every model are compared:

  TEST nRMSE      four 7 wt% samples, trained on <= 6 wt%, RMSE / SD of the 21 samples
  TEST % error    mean absolute error as % of the measured value
  Seed SD         spread of the test error over training seeds (models with 3 seeds)
  R² target-like  validation R² on the samples with a magnetic phase + carbon filler (where saved)
  Band coverage   share of the 7 wt% values inside the 95 % band (Gaussian processes)
  Shape 7->10     does any property DECREASE from 7 to 10 wt% along a series (unphysical here)?
  Best composition (7-10 wt%)

Validation / selection scores are NOT compared: every validation scheme measures different samples.

Verdict rules (applied in this order):
  Not suggested   test used to select the model; or properties fall from 7 to 10 wt%;
                  or clean test clearly worse than ridge (> ridge + 0.05)
  Main            clean test (neither used for selection nor for the design) and within ridge + 0.01
  Supporting      everything else that passed: exploratory test or slightly worse than ridge;
                  Gaussian process with calibrated bands (coverage >= 0.9) -> "Supporting (uncertainty)"

  py -3.12 model_scorecard.py      -> results_extrapolation/model_scorecard/
"""
import json
import textwrap
import os

os.environ.setdefault("EXTRAP_MODEL", "model_13_gp_physics")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import extrapolation_study as es
from model_configs import MODEL_CONFIGS

ab = es.ab
RES = os.path.join(es.HERE, "results_extrapolation")
RIDGE = "Baseline: ridge regression"
SHORT = {"model_0_baseline": "0 Baseline", "model_1_independent_test": "1 Independent test",
         "model_2_target_like_validation": "2 Target-like validation", "model_3_huber_delta_0.3": "3 Huber δ=0.3",
         "model_4_three_seeds": "4 Three seeds", "model_5_mech_linear_skip": "5 Linear + network",
         "model_6_mech_per_property": "6 One network per property", "model_7_mech_ridge_average": "7 Network–ridge average",
         "model_8_mech_halpin_tsai": "8 Halpin–Tsai + network", "model_9_em_series_forward": "9 Network (series-wise val.)",
         "model_10_em_percolation": "10 Percolation + network", "model_11_mech_series_forward": "11 Linear + network (series-wise val.)",
         "model_12_mech_halpin_tsai": "12 Halpin–Tsai + network (series-wise val.)", "model_13_gp_physics": "13"}
VERDICT_COLOR = {"Main": "#2a7f8f", "Supporting": "#f28e2b", "Supporting (uncertainty)": "#7b4fa0",
                 "Not suggested": "0.7", "Reference": "0.35"}


def shape_check(steps, g, mid):
    """Properties that fall from 7 to 10 wt% along any series (> 1 % of the value)."""
    q = steps[(steps["Group"] == g) & (steps["Model"] == mid)]
    bad = []
    for (sid, t), s in q.groupby(["Series", "Target"]):
        s = s.set_index("Loading_wt")["Mean"]
        if 7.0 in s.index and 10.0 in s.index and s[10.0] < s[7.0] - 0.01 * abs(s[7.0]):
            bad.append(f"{ab.short(t)} ({es.SERIES_LABEL[sid]})")
    return bad


def best_of(steps, g, mid):
    s = steps[(steps["Group"] == g) & (steps["Model"] == mid) & (steps["Distance_to_tested_wt"] > 1e-9)]
    obj = ab.PARETO_OBJECTIVES[g]
    w = s.pivot_table(index=["Series", "Phase", "Loading_wt", "CNT_wt", "Graphene_wt"], columns="Target",
                      values="Mean").reset_index()
    front = w[es.non_dominated(w[obj].values)].reset_index(drop=True)
    k = ab.select_knee_point(front, obj)
    return es.comp_label(k), {c: k[c] for c in obj}


def ridge_steps(df, X, y, magnetic_wt, measured5):
    rows = []
    for g, cols in ab.PROPERTY_GROUPS.items():
        s, r = es._ridge(X, y[:, ab.group_indices(g)])
        for sid, phase, swept, other in es.SERIES:
            for v in es.EXTRAP_LEVELS:
                cnt, gra = (v, other) if swept == "CNT_wt" else (other, v)
                c = np.array([es.composition(phase, cnt, gra, magnetic_wt)])
                mu = r.predict(s.transform(ab.with_physics_features(c)))[0]
                for t, col in enumerate(cols):
                    rows.append({"Series": sid, "Phase": phase, "Loading_wt": float(v), "CNT_wt": cnt,
                                 "Graphene_wt": gra, "Distance_to_tested_wt": ab.design_distance(c[0, 1:], measured5),
                                 "Group": g, "Model": "R", "Target": col, "Mean": mu[t]})
    return pd.DataFrame(rows)


def main():
    out = os.path.join(RES, "model_scorecard")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(RES, "queue_state.json"), encoding="utf-8") as fh:
        state = json.load(fh)
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    magnetic_wt = ab.audit_design_space(df)
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(np.float64))
    y = df[ab.TARGET_COLS].values.astype(np.float64)
    sd21 = df[ab.TARGET_COLS].std(axis=0, ddof=0).to_dict()
    measured5 = df[ab.PARETO_INPUT_COLS].values.astype(float)

    def test_of(run, g, label):
        f = pd.read_csv(os.path.join(run, "forward_split_predictions.csv"))
        f = f[(f["Group"] == g) & (f["Model"] == label)]
        if f.empty:
            return np.nan, np.nan
        e = f["Predicted"] - f["Measured"]
        nr = float(np.mean([np.sqrt(np.mean(q ** 2)) / sd21[t] for t, q in e.groupby(f["Target"])]))
        return nr, float(np.mean(np.abs(e) / f["Measured"].abs()) * 100)

    rows = []
    for name, cfg in MODEL_CONFIGS.items():
        st = state.get(name, {})
        if st.get("status") != "done":
            continue
        run = st["run"]
        s2 = pd.read_csv(os.path.join(run, "stage2_every_function_pair.csv"))
        steps = pd.read_csv(os.path.join(run, f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv"))
        extra = os.path.join(run, "predictions_extra_ranks.csv")
        if os.path.isfile(extra):
            steps = pd.concat([steps, pd.read_csv(extra).query("Kind == 'steps'").drop(columns="Kind")])
        cov = os.path.join(run, "band_coverage.csv")
        cov = pd.read_csv(cov) if os.path.isfile(cov) else None
        ranks = [1, 2, 3] if cfg.get("script") else [1]
        for g in ab.PROPERTY_GROUPS:
            if not (s2["Group"] == g).any():
                continue
            for rank in ranks:
                r = s2[(s2["Group"] == g) & (s2["Rank"] == rank)].iloc[0]
                label = f"Pair {rank}: {r['Activation']} + {r['Loss']}"
                nr, pct = test_of(run, g, label)
                mid = f"P{rank}"
                bad = shape_check(steps, g, mid)
                comp, vals = best_of(steps, g, mid)
                c = None
                if cov is not None:
                    q = cov[(cov["Group"] == g) & (cov["Split"] == "Test (7 wt%)") & (cov["Model"] == label)]
                    c = float(q["Coverage of 95 % band"].iloc[0]) if len(q) else None
                nm = SHORT[name] + (f" {r['Architecture'].replace('Physics curve', 'physics curve only')}"
                                    if cfg.get("script") else f": {r['Activation']} + {r['Loss']}")
                rows.append({"Group": g, "Model": nm, "name": name,
                             "Test status": ("used for selection" if cfg["selection"] == "combined_7wt" else
                                             "clean" if cfg.get("script") and rank == 2 else   # plain GP: standard model
                                             "exploratory" if cfg.get("exploratory_test") else "clean"),
                             "TEST nRMSE": nr, "TEST % error": pct, "Seed SD": r.get("Forward_nRMSE_SD", np.nan),
                             "R² target-like": (r["LOOCV_R2"] if cfg.get("validation_set") == "target_like" else
                                                r.get("LOOCV_R2_target_like", np.nan)),
                             "Band coverage (test)": c, "Falls from 7 to 10 wt%": "; ".join(bad) or "no",
                             "Best composition": comp,
                             "Predicted at best": ", ".join(f"{ab.short(k)} {v:.2f}" for k, v in vals.items()),
                             "bands": "GP" if cfg.get("script") and rank < 3 else
                                      ("bootstrap" if cfg.get("script") else "ensemble")})
    # ridge (same test for every run; take it from model 4)
    rs = ridge_steps(df, X, y, magnetic_wt, measured5)
    for g in ab.PROPERTY_GROUPS:
        nr, pct = test_of(state["model_4_three_seeds"]["run"], g, RIDGE)
        comp, vals = best_of(rs, g, "R")
        bad = shape_check(rs, g, "R")
        rows.append({"Group": g, "Model": "Ridge regression", "name": None, "Test status": "clean",
                     "TEST nRMSE": nr, "TEST % error": pct, "Seed SD": np.nan, "R² target-like": np.nan,
                     "Band coverage (test)": None, "Falls from 7 to 10 wt%": "; ".join(bad) or "no",
                     "Best composition": comp,
                     "Predicted at best": ", ".join(f"{ab.short(k)} {v:.2f}" for k, v in vals.items()),
                     "bands": "none"})
    t = pd.DataFrame(rows)
    # models that selected exactly the same network -> one row ("5 / 11 ...")
    key = t["Group"] + t["TEST nRMSE"].round(6).astype(str) + t["Best composition"] + t["Predicted at best"]
    merged = []
    for _, grp in t.groupby(key, sort=False):
        r = grp.iloc[0].copy()
        if len(grp) > 1:
            nums = " / ".join(m.split(" ", 1)[0] for m in grp["Model"])
            r["Model"] = nums + " " + r["Model"].split(" ", 1)[1] + " (identical networks)"
        merged.append(r)
    t = pd.DataFrame(merged).reset_index(drop=True)

    # ---- faults and verdict ----
    faults, verdict = [], []
    for _, r in t.iterrows():
        ridge = float(t[(t["Group"] == r["Group"]) & (t["Model"] == "Ridge regression")]["TEST nRMSE"].iloc[0])
        f = []
        if r["Test status"] == "used for selection":
            f.append("test used to select the model (optimistic)")
        if r["Test status"] == "exploratory":
            f.append("design informed by the test (exploratory)")
        if r["Falls from 7 to 10 wt%"] != "no":
            f.append("properties fall beyond 7 wt% (unphysical)")
        if r["TEST nRMSE"] > ridge + 0.05:
            f.append(f"test worse than ridge by {r['TEST nRMSE'] - ridge:.2f}")
        if r["bands"] == "ensemble":
            f.append("bands = network disagreement only (too narrow)")
        if r["bands"] == "none":
            f.append("no uncertainty band")
        if r["Group"] == "Electromagnetic" and isinstance(r["R² target-like"], float) and r["R² target-like"] < 0.3:
            f.append("weak within-range fit (R² < 0.3)")
        if r["Model"] == "Ridge regression":
            v = "Reference" if r["Group"] == "Mechanical" else "Main"
        elif r["Test status"] == "used for selection" or r["Falls from 7 to 10 wt%"] != "no" or \
                (r["Test status"] == "clean" and r["TEST nRMSE"] > ridge + 0.05):
            v = "Not suggested"
        elif r["Test status"] == "clean" and r["TEST nRMSE"] <= ridge + 0.01:
            v = "Main"
        elif r["bands"] == "GP" and (r["Band coverage (test)"] or 0) >= 0.9:
            v = "Supporting (uncertainty)"
        else:
            v = "Supporting"
        if r["Model"] == "Ridge regression" and r["Group"] == "Electromagnetic":
            v = "Main"
        faults.append("; ".join(f) or "—")
        verdict.append(v)
    t["Faults"] = faults
    t["Verdict"] = verdict
    t.drop(columns=["name", "bands"]).to_csv(os.path.join(out, "scorecard.csv"), index=False)

    md = ab.df_to_markdown
    lines = ["# Score and fault table of every model\n",
             "Compared only on quantities that mean the same for every model (validation scores are not: every "
             "validation scheme measures different samples).\n",
             "- **TEST nRMSE**: four 7 wt% samples (#4, #7, #17, #21), trained on ≤ 6 wt%, RMSE / SD of the 21 samples, "
             "averaged over the group; lower is better. **TEST % error**: mean absolute error as % of the measured value.",
             "- **Test status**: *clean* = never used for selection or design; *exploratory* = model designed after the "
             "7 wt% results were seen; *used for selection* = optimistic.",
             "- **Seed SD**: spread of the test error over 3 training seeds. **R² target-like**: validation R² on the "
             "samples with a magnetic phase + carbon filler.",
             "- **Band coverage**: share of the 7 wt% values inside the 95 % band (ideal ≈ 0.95; Gaussian processes only).",
             "- **Falls from 7 to 10 wt%**: a property predicted to decrease with more filler beyond the data (> 1 %).",
             "- **Verdict** (fixed rules): *Not suggested* = test used for selection, unphysical fall, or clean test "
             "> ridge + 0.05; *Main* = clean test within ridge + 0.01; *Supporting (uncertainty)* = Gaussian process "
             "with coverage ≥ 0.9; *Supporting* = the rest. Ridge = main (electromagnetic) / reference (mechanical).\n"]
    for g in ab.PROPERTY_GROUPS:
        q = t[t["Group"] == g].sort_values("TEST nRMSE").reset_index(drop=True)
        lines.append(f"\n## {g} properties\n")
        show = q[["Model", "Verdict", "Test status", "TEST nRMSE", "Seed SD", "TEST % error", "R² target-like",
                  "Band coverage (test)", "Falls from 7 to 10 wt%", "Best composition", "Predicted at best", "Faults"]]
        lines.append(md(show.round(3).fillna("—")))
        lines.append("\n")
        main = q[q["Verdict"] == "Main"]["Model"].tolist()
        sup = q[q["Verdict"].str.startswith("Supporting")]["Model"].tolist()
        lines.append(f"**Suggested for the article** — main: {', '.join(main) or '—'}; supporting: "
                     f"{', '.join(sup) or '—'}.\n")
        lines.append(f"\n![Scorecard](scorecard_{ab.group_tag(g)}.png)\n")
        # figure
        fig, ax = plt.subplots(figsize=(9.5, 0.48 * len(q) + 1.9))
        yy = np.arange(len(q))[::-1]
        bars = ax.barh(yy, q["TEST nRMSE"], color=[VERDICT_COLOR[v] for v in q["Verdict"]], edgecolor="black",
                       lw=0.5, zorder=3)
        sd = q["Seed SD"].fillna(0).values
        ax.errorbar(q["TEST nRMSE"], yy, xerr=sd, fmt="none", ecolor="black", capsize=2, lw=0.8, zorder=4)
        for b, v, s, st in zip(bars, q["TEST nRMSE"], sd, q["Test status"]):
            ax.text(v + s + 0.005, b.get_y() + b.get_height() / 2,
                    f"{v:.3f}" + (" (expl.)" if st == "exploratory" else " (sel.)" if st == "used for selection" else ""),
                    va="center", fontsize=7)
        ax.set_yticks(yy)
        ax.set_yticklabels([chr(10).join(textwrap.wrap(m, 32)) for m in q["Model"]], fontsize=7.5)
        ax.set_xlabel("TEST nRMSE on the four 7 wt% samples (lower is better)")
        ax.set_xlim(0, q["TEST nRMSE"].max() * 1.25)
        ab._clean_axes(ax, grid_axis="x")
        h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in VERDICT_COLOR.values()]
        es._finish(fig, h, list(VERDICT_COLOR), f"Score and verdict of every model: {g.lower()} properties",
                   "Colour = verdict from the fixed rules (see report). (expl.) = exploratory test, (sel.) = test used "
                   "for selection. Whiskers: SD over 3 training seeds.", ncol=5)
        fig.savefig(os.path.join(out, f"scorecard_{ab.group_tag(g)}.png"), dpi=200)
        plt.close(fig)
    with open(os.path.join(out, "scorecard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("written to", out)


if __name__ == "__main__":
    main()
