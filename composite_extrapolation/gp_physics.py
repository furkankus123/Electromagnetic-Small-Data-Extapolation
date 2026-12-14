"""
Gaussian process on a physics base curve (model_13_gp_physics in model_configs.py).

For every property group two variants, scored exactly like the networks (series-wise forward
validation + LOOCV on the target-like samples <= 6 wt%, untouched 7 wt% test):

  Pair 1  "GP + physics mean":  y = base curve + GP(residual)
            electromagnetic: percolation curve (absorbance, S21)
            mechanical:      Halpin-Tsai (elastic, storage modulus); ridge regression (impact
                             energy, loss modulus, Tg)
          uncertainty = GP uncertainty + spread of the base curve over bootstrap refits, so the
          bands include how uncertain the fitted physics parameters are
  Pair 2  "GP + constant mean": a plain Gaussian process, for comparison

Writes the same files as extrapolation_study.py (stage tables, forward split, 7-10 wt%
predictions, 0-10 wt% curves, validation/test predictions) so the reports treat it like any
model, plus coverage of the 95 % bands and the fitted physics parameters.

  EXTRAP_MODEL=model_13_gp_physics EXTRAP_OUT_DIR=<folder> py -3.12 gp_physics.py
"""
import json
import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("EXTRAP_MODEL", "model_13_gp_physics")
import extrapolation_study as es
import halpin_tsai
import percolation

ab = es.ab
N_BOOT = int(os.environ.get("GP_N_BOOT", "30"))
LABELS = {"P1": "Pair 1: GP + physics mean", "P2": "Pair 2: GP + constant mean",
          "P3": "Pair 3: physics curve + no correction"}


class PhysicsMean:
    """The base curve of one property group, fitted on training rows."""

    def __init__(self, cols):
        self.cols = cols
        self.perc = [j for j, c in enumerate(cols) if c in percolation.TARGETS]
        self.ht = [j for j, c in enumerate(cols) if c in halpin_tsai.TARGETS]
        self.lin = [j for j in range(len(cols)) if j not in self.perc + self.ht]

    def fit(self, X, Y):
        Xb = X[:, :len(halpin_tsai.BASE_COLS)]
        self.p = percolation.Prior().fit(Xb, Y[:, self.perc]) if self.perc else None
        self.h = halpin_tsai.Prior().fit(Xb, Y[:, self.ht]) if self.ht else None
        self.r = es._ridge(X, Y[:, self.lin]) if self.lin else None
        return self

    def predict(self, X):
        Xb = X[:, :len(halpin_tsai.BASE_COLS)]
        out = np.zeros((len(X), len(self.cols)))
        if self.p is not None:
            out[:, self.perc] = self.p.predict(Xb)
        if self.h is not None:
            out[:, self.ht] = self.h.predict(Xb)
        if self.r is not None:
            s, r = self.r
            out[:, self.lin] = r.predict(s.transform(X))
        return out


def fit_predict(variant, cols, X_tr, y_tr, X_te, seed=0):
    """(mean, sd) of one variant trained on (X_tr, y_tr)."""
    if variant == "P2":
        return ab.GPModel().fit(X_tr, y_tr).predict(X_te)
    mean = PhysicsMean(cols).fit(X_tr, y_tr)
    if variant == "P3":                           # the physics curve alone; band = bootstrap spread only
        m, s = np.zeros((len(X_te), len(cols))), np.zeros((len(X_te), len(cols)))
    else:
        m, s = ab.GPModel().fit(X_tr, y_tr - mean.predict(X_tr)).predict(X_te)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOT):                       # how much the base curve moves with the training rows
        b = rng.integers(0, len(X_tr), len(X_tr))
        try:
            boot.append(PhysicsMean(cols).fit(X_tr[b], y_tr[b]).predict(X_te))
        except (np.linalg.LinAlgError, ValueError):
            continue
    boot_sd = np.std(boot, axis=0, ddof=1) if len(boot) > 1 else 0.0
    return mean.predict(X_te) + m, np.sqrt(s ** 2 + boot_sd ** 2)


def main():
    t0 = time.time()
    out = os.environ["EXTRAP_OUT_DIR"]
    os.makedirs(out, exist_ok=True)
    es._snapshot(out)
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    magnetic_wt = ab.audit_design_space(df)
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(np.float64))
    y = df[ab.TARGET_COLS].values.astype(np.float64)
    sp = es.Splits(df, y)
    for line in sp.describe(df):
        print("  " + line, flush=True)
    measured5 = df[ab.PARETO_INPUT_COLS].values.astype(float)

    s1, s2, fwd_rows, log, cover = [], [], [], [], []
    for g, cols in ab.PROPERTY_GROUPS.items():
        yg = y[:, ab.group_indices(g)]
        for rank, variant in ((1, "P1"), (2, "P2"), (3, "P3")):
            t1 = time.time()
            oof, oof_sd = np.full_like(yg, np.nan), np.full_like(yg, np.nan)
            for k, (tr, te) in enumerate(sp.loo):
                oof[te], oof_sd[te] = fit_predict(variant, cols, X[tr], yg[tr], X[te], k)
            fw = [fit_predict(variant, cols, X[tr], yg[tr], X[va], 500 + c) for c, (tr, va, _) in enumerate(sp.fwd_cases)]
            inner, inner_sd = np.vstack([m for m, _ in fw]), np.vstack([s for _, s in fw])
            test, test_sd = fit_predict(variant, cols, X[sp.test_train], yg[sp.test_train], X[sp.test], 999)
            per_t = es._metrics(yg, oof, inner, test, sp, g)
            arch, act, loss = {"P1": ("GP + physics mean", "GP", "physics mean"),
                               "P2": ("GP", "GP", "constant mean"),
                               "P3": ("Physics curve", "physics curve", "no correction")}[variant]
            row = {"Group": g, "Architecture": arch, "Activation": act, "Loss": loss,
                   "Mono_mode": "all", **es.summary_row(per_t),
                   **{f"{c}_{k}": v for c, d in per_t.items() for k, v in d.items()}, "Rank": rank}
            s2.append(row)
            s1.append({k: v for k, v in row.items() if k not in ("Loss", "Mono_mode", "Rank")})
            fv = np.concatenate([c[1] for c in sp.fwd_cases])
            for split, idx, m, s in (("Validation LOOCV", sp.pool, oof[sp.pool], oof_sd[sp.pool]),
                                     ("Validation inner split", fv, inner, inner_sd),
                                     ("Test (7 wt%)", sp.test, test, test_sd)):
                inside = np.abs(yg[idx] - m) <= 1.96 * s
                cover.append({"Group": g, "Model": LABELS[variant], "Split": split,
                              "Coverage of 95 % band": float(inside.mean()), "Points": int(inside.size)})
                for r, i in enumerate(idx):
                    for t, c in enumerate(cols):
                        log.append({"Stage": 2, "Loss": row["Loss"], "Mono_mode": "all", "Group": g,
                                    "Architecture": row["Architecture"], "Activation": act, "Seed": 0,
                                    "Split": split, "Sample_ID": i + 1, "Target_like": bool(sp.target_like[i]),
                                    "Target": c, "Measured": yg[i, t], "Predicted": m[r, t],
                                    "Lower": m[r, t] - 1.96 * s[r, t], "Upper": m[r, t] + 1.96 * s[r, t]})
            for k, i in enumerate(sp.test):
                for t, c in enumerate(cols):
                    fwd_rows.append({"Group": g, "Model": LABELS[variant], "Sample_ID": i + 1,
                                     "Composition": df["Composition"].iloc[i], "Target": c,
                                     "Measured": yg[i, t], "Predicted": test[k, t]})
            print(f"  {g:15s} {LABELS[variant]:28s} LOOCV {row['LOOCV_nRMSE']:.3f}  series-forward "
                  f"{row['Inner_nRMSE']:.3f}  score {row['Combined_nRMSE']:.3f}  test {row['Forward_nRMSE']:.3f}  "
                  f"({time.time() - t1:.0f}s)", flush=True)
        ridge = es.baselines(df, X, yg, cols, sp.test_train, sp.test)["Baseline: ridge regression"]
        for k, i in enumerate(sp.test):
            for t, c in enumerate(cols):
                fwd_rows.append({"Group": g, "Model": "Baseline: ridge regression", "Sample_ID": i + 1,
                                 "Composition": df["Composition"].iloc[i], "Target": c,
                                 "Measured": yg[i, t], "Predicted": ridge[k, t]})

    pd.DataFrame(s1).to_csv(os.path.join(out, "stage1_architecture_activation.csv"), index=False)
    pd.DataFrame(s2).to_csv(os.path.join(out, "stage2_every_function_pair.csv"), index=False)
    pd.DataFrame(fwd_rows).to_csv(os.path.join(out, "forward_split_predictions.csv"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(out, "validation_and_test_predictions.csv"), index=False)
    cov = pd.DataFrame(cover)
    cov.to_csv(os.path.join(out, "band_coverage.csv"), index=False)

    # ---- final models on all 21 samples: 7-10 wt% steps and 0-10 wt% curves ----
    print("Final models on all samples", flush=True)
    rows, params = [], []
    for g, cols in ab.PROPERTY_GROUPS.items():
        yg = y[:, ab.group_indices(g)]
        pm = PhysicsMean(cols).fit(X, yg)
        for name, pr in (("percolation", pm.p), ("halpin_tsai", pm.h)):
            if pr is not None:
                idx = pm.perc if name == "percolation" else pm.ht
                for j, q in zip(idx, pr.params):
                    params.append({"Group": g, "Property": ab.pretty(cols[j]), "Base curve": name,
                                   **{k: (json.dumps([round(v, 3) for v in x]) if isinstance(x, list) else x)
                                      for k, x in q.items()}})
        for kind, levels in (("steps", es.EXTRAP_LEVELS), ("curves", es.SWEEP)):
            comps, meta = [], []
            for sid, phase, swept, other in es.SERIES:
                for v in levels:
                    cnt, gra = (v, other) if swept == "CNT_wt" else (other, v)
                    comps.append(es.composition(phase, cnt, gra, magnetic_wt))
                    meta.append({"Kind": kind, "Series": sid, "Series_label": es.SERIES_LABEL[sid], "Phase": phase,
                                 "Swept": swept, "Loading_wt": float(v), "CNT_wt": cnt, "Graphene_wt": gra})
            comps = np.array(comps, float)
            Xn = ab.with_physics_features(comps)
            for variant, mids in (("P1", ["P1"]), ("P2", ["P2", "GP"]), ("P3", ["P3"])):
                mu, sd = fit_predict(variant, cols, X, yg, Xn, 12345)
                for mid in mids:
                    for t, col in enumerate(cols):
                        for r in range(len(comps)):
                            rows.append({**meta[r], "Total_filler_wt": comps[r, 1:].sum(),
                                         "Distance_to_tested_wt": ab.design_distance(comps[r, 1:], measured5),
                                         "Group": g, "Model": mid,
                                         "Model_label": LABELS[variant] if mid != "GP" else "Gaussian process",
                                         "Target": col, "Mean": mu[r, t], "Lower": mu[r, t] - 1.96 * sd[r, t],
                                         "Upper": mu[r, t] + 1.96 * sd[r, t]})
    pred = pd.DataFrame(rows)
    pred[pred["Model"] == "P3"].to_csv(os.path.join(out, "predictions_extra_ranks.csv"), index=False)
    pred = pred[pred["Model"] != "P3"]
    pred[pred["Kind"] == "steps"].drop(columns="Kind").to_csv(
        os.path.join(out, f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv"), index=False)
    pred[pred["Kind"] == "curves"].drop(columns="Kind").to_csv(
        os.path.join(out, "predictions_0_to_10_curves.csv"), index=False)
    pd.DataFrame(params).to_csv(os.path.join(out, "physics_curve_fit.csv"), index=False)

    md = ab.df_to_markdown
    with open(os.path.join(out, "gp_physics_results.md"), "w", encoding="utf-8") as f:
        f.write("# Gaussian process on a physics base curve\n\n" + es.CFG["fix"] + "\n\n")
        for line in sp.describe(df):
            f.write(f"- {line}\n")
        f.write("\n## Scores (nRMSE, lower is better)\n\n")
        t = pd.DataFrame(s2)[["Group", "Activation", "Loss", "LOOCV_nRMSE", "Inner_nRMSE", "Combined_nRMSE",
                              "Forward_nRMSE", "LOOCV_R2"]].rename(columns={
            "Activation": "Model", "Loss": "Mean", "LOOCV_nRMSE": "Validation LOOCV",
            "Inner_nRMSE": "Validation series-wise forward", "Combined_nRMSE": "Selection score",
            "Forward_nRMSE": "TEST (7 wt%, exploratory)", "LOOCV_R2": "LOOCV R² (target-like)"})
        f.write(md(t.round(3)))
        f.write("\n\n## Coverage of the 95 % bands (should be close to 0.95)\n\n")
        f.write(md(cov.round(2)))
        f.write("\n\n## Physics curves fitted on all 21 samples\n\n")
        f.write(md(pd.DataFrame(params).round(4)))
        f.write("\n")
    with open(os.path.join(out, "complete.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": es.MODEL_NAME, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "minutes_this_session": round((time.time() - t0) / 60, 1)}, fh, indent=2)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Files in {out}", flush=True)


if __name__ == "__main__":
    main()
