"""Fair, nested re-evaluation of the ChatGPT model families in composite_full_model_2026_11_25.

Rules (declared before scoring):
  * One fixed candidate grid per group, taken from the settings those folders themselves used
    (their BMA lists / exploration), not from the test ranking.
  * Inside every outer fold, each property picks its setting using ONLY that fold's training
    samples: inner loss = 0.5 LOO + 0.25 Forward_A + 0.25 Forward_B (nRMSE^2), as in the folder.
  * Two ways to use the inner scores: hard pick (lowest inner loss) and the folder's geometric
    BMA (softmax weights, temperature 0.08).
  * The 7 wt% test (#4, #7, #17, #21) is scored once, after everything is fixed.
Mechanical and electromagnetic are scored separately.

Run:  python fair_nested_check.py      (CPU only, about 5-10 min on 12 cores)
"""
import sys, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

SRC = Path(__file__).resolve().parent.parent / "composite_full_model_2026_11_25"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import run_full_composite_model as m  # noqa: E402  (its main() is not run on import)

S = pd.read_csv(SRC / "composite_dataset_extended.csv")
for c in m.ab.BASE_INPUT_COLS + m.ALL_TARGETS:
    S[c] = S[c].astype(float)

# ---- pre-declared grids -------------------------------------------------------
GRID = {
    "Mechanical": [("linear", 0.0, a, rm) for a in (5.0, 15.0, 40.0) for rm in ("none", "lap", "gbr")]
                + [("rational", p, a, rm) for p in ((8.0, 8.0), (10.0, 7.0))
                   for a in (5.0, 15.0, 40.0) for rm in ("none", "lap", "gbr")],
    "Electromagnetic": [(k, a, rm) for k in (0.0, 2.0, 3.5, 5.0) for a in (3.0, 8.0)
                        for rm in ("none", "lap", "gbr")],
}
TARGETS = {"Mechanical": m.MECH_TARGETS, "Electromagnetic": m.EM_TARGETS}


def build(group, cfg):
    if group == "Mechanical":
        mode, p, a, rm = cfg
        return m.SingleMechMultiplicativeModel(mode, p, a, 1.5, rm)
    k, a, rm = cfg
    return m.SingleEMRegimeModel(k, a, rm)


def nested(group, tr, te, temp=0.08):
    sp = m.BenchmarkSplits(S, TARGETS[group])
    y, grid = sp.y, GRID[group]
    folds = sp.folds(tr)
    active = [(n, w) for n, w in (("LOO", 0.5), ("Forward_A", 0.25), ("Forward_B", 0.25)) if folds[n]]
    wsum = sum(w for _, w in active)
    hard = np.zeros((len(te), y.shape[1])); bma = np.zeros_like(hard); picks = []
    for k in range(y.shape[1]):
        sd = max(float(y[tr[sp.eligible[tr]], k].std()), 1e-10)
        loss = np.zeros(len(grid))
        for ci, cfg in enumerate(grid):
            for n, w in active:
                cnt = sum(len(v) for _, v in folds[n])
                for itr, ite in folds[n]:
                    p = build(group, cfg).fit(S.iloc[itr], y[itr, k]).predict(S.iloc[ite])
                    loss[ci] += (w / wsum) / cnt * float(np.sum(((p - y[ite, k]) / sd) ** 2))
        preds = np.stack([build(group, cfg).fit(S.iloc[tr], y[tr, k]).predict(S.iloc[te]) for cfg in grid])
        best = int(np.argmin(loss))
        wts = np.exp(-(loss - loss.min()) / temp); wts /= wts.sum()
        hard[:, k] = preds[best]
        bma[:, k] = np.exp(wts @ np.log(np.maximum(preds, 1e-9)))
        picks.append(str(grid[best]))
    return hard, bma, picks


def main():
    t0 = time.time()
    rows, per_prop, pick_rows = [], [], []
    for group in ("Mechanical", "Electromagnetic"):
        sp = m.BenchmarkSplits(S, TARGETS[group])
        outer = sp.outer_folds()
        jobs = [(name, tr, te) for name, pairs in outer.items() for tr, te in pairs]
        res = Parallel(n_jobs=-2)(delayed(nested)(group, tr, te) for _, tr, te in jobs)
        for mode, idx in (("hard pick", 0), ("BMA", 1)):
            sc = {}
            for name in outer:
                err = np.vstack([r[idx] - sp.y[te] for (nm, _, te), r in zip(jobs, res) if nm == name])
                scale = sp.sd_test if name == "Test" else sp.sd_val
                sc[name] = float(np.mean(np.sqrt(np.mean(err ** 2, axis=0)) / scale))
                if name == "Test":
                    for k, prop in enumerate(TARGETS[group]):
                        per_prop.append({"Group": group, "Mode": mode, "Property": prop,
                                         "Test_MAE": float(np.mean(np.abs(err[:, k]))),
                                         "Too_low": int(np.sum(err[:, k] < 0))})
            sc["Scheme_A"] = 0.5 * (sc["LOO"] + sc["Forward_A"])
            sc["Scheme_B"] = 0.5 * (sc["LOO"] + sc["Forward_B"])
            sc["Selection"] = 0.5 * (sc["Scheme_A"] + sc["Scheme_B"])
            rows.append({"Group": group, "Mode": mode, "Grid_size": len(GRID[group]), **sc})
        test_picks = [r[2] for (nm, _, _), r in zip(jobs, res) if nm == "Test"][0]
        for prop, pk in zip(TARGETS[group], test_picks):
            pick_rows.append({"Group": group, "Property": prop, "Setting_picked_for_test": pk})
    scores = pd.DataFrame(rows)
    cols = ["Group", "Mode", "Grid_size", "LOO", "Forward_A", "Forward_B", "Scheme_A", "Scheme_B", "Selection", "Test"]
    scores[cols].to_csv(OUT / "fair_nested_scores.csv", index=False)
    pd.DataFrame(per_prop).to_csv(OUT / "fair_nested_test_per_property.csv", index=False)
    pd.DataFrame(pick_rows).to_csv(OUT / "fair_nested_test_picks.csv", index=False)
    pd.set_option("display.width", 220)
    print(scores[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(per_prop).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(pick_rows).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
