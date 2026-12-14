"""Uncertainty of the 7 wt% test scores and of the validation-vs-test rank correlations (ICMLT 2027 draft).

No network is retrained. Test predictions are read from the saved run folders; the two nested models
(two-regime microwave, multiplicative mechanical) are re-fitted on CPU for the test fold only, with the
grids and rules of fair_nested_check.py.

Test nRMSE = mean over properties of RMSE / SD of that property over all 21 samples (population SD),
as in the paper. With four test samples there are 4^4 = 256 equally likely bootstrap resamples, so the
bootstrap is enumerated exactly instead of sampled.

Run:  python test_uncertainty.py        (about 1-2 min on CPU)
Writes: test_score_intervals.csv, paired_comparisons.csv, rank_correlations.csv (next to this file).
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CW = HERE.parent.parent  # repository root
EX = CW / "composite_extrapolation"
RES = EX / "results_extrapolation"
DATA = pd.read_csv(EX / "composite_dataset_extended.csv")
EM = ["Absorbance_dB", "Attenuation_S21_dB"]
MECH = ["ElasticModulus_GPa", "ImpactEnergy_kJm2", "StorageModulus_GPa", "LossModulus_MPa", "Tg_C"]
TEST_IDS = [4, 7, 17, 21]
SD = {t: DATA[t].std(ddof=0) for t in EM + MECH}
RNG = np.random.default_rng(0)


def from_long(path, group, model):
    p = pd.read_csv(path)
    p = p[(p.Group == group) & (p.Model == model)]
    props = EM if group == "Electromagnetic" else MECH
    P = np.array([[p[(p.Sample_ID == s) & (p.Target == t)].Predicted.iloc[0] for t in props] for s in TEST_IDS])
    Y = np.array([[p[(p.Sample_ID == s) & (p.Target == t)].Measured.iloc[0] for t in props] for s in TEST_IDS])
    return P, Y


def m4_dft():
    p = pd.read_csv(RES / "dft_multifidelity" / "test_predictions.csv")
    names = ["Elastic modulus (GPa)", "Impact energy (kJ/m²)", "Storage modulus (GPa)", "Loss modulus (MPa)", "Tg (°C)"]
    p["id"] = p.Sample_ID.str.lstrip("#").astype(int)
    p = p.set_index("id").loc[TEST_IDS]
    return p[[n + " predicted" for n in names]].values, p[[n + " measured" for n in names]].values


def m5_pooled():
    p = pd.read_csv(CW / "mechanical_adaptive_pooling_test" / "results" / "run_2026-11-25_15-48-15_238029"
                    / "held_out_predictions.csv")
    p = p[p.Split == "Test"]
    P = np.array([[p[(p.Sample_ID == s) & (p.Property == t)].Predicted.iloc[0] for t in MECH] for s in TEST_IDS])
    Y = np.array([[p[(p.Sample_ID == s) & (p.Property == t)].Measured.iloc[0] for t in MECH] for s in TEST_IDS])
    return P, Y


def nested_bma(group):
    sys.path.insert(0, str(CW / "fair_nested_check_2026_11_26"))
    import fair_nested_check as fn
    sp = fn.m.BenchmarkSplits(fn.S, fn.TARGETS[group])
    tr, te = sp.outer_folds()["Test"][0]
    ids = [int(i) + 1 for i in te]
    _, bma, _ = fn.nested(group, tr, te)
    order = [ids.index(s) for s in TEST_IDS]
    return bma[order], sp.y[te][order]


def nrmse(P, Y, props):
    sd = np.array([SD[t] for t in props])
    return float(np.mean(np.sqrt(np.mean((P - Y) ** 2, axis=0)) / sd))


RESAMPLES = np.array(list(itertools.product(range(4), repeat=4)))


def boot(P, Y, props):
    return np.array([nrmse(P[r], Y[r], props) for r in RESAMPLES])


def models():
    m4 = RES / "model_4_three_seeds_2026-10-24_02-52-23" / "forward_split_predictions.csv"
    m13 = RES / "model_13_gp_physics_2026-10-24_16-07-48" / "forward_split_predictions.csv"
    m5 = RES / "model_5_mech_linear_skip_2026-10-24_07-07-00" / "forward_split_predictions.csv"
    m8 = RES / "model_8_mech_halpin_tsai_2026-10-24_10-13-19" / "forward_split_predictions.csv"
    E, M = "Electromagnetic", "Mechanical"
    return [
        (E, "E1 residual NN (SiLU+MSE)", "clean", from_long(m4, E, "Pair 1: SiLU + MSE")),
        (E, "E2 residual NN (Tanh+MSE)", "clean", from_long(m4, E, "Pair 2: Tanh + MSE")),
        (E, "Ridge regression", "clean", from_long(m4, E, "Baseline: ridge regression")),
        (E, "Gaussian process", "clean", from_long(m13, E, "Pair 2: GP + constant mean")),
        (E, "Percolation curve", "exploratory", from_long(m13, E, "Pair 3: physics curve + no correction")),
        (E, "Two-regime (nested)", "exploratory", nested_bma(E)),
        (M, "M1 plain NN", "clean", from_long(m4, M, "Pair 1: Tanh + MSE")),
        (M, "Ridge regression", "clean", from_long(m4, M, "Baseline: ridge regression")),
        (M, "M2 linear path + NN", "clean", from_long(m5, M, "Pair 1: GELU + MSE")),
        (M, "M3 Halpin-Tsai + NN", "exploratory", from_long(m8, M, "Pair 1: SiLU + MSE")),
        (M, "M4 ridge + DFT", "exploratory", m4_dft()),
        (M, "M5 pooled ridge", "exploratory", m5_pooled()),
        (M, "Multiplicative (nested)", "exploratory", nested_bma(M)),
    ]


PAIRS = [("Electromagnetic", "Gaussian process", "Ridge regression"),
         ("Electromagnetic", "Ridge regression", "E2 residual NN (Tanh+MSE)"),
         ("Electromagnetic", "Gaussian process", "E2 residual NN (Tanh+MSE)"),
         ("Electromagnetic", "Two-regime (nested)", "Gaussian process"),
         ("Mechanical", "Ridge regression", "M1 plain NN"),
         ("Mechanical", "M2 linear path + NN", "Ridge regression"),
         ("Mechanical", "M2 linear path + NN", "M1 plain NN"),
         ("Mechanical", "M3 Halpin-Tsai + NN", "M2 linear path + NN"),
         ("Mechanical", "Multiplicative (nested)", "M5 pooled ridge")]


def rank_corr(val, test, n_boot=10000, n_perm=20000):
    val, test = np.asarray(val, float), np.asarray(test, float)
    rho = spearmanr(val, test).statistic
    perm = np.array([spearmanr(val, RNG.permutation(test)).statistic for _ in range(n_perm)])
    p = float((np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (n_perm + 1))
    bs = []
    for _ in range(n_boot):
        i = RNG.integers(0, len(val), len(val))
        if np.ptp(val[i]) > 0 and np.ptp(test[i]) > 0:
            bs.append(spearmanr(val[i], test[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, lo, hi, p


def correlations():
    rows = []
    s2 = pd.read_csv(RES / "model_4_three_seeds_2026-10-24_02-52-23" / "stage2_every_function_pair.csv")
    cand = pd.read_csv(RES / "series_forward_selection" / "every_candidate.csv")
    for g in ("Electromagnetic", "Mechanical"):
        t = s2[s2.Group == g]
        rows.append((g, "Scheme A, 28 activation-loss pairs (model 4)", len(t), *rank_corr(t.Combined_nRMSE, t.Forward_nRMSE)))
        c = cand[(cand.Group == g)].dropna(subset=["Combined_nRMSE", "Forward_nRMSE"])
        rows.append((g, "Scheme B, all series-forward candidates", len(c), *rank_corr(c.Combined_nRMSE, c.Forward_nRMSE)))
    scr = HERE / "screen_17_families.csv"
    if scr.exists():
        s = pd.read_csv(scr)
        rows.append(("Mechanical", "17-family screen, 51 variants (selection vs test)", len(s), *rank_corr(s.Selection, s.Test)))
    return pd.DataFrame(rows, columns=["Group", "Candidates", "n", "Spearman", "CI_low", "CI_high", "p_permutation"])


def main():
    out, B = [], {}
    for g, name, status, (P, Y) in models():
        props = EM if g == "Electromagnetic" else MECH
        b = boot(P, Y, props)
        loo = [nrmse(np.delete(P, i, 0), np.delete(Y, i, 0), props) for i in range(4)]
        B[(g, name)] = b
        out.append({"Group": g, "Model": name, "Status": status, "Test_nRMSE": nrmse(P, Y, props),
                    "Boot_2.5": np.percentile(b, 2.5), "Boot_97.5": np.percentile(b, 97.5),
                    "Leave_one_out_min": min(loo), "Leave_one_out_max": max(loo)})
    t = pd.DataFrame(out)
    t.to_csv(HERE / "test_score_intervals.csv", index=False)
    pr = []
    for g, a, b in PAIRS:
        d = B[(g, a)] - B[(g, b)]
        pr.append({"Group": g, "A": a, "B": b, "A_better_share": float(np.mean(d < 0) + 0.5 * np.mean(d == 0)),
                   "Diff_2.5": np.percentile(d, 2.5), "Diff_97.5": np.percentile(d, 97.5)})
    pr = pd.DataFrame(pr)
    pr.to_csv(HERE / "paired_comparisons.csv", index=False)
    rc = correlations()
    rc.to_csv(HERE / "rank_correlations.csv", index=False)
    pd.set_option("display.width", 200)
    f = lambda x: f"{x:.3f}"
    print(t.to_string(index=False, float_format=f)); print()
    print(pr.to_string(index=False, float_format=f)); print()
    print(rc.to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
