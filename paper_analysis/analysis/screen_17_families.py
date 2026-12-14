"""17-family mechanical screen for the ICMLT 2027 draft, re-run from code.

Seventeen scikit-learn families x three input sets (composition; + DFT modulus; + DFT and MD modulus)
= 51 variants. Each family has a small fixed grid, declared here before running. Within each variant the
setting is chosen by validation only: selection = mean of the Scheme A and Scheme B combined nRMSE
(Scheme A = LOOCV + train <=4 -> predict 5 wt%; Scheme B = LOOCV + 8 series-forward cases), exactly the
splits used for the networks. The 7 wt% test (#4, #7, #17, #21) is scored once for the chosen setting.

DFT and MD values beyond the simulated points are extrapolated per series with the rule of
dft_multifidelity.dft_values (linear continuation), using only the training samples of each fold.

Run:  python screen_17_families.py      (CPU, a few minutes)
Writes: screen_17_families.csv, screen_17_settings.json
"""
import json, os, sys, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge, HuberRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import LinearSVR, SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "composite_extrapolation"))
import dft_multifidelity as dm  # noqa: E402
es, ab = dm.es, dm.ab

df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
df["Phase"] = df.apply(ab.phase_of_row, axis=1)
y = df[ab.TARGET_COLS].values.astype(float)
yg = y[:, ab.group_indices(dm.G)]
es.SERIES_FORWARD = False; spA = es.Splits(df, y)
es.SERIES_FORWARD = True; spB = es.Splits(df, y)
es.SERIES_FORWARD = False


def multi(est):
    return lambda: MultiOutputRegressor(est())


# family -> (kind, {setting label: constructor})
FAMILIES = {
    "Ridge": ("linear", {f"alpha={a}": (lambda a=a: Ridge(alpha=a)) for a in (0.1, 1, 10, 100)}),
    "Lasso": ("linear", {f"alpha={a}": multi(lambda a=a: Lasso(alpha=a, max_iter=50000)) for a in (0.001, 0.01, 0.1)}),
    "Elastic net": ("linear", {f"alpha={a}": multi(lambda a=a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=50000))
                               for a in (0.001, 0.01, 0.1)}),
    "Bayesian ridge": ("linear", {"default": multi(BayesianRidge)}),
    "PLS": ("linear", {f"components={n}": (lambda n=n: PLSRegression(n_components=n)) for n in (1, 2, 3)}),
    "Huber": ("linear", {f"alpha={a}": multi(lambda a=a: HuberRegressor(alpha=a, max_iter=5000)) for a in (0.0001, 1.0)}),
    "Linear SVR": ("linear", {f"C={c}": multi(lambda c=c: LinearSVR(C=c, epsilon=0.1, max_iter=100000, random_state=0))
                              for c in (0.1, 1, 10)}),
    "Kernel ridge (RBF)": ("kernel", {f"alpha={a},gamma={g}": (lambda a=a, g=g: KernelRidge(alpha=a, kernel="rbf", gamma=g))
                                      for a in (0.1, 1) for g in (0.05, 0.2)}),
    "Kernel ridge (poly 2)": ("kernel", {f"alpha={a}": (lambda a=a: KernelRidge(alpha=a, kernel="poly", degree=2, coef0=1))
                                         for a in (0.1, 1, 10)}),
    "SVR (RBF)": ("kernel", {f"C={c},eps={e}": multi(lambda c=c, e=e: SVR(kernel="rbf", C=c, epsilon=e))
                             for c in (1, 10) for e in (0.05, 0.2)}),
    # GP kernels are built in run_variant (ARD length scales need the feature count)
    "GP (RBF)": ("kernel", {"ARD RBF + white noise, marginal likelihood": None}),
    "GP (Matern 5/2)": ("kernel", {"ARD Matern 5/2 + white noise, marginal likelihood": None}),
    "k-nearest neighbours": ("tree", {f"k={k}": (lambda k=k: KNeighborsRegressor(n_neighbors=k, weights="distance"))
                                      for k in (2, 3, 5)}),
    "Decision tree": ("tree", {f"depth={d}": (lambda d=d: DecisionTreeRegressor(max_depth=d, random_state=0)) for d in (2, 3)}),
    "Random forest": ("tree", {f"min_leaf={m}": (lambda m=m: RandomForestRegressor(300, min_samples_leaf=m, random_state=0))
                               for m in (1, 3)}),
    "Extra trees": ("tree", {f"min_leaf={m}": (lambda m=m: ExtraTreesRegressor(300, min_samples_leaf=m, random_state=0))
                             for m in (1, 3)}),
    "Gradient boosting": ("tree", {f"lr={l}": multi(lambda l=l: GradientBoostingRegressor(n_estimators=200, learning_rate=l,
                                                                                         max_depth=2, random_state=0))
                                   for l in (0.05, 0.2)}),
}
INPUTS = ("composition", "+DFT", "+DFT+MD")


def sim_values(col, known, comps):
    """DFT or MD of each composition, extrapolated per series from the known samples (dm.dft_values rule)."""
    old, dm.DFT = dm.DFT, col
    try:
        return dm.dft_values(df, known, comps)
    finally:
        dm.DFT = old


def X_for(train, comps, inputs):
    base = np.array([es.composition(p, c, g, dm.MAGNETIC_WT) for p, c, g in comps], float)
    X = ab.with_physics_features(base)
    if inputs != "composition":
        X = np.column_stack([X, sim_values("DFT_Modulus_GPa", train, comps)])
    if inputs == "+DFT+MD":
        X = np.column_stack([X, sim_values("MD_Modulus_GPa", train, comps)])
    return X


def fit_pred(make, inputs, tr, comps_te):
    Xtr, Xte = X_for(tr, dm.comps_of(df, tr), inputs), X_for(tr, comps_te, inputs)
    if Xtr.shape[1] != 10 + (inputs != "composition") + (inputs == "+DFT+MD"):
        raise ValueError("unexpected feature count")
    sx, sy = StandardScaler().fit(Xtr), StandardScaler().fit(yg[tr])
    m = make().fit(sx.transform(Xtr), sy.transform(yg[tr]))
    return sy.inverse_transform(np.asarray(m.predict(sx.transform(Xte))).reshape(len(comps_te), -1))


def score(make, inputs, sp):
    oof = np.full_like(yg, np.nan)
    for tr, te in sp.loo:
        oof[te] = fit_pred(make, inputs, tr, dm.comps_of(df, te))
    inner = np.vstack([fit_pred(make, inputs, tr, dm.comps_of(df, te)) for tr, te, _ in sp.fwd_cases])
    test = fit_pred(make, inputs, sp.test_train, dm.comps_of(df, sp.test))
    return es.summary_row(es._metrics(yg, oof, inner, test, sp, dm.G)), test


def run_variant(family, inputs):
    kind, grid = FAMILIES[family]
    feats = 10 + (inputs != "composition") + (inputs == "+DFT+MD")
    best = None
    for label, make in grid.items():
        if family.startswith("GP"):   # ARD length scales must match the feature count
            base_k = RBF if "RBF" in family else Matern
            kw = {} if base_k is RBF else {"nu": 2.5}
            make = (lambda bk=base_k, kw=kw: GaussianProcessRegressor(
                kernel=C(1.0) * bk(np.ones(feats), (1e-2, 1e3), **kw) + WhiteKernel(0.1, (1e-4, 1)),
                n_restarts_optimizer=2, random_state=0))
        rA, test = score(make, inputs, spA)
        rB, _ = score(make, inputs, spB)
        sel = 0.5 * (rA["Combined_nRMSE"] + rB["Combined_nRMSE"])
        if best is None or sel < best["Selection"]:
            # extrapolation shape: elastic modulus along Fe 1 + CNT 1 + graphene, trained on all 21 samples
            curve = fit_pred(make, inputs, np.arange(21), [("Fe", 1, g) for g in (7, 10)])
            best = {"Family": family, "Kind": kind, "Inputs": inputs, "Setting": label,
                    "Scheme_A": rA["Combined_nRMSE"], "Scheme_B": rB["Combined_nRMSE"], "Selection": sel,
                    "Test": rA["Forward_nRMSE"], "Too_low": int((test < yg[spA.test]).sum()),
                    "E_7wt": curve[0, 0], "E_10wt": curve[1, 0]}
    return best


def main():
    jobs = list(itertools.product(FAMILIES, INPUTS))
    rows = Parallel(n_jobs=-2)(delayed(run_variant)(f, i) for f, i in jobs)
    t = pd.DataFrame(rows).sort_values("Selection").reset_index(drop=True)
    t["E_change_7_to_10"] = t.E_10wt - t.E_7wt
    t.to_csv(HERE / "screen_17_families.csv", index=False)
    json.dump({f: {"kind": k, "settings": list(g)} for f, (k, g) in FAMILIES.items()},
              open(HERE / "screen_17_settings.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    from scipy.stats import spearmanr
    print("Spearman selection vs test:", round(spearmanr(t.Selection, t.Test).statistic, 3))
    for k, d in t.groupby("Kind"):
        print(k, "selection", round(d.Selection.median(), 3), "test", round(d.Test.median(), 3))


if __name__ == "__main__":
    main()
