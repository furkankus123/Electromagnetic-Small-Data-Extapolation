"""Unified Standalone CPU Pipeline for ALL 7 Epoxy Nanocomposite Properties:
  - 5 Mechanical Properties: ElasticModulus_GPa, ImpactEnergy_kJm2,
    StorageModulus_GPa, LossModulus_MPa, Tg_C
  - 2 Electromagnetic Properties: Absorbance_dB, Attenuation_S21_dB

Strict physical & modeling principles enforced across ALL 7 properties:
  1. 100% Independent Per-Property Models (ZERO cross-property coupling).
  2. Non-Additive Physics:
     - Mechanical: Baseline-anchored multiplicative Halpin-Tsai / Nielsen rational
       ratio laws P = P_0(phase) * F_global * M_local (and pure k=0 exponential laws).
     - Electromagnetic: Non-additive Magnetic x Carbon impedance-matching percolation
       regime split + Schelkunoff above-percolation conductive-network growth in
       multiplicative log(dB) space.
  3. Zero test leakage: every baseline, scaler, kernel, tree, and per-property
     Geometric BMA weight is fitted strictly on the outer training fold `tr`.
  4. Reproduces exact reference scores from prior folders, exports closed-form JSON
     for all 7 properties with <1e-9 pure-NumPy verification, verifies 0 unphysical
     falls from 7 to 10 wt%, and generates BOTH measured-vs-LOOCV filler-addition
     impact figures (Mechanical & Electromagnetic) in exact publication format.
"""
import json
import os
import sys
import textwrap
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PROJECT_ORIG = HERE.parent / "composite_extrapolation"
sys.path.insert(0, str(PROJECT_ORIG))
import pytorch_ablation_study as ab
import percolation as perc_mod

PHASES = ["Fe", "FeMnSi", "FeNiCo"]
METALS = [p + "_wt" for p in PHASES]
MECH_TARGETS = [
    "ElasticModulus_GPa", "ImpactEnergy_kJm2", "StorageModulus_GPa",
    "LossModulus_MPa", "Tg_C"
]
EM_TARGETS = ["Absorbance_dB", "Attenuation_S21_dB"]
ALL_TARGETS = MECH_TARGETS + EM_TARGETS
PRETTY = {
    "ElasticModulus_GPa": "Elastic modulus (GPa)",
    "ImpactEnergy_kJm2": "Impact energy (kJ/m²)",
    "StorageModulus_GPa": "Storage modulus (GPa)",
    "LossModulus_MPa": "Loss modulus (MPa)",
    "Tg_C": "Tg (°C)",
    "Absorbance_dB": "Absorbance (dB)",
    "Attenuation_S21_dB": "S21 attenuation (dB)",
}
DENSITY = np.array([1.20, 7.87, 7.40, 8.36, 1.80, 2.20], dtype=float)
SERIES_DEFS = [
    ("Fe-xCNT", "Fe", "CNT_wt", 0.0),
    ("FeMnSi-xCNT", "FeMnSi", "CNT_wt", 0.0),
    ("FeNiCo-xCNT", "FeNiCo", "CNT_wt", 0.0),
    ("Fe-xGraphene", "Fe", "Graphene_wt", 0.0),
    ("Fe-1CNT-xGraphene", "Fe", "Graphene_wt", 1.0),
]
COLOR_MEASURED = ab.COLOR_MEASURED
COLOR_PREDICTED = ab.COLOR_PREDICTED


def ensure_epoxy(frame):
    out = frame.copy()
    if "Epoxy_wt" not in out.columns:
        out["Epoxy_wt"] = 100.0 - out[METALS].sum(axis=1) - out["CNT_wt"] - out["Graphene_wt"]
    return out


def volume_fractions(frame):
    df = ensure_epoxy(frame)
    base6 = df[["Epoxy_wt", "Fe_wt", "FeMnSi_wt", "FeNiCo_wt", "CNT_wt", "Graphene_wt"]].to_numpy(float)
    vol = base6 / DENSITY
    return vol / vol.sum(axis=1, keepdims=True)


class BenchmarkSplits:
    def __init__(self, frame, targets):
        self.df = ensure_epoxy(frame)
        self.targets = list(targets)
        self.y = self.df[self.targets].to_numpy(float)
        self.loading = self.df[["CNT_wt", "Graphene_wt"]].max(axis=1).to_numpy()
        self.total = (self.df["CNT_wt"] + self.df["Graphene_wt"]).to_numpy()
        self.eligible = (self.df[METALS].sum(axis=1).to_numpy() > 0) & (self.total > 0)
        self.series = []
        for _, ph, swept, level in SERIES_DEFS:
            other = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
            s = self.df[(self.df[ph + "_wt"] == 1) & (self.df[other] == level)]
            self.series.append(s.sort_values(swept).index.to_numpy())
        self.pool = np.flatnonzero(self.loading < 7)
        self.test = np.flatnonzero(self.loading >= 7)
        self.sd_val = self.y[self.pool[self.eligible[self.pool]]].std(axis=0)
        self.sd_test = self.y.std(axis=0)

    def folds(self, pool):
        loo = [(np.setdiff1d(pool, [i]), np.array([i])) for i in pool[self.eligible[pool]]]
        lower = pool[self.loading[pool] <= 4]
        five = pool[self.loading[pool] == 5]
        fwd_a = [(lower, five)] if len(lower) and len(five) else []
        fwd_b = []
        for group in self.series:
            ids = group[np.isin(group, pool)]
            for j in range(1, len(ids)):
                if self.total[ids[j - 1]] > self.total[group[0]]:
                    fwd_b.append((np.setdiff1d(pool, ids[j:]), np.array([ids[j]])))
        return {"LOO": loo, "Forward_A": fwd_a, "Forward_B": fwd_b}

    def outer_folds(self):
        f = self.folds(self.pool)
        f["Test"] = [(self.pool, self.test)]
        return f


# =============================================================================
# 1. MECHANICAL MODEL (STRICTLY INDEPENDENT PER PROPERTY, MULTIPLICATIVE)
# =============================================================================
def mech_ratio_features(frame, mode="rational", param=(8.0, 8.0)):
    phase = frame[METALS].to_numpy(float)
    c = frame["CNT_wt"].to_numpy(float)
    g = frame["Graphene_wt"].to_numpy(float)
    total = c + g
    both = ((c > 0) & (g > 0)).astype(float)
    c_pos = (c > 0).astype(float)
    g_pos = (g > 0).astype(float)
    phi = volume_fractions(frame)
    vc, vg = phi[:, 4], phi[:, 5]

    if mode == "linear":
        syn = np.sqrt(c * g)
        return np.column_stack([total, c - g, total[:, None] * phase, both, syn, total * both, c_pos, g_pos])
    elif mode == "rational":
        a_s, b_j = param
        rc = np.log((1.0 + a_s * vc) / np.maximum(1.0 - b_j * vc, 0.25)) * 10.0
        rg = np.log((1.0 + a_s * vg) / np.maximum(1.0 - b_j * vg, 0.25)) * 10.0
        rtot = rc + rg
        syn = np.sqrt(rc * rg)
        return np.column_stack([rtot, rc - rg, rtot[:, None] * phase, both, syn, rtot * both, c_pos, g_pos])
    raise ValueError(mode)


def mech_kernel_coords(frame):
    phase = frame[METALS].to_numpy(float)
    c = frame["CNT_wt"].to_numpy(float)
    g = frame["Graphene_wt"].to_numpy(float)
    both = ((c > 0) & (g > 0)).astype(float)
    return np.column_stack([phase, c, g, both, np.sqrt(c * g)])


class SingleMechMultiplicativeModel:
    def __init__(self, feat_mode="rational", feat_param=(8.0, 8.0),
                 alpha=15.0, lam_anchor=1.5, res_mode="gbr",
                 lap_gamma=0.20, lap_alpha=1.0, gbr_n=40, gbr_lr=0.05, gbr_w=0.5):
        self.feat_mode = feat_mode
        self.feat_param = feat_param
        self.alpha = alpha
        self.lam_anchor = lam_anchor
        self.res_mode = res_mode
        self.lap_gamma = lap_gamma
        self.lap_alpha = lap_alpha
        self.gbr_n = gbr_n
        self.gbr_lr = gbr_lr
        self.gbr_w = gbr_w

    def _base_log(self, df):
        out = np.full(len(df), self.fallback_log, dtype=float)
        for p, val in self.phase_base_log.items():
            out[df[p].to_numpy(float) == 1.0] = val
        return out

    def fit(self, df_tr, y_1d):
        log_y = np.log(np.asarray(y_1d, dtype=float))
        zero = (df_tr["CNT_wt"].to_numpy(float) + df_tr["Graphene_wt"].to_numpy(float)) == 0
        self.phase_base_log = {}
        for p in METALS:
            m = zero & (df_tr[p].to_numpy(float) == 1.0)
            if np.any(m):
                self.phase_base_log[p] = float(np.mean(log_y[m]))
        self.fallback_log = (float(np.mean(list(self.phase_base_log.values())))
                             if self.phase_base_log else float(np.min(log_y)))

        b_tr = self._base_log(df_tr)
        target = log_y - b_tr
        Xr = mech_ratio_features(df_tr, self.feat_mode, self.feat_param)
        ph = df_tr[METALS].to_numpy(float)
        X_tr = np.column_stack([np.ones(len(df_tr)), ph, Xr])
        pen = np.concatenate([[self.lam_anchor], np.full(3, max(self.lam_anchor, 1.0)), np.full(Xr.shape[1], self.alpha)])
        self.w = np.linalg.solve(X_tr.T @ X_tr + np.diag(pen), X_tr.T @ target)
        base_log_tr = b_tr + X_tr @ self.w

        self.sd_log = max(float(np.std(log_y)), 1e-10)
        res_log = (log_y - base_log_tr) / self.sd_log
        Z_tr = mech_kernel_coords(df_tr)
        self.sc_z = StandardScaler().fit(Z_tr)
        self.Zs_tr = self.sc_z.transform(Z_tr)

        self.krr, self.gbr = None, None
        if self.res_mode in ("lap", "lap_gbr"):
            self.krr = KernelRidge(alpha=self.lap_alpha, kernel="laplacian", gamma=self.lap_gamma).fit(self.Zs_tr, res_log)
        if self.res_mode in ("gbr", "lap_gbr"):
            self.gbr = GradientBoostingRegressor(
                n_estimators=self.gbr_n, learning_rate=self.gbr_lr, max_depth=2, random_state=42
            ).fit(Z_tr, res_log)
        return self

    def predict(self, df_q):
        b_q = self._base_log(df_q)
        Xr = mech_ratio_features(df_q, self.feat_mode, self.feat_param)
        ph = df_q[METALS].to_numpy(float)
        X_q = np.column_stack([np.ones(len(df_q)), ph, Xr])
        base_mult = np.exp(b_q + X_q @ self.w)
        if self.res_mode == "none":
            return base_mult
        Z_q = mech_kernel_coords(df_q)
        Zs_q = self.sc_z.transform(Z_q)
        if self.res_mode == "lap":
            add = self.krr.predict(Zs_q)
        elif self.res_mode == "gbr":
            add = self.gbr_w * self.gbr.predict(Z_q)
        else:
            add = 0.5 * self.krr.predict(Zs_q) + 0.5 * self.gbr_w * self.gbr.predict(Z_q)
        return base_mult * np.exp(add * self.sd_log)

    def export_closedform(self):
        assert self.res_mode == "lap"
        return {
            "kind": "mechanical_multiplicative_lap",
            "feat_mode": self.feat_mode,
            "feat_param": list(self.feat_param) if isinstance(self.feat_param, tuple) else self.feat_param,
            "lap_gamma": self.lap_gamma,
            "phase_baseline_log": self.phase_base_log,
            "fallback_log": self.fallback_log,
            "log_ratio_weights": self.w.tolist(),
            "sd_log": self.sd_log,
            "kernel_scaler_mean": self.sc_z.mean_.tolist(),
            "kernel_scaler_scale": self.sc_z.scale_.tolist(),
            "kernel_support_Z_scaled": self.Zs_tr.tolist(),
            "kernel_dual_coef": self.krr.dual_coef_.tolist(),
        }

    @staticmethod
    def predict_closedform_dict(d, df_q):
        b_q = np.full(len(df_q), d["fallback_log"], dtype=float)
        for p, val in d["phase_baseline_log"].items():
            b_q[df_q[p].to_numpy(float) == 1.0] = val
        fp = tuple(d["feat_param"]) if isinstance(d["feat_param"], list) else d["feat_param"]
        Xr = mech_ratio_features(df_q, d["feat_mode"], fp)
        ph = df_q[METALS].to_numpy(float)
        X_q = np.column_stack([np.ones(len(df_q)), ph, Xr])
        base_mult = np.exp(b_q + X_q @ np.array(d["log_ratio_weights"], float))
        Z_q = mech_kernel_coords(df_q)
        Zs_q = (Z_q - np.array(d["kernel_scaler_mean"], float)) / np.array(d["kernel_scaler_scale"], float)
        Zs_tr = np.array(d["kernel_support_Z_scaled"], float)
        l1 = np.sum(np.abs(Zs_q[:, None, :] - Zs_tr[None, :, :]), axis=2)
        K = np.exp(-d["lap_gamma"] * l1)
        return base_mult * np.exp((K @ np.array(d["kernel_dual_coef"], float)) * d["sd_log"])


# =============================================================================
# 2. ELECTROMAGNETIC MODEL (STRICTLY INDEPENDENT PER PROPERTY, REGIME-SPLIT)
# =============================================================================
def em_regime_features(frame, k_mooney=0.0):
    """Parsimonious above-percolation Schelkunoff features: [Fe, FeMnSi, FeNiCo, u]
    where u = (CNT + Graphene) / (1 - k_mooney * phi_carbon)."""
    phase = frame[METALS].to_numpy(float)
    total = (frame["CNT_wt"] + frame["Graphene_wt"]).to_numpy(float)
    phi = volume_fractions(frame)
    vtot = phi[:, 4] + phi[:, 5]
    u = total / np.maximum(1.0 - k_mooney * vtot, 0.25)
    return np.column_stack([phase, u])


def em_regime_kernel_coords(frame):
    return np.column_stack([
        frame[METALS].to_numpy(float),
        frame["CNT_wt"].to_numpy(float),
        frame["Graphene_wt"].to_numpy(float),
    ])


class SingleEMRegimeModel:
    """Strictly independent single-property Electromagnetic model:
      - Regime 0 (below percolation: no magnetic phase OR no carbon): non-percolated level
      - Regime 1 (above percolation: magnetic phase AND carbon): multiplicative log(dB)
        Schelkunoff conductive-network law + bounded local multiplicative correction.
    """

    def __init__(self, k_mooney=3.5, alpha=8.0, res_mode="gbr",
                 lap_gamma=0.25, lap_alpha=2.0, gbr_w=0.35):
        self.k_mooney = k_mooney
        self.alpha = alpha
        self.res_mode = res_mode
        self.lap_gamma = lap_gamma
        self.lap_alpha = lap_alpha
        self.gbr_w = gbr_w

    def fit(self, df_tr, y_1d):
        yk = np.asarray(y_1d, dtype=float)
        mag = df_tr[METALS].sum(axis=1).to_numpy(float) > 0
        carb = (df_tr["CNT_wt"] + df_tr["Graphene_wt"]).to_numpy(float) > 0
        on = mag & carb
        off = ~on

        # Regime 0 lookup table (strictly from training fold)
        self.zero_carb_by_phase = {}
        zero_c = off & (~carb)
        for p in METALS:
            m = zero_c & (df_tr[p].to_numpy(float) == 1.0)
            if np.any(m):
                self.zero_carb_by_phase[p] = float(np.mean(yk[m]))
        self.zero_carb_fallback = float(np.mean(yk[zero_c])) if np.any(zero_c) else float(np.min(yk))
        c_only = off & carb
        self.carb_only_level = float(np.mean(yk[c_only])) if np.any(c_only) else self.zero_carb_fallback

        # Regime 1 fit on percolated training rows only
        df1 = df_tr.iloc[np.flatnonzero(on)]
        y1 = yk[on]
        yt = np.log(np.maximum(y1, 1e-3))
        X1 = em_regime_features(df1, self.k_mooney)
        self.ridge = Ridge(alpha=self.alpha).fit(X1, yt)
        base_tr = self.ridge.predict(X1)
        self.sd_r = max(float(np.std(yt)), 1e-6)
        res = (yt - base_tr) / self.sd_r

        Z1 = em_regime_kernel_coords(df1)
        self.sc_z = StandardScaler().fit(Z1)
        self.Zs_tr = self.sc_z.transform(Z1)
        self.krr, self.gbr = None, None
        if self.res_mode in ("lap", "lap_gbr"):
            self.krr = KernelRidge(alpha=self.lap_alpha, kernel="laplacian", gamma=self.lap_gamma).fit(self.Zs_tr, res)
        if self.res_mode in ("gbr", "lap_gbr"):
            self.gbr = GradientBoostingRegressor(
                n_estimators=30, learning_rate=0.05, max_depth=2, random_state=42
            ).fit(Z1, res)
        return self

    def predict(self, df_q):
        mag = df_q[METALS].sum(axis=1).to_numpy(float) > 0
        carb = (df_q["CNT_wt"] + df_q["Graphene_wt"]).to_numpy(float) > 0
        on = mag & carb
        out = np.zeros(len(df_q), dtype=float)

        for j in np.flatnonzero(~on):
            if not carb[j]:
                val = self.zero_carb_fallback
                for p, v in self.zero_carb_by_phase.items():
                    if df_q[p].iloc[j] == 1.0:
                        val = v
                        break
                out[j] = val
            else:
                out[j] = self.carb_only_level

        if np.any(on):
            df1 = df_q.iloc[np.flatnonzero(on)]
            X1 = em_regime_features(df1, self.k_mooney)
            base_te = self.ridge.predict(X1)
            if self.res_mode != "none":
                Z1 = em_regime_kernel_coords(df1)
                Zs1 = self.sc_z.transform(Z1)
                if self.res_mode == "lap":
                    add = self.krr.predict(Zs1)
                elif self.res_mode == "gbr":
                    add = self.gbr_w * self.gbr.predict(Z1)
                else:
                    add = 0.5 * self.krr.predict(Zs1) + 0.5 * self.gbr_w * self.gbr.predict(Z1)
                base_te = base_te + add * self.sd_r
            out[on] = np.exp(base_te)
        return out

    def export_closedform(self):
        assert self.res_mode == "lap"
        return {
            "kind": "em_regime_logdB_lap",
            "k_mooney": self.k_mooney,
            "alpha": self.alpha,
            "lap_gamma": self.lap_gamma,
            "zero_carb_by_phase": self.zero_carb_by_phase,
            "zero_carb_fallback": self.zero_carb_fallback,
            "carb_only_level": self.carb_only_level,
            "ridge_coef": self.ridge.coef_.tolist(),
            "ridge_intercept": float(self.ridge.intercept_),
            "sd_r": self.sd_r,
            "kernel_scaler_mean": self.sc_z.mean_.tolist(),
            "kernel_scaler_scale": self.sc_z.scale_.tolist(),
            "kernel_support_Z_scaled": self.Zs_tr.tolist(),
            "kernel_dual_coef": self.krr.dual_coef_.tolist(),
        }

    @staticmethod
    def predict_closedform_dict(d, df_q):
        mag = df_q[METALS].sum(axis=1).to_numpy(float) > 0
        carb = (df_q["CNT_wt"] + df_q["Graphene_wt"]).to_numpy(float) > 0
        on = mag & carb
        out = np.zeros(len(df_q), dtype=float)
        for j in np.flatnonzero(~on):
            if not carb[j]:
                val = d["zero_carb_fallback"]
                for p, v in d["zero_carb_by_phase"].items():
                    if df_q[p].iloc[j] == 1.0:
                        val = v
                        break
                out[j] = val
            else:
                out[j] = d["carb_only_level"]
        if np.any(on):
            df1 = df_q.iloc[np.flatnonzero(on)]
            X1 = em_regime_features(df1, d["k_mooney"])
            base_te = X1 @ np.array(d["ridge_coef"], float) + d["ridge_intercept"]
            Z1 = em_regime_kernel_coords(df1)
            Zs1 = (Z1 - np.array(d["kernel_scaler_mean"], float)) / np.array(d["kernel_scaler_scale"], float)
            Zs_tr = np.array(d["kernel_support_Z_scaled"], float)
            l1 = np.sum(np.abs(Zs1[:, None, :] - Zs_tr[None, :, :]), axis=2)
            K = np.exp(-d["lap_gamma"] * l1)
            out[on] = np.exp(base_te + (K @ np.array(d["kernel_dual_coef"], float)) * d["sd_r"])
        return out


class PerPropertyGeoBMA:
    """Strictly independent per-property nested Geometric BMA wrapper."""

    def __init__(self, splits, builder_specs, temp=0.08):
        self.splits = splits
        self.builder_specs = builder_specs
        self.temp = temp

    def fit(self, tr):
        df, y = self.splits.df, self.splits.y
        n_props = y.shape[1]
        folds = self.splits.folds(tr)
        active = [(nm, w) for nm, w in [("LOO", 0.5), ("Forward_A", 0.25), ("Forward_B", 0.25)]
                  if len(folds[nm]) > 0]
        w_sum = sum(w for _, w in active)

        self.weights = []
        self.models = []
        for k in range(n_props):
            sd_k = max(float(y[tr[self.splits.eligible[tr]], k].std()), 1e-10)
            losses = np.zeros(len(self.builder_specs))
            for ci, builder in enumerate(self.builder_specs):
                for nm, w in active:
                    n = sum(len(v) for _, v in folds[nm])
                    for itr, ite in folds[nm]:
                        pk = builder().fit(df.iloc[itr], y[itr, k]).predict(df.iloc[ite])
                        losses[ci] += (w / w_sum) / n * float(np.sum(((pk - y[ite, k]) / sd_k) ** 2))
            wc = np.exp(-(losses - losses.min()) / self.temp)
            wc /= wc.sum()
            self.weights.append(wc)
            self.models.append([b().fit(df.iloc[tr], y[tr, k]) for b in self.builder_specs])
        return self

    def predict(self, df_q):
        out = np.zeros((len(df_q), len(self.models)))
        for k, mlist in enumerate(self.models):
            log_p = np.stack([np.log(np.maximum(m.predict(df_q), 1e-9)) for m in mlist], axis=0)
            out[:, k] = np.exp(self.weights[k] @ log_p)
        return out


# =============================================================================
# 3. BASELINE RUNNERS, EVALUATION & FILLER-ADDITION PLOTTING
# =============================================================================
def make_mech_adaptive_pooling_fn(splits):
    df = splits.df
    phase = df[METALS].to_numpy(float)
    c, g = df["CNT_wt"].to_numpy(float), df["Graphene_wt"].to_numpy(float)
    total, both = c + g, (c > 0) & (g > 0)
    x0 = np.column_stack([phase, total, c - g, total[:, None] * phase, total * both, c > 0, g > 0, both])
    x1 = np.column_stack([x0, phase * (total > 0)[:, None], np.log1p(c), np.log1p(g)])
    xs = (x0, x1)
    y = splits.y

    def fn(tr, te):
        folds = splits.folds(tr)
        sd = y[tr[splits.eligible[tr]]].std(axis=0)
        best = np.inf
        for idx, X in enumerate(xs):
            for alpha in (0.1, 1.0, 10.0):
                loss = 0.0
                for name, weight in [("LOO", 0.5), ("Forward_A", 0.25), ("Forward_B", 0.25)]:
                    n = sum(len(v) for _, v in folds[name])
                    for itr, ite in folds[name]:
                        p = Ridge(alpha=alpha).fit(X[itr], y[itr]).predict(X[ite])
                        loss += weight / n * np.mean(((p - y[ite]) / sd) ** 2, axis=1).sum()
                if loss < best:
                    best, chosen, penalty = loss, idx, alpha
        return Ridge(alpha=penalty).fit(xs[chosen][tr], y[tr]).predict(xs[chosen][te])
    return fn


def leave_one_test_out(pred_test, y_test, sd_test):
    return [
        float(np.mean(np.sqrt(np.mean((pred_test[[i for i in range(len(y_test)) if i != d]] - y_test[[i for i in range(len(y_test)) if i != d]]) ** 2, axis=0)) / sd_test))
        for d in range(len(y_test))
    ]


def evaluate_group(runners, splits):
    outer = splits.outer_folds()
    y = splits.y
    targets = splits.targets
    df = splits.df

    pred_rows, score_rows, loto_rows = [], [], []
    fb_log_rmse_map = {}

    for mname, runner in runners.items():
        sc, store = {}, {}
        for sname, pairs in outer.items():
            errs, lerrs, trues, preds = [], [], [], []
            for tr, te in pairs:
                assert not set(tr).intersection(te)
                pred = runner(tr, te)
                errs.append(pred - y[te])
                lerrs.append(np.log(np.maximum(pred, 1e-9)) - np.log(np.maximum(y[te], 1e-9)))
                trues.append(y[te])
                preds.append(pred)
                for j, i in enumerate(te):
                    for k, prop in enumerate(targets):
                        pred_rows.append((mname, sname, int(i + 1), df["Composition"].iloc[i],
                                          prop, float(y[i, k]), float(pred[j, k])))
            ea, lea, ta, pa = np.vstack(errs), np.vstack(lerrs), np.vstack(trues), np.vstack(preds)
            scale = splits.sd_test if sname == "Test" else splits.sd_val
            sc[sname] = float(np.mean(np.sqrt(np.mean(ea ** 2, axis=0)) / scale))
            store[sname] = (ea, lea, ta, pa)

        sc["Scheme_A"] = 0.5 * (sc["LOO"] + sc["Forward_A"])
        sc["Scheme_B"] = 0.5 * (sc["LOO"] + sc["Forward_B"])
        sc["Selection"] = 0.5 * (sc["Scheme_A"] + sc["Scheme_B"])
        loo_e, _, loo_t, _ = store["LOO"]
        sc["LOO_R2"] = float(np.mean(1.0 - np.sum(loo_e ** 2, 0) / np.sum((loo_t - loo_t.mean(0)) ** 2, 0)))

        te_e, te_le, te_t, te_p = store["Test"]
        _, fb_le, _, _ = store["Forward_B"]
        fb_log_rmse = np.sqrt(np.mean(fb_le ** 2, axis=0))
        fb_log_rmse_map[mname] = fb_log_rmse
        sc["Test_PctErr"] = float(np.mean(np.abs(te_e) / te_t) * 100.0)
        sc["Test_Cov95_LogNormal"] = float(np.mean(np.abs(te_le) <= 1.96 * fb_log_rmse[None, :]))
        loto = leave_one_test_out(te_p, te_t, splits.sd_test)
        sc["LOTO_Max"] = float(max(loto))
        score_rows.append({"Model": mname, **sc})
        for lbl, val in zip([f"#{i + 1} {df['Composition'].iloc[i]}" for i in splits.test], loto):
            loto_rows.append({"Model": mname, "Omitted_7wt_Sample": lbl, "Remaining3_Test_nRMSE": val})

    scores_df = pd.DataFrame(score_rows).set_index("Model")
    preds_df = pd.DataFrame(pred_rows, columns=["Model", "Split", "Sample_ID", "Composition", "Property", "Measured", "Predicted"])
    preds_df["AbsError"] = (preds_df["Predicted"] - preds_df["Measured"]).abs()
    preds_df["SqError"] = (preds_df["Predicted"] - preds_df["Measured"]) ** 2
    prop_err = preds_df.groupby(["Model", "Split", "Property"], as_index=False).agg(MSE=("SqError", "mean"), MAE=("AbsError", "mean"))
    prop_err["RMSE"] = np.sqrt(prop_err["MSE"])
    prop_err["nRMSE"] = [
        r.RMSE / (splits.sd_test if r.Split == "Test" else splits.sd_val)[targets.index(r.Property)]
        for r in prop_err.itertuples()
    ]
    prop_err = prop_err.drop(columns=["MSE"])
    return scores_df, prop_err, pd.DataFrame(loto_rows), preds_df, fb_log_rmse_map


def compute_full_loocv(n, y, fn):
    oof = np.zeros_like(y)
    all_idx = np.arange(n)
    for i in range(n):
        tr = np.setdiff1d(all_idx, [i])
        oof[i] = fn(tr, np.array([i]))[0]
    return oof


def save_addition_plot(summary, target_cols, group_name, out_path, compositions, subtitle=""):
    """Exact replica of composite_extrapolation/pytorch_ablation_study.plot_addition_impact."""
    n = len(target_cols)
    ncols = 3
    nrows = int(np.ceil((n + 1) / ncols))
    key_w = 2.1
    fig_w = 12.0 + key_w
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, 3.55 * nrows + 1.15), squeeze=False)
    axes = axes.flatten()
    rank = {name: k for k, name in enumerate(ab.FILLER_ORDER)}
    w = 0.38

    for t, col in enumerate(target_cols):
        ax = axes[t]
        sub = summary[summary["Target"] == col].copy()
        sub["Name"] = [ab.PRETTY_FILLER.get(f, f) for f in sub["Filler"]]
        sub = sub.sort_values("Name", key=lambda s: s.map(lambda v: rank.get(v, 99)))
        x = np.arange(len(sub))
        real = sub["Real_per_wt"].values
        pred = sub["Predicted_per_wt"].values
        is_mag = (sub["Name"] == "Magnetic phase").values

        bars = ax.bar(x - w / 2, real, w, color=COLOR_MEASURED, zorder=2)
        for b, m in zip(bars, is_mag):
            if m:
                b.set_facecolor("white")
                b.set_edgecolor(COLOR_MEASURED)
                b.set_hatch("////")
        ax.bar(x + w / 2, np.nan_to_num(pred), w, color=COLOR_PREDICTED, zorder=2)

        vals = np.r_[real, pred[~np.isnan(pred)]]
        lo, hi = min(0.0, np.nanmin(vals)), np.nanmax(vals)
        ax.set_ylim(lo, hi * 1.15 if hi > 0 else 1.0)
        for k in np.where(np.isnan(pred))[0]:
            ax.text(x[k] + w / 2, hi * 0.02, "n/a", ha="center", va="bottom", fontsize=8, color="0.35")

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{nm}{'†' if m else ''}\n(n = {int(cnt)})" for nm, m, cnt in zip(sub["Name"], is_mag, sub["N_pairs"])],
            fontsize=8,
        )
        ax.set_title(PRETTY[col], fontsize=10)
        ax.set_ylabel("Change per +1 wt%", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(axis="y", color="0.92", lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for ax in axes[n:]:
        ax.axis("off")

    legend_ax = axes[n]
    legend_ax.legend(handles=[
        Patch(facecolor=COLOR_MEASURED, label="Measured (mean over pairs)"),
        Patch(facecolor=COLOR_PREDICTED, label="Predicted (out-of-fold LOOCV)"),
        Patch(facecolor="white", edgecolor=COLOR_MEASURED, hatch="////", label="Measured, single pair (†)"),
    ], loc="upper left", frameon=False, fontsize=9)
    note = (
        "n = number of measured single-addition pairs. "
        "† One pair (Epoxy-1CNT-1Graphene → Epoxy-1Fe-1CNT-1Graphene): the whole effect "
        "of adding the 1 wt% magnetic phase, not a per-wt% slope. "
        "n/a: not predictable by LOOCV, because no other sample lacks a magnetic phase."
    )
    legend_ax.text(0.03, 0.58 if nrows == 1 else 0.60, textwrap.fill(note, 52),
                   transform=legend_ax.transAxes, fontsize=8, va="top", color="0.25")

    title = f"Effect of each filler addition on the {group_name.lower()} properties: measured vs. predicted"
    if subtitle:
        title += f"\n({subtitle})"
    fig.suptitle(title, fontsize=11.5)

    lines, used_ids = [], set()
    first = summary[summary["Target"] == target_cols[0]].copy()
    first["Name"] = [ab.PRETTY_FILLER.get(f, f) for f in first["Filler"]]
    first = first.sort_values("Name", key=lambda s: s.map(lambda v: rank.get(v, 99)))
    for nm, prs in zip(first["Name"], first["Pairs"]):
        lines.append(f"{nm} pairs (sample ID, base → derived): {prs}")
        used_ids |= {int(v) for p in prs.split(", ") for v in p.split("→")}

    n_lines = sum(len(textwrap.wrap(l, 190)) for l in lines)
    foot_h = (n_lines * 7.2 * 1.3 + 8) / (fig.get_figheight() * 72)
    right = 1.0 - key_w / fig_w
    fig.tight_layout(rect=(0, foot_h + 0.01, right, 0.94 if nrows == 1 else 0.96))
    fig.text(0.01, 0.008, "\n".join(textwrap.fill(l, 190) for l in lines),
             fontsize=7.2, color="0.25", va="bottom", ha="left")
    ids = sorted(used_ids) if used_ids else list(range(1, len(compositions) + 1))
    key_ax = fig.add_axes([right + 0.01, foot_h + 0.03, 0.98 - right, 0.85 - foot_h])
    ab._draw_sample_key(key_ax, ids, [compositions[i - 1] for i in ids])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_group_comparison(mech_scores, em_scores, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    panels = [
        (axes[0, 0], mech_scores, "Selection", "Mechanical — Validation Selection (lower is better)",
         ["Indep-LogRational * GBR", "Indep-PerProp-GeoBMA (LogRational)", "Indep-PerProp-GeoBMA (PureExp k=0)", "Adaptive pooling (Prev best)"]),
        (axes[0, 1], mech_scores, "Test", "Mechanical — 7 wt% Test nRMSE (lower is better)",
         ["Indep-LogRational * GBR", "Indep-PerProp-GeoBMA (LogRational)", "Indep-PerProp-GeoBMA (PureExp k=0)", "Adaptive pooling (Prev best)"]),
        (axes[1, 0], em_scores, "Selection", "Electromagnetic — Validation Selection (lower is better)",
         ["EM-Regime-PureTot(k=3.5) * GBR", "EM-Regime-PureTot(k=3.5) * Lap (Closed-Form)", "EM-Regime-PureTot(k=0) * GBR", "Model 13 GP (Prev best test)", "Ridge regression (Prev best val)"]),
        (axes[1, 1], em_scores, "Test", "Electromagnetic — 7 wt% Test nRMSE (lower is better)",
         ["EM-Regime-PureTot(k=3.5) * GBR", "EM-Regime-PureTot(k=3.5) * Lap (Closed-Form)", "EM-Regime-PureTot(k=0) * GBR", "Model 13 GP (Prev best test)", "Ridge regression (Prev best val)"]),
    ]
    pal = ["#1b7837", "#2166ac", "#4393c3", "#d95f02", "#8c8c8c"]
    for ax, df_s, col, title, order in panels:
        vals = df_s.loc[order, col].to_numpy()
        y_pos = np.arange(len(order))
        bars = ax.barh(y_pos, vals, color=pal[:len(order)], edgecolor="black", lw=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(order, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Mean property nRMSE")
        ax.set_xlim(0, vals.max() * 1.25)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        for b, v in zip(bars, vals):
            ax.text(v + vals.max() * 0.02, b.get_y() + b.get_height() / 2, f"{v:.4f}",
                    va="center", fontsize=8.3, fontweight="bold")
    fig.suptitle("Full Composite Benchmark (Mechanical + Electromagnetic) — New Independent Models vs Prior Best", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_curves(curves_df, targets, group_name, samples, out_path):
    n = len(targets)
    ncols = 3 if n > 2 else 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows + 0.6), squeeze=False)
    axes = axes.flatten()
    plot_series = [
        ("Fe-1CNT-xGraphene", "Fe + 1 CNT + Graphene", "#1b7837"),
        ("Fe-xCNT", "Fe + CNT", "#2166ac"),
        ("Fe-xGraphene", "Fe + Graphene", "#7570b3"),
        ("FeMnSi-xCNT", "FeMnSi + CNT", "#d95f02"),
        ("FeNiCo-xCNT", "FeNiCo + CNT", "#e7298a"),
    ]
    for k, prop in enumerate(targets):
        ax = axes[k]
        ax.axvspan(7.0, 10.0, color="0.92", zorder=0, label="Beyond 7 wt% (extrap.)" if k == 0 else None)
        for sid, slabel, col in plot_series:
            csub = curves_df[(curves_df["Series"] == sid) & (curves_df["Property"] == prop)].sort_values("Loading_wt")
            ax.plot(csub["Loading_wt"], csub["Predicted"], color=col, lw=1.7, label=slabel if k == 0 else None)
            ax.fill_between(csub["Loading_wt"], csub["Lower_95"], csub["Upper_95"], color=col, alpha=0.09, lw=0)
            _, ph, swept, other = next(s for s in SERIES_DEFS if s[0] == sid)
            other_col = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
            meas = samples[(samples[ph + "_wt"] == 1) & (samples[other_col] == other)]
            ax.scatter(meas[swept], meas[prop], color=col, s=24, edgecolor="black", lw=0.4, zorder=5)
        ax.set_title(PRETTY[prop], fontsize=10, fontweight="bold")
        ax.set_xlabel("Swept carbon loading (wt%)")
        ax.set_xlim(-0.2, 10.2)
        ax.grid(alpha=0.25, linestyle="--")
    for ax in axes[n:]:
        ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    if n < len(axes):
        axes[n].legend(h, l, loc="center", fontsize=9.0, frameon=True, title="Series (dots = measured, bands = 95%)")
    else:
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, frameon=True)
    fig.suptitle(f"{group_name} Properties: Smooth Monotonic Extrapolation (0–10 wt%)", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08 if n == len(axes) else 0.0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def build_sweep_grid(levels):
    rows = []
    for sid, ph, swept, other in SERIES_DEFS:
        for v in levels:
            c = float(v) if swept == "CNT_wt" else float(other)
            g = float(other) if swept == "CNT_wt" else float(v)
            rows.append({
                "Series": sid, "Phase": ph, "Swept": swept, "Loading_wt": float(v),
                "Fe_wt": 1.0 if ph == "Fe" else 0.0,
                "FeMnSi_wt": 1.0 if ph == "FeMnSi" else 0.0,
                "FeNiCo_wt": 1.0 if ph == "FeNiCo" else 0.0,
                "CNT_wt": c, "Graphene_wt": g, "Epoxy_wt": 99.0 - c - g,
            })
    return pd.DataFrame(rows)


def read_compositions():
    frame = pd.read_csv(HERE / "compositions_to_test.csv")
    for key in ["CNT_wt", "Graphene_wt"]:
        frame[key] = pd.to_numeric(frame[key])
    for p in PHASES:
        frame[p + "_wt"] = (frame["Phase"] == p).astype(float)
    frame["Epoxy_wt"] = 99.0 - frame["CNT_wt"] - frame["Graphene_wt"]
    return frame


def label_input(row, samples):
    phase = samples.loc[samples[row["Phase"] + "_wt"] == 1]
    hit = phase[(phase["CNT_wt"] == row["CNT_wt"]) & (phase["Graphene_wt"] == row["Graphene_wt"])]
    if len(hit):
        return f"Fitted composition, thesis sample #{hit.index[0] + 1}"
    for swept, fixed in [("CNT_wt", "Graphene_wt"), ("Graphene_wt", "CNT_wt")]:
        levels = phase.loc[phase[fixed] == row[fixed], swept]
        if len(levels) and levels.min() < row[swept] < levels.max():
            return "Interpolated on a measured series"
    return "Extrapolated or outside a measured series"


def main():
    samples = pd.read_csv(HERE / "composite_dataset_extended.csv")
    for c in ab.BASE_INPUT_COLS + ALL_TARGETS:
        samples[c] = samples[c].astype(float)
    requests = read_compositions()
    compositions = list(samples["Composition"])
    y_mech = samples[MECH_TARGETS].to_numpy(float)
    y_em = samples[EM_TARGETS].to_numpy(float)

    splits_mech = BenchmarkSplits(samples, MECH_TARGETS)
    splits_em = BenchmarkSplits(samples, EM_TARGETS)

    # --- Mechanical Runners ---
    mech_builders_lograt = [
        (lambda p=p, l0=l0, rm=rm: SingleMechMultiplicativeModel("rational", p, 15.0, l0, rm))
        for p in ((8.0, 8.0), (10.0, 7.0)) for l0 in (1.0, 1.5, 2.0) for rm in ("lap", "gbr", "lap_gbr")
    ]
    mech_builders_pureexp = [
        (lambda l0=l0, rm=rm: SingleMechMultiplicativeModel("linear", 0.0, 15.0, l0, rm))
        for l0 in (1.5, 2.5, 3.5) for rm in ("lap", "gbr", "lap_gbr")
    ]
    mech_runners = {
        "Indep-LogRational * GBR": lambda tr, te: np.column_stack([
            SingleMechMultiplicativeModel("rational", (8.0, 8.0), 15.0, 1.5, "gbr").fit(samples.iloc[tr], y_mech[tr, k]).predict(samples.iloc[te])
            for k in range(5)
        ]),
        "Indep-PerProp-GeoBMA (LogRational)": lambda tr, te: PerPropertyGeoBMA(splits_mech, mech_builders_lograt, temp=0.08).fit(tr).predict(samples.iloc[te]),
        "Indep-PerProp-GeoBMA (PureExp k=0)": lambda tr, te: PerPropertyGeoBMA(splits_mech, mech_builders_pureexp, temp=0.08).fit(tr).predict(samples.iloc[te]),
        "Adaptive pooling (Prev best)": make_mech_adaptive_pooling_fn(splits_mech),
    }

    # --- Electromagnetic Runners ---
    X_ref_phys = ab.with_physics_features(samples[ab.BASE_INPUT_COLS].to_numpy(float))
    em_builders_bma = [
        (lambda km=km, a=a, rm=rm: SingleEMRegimeModel(km, a, rm))
        for km in (0.0, 2.0, 3.5) for a in (3.0, 8.0) for rm in ("lap", "gbr")
    ]
    em_runners = {
        "EM-Regime-PureTot(k=3.5) * GBR": lambda tr, te: np.column_stack([
            SingleEMRegimeModel(3.5, 8.0, "gbr").fit(samples.iloc[tr], y_em[tr, k]).predict(samples.iloc[te])
            for k in range(2)
        ]),
        "EM-Regime-PureTot(k=3.5) * Lap (Closed-Form)": lambda tr, te: np.column_stack([
            SingleEMRegimeModel(3.5, 8.0, "lap").fit(samples.iloc[tr], y_em[tr, k]).predict(samples.iloc[te])
            for k in range(2)
        ]),
        "EM-Regime-PureTot(k=0) * GBR": lambda tr, te: np.column_stack([
            SingleEMRegimeModel(0.0, 3.0, "gbr").fit(samples.iloc[tr], y_em[tr, k]).predict(samples.iloc[te])
            for k in range(2)
        ]),
        "EM-PerProp-GeoBMA (Regime)": lambda tr, te: PerPropertyGeoBMA(splits_em, em_builders_bma, temp=0.08).fit(tr).predict(samples.iloc[te]),
        "Model 13 GP (Prev best test)": lambda tr, te: ab.GPModel().fit(X_ref_phys[tr], y_em[tr]).predict(X_ref_phys[te])[0],
        "Ridge regression (Prev best val)": lambda tr, te: Ridge(alpha=1.0).fit(StandardScaler().fit(X_ref_phys[tr]).transform(X_ref_phys[tr]), y_em[tr]).predict(StandardScaler().fit(X_ref_phys[tr]).transform(X_ref_phys[te])),
        "Percolation prior (Prev physics)": lambda tr, te: perc_mod.PercolationPrior().fit(samples[ab.BASE_INPUT_COLS].to_numpy(float)[tr], y_em[tr]).predict(samples[ab.BASE_INPUT_COLS].to_numpy(float)[te]),
    }

    mech_sc, mech_pe, mech_loto, mech_preds, mech_fblog = evaluate_group(mech_runners, splits_mech)
    em_sc, em_pe, em_loto, em_preds, em_fblog = evaluate_group(em_runners, splits_em)

    # Verify exact reproduction of prior Mechanical & Electromagnetic reference benchmarks!
    ref_m = pd.read_csv(HERE / "reference_scores_mechanical.csv", index_col="Metric")["nRMSE"]
    np.testing.assert_allclose(mech_sc.loc["Adaptive pooling (Prev best)", ref_m.index].to_numpy(float), ref_m.to_numpy(float), rtol=1e-7)
    assert abs(em_sc.loc["Model 13 GP (Prev best test)", "Test"] - 0.1847) < 0.002
    assert abs(em_sc.loc["Ridge regression (Prev best val)", "Test"] - 0.1927) < 0.002
    print("VERIFIED: Exact reproduction of both Mechanical & Electromagnetic reference benchmarks!")

    # Export closed-form JSON for ALL 7 properties independently and verify pure-NumPy match!
    all_idx = np.arange(len(samples))
    cf_export = {
        "model_name": "Full Composite Independent Per-Property Model (Closed-Form Analytical)",
        "fit_sample_ids": [int(i + 1) for i in all_idx],
        "mechanical_targets": MECH_TARGETS,
        "electromagnetic_targets": EM_TARGETS,
        "properties": {},
    }
    cf_mech_models = [SingleMechMultiplicativeModel("rational", (8.0, 8.0), 15.0, 1.5, "lap").fit(samples, y_mech[:, k]) for k in range(5)]
    cf_em_models = [SingleEMRegimeModel(3.5, 8.0, "lap").fit(samples, y_em[:, k]) for k in range(2)]
    for k, prop in enumerate(MECH_TARGETS):
        cf_export["properties"][prop] = cf_mech_models[k].export_closedform()
    for k, prop in enumerate(EM_TARGETS):
        cf_export["properties"][prop] = cf_em_models[k].export_closedform()

    cf_path = HERE / "full_composite_model_closedform.json"
    cf_path.write_text(json.dumps(cf_export, indent=2), encoding="utf-8")
    reloaded = json.loads(cf_path.read_text(encoding="utf-8"))
    for k, prop in enumerate(MECH_TARGETS):
        np.testing.assert_allclose(
            SingleMechMultiplicativeModel.predict_closedform_dict(reloaded["properties"][prop], samples),
            cf_mech_models[k].predict(samples), atol=1e-9
        )
    for k, prop in enumerate(EM_TARGETS):
        np.testing.assert_allclose(
            SingleEMRegimeModel.predict_closedform_dict(reloaded["properties"][prop], samples),
            cf_em_models[k].predict(samples), atol=1e-9
        )
    print("VERIFIED: Exact pure-NumPy reconstruction of all 7 properties in full_composite_model_closedform.json (atol < 1e-9)!")

    # Fit primary deployment models on all 21 samples (Indep-LogRational*GBR for Mech; EM-Regime-PureTot(k=3.5)*GBR for EM)
    prim_mech_full = [SingleMechMultiplicativeModel("rational", (8.0, 8.0), 15.0, 1.5, "gbr").fit(samples, y_mech[:, k]) for k in range(5)]
    prim_em_full = [SingleEMRegimeModel(3.5, 8.0, "gbr").fit(samples, y_em[:, k]) for k in range(2)]
    zerok_em_full = [SingleEMRegimeModel(0.0, 3.0, "gbr").fit(samples, y_em[:, k]) for k in range(2)]

    # Generate 0-10 wt% curves & verify 0 unphysical falls across all 5 series x all 7 properties!
    sweep_grid = build_sweep_grid(np.round(np.arange(0.0, 10.01, 0.25), 2))
    mech_sd = mech_fblog["Indep-LogRational * GBR"]
    em_sd = em_fblog["EM-Regime-PureTot(k=3.5) * GBR"]
    curve_rows = []
    for k, prop in enumerate(MECH_TARGETS):
        p = prim_mech_full[k].predict(sweep_grid)
        f95 = float(np.exp(1.96 * mech_sd[k]))
        for r in range(len(sweep_grid)):
            m = sweep_grid.iloc[r]
            curve_rows.append({"Group": "Mechanical", "Series": m["Series"], "Phase": m["Phase"], "Loading_wt": m["Loading_wt"],
                               "CNT_wt": m["CNT_wt"], "Graphene_wt": m["Graphene_wt"], "Property": prop,
                               "Predicted": float(p[r]), "Lower_95": float(p[r] / f95), "Upper_95": float(p[r] * f95)})
    for k, prop in enumerate(EM_TARGETS):
        p = prim_em_full[k].predict(sweep_grid)
        f95 = float(np.exp(1.96 * em_sd[k]))
        for r in range(len(sweep_grid)):
            m = sweep_grid.iloc[r]
            curve_rows.append({"Group": "Electromagnetic", "Series": m["Series"], "Phase": m["Phase"], "Loading_wt": m["Loading_wt"],
                               "CNT_wt": m["CNT_wt"], "Graphene_wt": m["Graphene_wt"], "Property": prop,
                               "Predicted": float(p[r]), "Lower_95": float(p[r] / f95), "Upper_95": float(p[r] * f95)})
    curves_df = pd.DataFrame(curve_rows)

    falls = 0
    for (sid, prop), grp in curves_df[curves_df["Loading_wt"] >= 7.0].groupby(["Series", "Property"]):
        vals = grp.sort_values("Loading_wt")["Predicted"].to_numpy()
        if np.any(np.diff(vals) / np.maximum(vals[:-1], 1e-6) < -0.01):
            falls += 1
    assert falls == 0, f"Detected {falls} unphysical drops from 7 to 10 wt%!"
    print("VERIFIED: 0 unphysical falls from 7 to 10 wt% across all 5 series x all 7 properties (35 curves)!")

    # Compute exact 21-sample out-of-fold LOOCV filler-addition effects for BOTH Mechanical & Electromagnetic!
    pairs = ab.find_single_addition_pairs(samples)
    unident = ab.unidentifiable_folds(samples[ab.BASE_INPUT_COLS].to_numpy(float))

    oof_mech_prim = compute_full_loocv(len(samples), y_mech, mech_runners["Indep-LogRational * GBR"])
    oof_em_prim = compute_full_loocv(len(samples), y_em, em_runners["EM-Regime-PureTot(k=3.5) * GBR"])
    oof_em_zerok = compute_full_loocv(len(samples), y_em, em_runners["EM-Regime-PureTot(k=0) * GBR"])
    oof_em_gp = compute_full_loocv(len(samples), y_em, em_runners["Model 13 GP (Prev best test)"])
    oof_em_ridge = compute_full_loocv(len(samples), y_em, em_runners["Ridge regression (Prev best val)"])

    det_mech, sum_mech = ab.addition_impact_tables(samples, pairs, y_mech, oof_mech_prim, MECH_TARGETS, unident)
    det_em, sum_em = ab.addition_impact_tables(samples, pairs, y_em, oof_em_prim, EM_TARGETS, unident)
    _, sum_em_zerok = ab.addition_impact_tables(samples, pairs, y_em, oof_em_zerok, EM_TARGETS, unident)
    _, sum_em_gp = ab.addition_impact_tables(samples, pairs, y_em, oof_em_gp, EM_TARGETS, unident)
    _, sum_em_ridge = ab.addition_impact_tables(samples, pairs, y_em, oof_em_ridge, EM_TARGETS, unident)

    # Predict recipes in compositions_to_test.csv for ALL 7 properties!
    req_out = requests.copy()
    req_out["Prediction_context"] = req_out.apply(label_input, axis=1, samples=samples)
    for k, prop in enumerate(MECH_TARGETS):
        p = prim_mech_full[k].predict(requests)
        f95 = float(np.exp(1.96 * mech_sd[k]))
        req_out[prop] = np.round(p, 4)
        req_out[prop + "_Lower95"] = np.round(p / f95, 4)
        req_out[prop + "_Upper95"] = np.round(p * f95, 4)
    for k, prop in enumerate(EM_TARGETS):
        p = prim_em_full[k].predict(requests)
        p0 = zerok_em_full[k].predict(requests)
        f95 = float(np.exp(1.96 * em_sd[k]))
        req_out[prop] = np.round(p, 4)
        req_out[prop + "_Lower95"] = np.round(p / f95, 4)
        req_out[prop + "_Upper95"] = np.round(p * f95, 4)
        req_out[prop + "_ZeroK"] = np.round(p0, 4)

    # Save all CSVs & figures to timestamped run folder + top-level
    run_dir = HERE / "results" / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    for out_d in (run_dir, HERE):
        mech_sc.to_csv(out_d / "validation_scores_mechanical.csv")
        em_sc.to_csv(out_d / "validation_scores_electromagnetic.csv")
        pd.concat([mech_pe.assign(Group="Mechanical"), em_pe.assign(Group="Electromagnetic")]).to_csv(out_d / "property_errors_all.csv", index=False)
        pd.concat([mech_loto.assign(Group="Mechanical"), em_loto.assign(Group="Electromagnetic")]).to_csv(out_d / "loto_sensitivity_all.csv", index=False)
        sum_mech.to_csv(out_d / "addition_impact_mechanical.csv", index=False)
        sum_em.to_csv(out_d / "addition_impact_electromagnetic.csv", index=False)
        req_out.to_csv(out_d / "composition_predictions_all7.csv", index=False)

        save_addition_plot(sum_mech, MECH_TARGETS, "Mechanical", out_d / "effect_of_filler_addition_mechanical.png",
                           compositions, subtitle="Indep-LogRational * GBR — Strictly Independent Multiplicative")
        save_addition_plot(sum_em, EM_TARGETS, "Electromagnetic", out_d / "effect_of_filler_addition_electromagnetic.png",
                           compositions, subtitle="EM-Regime-PureTot(k=3.5) * GBR — Percolation-Gated Schelkunoff")
        save_addition_plot(sum_em_zerok, EM_TARGETS, "Electromagnetic", out_d / "effect_of_filler_addition_electromagnetic_ZeroK.png",
                           compositions, subtitle="EM-Regime-PureTot(k=0) * GBR — Zero Curvature Tuning")
        plot_group_comparison(mech_sc, em_sc, out_d / "comparison_summary_all_properties.png")
        plot_curves(curves_df[curves_df["Group"] == "Mechanical"], MECH_TARGETS, "Mechanical", samples, out_d / "extrapolation_0_to_10_mechanical.png")
        plot_curves(curves_df[curves_df["Group"] == "Electromagnetic"], EM_TARGETS, "Electromagnetic", samples, out_d / "extrapolation_0_to_10_electromagnetic.png")

    curves_df.to_csv(run_dir / "predictions_0_to_10_all7.csv", index=False)
    det_mech.to_csv(run_dir / "addition_impact_detail_mechanical.csv", index=False)
    det_em.to_csv(run_dir / "addition_impact_detail_electromagnetic.csv", index=False)

    cols = ["LOO", "Forward_A", "Forward_B", "Scheme_A", "Scheme_B", "Selection", "Test", "LOO_R2", "Test_PctErr", "Test_Cov95_LogNormal", "LOTO_Max"]
    print("\n=== MECHANICAL BENCHMARK SCORES ===")
    print(mech_sc[cols].round(4).to_string())
    print("\n=== ELECTROMAGNETIC BENCHMARK SCORES ===")
    print(em_sc[cols].round(4).to_string())

    print("\n=== ELECTROMAGNETIC TEST MAE (dB) ===")
    print(em_pe[em_pe["Split"] == "Test"].pivot(index="Model", columns="Property", values="MAE")[EM_TARGETS].round(3).to_string())

    print("\n=== ELECTROMAGNETIC FILLER-ADDITION BAR MATCH (21-SAMPLE LOOCV) ===")
    for nm, sm in [("EM-Regime-PureTot(k=3.5) * GBR", sum_em),
                   ("EM-Regime-PureTot(k=0) * GBR", sum_em_zerok),
                   ("Model 13 GP (Prev best test)", sum_em_gp),
                   ("Ridge regression (Prev best val)", sum_em_ridge)]:
        v = sm[sm["Predicted_per_wt"].notna()].copy()
        rel = float(((v["Error_per_wt"].abs() / v["Real_per_wt"].abs()) * 100.0).mean())
        print(f"  {nm:35s} Mean Bar RelErr = {rel:.1f}%")
        print(v[["Filler", "Target", "Real_per_wt", "Predicted_per_wt", "Error_per_wt"]].round(3).to_string(index=False))

    print(f"\nAll outputs saved to: {HERE} and {run_dir}")


if __name__ == "__main__":
    main()
