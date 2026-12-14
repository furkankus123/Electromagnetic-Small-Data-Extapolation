"""
extrapolation_study.py  (v2)
============================
Predicts the composites at CNT and graphene loadings BEYOND the tested range
(7-10 wt%, every 0.5 wt%; the magnetic phase stays at its tested 1 wt%), compares
EVERY activation x loss function pair, takes the two best pairs forward, and
compares the effect of the two additives (CNT vs. graphene) on every property.
v1 (the run of 2026-10-14) is kept as extrapolation_study_v1.py.

Background for every choice: reports/Activations and losses for extrapolation.md.

Stages, each property group (electromagnetic, mechanical) separately:
  1. Architecture x activation (3 x 7), loss MSE -> the group's architecture.
     Can be reused from an earlier run: set EXTRAP_REUSE_STAGE1=<run folder>
     (identical code and seeds give identical results).
  2. Every activation x loss pair (7 x 4 = 28) on that architecture, monotonicity
     on all properties -> the two best pairs ("Pair 1", "Pair 2").
  3. The two best pairs again with monotonicity on S21 + elastic/storage modulus only.
  4. Forward split, per sample: both pairs vs. three simple baselines.
  5. Full-data ensembles of both pairs (+ Gaussian process): 0-10 wt% curves,
     every 0.5 wt% step from 7 to 10 wt%, CNT and graphene both 7-10 wt% (flagged),
     best composition per pair, CNT-vs-graphene comparison.

Scoring. LOOCV tests interpolation. The FORWARD split tests extrapolation: train
on the 17 samples loaded at <= 6 wt%, predict the 4 samples at 7 wt% (#4 1Fe-7CNT,
#7 1Fe-7Graphene, #17 1FeMnSi-7CNT, #21 1FeNiCo-7CNT) -- the same ~40 % step beyond
the training range as 7 -> 10 wt%. Errors are divided by the property's standard
deviation (nRMSE) and averaged over the group's properties; the selection score is
the mean of the LOOCV and forward-split errors (lower = better).

Model versions (model_configs.py): EXTRAP_MODEL=<name> picks how models are validated,
tested and trained (default model_0_baseline = the description above). From model 1 on,
the 7 wt% samples are an untouched TEST set and selection uses validation data only.

Outputs: results_extrapolation/<run_ or model name>_<timestamp>/ including code/ (a copy of
the scripts), config.json and weights/ (every final network). Smoke test: EXTRAP_QUICK=1.
Weights of an earlier run, without re-scoring: EXTRAP_EXPORT_FROM=<run> EXTRAP_EXPORT_TO=<dir>.
"""
import os
import sys
import time
import itertools
import textwrap
import importlib.util

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")       # units such as R², °C, kJ/m² in the console log
_spec = importlib.util.spec_from_file_location("ablation", os.path.join(HERE, "pytorch_ablation_study.py"))
ab = importlib.util.module_from_spec(_spec)
sys.modules["ablation"] = ab
_spec.loader.exec_module(ab)

QUICK = os.environ.get("EXTRAP_QUICK") == "1"
if QUICK:                                  # pipeline check only -- numbers are meaningless
    ab.EPOCHS = 5
    ab.REGULARIZATION["ensemble"] = 1
    ab.ARCHITECTURES = {k: ab.ARCHITECTURES[k] for k in ["StandardMLP", "ResidualMLP"]}
    ab.ACTIVATIONS = {k: ab.ACTIVATIONS[k] for k in ["ReLU", "Tanh", "ELU"]}
REUSE_STAGE1 = None if QUICK else os.environ.get("EXTRAP_REUSE_STAGE1")

from model_configs import MODEL_CONFIGS, DEFAULT_MODEL
MODEL_NAME = os.environ.get("EXTRAP_MODEL", DEFAULT_MODEL)
if MODEL_NAME not in MODEL_CONFIGS:
    raise SystemExit(f"Unknown EXTRAP_MODEL {MODEL_NAME!r}; choose one of {list(MODEL_CONFIGS)}")
CFG = MODEL_CONFIGS[MODEL_NAME]
INDEPENDENT = CFG["selection"] in ("independent", "series_forward")
SERIES_FORWARD = CFG["selection"] == "series_forward"
TARGET_LIKE = CFG["validation_set"] == "target_like"
N_SEEDS = CFG["seeds"]
HUBER_KEY = "Huber" if CFG["huber_delta"] == 1.0 else f"Huber (δ={CFG['huber_delta']:g})"
if HUBER_KEY != "Huber":            # the label carries the delta everywhere (tables, figures)
    ab.LOSS_VARIANTS = {(HUBER_KEY if k == "Huber" else k): v for k, v in ab.LOSS_VARIANTS.items()}
ab.LOSS_VARIANTS[HUBER_KEY] = {**ab.LOSS_VARIANTS[HUBER_KEY], "huber_delta": CFG["huber_delta"]}
INNER_MAX_TRAIN_WT, INNER_VAL_WT = 4.0, 5.0   # inner forward split (independent selection)
# Optional, mechanical-improvement models (model_configs.py):
if "groups" in CFG:                 # only these property groups are trained
    ab.PROPERTY_GROUPS = {g: ab.PROPERTY_GROUPS[g] for g in CFG["groups"]}
if "losses" in CFG:                 # restricted loss search
    ab.LOSS_VARIANTS = {k: v for k, v in ab.LOSS_VARIANTS.items() if k in CFG["losses"]}
if CFG.get("architectures") == "linear_skip":
    ab.ARCHITECTURES = (ab.LINEAR_SKIP_ARCHITECTURES if not QUICK else
                        {k: v for k, v in ab.LINEAR_SKIP_ARCHITECTURES.items() if k.split("-", 1)[1] in ab.ARCHITECTURES})
PER_PROPERTY = bool(CFG.get("per_property"))
RIDGE_BLEND = float(CFG.get("ridge_blend", 0.0))
# Physics starting point (base curve): the network learns only the difference from it.
#   halpin_tsai -- elastic and storage modulus;  percolation -- absorbance and S21
PRIOR_NAME = CFG.get("physics_prior") or ("halpin_tsai" if CFG.get("halpin_tsai") else None)
HT_PRIOR = PRIOR_NAME is not None
if HT_PRIOR:
    ht = importlib.import_module(PRIOR_NAME)
    ab.MONO_EXCLUDE = set(ht.TARGETS)   # the network learns a correction there; the base curve is monotonic


def _ht_index(cols):
    """Positions of the base-curve properties among cols (empty without a physics prior)."""
    return [j for j, c in enumerate(cols) if HT_PRIOR and c in ht.TARGETS]


def _ht_fit(X_tr, y_tr, cols):
    j = _ht_index(cols)
    if not j:
        return None, j
    return ht.Prior().fit(X_tr[:, :len(ht.BASE_COLS)], y_tr[:, j]), j


def _ridge(X_tr, y_tr):
    """Ridge regression as in the baselines (standardized inputs, alpha 1)."""
    s = StandardScaler().fit(X_tr)
    return s, Ridge(alpha=1.0).fit(s.transform(X_tr), y_tr)


def fit_predict(X_tr, y_tr, X_te, arch, act, seed, cols):
    """One validation/test prediction of the current model version: the ensemble trained on
    (X_tr, y_tr) -- one network for all columns, or one per column (PER_PROPERTY) -- and,
    with RIDGE_BLEND > 0, averaged with ridge regression fitted on the same rows. With a
    Halpin-Tsai prior, the moduli are fitted by Halpin-Tsai on (X_tr, y_tr) and the network
    learns only the difference from it."""
    prior, j = _ht_fit(X_tr, y_tr, cols)
    if prior is not None:
        y_tr = y_tr.copy()
        y_tr[:, j] -= prior.predict(X_tr[:, :len(ht.BASE_COLS)])
    if PER_PROPERTY:
        parts = []
        for j, c in enumerate(cols):
            ab.TARGET_NAMES_OVERRIDE = [c]
            parts.append(ab.train_one_fold(X_tr, y_tr[:, [j]], X_te, arch, act, seed=seed).y_pred)
        ab.TARGET_NAMES_OVERRIDE = None
        pred = np.hstack(parts)
    else:
        pred = ab.train_one_fold(X_tr, y_tr, X_te, arch, act, seed=seed).y_pred
    if RIDGE_BLEND > 0:
        s, r = _ridge(X_tr, y_tr)
        pred = (1 - RIDGE_BLEND) * pred + RIDGE_BLEND * r.predict(s.transform(X_te))
    if prior is not None:
        pred = pred.copy()
        pred[:, j] += prior.predict(X_te[:, :len(ht.BASE_COLS)])
    return pred

EXTRAP_STEP_WT = 0.5                       # every 0.5 wt% step from 7 to 10 wt% is its own composition
EXTRAP_LEVELS = list(np.round(np.arange(7.0, ab.SHAPE_DOMAIN_MAX_WT + 1e-9, EXTRAP_STEP_WT), 2))
SWEEP = np.round(np.arange(0.0, ab.SHAPE_DOMAIN_MAX_WT + 1e-9, 0.5 if QUICK else 0.1), 2)
GRID = np.array(EXTRAP_LEVELS)
BASELINE_LOSS = "MSE"
N_MEMBERS = ab.REGULARIZATION["ensemble"]
NEW_ACTIVATIONS = ("Tanh", "ELU", "Softplus")

# One-filler-at-a-time series: (id, magnetic phase, swept filler, level of the other filler).
# Graphene was never combined with FeMnSi or FeNiCo, so those graphene series are not built.
SERIES = [
    ("Fe-xCNT", "Fe", "CNT_wt", 0.0),
    ("FeMnSi-xCNT", "FeMnSi", "CNT_wt", 0.0),
    ("FeNiCo-xCNT", "FeNiCo", "CNT_wt", 0.0),
    ("Fe-xGraphene", "Fe", "Graphene_wt", 0.0),
    ("Fe-1CNT-xGraphene", "Fe", "Graphene_wt", 1.0),
]

# ---- Labels used in every figure and table ---------------------------------
SERIES_LABEL = {
    "Fe-xCNT": "Fe 1 wt% + CNT",
    "FeMnSi-xCNT": "FeMnSi 1 wt% + CNT",
    "FeNiCo-xCNT": "FeNiCo 1 wt% + CNT",
    "Fe-xGraphene": "Fe 1 wt% + graphene",
    "Fe-1CNT-xGraphene": "Fe 1 wt% + CNT 1 wt% + graphene",
}
SERIES_COLOR = {"Fe-xCNT": ab.COLOR_PHASE["Fe"], "FeMnSi-xCNT": ab.COLOR_PHASE["FeMnSi"],
                "FeNiCo-xCNT": ab.COLOR_PHASE["FeNiCo"], "Fe-xGraphene": ab.COLOR_PHASE["Fe"],
                "Fe-1CNT-xGraphene": "#d6872b"}
MODE_LABEL = {"all": "monotonic: all properties",
              "selective": "monotonic: S21 and elastic/storage modulus only"}
METRIC_LABEL = {"LOOCV_R2": "LOOCV R²",
                "LOOCV_nRMSE": "Interpolation error (LOOCV nRMSE)",
                "Forward_nRMSE": "Extrapolation error (forward-split nRMSE)",
                "Combined_nRMSE": "Selection score (mean of both errors)"}
PAIR_COLOR = {"P1": "#2a7f8f", "P2": "#f28e2b", "P1-sel": "#c0504d"}
PAIR_STYLE = {"P1": "-", "P2": "--", "P1-sel": "-."}
ADDITIVE_COLOR = {"CNT": "#2a7f8f", "Graphene": "#d6872b"}
NOTE_NRMSE = ("nRMSE = root-mean-square error divided by the property's standard deviation over the 21 "
              "samples, averaged over the group's properties (0 = perfect; 1 = no better than predicting the "
              "mean).")
SELECTION_NOTE = "lowest selection score = mean of the two errors"
if INDEPENDENT:
    _val = ("target-like samples (magnetic phase + CNT/graphene)" if TARGET_LIKE else "samples")
    METRIC_LABEL = {"LOOCV_R2": f"Validation LOOCV R² ({'target-like samples' if TARGET_LIKE else '≤ 6 wt%'})",
                    "LOOCV_nRMSE": f"Validation: LOOCV nRMSE, {'target-like' if TARGET_LIKE else 'all'} samples ≤ 6 wt%",
                    "Inner_nRMSE": ("Validation: series-wise forward nRMSE (next loading step of every series)"
                                    if SERIES_FORWARD else "Validation: inner forward split nRMSE (≤ 4 → 5 wt%)"),
                    "Forward_nRMSE": "TEST: 7 wt% samples, never used for selection (nRMSE)",
                    "Combined_nRMSE": "Selection score (mean of the two validation errors)",
                    "LOOCV_R2_target_like": "Validation LOOCV R², target-like samples only"}
    SELECTION_NOTE = "lowest selection score = mean of the two validation errors; the test samples are never used"
    NOTE_NRMSE = ("nRMSE = root-mean-square error divided by a standard deviation and averaged over the group's "
                  "properties (0 = perfect). Validation errors use the SD of the "
                  + ("target-like validation samples" if TARGET_LIKE else "21 samples")
                  + "; the TEST error always uses the SD of the 21 samples, so it compares across models.")
METRIC_LABEL.setdefault("Inner_nRMSE", "Validation: inner forward split nRMSE (≤ 4 → 5 wt%)")
METRIC_LABEL.setdefault("LOOCV_R2_target_like", "LOOCV R², target-like samples only")
for _k in list(METRIC_LABEL):
    METRIC_LABEL.setdefault(_k + "_SD", METRIC_LABEL[_k] + f", SD over {N_SEEDS} seeds")


# ---------------------------------------------------------------------------
# Data, scoring, models
# ---------------------------------------------------------------------------

def composition(phase: str, cnt: float, graphene: float, magnetic_wt: float) -> list:
    """One composition in BASE_INPUT_COLS order; epoxy is the balance to 100 wt%."""
    row = dict.fromkeys(ab.BASE_INPUT_COLS, 0.0)
    if phase != "none":
        row[f"{phase}_wt"] = magnetic_wt
    row["CNT_wt"], row["Graphene_wt"] = cnt, graphene
    row["Epoxy_wt"] = 100.0 - sum(v for k, v in row.items() if k != "Epoxy_wt")
    return [row[c] for c in ab.BASE_INPUT_COLS]


def nrmse(y_true, y_pred, sd):
    return mean_squared_error(y_true, y_pred) ** 0.5 / sd


class Splits:
    """Which samples validate and which test, for the current model version.
      combined_7wt: LOOCV over all 21 (its error over every sample) + forward split
                    (<= 6 wt% -> 7 wt%); both enter the selection score.
      independent : the 7 wt% samples are only a TEST set. Validation = LOOCV over the
                    17 samples <= 6 wt% (error over all of them, or over the target-like
                    ones) + inner forward split (<= 4 wt% -> 5 wt%).
    Validation errors use sd_val; the test error always uses the SD of the 21 samples."""

    def __init__(self, df, y):
        n = len(df)
        loading = np.maximum(df["CNT_wt"], df["Graphene_wt"]).values
        has_mag = (df[ab.MAGNETIC_COLS].sum(axis=1) > 0).values
        self.target_like = has_mag & ((df["CNT_wt"] + df["Graphene_wt"]).values > 0)
        self.test = np.where(loading >= 7.0)[0]
        self.test_train = np.setdiff1d(np.arange(n), self.test)
        self.pool = self.test_train if INDEPENDENT else np.arange(n)
        self.loo = [(np.setdiff1d(self.pool, [i]), np.array([i])) for i in self.pool]
        self.loo_eval = self.pool[self.target_like[self.pool]] if TARGET_LIKE else self.pool
        self.inner = None
        self.fwd_cases = []
        if SERIES_FORWARD:
            # every series' next loading step: train without that sample and the higher-loading samples
            # of its own series (the other series keep theirs), predict it
            pool = set(self.pool.tolist())
            for sid, phase, swept, other in SERIES:
                oth = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
                mem = df[(df["Phase"] == phase) & (df[oth] == other)].sort_values(swept)
                mem = [i for i in mem.index if i in pool]
                levels = [df[swept].iloc[i] for i in mem]
                first = min((v for v in levels if v > 0), default=None)
                for i, v in zip(mem, levels):
                    if first is None or v <= first:
                        continue
                    drop = {k for k, w in zip(mem, levels) if w >= v}
                    self.fwd_cases.append((np.array(sorted(pool - drop)), np.array([i]), sid))
            self.inner = (self.fwd_cases[0][0], self.fwd_cases[0][1])
        elif INDEPENDENT:
            self.inner = (self.pool[loading[self.pool] <= INNER_MAX_TRAIN_WT],
                          self.pool[loading[self.pool] == INNER_VAL_WT])
            self.fwd_cases = [(self.inner[0], self.inner[1], "inner split")]
        sd_rows = self.loo_eval if TARGET_LIKE else np.arange(n)
        self.sd_val = {g: y[sd_rows][:, ab.group_indices(g)].std(axis=0) for g in ab.PROPERTY_GROUPS}
        self.sd_test = {g: y[:, ab.group_indices(g)].std(axis=0) for g in ab.PROPERTY_GROUPS}

    def describe(self, df) -> list:
        ids = lambda idx: ", ".join(f"#{i + 1}" for i in idx)
        lines = [f"Test set (7 wt%): {ids(self.test)}; test models are trained on the other {len(self.test_train)}."]
        if INDEPENDENT:
            lines.append(f"Validation LOOCV over the {len(self.pool)} samples ≤ 6 wt% (each predicted by a model "
                         f"trained on the other {len(self.pool) - 1}); its error is taken over "
                         + (f"the {len(self.loo_eval)} target-like samples ({ids(self.loo_eval)})" if TARGET_LIKE
                            else "all of them") + ".")
            if SERIES_FORWARD:
                lines.append(f"Series-wise forward validation, {len(self.fwd_cases)} cases: each sample below is "
                             "predicted by a model trained without it and without the higher-loading samples of "
                             "its own series (the other series keep theirs): "
                             + "; ".join(f"#{v[0] + 1} ({SERIES_LABEL[sid]})" for _, v, sid in self.fwd_cases) + ".")
            else:
                lines.append(f"Inner forward split: train on {ids(self.inner[0])} (≤ {INNER_MAX_TRAIN_WT:g} wt%), "
                             f"validate on {ids(self.inner[1])} ({INNER_VAL_WT:g} wt%).")
        else:
            lines.append("LOOCV over all 21 samples; the 7 wt% forward split is part of the selection score.")
        return lines


PRED_LOG = []        # every validation / test prediction: validation_and_test_predictions.csv


def _snapshot(out_dir):
    """Copies the scripts and data into <run>/code and writes config.json, so every run can be
    reproduced exactly as it was made. On a resumed run config.json gets a 'resumed' entry."""
    import json
    import shutil
    os.makedirs(os.path.join(out_dir, "code"), exist_ok=True)
    for f in ("extrapolation_study.py", "pytorch_ablation_study.py", "model_configs.py",
              "real_vs_extrapolation.py", "load_saved_model.py", "halpin_tsai.py", "percolation.py",
              "gp_physics.py", ab.DATA_FILE):
        if os.path.isfile(os.path.join(HERE, f)):
            shutil.copy2(os.path.join(HERE, f), os.path.join(out_dir, "code", f))
    path = os.path.join(out_dir, "config.json")
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        cfg.setdefault("resumed", []).append(now)
    else:
        cfg = {"model": MODEL_NAME, **CFG, "quick": QUICK, "reuse_stage1": REUSE_STAGE1,
               "epochs": ab.EPOCHS, "ensemble_members": N_MEMBERS, "master_seed": ab.MASTER_SEED,
               "loss_variants": ab.LOSS_VARIANTS, "started": now}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)


class Checkpoint:
    """Progress of stages 1-3 (every finished configuration: its table row, its test predictions
    and its logged validation/test predictions), saved to <run>/checkpoint.pkl every
    EXTRAP_CHECKPOINT_MIN minutes (default 30) and at the end of every stage. A run started
    again in the same folder (EXTRAP_OUT_DIR) skips the finished configurations; every
    configuration has fixed seeds, so the result is identical to an uninterrupted run."""

    def __init__(self, out_dir):
        self.path = os.path.join(out_dir, "checkpoint.pkl")
        self.every = float(os.environ.get("EXTRAP_CHECKPOINT_MIN", "30")) * 60
        self.data = {"rows": {1: [], 2: [], 3: []}, "fwd_store": {}, "pred_log": [], "done": []}
        if os.path.isfile(self.path):
            import pickle
            with open(self.path, "rb") as f:
                self.data = pickle.load(f)
            PRED_LOG[:] = self.data["pred_log"]
            print(f"Resuming from checkpoint: {len(self.data['done'])} configurations already done "
                  f"(saved {time.ctime(os.path.getmtime(self.path))})", flush=True)
        self.done_set = set(self.data["done"])
        self.last = time.time()

    def has(self, key):
        return key in self.done_set

    def add(self, key, stage, row, fwd_key=None, fwd=None):
        self.data["rows"][stage].append(row)
        self.data["done"].append(key)
        self.done_set.add(key)
        if fwd_key is not None:
            self.data["fwd_store"][fwd_key] = fwd
        self.save()

    def rows(self, stage):
        return list(self.data["rows"][stage])

    def save(self, force=False):
        if not force and time.time() - self.last < self.every:
            return
        import pickle
        self.data["pred_log"] = PRED_LOG
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self.data, f)
        os.replace(tmp, self.path)
        self.last = time.time()
        print(f"  [checkpoint saved {time.strftime('%H:%M')}: {len(self.data['done'])} configurations]", flush=True)


def _metrics(yg, oof, inner_pred, test_pred, sp, g):
    out = {}
    tl = sp.pool[sp.target_like[sp.pool]]
    for t in range(yg.shape[1]):
        ev = sp.loo_eval
        m = {"LOOCV_R2": r2_score(yg[ev, t], oof[ev, t]),
             "LOOCV_nRMSE": nrmse(yg[ev, t], oof[ev, t], sp.sd_val[g][t]),
             "Forward_nRMSE": nrmse(yg[sp.test, t], test_pred[:, t], sp.sd_test[g][t]),
             "LOOCV_R2_target_like": r2_score(yg[tl, t], oof[tl, t])}
        if inner_pred is not None:
            fv = np.concatenate([c[1] for c in sp.fwd_cases])
            m["Inner_nRMSE"] = nrmse(yg[fv, t], inner_pred[:, t], sp.sd_val[g][t])
        out[ab.PROPERTY_GROUPS[g][t]] = m
    return out


def summary_row(per_target: dict) -> dict:
    keys = [k for k in ("LOOCV_R2", "LOOCV_nRMSE", "Inner_nRMSE", "Forward_nRMSE", "LOOCV_R2_target_like")
            if k in next(iter(per_target.values()))]
    m = {k: float(np.mean([v[k] for v in per_target.values()])) for k in keys}
    m["Combined_nRMSE"] = 0.5 * (m["LOOCV_nRMSE"] + (m["Inner_nRMSE"] if INDEPENDENT else m["Forward_nRMSE"]))
    return m


def evaluate(X, yg, cols, arch, act, sp: Splits, g, tag: dict):
    """Validation and test predictions of one configuration under the current LOSS /
    MONO_MODE settings (each prediction = mean of the ensemble members), repeated over
    N_SEEDS seeds. Returns (per-target metrics averaged over seeds, per-seed SD of the
    summary metrics, test predictions averaged over seeds)."""
    per_seed, tests = [], []
    for s in range(N_SEEDS):
        off = 100000 * s
        oof = np.full_like(yg, np.nan)
        for k, (tr, te) in enumerate(sp.loo):
            oof[te] = fit_predict(X[tr], yg[tr], X[te], arch, act, ab.MASTER_SEED * 1000 + k + off, cols)
        inner_pred = None
        if sp.fwd_cases:            # inner split (1 case) or series-wise forward cases; case 0 keeps seed 998
            inner_pred = np.vstack([fit_predict(X[itr], yg[itr], X[iva], arch, act,
                                                ab.MASTER_SEED * 1000 + (998 if c == 0 else 500 + c) + off, cols)
                                    for c, (itr, iva, _) in enumerate(sp.fwd_cases)])
        test_pred = fit_predict(X[sp.test_train], yg[sp.test_train], X[sp.test], arch, act,
                                ab.MASTER_SEED * 1000 + 999 + off, cols)
        per_seed.append(_metrics(yg, oof, inner_pred, test_pred, sp, g))
        tests.append(test_pred)
        for split, idx, pred in (("Validation LOOCV", sp.pool, oof[sp.pool]),
                                 ("Validation inner split", None if not sp.fwd_cases else
                                  np.concatenate([c[1] for c in sp.fwd_cases]), inner_pred),
                                 ("Test (7 wt%)", sp.test, test_pred)):
            if idx is None:
                continue
            for r, i in enumerate(idx):
                for t, c in enumerate(cols):
                    PRED_LOG.append({**tag, "Group": g, "Architecture": arch, "Activation": act, "Seed": s,
                                     "Split": split, "Sample_ID": i + 1, "Target_like": bool(sp.target_like[i]),
                                     "Target": c, "Measured": yg[i, t], "Predicted": pred[r, t]})
    per_t = {c: {k: float(np.mean([p[c][k] for p in per_seed])) for k in per_seed[0][c]} for c in cols}
    sd = {}
    if N_SEEDS > 1:
        rows = pd.DataFrame([summary_row(p) for p in per_seed])
        sd = {f"{k}_SD": float(rows[k].std(ddof=1)) for k in rows.columns}
    return per_t, sd, np.mean(tests, axis=0)


class Ensemble:
    """Full-data ensemble of one property group: mean, and a band combining the
    members' disagreement with the learned beta-NLL variance (if any)."""

    def __init__(self, X, yg, arch, act, cols=None):
        """cols: the group's property names (needed for one network per property)."""
        seeds = [ab._member_seed(ab.MASTER_SEED, k) for k in range(N_MEMBERS)]
        self.ht, self.ht_j = _ht_fit(X, yg, cols or [])
        if self.ht is not None:                 # the networks learn the difference from Halpin-Tsai
            yg = yg.copy()
            yg[:, self.ht_j] -= self.ht.predict(X[:, :len(ht.BASE_COLS)])
        if PER_PROPERTY:
            self.parts = []
            for j, c in enumerate(cols):
                ab.TARGET_NAMES_OVERRIDE = [c]
                self.parts.append([ab._fit_net(X, yg[:, [j]], arch, act, s) for s in seeds])
            ab.TARGET_NAMES_OVERRIDE = None
        else:
            self.parts = [[ab._fit_net(X, yg, arch, act, s) for s in seeds]]
        self.members = self.parts[0]
        self.cols = cols
        self.ridge = _ridge(X, yg) if RIDGE_BLEND > 0 else None

    @staticmethod
    def _members_predict(members, X_new):
        mus = np.array([ab._predict_net(m, xs, ys, X_new) for m, xs, ys, *_ in members])
        alea = np.array([ab._predict_var(m, ys, len(X_new)) for m, _, ys, *_ in members])
        var = alea.mean(axis=0) + (mus.var(axis=0, ddof=1) if len(mus) > 1 else 0.0)
        return mus.mean(axis=0), np.sqrt(var)

    def predict(self, X_new):
        out = [self._members_predict(p, X_new) for p in self.parts]
        mu, sd = np.hstack([o[0] for o in out]), np.hstack([o[1] for o in out])
        if self.ridge is not None:      # the band is the network part's (ridge has no spread)
            s, r = self.ridge
            mu = (1 - RIDGE_BLEND) * mu + RIDGE_BLEND * r.predict(s.transform(X_new))
            sd = (1 - RIDGE_BLEND) * sd
        if self.ht is not None:
            mu = mu.copy()
            mu[:, self.ht_j] += self.ht.predict(X_new[:, :len(ht.BASE_COLS)])
        return mu, sd

    @staticmethod
    def _save_members(members, folder):
        import torch
        os.makedirs(folder, exist_ok=True)
        files = []
        for k, (m, xs, ys, *_) in enumerate(members):
            name = f"member_{k}.pt"
            torch.save({"state_dict": {n: v.detach().cpu() for n, v in m.state_dict().items()},
                        "has_log_var": hasattr(m, "log_var"),
                        "x_mean": xs.mean_, "x_scale": xs.scale_, "y_mean": ys.mean_, "y_scale": ys.scale_},
                       os.path.join(folder, name))
            files.append(name)
        return files

    def save(self, folder, meta: dict):
        """One .pt per member (weights + both scalers) and a manifest.json; load_saved_model.py
        rebuilds the ensemble from them. One sub-folder per property with PER_PROPERTY; the
        ridge part of a blend is stored in the manifest."""
        import json
        os.makedirs(folder, exist_ok=True)
        extra = {}
        if PER_PROPERTY:
            extra["per_property"] = {c: [f"{c}/{f}" for f in self._save_members(p, os.path.join(folder, c))]
                                     for c, p in zip(self.cols, self.parts)}
            files = []
        else:
            files = self._save_members(self.members, folder)
        if self.ridge is not None:
            s, r = self.ridge
            extra["ridge"] = {"weight": RIDGE_BLEND, "x_mean": s.mean_.tolist(), "x_scale": s.scale_.tolist(),
                              "coef": r.coef_.tolist(), "intercept": np.atleast_1d(r.intercept_).tolist()}
        if self.ht is not None:
            import halpin_tsai as _h
            extra["physics_prior"] = {"module": PRIOR_NAME, "targets": [self.cols[j] for j in self.ht_j],
                                      "params": self.ht.params, "density": _h.DENSITY, "fillers": _h.FILLERS}
        with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({**meta, "members": files, **extra, "input_cols": list(ab.BASE_INPUT_COLS),
                       "n_inputs": int(self.members[0][1].mean_.shape[0])}, f, indent=2, ensure_ascii=False)


def save_ensembles(ens: dict, arch_of, top2, out_dir):
    for (g, mid), e in ens.items():
        act, loss = top2[g][0] if mid in ("P1", "P1-sel") else top2[g][1]
        mode = "selective" if mid == "P1-sel" else "all"
        e.save(os.path.join(out_dir, "weights", f"{ab.group_tag(g)}_{mid}"),
               {"model": MODEL_NAME, "group": g, "targets": ab.PROPERTY_GROUPS[g], "pair": mid,
                "architecture": arch_of[g], "activation": act, "loss": loss,
                "loss_settings": {**ab.LOSS, **ab.LOSS_VARIANTS[loss]}, "monotonicity": mode})


def export_extra_ranks(run_dir: str):
    """Final networks of further pairs of a finished run (CFG['extra_ranks'], e.g. the 3rd-best
    electromagnetic pair for the article): trained on all 21 samples exactly like Pair 1 and 2,
    saved to <run>/weights/<group>_P<rank>, predictions to predictions_extra_ranks.csv."""
    df, _ = ab.load_dataset(os.path.join(HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    magnetic_wt = ab.audit_design_space(df)
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(np.float64))
    y = df[ab.TARGET_COLS].values.astype(np.float64)
    measured5 = df[ab.PARETO_INPUT_COLS].values.astype(float)
    stage1 = pd.read_csv(os.path.join(run_dir, "stage1_architecture_activation.csv"))
    stage2 = pd.read_csv(os.path.join(run_dir, "stage2_every_function_pair.csv"))
    rows = []
    ab.MONO_MODE = "all"
    for g, ranks in CFG.get("extra_ranks", {}).items():
        cols = ab.PROPERTY_GROUPS[g]
        arch = stage1[stage1["Group"] == g].sort_values("Combined_nRMSE").iloc[0]["Architecture"]
        for rank in ranks:
            r = stage2[(stage2["Group"] == g) & (stage2["Rank"] == rank)].iloc[0]
            ab.set_loss(r["Loss"])
            e = Ensemble(X, y[:, ab.group_indices(g)], arch, r["Activation"], cols)
            mid, label = f"P{rank}", f"Pair {rank}: {r['Activation']} + {r['Loss']}"
            e.save(os.path.join(run_dir, "weights", f"{ab.group_tag(g)}_{mid}"),
                   {"model": MODEL_NAME, "group": g, "targets": cols, "pair": mid, "architecture": arch,
                    "activation": r["Activation"], "loss": r["Loss"],
                    "loss_settings": {**ab.LOSS, **ab.LOSS_VARIANTS[r["Loss"]]}, "monotonicity": "all"})
            print(f"  {g:15s} {mid}: {arch} + {r['Activation']}, loss {r['Loss']}", flush=True)
            for kind, levels in (("steps", EXTRAP_LEVELS), ("curves", SWEEP)):
                for sid, phase, swept, other in SERIES:
                    for v in levels:
                        cnt, gra = (v, other) if swept == "CNT_wt" else (other, v)
                        comp = np.array([composition(phase, cnt, gra, magnetic_wt)])
                        mu, sd = e.predict(ab.with_physics_features(comp))
                        for t, col in enumerate(cols):
                            rows.append({"Kind": kind, "Series": sid, "Series_label": SERIES_LABEL[sid],
                                         "Phase": phase, "Swept": swept, "Loading_wt": float(v), "CNT_wt": cnt,
                                         "Graphene_wt": gra, "Total_filler_wt": comp[0, 1:].sum(),
                                         "Distance_to_tested_wt": ab.design_distance(comp[0, 1:], measured5),
                                         "Group": g, "Model": mid, "Model_label": label, "Target": col,
                                         "Mean": mu[0, t], "Lower": mu[0, t] - 1.96 * sd[0, t],
                                         "Upper": mu[0, t] + 1.96 * sd[0, t]})
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "predictions_extra_ranks.csv"), index=False)
    print(f"Saved extra pairs to {run_dir}", flush=True)


def export_weights(run_dir: str, out_dir: str):
    """Rebuilds the final ensembles of a finished run from its stage 1/2 tables (same code and
    seeds -> same networks), saves their weights, and checks them against the run's saved
    7-10 wt% predictions."""
    df, _ = ab.load_dataset(os.path.join(HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    magnetic_wt = ab.audit_design_space(df)
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(np.float64))
    y = df[ab.TARGET_COLS].values.astype(np.float64)
    stage1 = pd.read_csv(os.path.join(run_dir, "stage1_architecture_activation.csv"))
    stage2 = pd.read_csv(os.path.join(run_dir, "stage2_every_function_pair.csv"))
    arch_of = {g: stage1[stage1["Group"] == g].sort_values("Combined_nRMSE").iloc[0]["Architecture"]
               for g in ab.PROPERTY_GROUPS}
    top2 = {g: [tuple(r) for r in stage2[stage2["Group"] == g].sort_values("Rank").iloc[:2][["Activation", "Loss"]].values]
            for g in ab.PROPERTY_GROUPS}
    ens = {}
    for g in ab.PROPERTY_GROUPS:
        yg = y[:, ab.group_indices(g)]
        for mid, (act, loss), mode in (("P1", top2[g][0], "all"), ("P2", top2[g][1], "all"),
                                       ("P1-sel", top2[g][0], "selective")):
            ab.MONO_MODE = mode
            ab.set_loss(loss)
            ens[(g, mid)] = Ensemble(X, yg, arch_of[g], act, ab.PROPERTY_GROUPS[g])
            print(f"  {g:15s} {mid:6s}: {arch_of[g]} + {act}, loss {loss}, {MODE_LABEL[mode]}", flush=True)
    ab.MONO_MODE = "all"
    save_ensembles(ens, arch_of, top2, out_dir)
    steps = pd.read_csv(os.path.join(run_dir, f"predictions_7_to_10_every_{EXTRAP_STEP_WT:g}wt.csv"))
    worst = 0.0
    for (g, mid), e in ens.items():
        q = steps[(steps["Group"] == g) & (steps["Model"] == mid)]
        for (sid, lv), s in q.groupby(["Series", "Loading_wt"]):
            phase, swept, other = next((p, sw, o) for i, p, sw, o in SERIES if i == sid)
            cnt, gra = (lv, other) if swept == "CNT_wt" else (other, lv)
            mu, _ = e.predict(ab.with_physics_features(np.array([composition(phase, cnt, gra, magnetic_wt)])))
            for t, col in enumerate(ab.PROPERTY_GROUPS[g]):
                worst = max(worst, abs(mu[0, t] - s[s["Target"] == col]["Mean"].iloc[0]))
    print(f"Saved weights to {os.path.join(out_dir, 'weights')}; largest difference from the run's saved "
          f"predictions: {worst:.2e}", flush=True)
    return worst


def series_baseline_fit(df, test_i, cols, train_idx):
    """y = a + b*log1p(c) fitted along the test sample's own series on training rows."""
    row = df.iloc[test_i]
    swept = "CNT_wt" if row["CNT_wt"] >= 7 else "Graphene_wt"
    other = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
    tr = df.iloc[train_idx]
    same = tr[(tr["Phase"] == row["Phase"]) & (tr[other] == row[other])]
    A = np.column_stack([np.ones(len(same)), np.log1p(same[swept].values)])
    out = []
    for col in cols:
        coef, *_ = np.linalg.lstsq(A, same[col].values, rcond=None)
        out.append(coef[0] + coef[1] * np.log1p(row[swept]))
    return np.array(out)


def baselines(df, X, yg, cols, fwd_train, fwd_test):
    fill = df[ab.PARETO_INPUT_COLS].values
    nn_idx = [fwd_train[np.argmin(np.linalg.norm(fill[fwd_train] - fill[i], axis=1))] for i in fwd_test]
    xs = StandardScaler().fit(X[fwd_train])
    ridge = Ridge(alpha=1.0).fit(xs.transform(X[fwd_train]), yg[fwd_train])
    return {"Baseline: nearest tested sample": yg[nn_idx],
            "Baseline: ridge regression": ridge.predict(xs.transform(X[fwd_test])),
            "Baseline: log-saturating fit along the series": np.array(
                [series_baseline_fit(df, i, cols, fwd_train) for i in fwd_test])}


def non_dominated(F: np.ndarray) -> np.ndarray:
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        others = np.delete(F, i, axis=0)
        keep[i] = not np.any(np.all(others >= F[i], axis=1) & np.any(others > F[i], axis=1))
    return keep


def comp_label(row) -> str:
    parts = ["Epoxy", f"1{row['Phase']}"]
    if row["CNT_wt"] > 0:
        parts.append(f"{row['CNT_wt']:g}CNT")
    if row["Graphene_wt"] > 0:
        parts.append(f"{row['Graphene_wt']:g}Graphene")
    return "-".join(parts)


def best_compositions(pred: pd.DataFrame, key_cols: list, model_ids: list) -> dict:
    """
    Per (model, property group): candidates' mean predictions of the group's
    PARETO_OBJECTIVES, the non-dominated candidates, and the recommended one = the
    balanced knee point among them (ab.select_knee_point). Groups never mix.
    """
    out = {}
    for g in ab.PROPERTY_GROUPS:
        obj = ab.PARETO_OBJECTIVES[g]
        base = pred[(pred["Group"] == g) & (pred["Target"].isin(obj))]
        gp = base[base["Model"] == "GP"]
        for mid in model_ids:
            nn = base[base["Model"] == mid]
            if nn.empty:
                continue
            wide = nn.pivot_table(index=key_cols, columns="Target", values="Mean").reset_index()
            for value, suffix, src in (("Lower", "_lo", nn), ("Upper", "_hi", nn), ("Mean", "_GP", gp),
                                       ("Lower", "_GP_lo", gp), ("Upper", "_GP_hi", gp)):
                w = src.pivot_table(index=key_cols, columns="Target", values=value).reset_index()
                wide = wide.merge(w.rename(columns={c: c + suffix for c in obj}), on=key_cols)
            wide = wide.merge(nn.drop_duplicates(key_cols)[key_cols + ["Total_filler_wt", "Distance_to_tested_wt"]],
                              on=key_cols)
            wide["Composition"] = wide.apply(comp_label, axis=1)
            front = wide[non_dominated(wide[obj].values)].reset_index(drop=True)
            out[(mid, g)] = {"objectives": obj, "candidates": wide, "front": front,
                             "knee": ab.select_knee_point(front, obj),
                             "per_objective": {c: wide.loc[wide[c].idxmax()] for c in obj}}
    return out


def fe_series(df):
    """Measured Fe series: {additive: DataFrame indexed by that additive's wt%}."""
    fe = df[df["Phase"] == "Fe"]
    return {"CNT": fe[fe["Graphene_wt"] == 0].set_index("CNT_wt").sort_index(),
            "Graphene": fe[fe["CNT_wt"] == 0].set_index("Graphene_wt").sort_index()}


def additive_tables(df, ids, steps, g, cols, models: dict):
    """CNT vs. graphene on the Fe series (no other filler): measured values at the shared
    loadings, measured and predicted change per +1 wt%, predicted values 7-10 wt%."""
    ser = fe_series(df)
    measured, effects, predicted = [], [], []
    shared = sorted(set(ser["CNT"].index) & set(ser["Graphene"].index) - {0.0})
    for lv in shared:
        c, gr = ser["CNT"].loc[lv], ser["Graphene"].loc[lv]
        for col in cols:
            measured.append({"Loading_wt": lv, "Target": col,
                             "CNT_sample": f"#{ids[c['Composition']]} {c['Composition']}", "CNT_value": c[col],
                             "Graphene_sample": f"#{ids[gr['Composition']]} {gr['Composition']}",
                             "Graphene_value": gr[col], "CNT_minus_Graphene": c[col] - gr[col]})
    for additive, s in ser.items():
        lv = list(s.index)
        for a, b in zip(lv[:-1], lv[1:]):
            for col in cols:
                effects.append({"Target": col, "Additive": additive, "Interval": f"{a:g}→{b:g} wt%",
                                "Source": "Measured",
                                "Samples": f"#{ids[s.loc[a]['Composition']]} → #{ids[s.loc[b]['Composition']]}",
                                "Change_per_wt": (s.loc[b][col] - s.loc[a][col]) / (b - a)})
    for mid, label in models.items():
        for additive, sid in (("CNT", "Fe-xCNT"), ("Graphene", "Fe-xGraphene")):
            q = steps[(steps["Group"] == g) & (steps["Model"] == mid) & (steps["Series"] == sid)]
            for col in cols:
                v = q[q["Target"] == col].set_index("Loading_wt")["Mean"]
                lo, hi = min(EXTRAP_LEVELS), max(EXTRAP_LEVELS)
                effects.append({"Target": col, "Additive": additive, "Interval": f"{lo:g}→{hi:g} wt%",
                                "Source": label, "Samples": "predicted",
                                "Change_per_wt": (v.loc[hi] - v.loc[lo]) / (hi - lo)})
        q = steps[(steps["Group"] == g) & (steps["Model"] == mid)]
        for lv in EXTRAP_LEVELS:
            for col in cols:
                pick = lambda sid: q[(q["Series"] == sid) & (q["Loading_wt"] == lv) & (q["Target"] == col)].iloc[0]
                c, gr = pick("Fe-xCNT"), pick("Fe-xGraphene")
                predicted.append({"Model": label, "Loading_wt": lv, "Target": col,
                                  "CNT_value": c["Mean"], "CNT_low": c["Lower"], "CNT_high": c["Upper"],
                                  "Graphene_value": gr["Mean"], "Graphene_low": gr["Lower"],
                                  "Graphene_high": gr["Upper"], "CNT_minus_Graphene": c["Mean"] - gr["Mean"]})
    return pd.DataFrame(measured), pd.DataFrame(effects), pd.DataFrame(predicted)


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _finish(fig, handles, labels, title, note="", ncol=None):
    """Title on top; legend and a wrapped footnote at the bottom, sized from the figure."""
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    note = textwrap.fill(note, int(fig_w * 72 / (7.2 * 0.6))) if note else ""
    note_h = ((note.count("\n") + 1) * 7.2 * 1.3 + 6) / (fig_h * 72) if note else 0.0
    ncol = ncol or (4 if fig_w >= 10 else 2)
    leg_h = (int(np.ceil(len(labels) / ncol)) * 8.5 * 1.9 + 6) / (fig_h * 72) if labels else 0.0
    if labels:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, note_h), ncol=ncol, frameon=False,
                   fontsize=8.5)
    if note:
        fig.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=7.2, color="0.3")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, note_h + leg_h + 0.01, 1, 1))


def _end_labels(ax, items, x):
    """Writes predicted values at x (e.g. 10 wt%) next to their curves; items =
    [(y, text, color)]. Two values close together are pushed above / below."""
    items = sorted(items, key=lambda it: it[0])
    span = np.diff(ax.get_ylim())[0]
    for k, (yv, text, color) in enumerate(items):
        close = len(items) > 1 and abs(items[1][0] - items[0][0]) < 0.08 * span
        below = close and k == 0
        ax.annotate(text, (x, yv), xytext=(-3, -4 if below else 4), textcoords="offset points",
                    ha="right", va="top" if below else "bottom", fontsize=7, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=7)


def _bar_values(ax, bars, fmt="{:.2f}", fontsize=6.5, horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if not np.isfinite(v):
            continue
        if horizontal:
            ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", ha="left",
                    fontsize=fontsize, color="0.2")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=fontsize, color="0.2")


def _measured_on_series(df, ids, phase, swept, other_level):
    other = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
    m = df[(df["Phase"] == phase) & (df[other] == other_level)].sort_values(swept)
    return m, [ids[c] for c in m["Composition"]]


def _curve(pred, g, mid, series, col):
    return pred[(pred["Group"] == g) & (pred["Model"] == mid) & (pred["Series"] == series)
                & (pred["Target"] == col)].sort_values("Loading_wt")


def _filler_axis(ax, swept):
    ax.axvspan(7.0, ab.SHAPE_DOMAIN_MAX_WT, color="0.94", zorder=0)
    ax.set_xlim(0, ab.SHAPE_DOMAIN_MAX_WT)
    ax.set_xticks(np.arange(0, ab.SHAPE_DOMAIN_MAX_WT + 1e-9, 1.0))
    ax.set_xlabel(f"{'CNT' if swept == 'CNT_wt' else 'Graphene'} content (wt%)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ab._clean_axes(ax)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_stage1(table, group, chosen, out_dir):
    t = table.sort_values("Combined_nRMSE", ascending=False).reset_index(drop=True)
    y = np.arange(len(t))
    fig_h = 0.34 * len(t) + 2.4
    shown = (["LOOCV_nRMSE", "Inner_nRMSE", "Forward_nRMSE"] if INDEPENDENT else ["LOOCV_nRMSE", "Forward_nRMSE"])
    colors = {"LOOCV_nRMSE": ab.COLOR_MEASURED, "Inner_nRMSE": "#4a7bb7", "Forward_nRMSE": ab.COLOR_PREDICTED}
    if INDEPENDENT:
        fig_h = 0.46 * len(t) + 2.4
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    h = 0.8 / len(shown)
    for k, met in enumerate(shown):
        b = ax.barh(y + 0.4 - h * (k + 0.5), t[met], h * 0.95, color=colors[met], label=METRIC_LABEL[met])
        _bar_values(ax, b, "{:.3f}", horizontal=True, fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} + {b}   (score {s:.3f})" for a, b, s in
                        zip(t["Architecture"], t["Activation"], t["Combined_nRMSE"])], fontsize=8)
    for tick, a, b in zip(ax.get_yticklabels(), t["Architecture"], t["Activation"]):
        if (a, b) == chosen:
            tick.set_fontweight("bold")
        if b in NEW_ACTIVATIONS:
            tick.set_color("#7b4fa0")
    ax.set_xlim(0, max(t[m].max() for m in shown) * 1.18)
    ax.set_xlabel("Error, nRMSE (lower is better)")
    ab._clean_axes(ax, grid_axis="x")
    _finish(fig, *ax.get_legend_handles_labels(),
            f"Stage 1 — architecture × activation, loss MSE: {group.lower()} properties",
            f"Bold = selected ({SELECTION_NOTE}). Purple = activations added in "
            "this study (Tanh, ELU, Softplus). " + NOTE_NRMSE, ncol=1 if INDEPENDENT else 2)
    fig.savefig(os.path.join(out_dir, f"stage1_architecture_activation_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_function_grid(table, group, arch, top2, out_dir):
    """Heatmaps over every activation (rows) x loss (columns) pair."""
    acts, losses = list(ab.ACTIVATIONS), list(ab.LOSS_VARIANTS)
    panels = [("LOOCV_R2", "viridis", "higher is better"), ("Forward_nRMSE", "viridis_r", "lower is better"),
              ("Combined_nRMSE", "viridis_r", "lower is better")]
    if INDEPENDENT:
        panels = [("LOOCV_nRMSE", "viridis_r", "lower is better"), ("Inner_nRMSE", "viridis_r", "lower is better"),
                  ("Combined_nRMSE", "viridis_r", "lower is better, ranks the pairs"),
                  ("Forward_nRMSE", "viridis_r", "lower is better, NOT used for ranking")]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.3 * len(panels), 0.42 * len(acts) + 2.9))
    for ax, (metric, cmap, sense) in zip(axes, panels):
        piv = table.pivot(index="Activation", columns="Loss", values=metric).reindex(index=acts, columns=losses)
        im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
        vmin, vmax = np.nanmin(piv.values), np.nanmax(piv.values)
        for i in range(len(acts)):
            for j in range(len(losses)):
                v = piv.values[i, j]
                frac = (v - vmin) / (vmax - vmin + 1e-12)
                dark = frac < 0.55 if cmap == "viridis" else frac > 0.45
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if dark else "black")
        for rank, (act, loss) in enumerate(top2, 1):
            i, j = acts.index(act), losses.index(loss)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#d62728", lw=2.2))
            if metric == "Combined_nRMSE":
                ax.text(j + 0.45, i - 0.42, str(rank), ha="right", va="top", fontsize=8, color="#d62728",
                        fontweight="bold")
        ax.set_xticks(range(len(losses)))
        ax.set_xticklabels(losses, fontsize=8.5)
        ax.set_yticks(range(len(acts)))
        ax.set_yticklabels([f"{a}{' *' if a in NEW_ACTIVATIONS else ''}" for a in acts], fontsize=8.5)
        ax.set_xlabel("Loss function", fontsize=9)
        ax.set_title("\n".join(textwrap.wrap(METRIC_LABEL[metric], 38)) + f"\n({sense})", fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.85).ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Activation function", fontsize=9)
    _finish(fig, [], [], f"Every activation × loss pair ({arch}, {MODE_LABEL['all']}): {group.lower()} properties",
            "Red boxes = the two best pairs (1, 2) by selection score. * = activation added in this study. "
            + NOTE_NRMSE)
    fig.savefig(os.path.join(out_dir, f"function_pairs_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_forward_split(df, cols, group, fwd_test, measured, model_preds: dict, out_dir):
    n = len(cols)
    fig, axes = ab._panel_grid(n, panel_w=4.4, panel_h=3.5)
    names = list(model_preds)
    markers = ["o", "s", "D", "^", "v", "P"]
    colors = [PAIR_COLOR["P1"], PAIR_COLOR["P2"], "0.55", "#4a7bb7", "#7b4fa0", "#2a7f8f"]
    offs = np.linspace(-0.3, 0.3, len(names))
    ticks = [f"#{i + 1}\n{ab.sample_code(df['Composition'].iloc[i])}" for i in fwd_test]
    for t, (ax, col) in enumerate(zip(axes, cols)):
        x = np.arange(len(fwd_test))
        ax.scatter(x, measured[:, t], marker="_", s=900, color="black", linewidths=2.2, zorder=4)
        for xi, v in zip(x, measured[:, t]):
            ax.annotate(f"{v:g}", (xi, v), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5)
        for k, name in enumerate(names):
            ax.scatter(x + offs[k], model_preds[name][:, t], marker=markers[k % 6], s=30,
                       color=colors[k % 6], edgecolor="black", linewidths=0.4, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, fontsize=7.5)
        ax.set_ylabel(ab.pretty(col), fontsize=9)
        ax.set_title(ab.short(col), fontsize=10)
        ab._clean_axes(ax, grid_axis="y")
    for ax in axes[n:]:
        ax.axis("off")
    handles = [Line2D([], [], color="black", lw=2.2)] + [
        Line2D([], [], marker=markers[k % 6], ls="", color=colors[k % 6], mec="black", mew=0.4)
        for k in range(len(names))]
    _finish(fig, handles, ["Measured value"] + names,
            f"Extrapolation test (trained on samples ≤ 6 wt%, predicting the 7 wt% samples): "
            f"{group.lower()} properties", "", ncol=2 if fig.get_figwidth() < 10 else 3)
    fig.savefig(os.path.join(out_dir, f"forward_split_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_top2(pred, df, ids, cols, group, labels, out_dir):
    """Rows = series, columns = properties: Pair 1 vs Pair 2 (+ Gaussian process)."""
    nr, nc = len(SERIES), len(cols)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc + 0.6, 2.75 * nr + 1.2), squeeze=False)
    for r, (sid, phase, swept, other) in enumerate(SERIES):
        m, idl = _measured_on_series(df, ids, phase, swept, other)
        for c_i, col in enumerate(cols):
            ax = axes[r, c_i]
            ends = []
            for mid in ("P1", "P2"):
                q = _curve(pred, group, mid, sid, col)
                ax.fill_between(q["Loading_wt"], q["Lower"], q["Upper"], color=PAIR_COLOR[mid], alpha=0.13, lw=0)
                ax.plot(q["Loading_wt"], q["Mean"], PAIR_STYLE[mid], color=PAIR_COLOR[mid], lw=1.6)
                ends.append((q["Mean"].iloc[-1], f"{q['Mean'].iloc[-1]:.2f}", PAIR_COLOR[mid]))
            q = _curve(pred, group, "GP", sid, col)
            ax.plot(q["Loading_wt"], q["Mean"], ":", color=ab.COLOR_GP, lw=1.3)
            ax.scatter(m[swept], m[col], s=22, color="black", zorder=5)
            _filler_axis(ax, swept)
            ax.set_ylabel(ab.pretty(col), fontsize=8)
            ax.set_title(f"{SERIES_LABEL[sid]}\n{ab.short(col)}", fontsize=8.5)
            _end_labels(ax, ends, ab.SHAPE_DOMAIN_MAX_WT)
    handles = [Line2D([], [], color=PAIR_COLOR["P1"], ls=PAIR_STYLE["P1"], lw=1.6),
               Line2D([], [], color=PAIR_COLOR["P2"], ls=PAIR_STYLE["P2"], lw=1.6),
               Line2D([], [], color=ab.COLOR_GP, ls=":", lw=1.3),
               Line2D([], [], marker="o", ls="", color="black")]
    _finish(fig, handles, [labels["P1"], labels["P2"], "Gaussian process", "Measured sample"],
            f"Two best activation × loss pairs, 0–10 wt%: {group.lower()} properties",
            "Shaded region: 7–10 wt%, beyond every tested sample. Bands: ensemble ±1.96 SD. Numbers: predicted "
            "value at 10 wt% (teal Pair 1, orange Pair 2). The Gaussian process falls back toward the data mean "
            "far from the data, so its downturn beyond ~8 wt% is not a physical prediction. Magnetic phase "
            "1 wt% in every series.")
    for r, (sid, phase, swept, other) in enumerate(SERIES):
        m, idl = _measured_on_series(df, ids, phase, swept, other)
        for c_i, col in enumerate(cols):
            ab._label_points(axes[r, c_i], m[swept].values.astype(float), m[col].values.astype(float), idl,
                             fontsize=5.5)
    fig.savefig(os.path.join(out_dir, f"top2_pairs_predictions_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_phase_sweeps(pred, df, ids, cols, group, kind, label, knee, out_dir):
    """Pair 1 along every series of one kind (CNT or graphene), with the recommended
    composition marked and its value written."""
    series = [s for s in SERIES if s[2] == ("CNT_wt" if kind == "cnt" else "Graphene_wt")]
    fig, axes = ab._panel_grid(len(cols), panel_w=4.2, panel_h=3.5)
    for ax, col in zip(axes, cols):
        for sid, phase, swept, other in series:
            c = SERIES_COLOR[sid]
            q = _curve(pred, group, "P1", sid, col)
            ax.fill_between(q["Loading_wt"], q["Lower"], q["Upper"], color=c, alpha=0.15, lw=0, zorder=1)
            ax.plot(q["Loading_wt"], q["Mean"], "-", color=c, lw=1.7, zorder=3, label=SERIES_LABEL[sid])
            m, _ = _measured_on_series(df, ids, phase, swept, other)
            ax.scatter(m[swept], m[col], s=26, color=c, edgecolor="black", linewidths=0.5, zorder=5)
        if knee["Series"] in [s[0] for s in series]:
            q = _curve(pred, group, "P1", knee["Series"], col)
            q = q.iloc[(q["Loading_wt"] - knee["Loading_wt"]).abs().argmin()]
            ax.scatter([q["Loading_wt"]], [q["Mean"]], marker="*", s=230, color=SERIES_COLOR[knee["Series"]],
                       edgecolor="black", linewidths=0.8, zorder=6, clip_on=False,
                       label=f"Recommended: {knee['Composition']}")
            ax.annotate(f"{q['Mean']:.2f}", (q["Loading_wt"], q["Mean"]), xytext=(-8, 8),
                        textcoords="offset points", ha="right", fontsize=7.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=7)
        _filler_axis(ax, series[0][2])
        ax.set_ylabel(ab.pretty(col), fontsize=9)
        ax.set_title(ab.short(col), fontsize=10)
    for ax in axes[len(cols):]:
        ax.axis("off")
    what = "CNT" if kind == "cnt" else "graphene"
    _finish(fig, *axes[0].get_legend_handles_labels(),
            f"Predicted {group.lower()} properties vs. {what} content, 0–10 wt%\n{label}, {MODE_LABEL['all']}",
            "Shaded region: 7–10 wt%, beyond every tested sample. Lines: ensemble mean; bands: ±1.96 SD. "
            "Points: measured samples (IDs as in the report). Star: recommended composition of this group "
            "with its predicted value. Magnetic phase 1 wt%.")
    for ax, col in zip(axes, cols):
        xs, ys, labs, cs = [], [], [], []
        for sid, phase, swept, other in series:
            m, idl = _measured_on_series(df, ids, phase, swept, other)
            xs += list(m[swept]); ys += list(m[col]); labs += idl; cs += [SERIES_COLOR[sid]] * len(idl)
        ab._label_points(ax, np.array(xs, float), np.array(ys, float), labs, colors=cs, fontsize=6)
    fig.savefig(os.path.join(out_dir, f"pair1_{kind}_series_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_monotonicity(pred, df, ids, cols, group, labels, out_dir):
    rows = [("Fe-xCNT", "CNT_wt", 0.0), ("Fe-xGraphene", "Graphene_wt", 0.0)]
    fig, axes = plt.subplots(2, len(cols), figsize=(3.6 * len(cols) + 0.6, 6.9), squeeze=False)
    for r, (sid, swept, other) in enumerate(rows):
        m, idl = _measured_on_series(df, ids, "Fe", swept, other)
        for c_i, col in enumerate(cols):
            ax = axes[r, c_i]
            ends = []
            for mid in ("P1", "P1-sel"):
                q = _curve(pred, group, mid, sid, col)
                ax.fill_between(q["Loading_wt"], q["Lower"], q["Upper"], color=PAIR_COLOR[mid], alpha=0.12, lw=0)
                ax.plot(q["Loading_wt"], q["Mean"], PAIR_STYLE[mid], color=PAIR_COLOR[mid], lw=1.6)
                ends.append((q["Mean"].iloc[-1], f"{q['Mean'].iloc[-1]:.2f}", PAIR_COLOR[mid]))
            ax.scatter(m[swept], m[col], s=24, color="black", zorder=5)
            _filler_axis(ax, swept)
            ax.set_ylabel(ab.pretty(col), fontsize=8)
            ax.set_title(f"{SERIES_LABEL[sid]}\n{ab.short(col)}", fontsize=8.5)
            _end_labels(ax, ends, ab.SHAPE_DOMAIN_MAX_WT)
    handles = [Line2D([], [], color=PAIR_COLOR[m_], ls=PAIR_STYLE[m_], lw=1.6) for m_ in ("P1", "P1-sel")] + \
              [Line2D([], [], marker="o", ls="", color="black")]
    _finish(fig, handles, [f"{labels['P1']}, {MODE_LABEL['all']}", f"{labels['P1']}, {MODE_LABEL['selective']}",
                           "Measured sample"],
            f"Effect of the monotonicity assumption beyond 7 wt%: {group.lower()} properties",
            "Numbers: predicted value at 10 wt%. Shaded: 7–10 wt%. Bands: ensemble ±1.96 SD.", ncol=2)
    for r, (sid, swept, other) in enumerate(rows):
        m, idl = _measured_on_series(df, ids, "Fe", swept, other)
        for c_i, col in enumerate(cols):
            ab._label_points(axes[r, c_i], m[swept].values.astype(float), m[col].values.astype(float), idl,
                             fontsize=5.5)
    fig.savefig(os.path.join(out_dir, f"monotonicity_comparison_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_additive_curves(pred, df, ids, cols, group, labels, out_dir):
    """CNT vs graphene on the Fe series: both pairs, measured points, values at 10 wt%."""
    ser = fe_series(df)
    fig, axes = ab._panel_grid(len(cols), panel_w=4.3, panel_h=3.6)
    for ax, col in zip(axes, cols):
        ends = []
        for additive, sid in (("CNT", "Fe-xCNT"), ("Graphene", "Fe-xGraphene")):
            c = ADDITIVE_COLOR[additive]
            for mid in ("P1", "P2"):
                q = _curve(pred, group, mid, sid, col)
                if mid == "P1":
                    ax.fill_between(q["Loading_wt"], q["Lower"], q["Upper"], color=c, alpha=0.13, lw=0)
                    ends.append((q["Mean"].iloc[-1], f"{additive}: {q['Mean'].iloc[-1]:.2f}", c))
                ax.plot(q["Loading_wt"], q["Mean"], PAIR_STYLE[mid], color=c, lw=1.7 if mid == "P1" else 1.2)
            s = ser[additive]
            ax.scatter(s.index, s[col], s=28, color=c, edgecolor="black", linewidths=0.5, zorder=5)
        ax.axvspan(7.0, ab.SHAPE_DOMAIN_MAX_WT, color="0.94", zorder=0)
        ax.set_xlim(0, ab.SHAPE_DOMAIN_MAX_WT)
        ax.set_xticks(np.arange(0, ab.SHAPE_DOMAIN_MAX_WT + 1e-9, 1.0))
        ax.set_xlabel("Additive content (wt%)", fontsize=8.5)
        ax.set_ylabel(ab.pretty(col), fontsize=9)
        ax.set_title(ab.short(col), fontsize=10)
        ab._clean_axes(ax)
        _end_labels(ax, ends, ab.SHAPE_DOMAIN_MAX_WT)
    for ax in axes[len(cols):]:
        ax.axis("off")
    handles = [Patch(color=ADDITIVE_COLOR["CNT"]), Patch(color=ADDITIVE_COLOR["Graphene"]),
               Line2D([], [], color="0.3", ls=PAIR_STYLE["P1"], lw=1.7),
               Line2D([], [], color="0.3", ls=PAIR_STYLE["P2"], lw=1.2),
               Line2D([], [], marker="o", ls="", color="0.3", mec="black")]
    _finish(fig, handles, ["CNT (Fe 1 wt% + CNT)", "Graphene (Fe 1 wt% + graphene)", labels["P1"], labels["P2"],
                           "Measured sample"],
            f"CNT vs. graphene: predicted {group.lower()} properties, 0–10 wt%",
            "Same base (epoxy + 1 wt% Fe), one additive at a time. Numbers: Pair 1 prediction at 10 wt%. "
            "Band: Pair 1 ensemble ±1.96 SD. Shaded: 7–10 wt%, beyond every tested sample.")
    for ax, col in zip(axes, cols):
        xs, ys, labs, cs = [], [], [], []
        for additive, s in ser.items():
            for lv, comp, v in zip(s.index, s["Composition"], s[col]):
                if ids[comp] in labs:              # the shared 0 wt% base sample is labelled once
                    continue
                xs.append(lv); ys.append(v); labs.append(ids[comp])
                cs.append("0.2" if lv == 0 else ADDITIVE_COLOR[additive])
        ab._label_points(ax, np.array(xs, float), np.array(ys, float), labs, colors=cs, fontsize=6)
    fig.savefig(os.path.join(out_dir, f"cnt_vs_graphene_curves_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_additive_effects(effects, cols, group, out_dir):
    """Change per +1 wt% of CNT vs graphene: measured steps and predicted 7-10 wt%."""
    cats = list(dict.fromkeys(zip(effects["Interval"], effects["Source"])))
    fig, axes = ab._panel_grid(len(cols), panel_w=5.0, panel_h=3.6)
    w = 0.38
    for ax, col in zip(axes, cols):
        sub = effects[effects["Target"] == col]
        x = np.arange(len(cats))
        for k, additive in enumerate(("CNT", "Graphene")):
            vals = [sub[(sub["Interval"] == i) & (sub["Source"] == s) & (sub["Additive"] == additive)]
                    ["Change_per_wt"].mean() for i, s in cats]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, color=ADDITIVE_COLOR[additive], label=additive, zorder=2)
            _bar_values(ax, bars, "{:.2f}", fontsize=6)
        n_meas = sum(1 for _, s in cats if s == "Measured")
        ax.axvspan(n_meas - 0.5, len(cats) - 0.5, color="0.94", zorder=0)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{i}\n{'measured' if s == 'Measured' else s.split(':')[0]}" for i, s in cats],
                           fontsize=7)
        ax.set_ylabel(f"Change per +1 wt% ({ab.pretty(col).split('(')[-1].rstrip(')')})", fontsize=8.5)
        ax.set_title(ab.short(col), fontsize=10)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.1 * (hi - lo))
        ab._clean_axes(ax, grid_axis="y")
    for ax in axes[len(cols):]:
        ax.axis("off")
    _finish(fig, *axes[0].get_legend_handles_labels(),
            f"Effect of each additive per +1 wt%: {group.lower()} properties (Fe 1 wt% series)",
            "Measured: difference between consecutive tested samples divided by the added wt% (0→1, 1→5, 5→7 "
            "wt%). Shaded: predicted change per wt% from 7 to 10 wt% by the two best function pairs.", ncol=2)
    fig.savefig(os.path.join(out_dir, f"cnt_vs_graphene_effect_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def fig_grid(grid, cols, group, label, out_dir):
    fig, axes = ab._panel_grid(len(cols), panel_w=4.3, panel_h=3.8)
    for ax, col in zip(axes, cols):
        sub = grid[(grid["Group"] == group) & (grid["Phase"] == "Fe") & (grid["Model"] == "P1")
                   & (grid["Target"] == col)]
        piv = sub.pivot(index="Graphene_wt", columns="CNT_wt", values="Mean")
        im = ax.imshow(piv.values, origin="lower", cmap="viridis", aspect="auto",
                       extent=(piv.columns.min() - 0.25, piv.columns.max() + 0.25,
                               piv.index.min() - 0.25, piv.index.max() + 0.25))
        vmin, vmax = np.nanmin(piv.values), np.nanmax(piv.values)
        for gi, gv in enumerate(piv.index):
            for ci, cv in enumerate(piv.columns):
                v = piv.values[gi, ci]
                ax.text(cv, gv, f"{v:.1f}" if abs(v) >= 100 else f"{v:.2f}", ha="center", va="center",
                        fontsize=5, color="white" if (v - vmin) / (vmax - vmin + 1e-12) < 0.55 else "black")
        fig.colorbar(im, ax=ax, shrink=0.85).ax.tick_params(labelsize=7)
        ax.set_xlabel("CNT content (wt%)", fontsize=9)
        ax.set_ylabel("Graphene content (wt%)", fontsize=9)
        ax.set_title(ab.pretty(col), fontsize=9.5)
    for ax in axes[len(cols):]:
        ax.axis("off")
    _finish(fig, [], [], f"CNT and graphene both 7–10 wt% (Fe 1 wt%): {group.lower()} properties, {label}",
            "EXPLORATORY: total filler 15–21 wt% against at most 8 wt% tested, and no tested sample has CNT and "
            "graphene both above 1 wt%. These values come from the model's shape, not from data.")
    fig.savefig(os.path.join(out_dir, f"both_additives_7_to_10_{ab.group_tag(group)}.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    df, _ = ab.load_dataset(os.path.join(HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    ids = ab.sample_id_map(df)
    magnetic_wt = ab.audit_design_space(df)
    if ab.magnetic_is_variable(magnetic_wt):
        raise SystemExit("This study assumes the magnetic phase is fixed (1 wt% in every sample).")
    X = ab.with_physics_features(df[ab.BASE_INPUT_COLS].values.astype(np.float64))
    y = df[ab.TARGET_COLS].values.astype(np.float64)
    n = len(df)
    sp = Splits(df, y)
    fwd_test, fwd_train = sp.test, sp.test_train
    loo = [(np.delete(np.arange(n), i), np.array([i])) for i in range(n)]     # GP calibration (all 21)

    prefix = "run" if MODEL_NAME == DEFAULT_MODEL else MODEL_NAME
    out_dir = os.environ.get("EXTRAP_OUT_DIR") or os.path.join(
        HERE, "results_extrapolation", ("quick_" if QUICK else "") + prefix + "_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out_dir, exist_ok=True)
    print(f"Results folder: {out_dir}")
    print(f"Model: {MODEL_NAME} -- {CFG['fix']}")
    for line in sp.describe(df):
        print("  " + line)
    _snapshot(out_dir)
    ck = Checkpoint(out_dir)

    def log_predictions():
        pd.DataFrame(PRED_LOG).to_csv(os.path.join(out_dir, "validation_and_test_predictions.csv"), index=False)

    # ---- Stage 1: architecture x activation ---------------------------------
    ab.MONO_MODE = "all"
    if REUSE_STAGE1:
        stage1 = pd.read_csv(os.path.join(REUSE_STAGE1, "stage1_architecture_activation.csv"))
        print(f"Stage 1 reused from {REUSE_STAGE1} (same code and seeds)")
    else:
        ab.set_loss(BASELINE_LOSS)
        for g, cols in ab.PROPERTY_GROUPS.items():
            yg = y[:, ab.group_indices(g)]
            print(f"=== Stage 1 — {g}: architecture x activation (loss {BASELINE_LOSS}) ===")
            for arch, act in itertools.product(ab.ARCHITECTURES, ab.ACTIVATIONS):
                key = (1, g, arch, act)
                if ck.has(key):
                    continue
                t0 = time.time()
                per_t, sd, _ = evaluate(X, yg, cols, arch, act, sp, g,
                                        {"Stage": 1, "Loss": BASELINE_LOSS, "Mono_mode": "all"})
                row = {"Group": g, "Architecture": arch, "Activation": act, **summary_row(per_t), **sd,
                       **{f"{c}_{k}": v for c, d in per_t.items() for k, v in d.items()}}
                print(f"  {arch:11s} + {act:9s} score {row['Combined_nRMSE']:.3f}  "
                      f"test {row['Forward_nRMSE']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                ck.add(key, 1, row)
        stage1 = pd.DataFrame(ck.rows(1))
        ck.save(force=True)
        log_predictions()
    stage1.to_csv(os.path.join(out_dir, "stage1_architecture_activation.csv"), index=False)
    chosen1 = {g: tuple(stage1[stage1["Group"] == g].sort_values("Combined_nRMSE").iloc[0][["Architecture",
                                                                                            "Activation"]])
               for g in ab.PROPERTY_GROUPS}
    arch_of = {g: a for g, (a, _) in chosen1.items()}
    print("Architecture per group:", arch_of)

    # ---- Stage 2: every activation x loss pair --------------------------------
    fwd_store = ck.data["fwd_store"]
    for g, cols in ab.PROPERTY_GROUPS.items():
        yg = y[:, ab.group_indices(g)]
        print(f"\n=== Stage 2 — {g}: every activation x loss pair on {arch_of[g]} ({MODE_LABEL['all']}) ===")
        for act, loss in itertools.product(ab.ACTIVATIONS, ab.LOSS_VARIANTS):
            key = (2, g, arch_of[g], act, loss)
            if ck.has(key):
                continue
            ab.set_loss(loss)
            t0 = time.time()
            per_t, sd, fwd = evaluate(X, yg, cols, arch_of[g], act, sp, g,
                                      {"Stage": 2, "Loss": loss, "Mono_mode": "all"})
            r = {"Group": g, "Architecture": arch_of[g], "Activation": act, "Loss": loss,
                 "Mono_mode": "all", **summary_row(per_t), **sd,
                 **{f"{c}_{k}": v for c, d in per_t.items() for k, v in d.items()}}
            inner = f"inner {r['Inner_nRMSE']:.3f}  " if INDEPENDENT else ""
            print(f"  {act:9s} + {loss:16s} LOOCV R2 {r['LOOCV_R2']:+.3f}  LOOCV {r['LOOCV_nRMSE']:.3f}  {inner}"
                  f"score {r['Combined_nRMSE']:.3f}  test {r['Forward_nRMSE']:.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)
            ck.add(key, 2, r, (g, act, loss, "all"), fwd)
        log_predictions()
    ck.save(force=True)
    stage2 = pd.DataFrame(ck.rows(2))
    stage2["Rank"] = stage2.groupby("Group")["Combined_nRMSE"].rank(method="first").astype(int)
    stage2.to_csv(os.path.join(out_dir, "stage2_every_function_pair.csv"), index=False)
    top2 = {g: [tuple(r) for r in stage2[stage2["Group"] == g].sort_values("Rank")
                .iloc[:2][["Activation", "Loss"]].values] for g in ab.PROPERTY_GROUPS}
    labels = {g: {"P1": f"Pair 1: {top2[g][0][0]} + {top2[g][0][1]}",
                  "P2": f"Pair 2: {top2[g][1][0]} + {top2[g][1][1]}",
                  "P1-sel": f"Pair 1 ({MODE_LABEL['selective']})", "GP": "Gaussian process"}
              for g in ab.PROPERTY_GROUPS}
    for g in ab.PROPERTY_GROUPS:
        print(f"Top two pairs, {g}: {labels[g]['P1']} | {labels[g]['P2']}")

    # ---- Stage 3: monotonicity on S21 + moduli only, for the two best pairs ---
    ab.MONO_MODE = "selective"
    for g, cols in ab.PROPERTY_GROUPS.items():
        yg = y[:, ab.group_indices(g)]
        for rank, (act, loss) in enumerate(top2[g], 1):
            key = (3, g, arch_of[g], act, loss)
            if ck.has(key):
                continue
            ab.set_loss(loss)
            per_t, sd, fwd = evaluate(X, yg, cols, arch_of[g], act, sp, g,
                                      {"Stage": 3, "Loss": loss, "Mono_mode": "selective"})
            ck.add(key, 3, {"Group": g, "Pair": f"Pair {rank}", "Activation": act, "Loss": loss,
                            "Mono_mode": "selective", **summary_row(per_t), **sd},
                   (g, act, loss, "selective"), fwd)
    ab.MONO_MODE = "all"
    ck.save(force=True)
    rows = ck.rows(3)
    log_predictions()
    stage3 = pd.concat([stage2[stage2.apply(lambda r: (r["Activation"], r["Loss"]) in top2[r["Group"]], axis=1)]
                        .assign(Pair=lambda d: d.apply(lambda r: f"Pair {top2[r['Group']].index((r['Activation'], r['Loss'])) + 1}", axis=1)),
                        pd.DataFrame(rows)], ignore_index=True)
    stage3.to_csv(os.path.join(out_dir, "stage3_monotonicity_top2.csv"), index=False)

    # ---- Stage 4: forward split per sample ----------------------------------
    fwd_rows = []
    for g, cols in ab.PROPERTY_GROUPS.items():
        yg = y[:, ab.group_indices(g)]
        models = {labels[g][f"P{k}"]: fwd_store[(g, *top2[g][k - 1], "all")] for k in (1, 2)}
        models.update(baselines(df, X, yg, cols, fwd_train, fwd_test))
        for name, p in models.items():
            for k, i in enumerate(fwd_test):
                for t, c in enumerate(cols):
                    fwd_rows.append({"Group": g, "Model": name, "Sample_ID": i + 1,
                                     "Composition": df["Composition"].iloc[i], "Target": c,
                                     "Measured": yg[i, t], "Predicted": p[k, t]})
        fig_forward_split(df, cols, g, fwd_test, yg[fwd_test], models, out_dir)
    fwd_df = pd.DataFrame(fwd_rows)
    fwd_df.to_csv(os.path.join(out_dir, "forward_split_predictions.csv"), index=False)
    sd_all = dict(zip(ab.TARGET_COLS, y.std(axis=0)))
    e = fwd_df.assign(SqErr=(fwd_df["Predicted"] - fwd_df["Measured"]) ** 2) \
              .groupby(["Group", "Model", "Target"], as_index=False)["SqErr"].mean()
    e["nRMSE"] = np.sqrt(e["SqErr"]) / e["Target"].map(sd_all)
    fwd_summary = e.groupby(["Group", "Model"], as_index=False)["nRMSE"].mean().sort_values(["Group", "nRMSE"])

    # ---- Stage 5: final models and predictions --------------------------------
    print("\n=== Final full-data models ===")
    gp = ab.GPModel().fit(X, y)
    gp_mu, gp_sd, _ = ab.gp_evaluate_splits(X, y, loo)
    calib = ab.gp_calibration(y, gp_mu, gp_sd)
    ens = {}
    for g in ab.PROPERTY_GROUPS:
        yg = y[:, ab.group_indices(g)]
        for mid, (act, loss), mode in (("P1", top2[g][0], "all"), ("P2", top2[g][1], "all"),
                                       ("P1-sel", top2[g][0], "selective")):
            ab.MONO_MODE = mode
            ab.set_loss(loss)
            ens[(g, mid)] = Ensemble(X, yg, arch_of[g], act, ab.PROPERTY_GROUPS[g])
            print(f"  {g:15s} {mid:6s}: {arch_of[g]} + {act}, loss {loss}, {MODE_LABEL[mode]}")
    ab.MONO_MODE = "all"
    ab.set_loss(BASELINE_LOSS)
    save_ensembles(ens, arch_of, top2, out_dir)
    phases = ["Fe", "FeMnSi", "FeNiCo", "no magnetic phase"]
    ht_rows = [{"Pair": mid, "Property": ab.pretty(e.cols[j]),
                **{(f"{k} [{n}]" if isinstance(v, list) else k): (x if isinstance(v, list) else v)
                   for k, v in q.items() for n, x in (zip(phases, v) if isinstance(v, list) else [(None, v)])}}
               for (g, mid), e in ens.items() if getattr(e, "ht", None) is not None
               for j, q in zip(e.ht_j, e.ht.params)]
    if ht_rows:
        pd.DataFrame(ht_rows).to_csv(os.path.join(out_dir, f"{PRIOR_NAME}_fit.csv"), index=False)
        print(pd.DataFrame(ht_rows).round(2).to_string(index=False))
    measured5 = df[ab.PARETO_INPUT_COLS].values.astype(float)

    def predict_rows(comps, meta):
        comps = np.array(comps, float)
        Xn = ab.with_physics_features(comps)
        g_mu, g_sd = gp.predict(Xn)
        g_sd = g_sd * calib
        extra = [{"Total_filler_wt": c[1:].sum(), "Distance_to_tested_wt": ab.design_distance(c[1:], measured5)}
                 for c in comps]
        rows = []
        for g, cols in ab.PROPERTY_GROUPS.items():
            for mid in ("P1", "P2", "P1-sel", "GP"):
                if mid == "GP":
                    idx = ab.group_indices(g)
                    mean, sd = g_mu[:, idx], g_sd[:, idx]
                else:
                    mean, sd = ens[(g, mid)].predict(Xn)
                for t, col in enumerate(cols):
                    for r in range(len(comps)):
                        rows.append({**meta[r], **extra[r], "Group": g, "Model": mid, "Model_label": labels[g][mid],
                                     "Target": col, "Mean": mean[r, t], "Lower": mean[r, t] - 1.96 * sd[r, t],
                                     "Upper": mean[r, t] + 1.96 * sd[r, t]})
        return pd.DataFrame(rows)

    def series_compositions(levels):
        comps, meta = [], []
        for sid, phase, swept, other in SERIES:
            for v in levels:
                cnt, gra = (v, other) if swept == "CNT_wt" else (other, v)
                comps.append(composition(phase, cnt, gra, magnetic_wt))
                meta.append({"Series": sid, "Series_label": SERIES_LABEL[sid], "Phase": phase, "Swept": swept,
                             "Loading_wt": float(v), "CNT_wt": cnt, "Graphene_wt": gra})
        return comps, meta

    sweeps = predict_rows(*series_compositions(SWEEP))
    sweeps.to_csv(os.path.join(out_dir, "predictions_0_to_10_curves.csv"), index=False)
    steps = predict_rows(*series_compositions(EXTRAP_LEVELS))
    steps.to_csv(os.path.join(out_dir, f"predictions_7_to_10_every_{EXTRAP_STEP_WT:g}wt.csv"), index=False)
    comps, meta = [], []
    for phase in ab.searchable_phases(df):
        for cnt, gra in itertools.product(GRID, GRID):
            comps.append(composition(phase, cnt, gra, magnetic_wt))
            meta.append({"Phase": phase, "CNT_wt": cnt, "Graphene_wt": gra})
    grid = predict_rows(comps, meta)
    grid.to_csv(os.path.join(out_dir, "predictions_cnt_and_graphene_both_7_to_10_EXPLORATORY.csv"), index=False)

    best = best_compositions(steps, ["Series", "Phase", "Loading_wt", "CNT_wt", "Graphene_wt"], ["P1", "P2", "P1-sel"])
    best_grid = best_compositions(grid, ["Phase", "CNT_wt", "Graphene_wt"], ["P1"])

    additive = {}
    for g, cols in ab.PROPERTY_GROUPS.items():
        meas, eff, pred = additive_tables(df, ids, steps, g, cols, {"P1": labels[g]["P1"], "P2": labels[g]["P2"]})
        additive[g] = (meas, eff, pred)
        meas.to_csv(os.path.join(out_dir, f"cnt_vs_graphene_measured_{ab.group_tag(g)}.csv"), index=False)
        eff.to_csv(os.path.join(out_dir, f"cnt_vs_graphene_effect_per_wt_{ab.group_tag(g)}.csv"), index=False)
        pred.to_csv(os.path.join(out_dir, f"cnt_vs_graphene_predicted_7_to_10_{ab.group_tag(g)}.csv"), index=False)

    # ---- Figures ------------------------------------------------------------
    for g, cols in ab.PROPERTY_GROUPS.items():
        fig_stage1(stage1[stage1["Group"] == g], g, chosen1[g], out_dir)
        fig_function_grid(stage2[stage2["Group"] == g], g, arch_of[g], top2[g], out_dir)
        fig_top2(sweeps, df, ids, cols, g, labels[g], out_dir)
        for kind in ("cnt", "graphene"):
            fig_phase_sweeps(sweeps, df, ids, cols, g, kind, labels[g]["P1"], best[("P1", g)]["knee"], out_dir)
        fig_monotonicity(sweeps, df, ids, cols, g, labels[g], out_dir)
        fig_additive_curves(sweeps, df, ids, cols, g, labels[g], out_dir)
        fig_additive_effects(additive[g][1], cols, g, out_dir)
        fig_grid(grid, cols, g, labels[g]["P1"], out_dir)

    write_report(out_dir, df, stage1, chosen1, arch_of, stage2, top2, labels, stage3, fwd_df, fwd_summary,
                 steps, best, best_grid, additive, fwd_test, fwd_train)

    print("\n" + "=" * 78)
    print(f"BEST COMPOSITION, 7-10 wt% in {EXTRAP_STEP_WT:g} wt% steps (one additive at a time), per group")
    print("=" * 78)
    for g in ab.PROPERTY_GROUPS:
        for mid in ("P1", "P2"):
            b = best[(mid, g)]
            k = b["knee"]
            vals = ", ".join(f"{ab.pretty(c)} {k[c]:.2f} [{k[c + '_lo']:.2f}, {k[c + '_hi']:.2f}]"
                             for c in b["objectives"])
            print(f"  {g:15s} {labels[g][mid]:32s}: {k['Composition']}  ->  {vals}")
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Files in {out_dir}")
    import json
    with open(os.path.join(out_dir, "complete.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": MODEL_NAME, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "minutes_this_session": round((time.time() - t_start) / 60, 1)}, fh, indent=2)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(v, lo=None, hi=None):
    return f"{v:.2f}" if lo is None else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def write_report(out_dir, df, stage1, chosen1, arch_of, stage2, top2, labels, stage3, fwd_df, fwd_summary,
                 steps, best, best_grid, additive, fwd_test, fwd_train):
    md = ab.df_to_markdown
    all_metrics = (["LOOCV_R2", "LOOCV_nRMSE"] + (["Inner_nRMSE"] if INDEPENDENT else [])
                   + ["Combined_nRMSE", "Forward_nRMSE", "LOOCV_R2_target_like"]
                   + (["Combined_nRMSE_SD", "Forward_nRMSE_SD"] if N_SEEDS > 1 else []))
    mc = lambda t: [c for c in all_metrics if c in t.columns
                    and not (TARGET_LIKE and c == "LOOCV_R2_target_like")]   # identical to LOOCV_R2 then
    with open(os.path.join(out_dir, "extrapolation_results.md"), "w", encoding="utf-8") as f:
        f.write("# Extrapolation to 7–10 wt% CNT and graphene: every activation × loss pair, the two best "
                "pairs, and CNT vs. graphene\n\n")
        f.write(f"Run `{os.path.basename(out_dir)}` — **{MODEL_NAME}**: {CFG['fix']} {len(df)} samples; magnetic "
                f"phase fixed at 1 wt%; ensembles of {N_MEMBERS} networks, {ab.EPOCHS} epochs each"
                + (f"; every score averaged over {N_SEEDS} training seeds (SD given)" if N_SEEDS > 1 else "")
                + ".\n\n")
        f.write("## How to read the numbers\n\n")
        test_ids = ", ".join(f"#{i + 1} {df.Composition.iloc[i]}" for i in fwd_test)
        if INDEPENDENT:
            for line in Splits(df, df[ab.TARGET_COLS].values.astype(float)).describe(df):
                f.write(f"- {line}\n")
            f.write(f"- **{METRIC_LABEL['Forward_nRMSE']}**: models trained on the {len(fwd_train)} samples ≤ 6 wt% "
                    f"predict {test_ids}. These samples are never seen by any selection step, so this is an "
                    "honest estimate of the error one step (~40 %) beyond the data.\n")
            f.write(f"- **{METRIC_LABEL['Combined_nRMSE']}**: lower is better; pairs are ranked on it.\n")
        else:
            f.write(f"- **Interpolation error (LOOCV nRMSE)**: each sample predicted by a model trained on the other "
                    f"{len(df) - 1}.\n")
            f.write(f"- **Extrapolation error (forward-split nRMSE)**: models trained on the {len(fwd_train)} samples "
                    f"loaded at ≤ 6 wt% predict the 7 wt% samples ({test_ids}): the same ~40 % step "
                    "beyond the data as 7 → 10 wt%.\n")
            f.write("- **Selection score** = mean of the two errors; lower is better. Pairs are ranked on it.\n")
        f.write(f"- {NOTE_NRMSE}\n")
        f.write(f"- **{METRIC_LABEL['LOOCV_R2_target_like']}**: R² of the validation predictions over the samples "
                "with a magnetic phase AND CNT/graphene only (the kind being predicted); the samples without "
                "carbon filler sit far below the rest and inflate the ordinary R².\n")
        f.write("- **Predictions** are given as mean [95 % range]. Network range: ensemble ±1.96 SD (+ learned "
                "noise for beta-NLL). Gaussian-process range: calibrated 95 % interval.\n")
        f.write(f"- **Monotonicity**: '{MODE_LABEL['all']}' = no property may decrease when CNT or graphene "
                f"increases; '{MODE_LABEL['selective']}' = only S21, elastic and storage modulus are forced.\n\n")
        f.write("## Samples\n\n")
        f.write(md(df[["Composition"] + ab.BASE_INPUT_COLS].assign(**{"Sample ID": np.arange(1, len(df) + 1)})
                   [["Sample ID", "Composition"] + ab.BASE_INPUT_COLS]))
        for g, cols in ab.PROPERTY_GROUPS.items():
            tag = ab.group_tag(g)
            L = labels[g]
            f.write(f"\n\n# {g} properties: {', '.join(ab.pretty(c) for c in cols)}\n\n")
            # Stage 1
            f.write("## Stage 1 — architecture × activation (loss MSE)\n\n")
            s1 = stage1[stage1["Group"] == g].sort_values("Combined_nRMSE")
            f.write(md(s1[["Architecture", "Activation"] + mc(s1)].rename(columns=METRIC_LABEL).round(3)))
            f.write(f"\n\nSelected architecture: **{arch_of[g]}** (best: {chosen1[g][0]} + {chosen1[g][1]}). "
                    f"Figure: `stage1_architecture_activation_{tag}.png`.\n")
            # Stage 2
            f.write(f"\n## Stage 2 — every activation × loss pair ({arch_of[g]}, {MODE_LABEL['all']})\n\n")
            s2 = stage2[stage2["Group"] == g].sort_values("Rank")
            f.write(md(s2[["Rank", "Activation", "Loss"] + mc(s2)].rename(columns=METRIC_LABEL).round(3)))
            f.write("\n\nSelection score of every pair (rows: activation, columns: loss):\n\n")
            piv = s2.pivot(index="Activation", columns="Loss", values="Combined_nRMSE") \
                    .reindex(index=list(ab.ACTIVATIONS), columns=list(ab.LOSS_VARIANTS)).round(3).reset_index()
            f.write(md(piv))
            f.write(f"\n\n**Two best pairs:** {L['P1']} and {L['P2']}. Figure: `function_pairs_{tag}.png`.\n")
            # Per-property detail of the two best pairs
            rows = []
            for k, (act, loss) in enumerate(top2[g], 1):
                r = s2[(s2["Activation"] == act) & (s2["Loss"] == loss)].iloc[0]
                for c in cols:
                    rows.append({"Pair": f"Pair {k}: {act} + {loss}", "Property": ab.pretty(c),
                                 **{METRIC_LABEL[m]: round(r[f"{c}_{m}"], 3)
                                    for m in ("LOOCV_R2", "LOOCV_R2_target_like", "LOOCV_nRMSE", "Inner_nRMSE",
                                              "Forward_nRMSE") if f"{c}_{m}" in r.index}})
            f.write("\nPer property, the two best pairs:\n\n")
            f.write(md(pd.DataFrame(rows)))
            # Stage 3
            f.write("\n\n## Monotonicity setting, the two best pairs\n\n")
            s3 = stage3[stage3["Group"] == g].assign(Monotonicity=lambda d: d["Mono_mode"].map(MODE_LABEL))
            f.write(md(s3[["Pair", "Activation", "Loss", "Monotonicity"] + mc(s3)]
                       .rename(columns=METRIC_LABEL).round(3)))
            f.write(f"\n\nFigure: `monotonicity_comparison_{tag}.png`.\n")
            # Forward split
            f.write("\n## Extrapolation test per sample — the two best pairs vs. simple baselines\n\n")
            f.write(md(fwd_summary[fwd_summary["Group"] == g].drop(columns="Group")
                       .rename(columns={"nRMSE": "Extrapolation error (nRMSE)"}).round(3)))
            per = fwd_df[fwd_df["Group"] == g].assign(Property=lambda d: d["Target"].map(ab.pretty)) \
                .pivot_table(index=["Sample_ID", "Composition", "Property", "Measured"], columns="Model",
                             values="Predicted").reset_index().rename(columns={"Sample_ID": "Sample ID"})
            f.write("\n\nMeasured vs. predicted at 7 wt%:\n\n")
            f.write(md(per.round(2)))
            f.write(f"\n\nFigure: `forward_split_{tag}.png`.\n")
            # Predictions every 0.5 wt%
            f.write(f"\n## Predictions every {EXTRAP_STEP_WT:g} wt% from 7 to 10 wt% (one additive at a time)\n\n")
            f.write("Mean [95 % range]. 7 wt% is the last tested loading; the measured value there is given for "
                    "comparison where it exists.\n")
            for sid, phase, swept, other in SERIES:
                f.write(f"\n### {SERIES_LABEL[sid]}\n\n")
                q = steps[(steps["Group"] == g) & (steps["Series"] == sid)]
                meas, _ = _measured_on_series(df, ab.sample_id_map(df), phase, swept, other)
                meas = meas.set_index(swept)
                rows = []
                for lv in EXTRAP_LEVELS:
                    if lv in meas.index:
                        rows.append({"Content (wt%)": f"{lv:g}", "Model": "Measured "
                                     f"(#{ab.sample_id_map(df)[meas.loc[lv]['Composition']]})",
                                     **{ab.pretty(c): _fmt(meas.loc[lv][c]) for c in cols}})
                    for mid in ("P1", "P2", "GP"):
                        s = q[(q["Loading_wt"] == lv) & (q["Model"] == mid)].set_index("Target")
                        rows.append({"Content (wt%)": f"{lv:g}", "Model": L[mid],
                                     **{ab.pretty(c): _fmt(s.loc[c, "Mean"], s.loc[c, "Lower"], s.loc[c, "Upper"])
                                        for c in cols}})
                f.write(md(pd.DataFrame(rows)))
                f.write("\n")
            # Pair 1 vs Pair 2 agreement
            rows = []
            for sid, *_ in SERIES:
                q = steps[(steps["Group"] == g) & (steps["Series"] == sid)]
                for c in cols:
                    a = q[(q["Model"] == "P1") & (q["Target"] == c)].set_index("Loading_wt")["Mean"]
                    b = q[(q["Model"] == "P2") & (q["Target"] == c)].set_index("Loading_wt")["Mean"]
                    d = (a - b).abs()
                    rows.append({"Series": SERIES_LABEL[sid], "Property": ab.pretty(c),
                                 "Largest difference, Pair 1 vs. Pair 2 (7–10 wt%)": round(d.max(), 3),
                                 "At (wt%)": f"{d.idxmax():g}"})
            f.write("\nHow much the two best pairs disagree beyond the data:\n\n")
            f.write(md(pd.DataFrame(rows)))
            f.write(f"\n\nFigures: `top2_pairs_predictions_{tag}.png`, `pair1_cnt_series_{tag}.png`, "
                    f"`pair1_graphene_series_{tag}.png`.\n")
            # CNT vs graphene
            meas, eff, pred = additive[g]
            f.write("\n## CNT vs. graphene (epoxy + 1 wt% Fe, one additive at a time)\n\n")
            f.write("### Measured, at the loadings tested with both additives\n\n")
            f.write(md(meas.assign(Property=lambda d: d["Target"].map(ab.pretty))
                       [["Loading_wt", "Property", "CNT_sample", "CNT_value", "Graphene_sample", "Graphene_value",
                         "CNT_minus_Graphene"]]
                       .rename(columns={"Loading_wt": "Content (wt%)", "CNT_sample": "CNT sample",
                                        "CNT_value": "CNT value", "Graphene_sample": "Graphene sample",
                                        "Graphene_value": "Graphene value",
                                        "CNT_minus_Graphene": "CNT − graphene"}).round(2)))
            f.write("\n\n### Change per +1 wt% of each additive\n\n")
            wide = eff.assign(Property=lambda d: d["Target"].map(ab.pretty)) \
                      .pivot_table(index=["Property", "Interval", "Source"], columns="Additive",
                                   values="Change_per_wt", sort=False).reset_index()
            wide["CNT − graphene"] = wide["CNT"] - wide["Graphene"]
            f.write(md(wide.rename(columns={"CNT": "CNT (per wt%)", "Graphene": "Graphene (per wt%)"}).round(3)))
            f.write("\n\n### Predicted, every 0.5 wt% from 7 to 10 wt%\n\n")
            pp = pred.assign(Property=lambda d: d["Target"].map(ab.pretty),
                             CNT=lambda d: [_fmt(v, lo, hi) for v, lo, hi in zip(d.CNT_value, d.CNT_low, d.CNT_high)],
                             Graphene=lambda d: [_fmt(v, lo, hi) for v, lo, hi in
                                                 zip(d.Graphene_value, d.Graphene_low, d.Graphene_high)])
            f.write(md(pp[["Model", "Loading_wt", "Property", "CNT", "Graphene", "CNT_minus_Graphene"]]
                       .rename(columns={"Loading_wt": "Content (wt%)", "CNT_minus_Graphene": "CNT − graphene"})
                       .round(2)))
            f.write("\n\nSummary at 10 wt%:\n\n")
            for c in cols:
                for mid in ("P1", "P2"):
                    r = pred[(pred["Model"] == L[mid]) & (pred["Target"] == c)
                             & (pred["Loading_wt"] == max(EXTRAP_LEVELS))].iloc[0]
                    better = "CNT" if r["CNT_minus_Graphene"] > 0 else "graphene"
                    f.write(f"- {ab.pretty(c)}, {L[mid]}: CNT {r['CNT_value']:.2f} vs. graphene "
                            f"{r['Graphene_value']:.2f} → {better} higher by {abs(r['CNT_minus_Graphene']):.2f}\n")
            f.write(f"\nFigures: `cnt_vs_graphene_curves_{tag}.png`, `cnt_vs_graphene_effect_{tag}.png`.\n")

        # Best compositions
        f.write("\n\n# Best composition beyond the tested range\n\n")
        f.write(f"Candidates: every one-additive composition from 7 to 10 wt% in {EXTRAP_STEP_WT:g} wt% steps "
                f"({', '.join(SERIES_LABEL[s[0]] for s in SERIES)}). Ranked within each property group on that "
                "group's objectives (all maximized): first the candidates no other candidate beats on every "
                "objective (non-dominated), then the most balanced of them (knee point). Predictions, not "
                "measurements: test the recommended composition before relying on it.\n")
        for g in ab.PROPERTY_GROUPS:
            L = labels[g]
            f.write(f"\n## {g} properties (objectives: {', '.join(ab.pretty(c) for c in ab.PARETO_OBJECTIVES[g])})\n")
            for mid in ("P1", "P2"):
                b = best[(mid, g)]
                k = b["knee"]
                f.write(f"\n### {L[mid]} → **{k['Composition']}**\n\n")
                f.write(f"Total filler {k['Total_filler_wt']:g} wt% (1 wt% magnetic phase included), "
                        f"{k['Distance_to_tested_wt']:.2f} wt% from the nearest tested sample; "
                        f"{len(b['front'])} of {len(b['candidates'])} candidates are non-dominated.\n\n")
                rows = [{"Property": ab.pretty(c),
                         "Network prediction [95 %]": _fmt(k[c], k[c + "_lo"], k[c + "_hi"]),
                         "Gaussian process [95 %]": _fmt(k[c + "_GP"], k[c + "_GP_lo"], k[c + "_GP_hi"]),
                         "Best candidate for this property alone": b["per_objective"][c]["Composition"],
                         "Its predicted value": _fmt(b["per_objective"][c][c])} for c in b["objectives"]]
                f.write(md(pd.DataFrame(rows)))
                f.write("\n\nNon-dominated candidates:\n\n")
                front = b["front"][["Composition"] + b["objectives"] + ["Distance_to_tested_wt"]] \
                    .sort_values(b["objectives"][0], ascending=False) \
                    .rename(columns={**{c: ab.pretty(c) for c in b["objectives"]},
                                     "Distance_to_tested_wt": "Distance to nearest tested sample (wt%)"})
                f.write(md(front.round(2)))
                f.write("\n")
            ks = best[("P1-sel", g)]["knee"]
            kg = best_grid[("P1", g)]["knee"]
            f.write(f"\nWith {MODE_LABEL['selective']}, Pair 1 recommends {ks['Composition']}. "
                    f"Exploratory grid (CNT and graphene both 7–10 wt%, total filler 15–21 wt%, far outside the "
                    f"data): Pair 1 would pick {kg['Composition']} — not a recommendation.\n")
        f.write("\n\n## Caveats\n\n")
        f.write("- The extrapolation test has 4 samples, so differences of a few hundredths in nRMSE are within "
                "noise.\n- No measurement exists above 7 wt%; every value beyond it rests on the assumed shape "
                "(activation, loss, monotonicity). Where the two best pairs disagree, the data cannot decide "
                "between them.\n- Graphene was never combined with FeMnSi or FeNiCo, so only the Fe series "
                "compares CNT with graphene.\n- Far from the data the Gaussian process returns toward the data "
                "mean; read its widening interval, not its mean, beyond ~8 wt%.\n")


if __name__ == "__main__":
    if os.environ.get("EXTRAP_EXTRA_RANKS_RUN"):
        export_extra_ranks(os.environ["EXTRAP_EXTRA_RANKS_RUN"])
    elif os.environ.get("EXTRAP_EXPORT_FROM"):
        export_weights(os.environ["EXTRAP_EXPORT_FROM"], os.environ["EXTRAP_EXPORT_TO"])
    else:
        main()
