"""
pytorch_ablation_study.py
==========================
A complete, self-contained PyTorch ablation study for multi-target property
prediction on the 21-composition epoxy/DGEBA-DETA radar-absorbing composite
dataset (composite_dataset_extended.csv).

Ablation grid: 3 architectures x 4 activation functions = 12 configurations,
each evaluated with repeated Leave-One-Out Cross-Validation (LOOCV), the
appropriate protocol at N=21 where a held-out fold of any larger size would
leave too little training data for a neural network.

READ THIS FIRST — sandbox execution note
-----------------------------------------
This script was authored in a network-restricted sandbox where `pip install
torch` could not reach PyPI (the same egress restriction that blocked
`pymoo`/`shap` in the companion optimization script) -- confirmed via a
407/403 ProxyError on both the default index and the PyTorch CPU wheel
index, with no cached/vendored torch anywhere on the filesystem. It could
therefore NOT be executed end-to-end here. What COULD be, and was, done
instead: every forward-pass tensor shape transformation in all three
modules (Linear / BatchNorm1d / LayerNorm / the GLU-style chunk-and-gate
split) was re-implemented and dry-run in pure numpy, for both batch=20
(LOOCV training fold at N=21) and batch=1 (the held-out test point), and
for both in_dim=6 and in_dim=8 (the multi-fidelity variant) -- all 12
combinations passed with no shape mismatch. That same numpy pass also
caught a real bug: the original hidden_dim choices (32/28/20) gave wildly
uneven parameter counts (1606 / 3786 / 2906 -- a 2.4x spread), which would
have confounded "architecture" with "model capacity" in the ablation. The
hidden dims below were re-solved from each module's exact parameter-count
formula to land within ~3% of each other (1950 / 1887 / 1942); this is
fixed already, not something you need to redo. What the numpy pass cannot
catch is anything torch-API-specific (autograd, optimizer step semantics,
scheduler behavior) -- run this on your own machine or Google Colab (both
support `pip install torch`), and if anything throws, send me the
traceback and I will fix it immediately.

READ THIS SECOND — an honest methodological note for your Methods section
---------------------------------------------------------------------------
N=21 is very small for a neural network. With repeated LOOCV over 12
configurations, this script trains ~750 small networks total, which is
entirely feasible on CPU in minutes -- but no amount of careful engineering
changes the fact that a 6-to-24-parameter-input, 7-output regression on 21
points is in a regime where classical methods (Gaussian Process, Random
Forest -- see the companion `ml_pareto_optimization.py`) are generally more
sample-efficient and more defensible than deep learning. This ablation is
scientifically legitimate as an architecture/activation comparison exercise
(that is a well-posed question you CAN answer with LOOCV on 21 points), but
frame it in your article as exactly that -- an ablation study, not a claim
that neural networks are the right tool for this dataset size. The script's
own `generate_discussion()` function (bottom of file) writes this caveat
into its output automatically.

What this script produces (terminal + files)
---------------------------------------------
Electromagnetic (absorbance, S21) and mechanical properties are evaluated as two
separate studies (PROPERTY_GROUPS): separate networks, separate ablation, separate
validation, separate Pareto optimization. No figure, Pareto front or mean R2
combines the two groups; every figure is written once per group
(`<name>_electromagnetic.png`, `<name>_mechanical.png`).

1. The 12-configuration architecture x activation ablation table per group
   (ranked by mean LOOCV R2), printed to the terminal and written to
   `ablation_results.md` / `ablation_results_full.csv`, with an
   auto-generated Discussion paragraph.
2. A second stage that retrains each group's WINNING configuration on the
   full 21-composition dataset and uses it as the surrogate inside the
   from-scratch NSGA-II optimizer, once per group (PARETO_OBJECTIVES): a
   Pareto front, a recommended knee-point composition, a GP front with
   uncertainty, `pareto_front_<group>.png` and
   `pytorch_feature_importance_<group>.png` for each group.

GPU / CUDA
----------
The script auto-detects a CUDA GPU (`torch.cuda.is_available()`) and, if
present, runs every model, every tensor, and every prediction call on it
via a single `DEVICE` constant (`torch.device("cuda")` or `"cpu"`) -- there
is no separate "GPU version" of the code to maintain, the same script
just uses whichever device it finds. Force a specific device with the
`PYTORCH_DEVICE` environment variable (e.g. `PYTORCH_DEVICE=cpu` to force
CPU even on a GPU machine, for an A/B wall-clock comparison). It prints
which device it picked, and the GPU name/CUDA capability if applicable,
at the very start of `main()`.

Two honest caveats on the GPU path, since I can't test a real CUDA run
in this sandbox (there is no GPU here, and torch itself can't install --
see below) and want you to know what to expect rather than discover it:
  1. This dataset is tiny (N=21, batch size ~20, hidden dims ~16-36). A
     GPU's advantage comes from parallelizing large matrix multiplies;
     at this size the actual compute is sub-millisecond either way, and
     each epoch instead pays a small fixed CPU<->GPU launch/sync
     overhead. So on a single ablation run, GPU is not guaranteed to be
     faster than CPU here -- it may even be slightly slower. Where GPU
     genuinely helps is if you scale this up later (larger hidden dims,
     more repeats, more epochs, or a bigger dataset).
  2. The NSGA-II composition-optimization stage calls
     `TorchSurrogate.predict()` once per candidate per generation
     (80 pop x 150 gen = up to ~12,000 single-row forward passes). Each
     call does a small CPU->GPU->CPU round trip. On GPU this is likely
     slower than CPU for that stage specifically, because the transfer
     overhead per call dominates at batch size 1. If you want to
     benchmark this honestly, time the ablation stage and the NSGA-II
     stage separately under both `PYTORCH_DEVICE=cpu` and the GPU
     default and compare -- don't assume GPU wins without checking, and
     say so plainly if you report timing numbers in your methods.

Usage
-----
    pip install torch pandas numpy scikit-learn matplotlib
    python3 pytorch_ablation_study.py                 # auto: GPU if available, else CPU
    PYTORCH_DEVICE=cuda python3 pytorch_ablation_study.py   # force GPU (errors if none present)
    PYTORCH_DEVICE=cpu  python3 pytorch_ablation_study.py   # force CPU
"""

from __future__ import annotations

import copy
import itertools
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_INPUT_COLS = ["Epoxy_wt", "Fe_wt", "FeMnSi_wt", "FeNiCo_wt", "CNT_wt", "Graphene_wt"]
MULTIFIDELITY_COLS = ["DFT_Modulus_GPa", "MD_Modulus_GPa"]
TARGET_COLS = [
    "Absorbance_dB",
    "Attenuation_S21_dB",
    "ElasticModulus_GPa",
    "ImpactEnergy_kJm2",
    "StorageModulus_GPa",
    "LossModulus_MPa",     # thesis Fig. 4.8 -- measured in the thesis, missing from the first dataset
    "Tg_C",
]

# ---------------------------------------------------------------------------
# Property groups, each modelled by its OWN network and its OWN architecture.
#
# Electromagnetic and mechanical properties arise from different mechanisms
# (dielectric/magnetic loss vs. load transfer, toughening and chain mobility)
# and behave differently in the data: the EM pair jumps ~20 dB at the first
# 1 wt% of conductive filler and then saturates, while the mechanical set rises
# gradually. One shared network, selected on the mean R2 of all 7 properties,
# let the five mechanical properties outvote the two EM ones: the selected net
# was the best on average but dropped absorbance R2 from 0.96 to 0.83. Now each
# group gets its own network, and the ablation and the nested CV pick the
# architecture x activation for each group separately.
# ---------------------------------------------------------------------------
PROPERTY_GROUPS = {
    "Electromagnetic": ["Absorbance_dB", "Attenuation_S21_dB"],
    "Mechanical": ["ElasticModulus_GPa", "ImpactEnergy_kJm2", "StorageModulus_GPa",
                   "LossModulus_MPa", "Tg_C"],
}
assert sorted(c for cols in PROPERTY_GROUPS.values() for c in cols) == sorted(TARGET_COLS), \
    "PROPERTY_GROUPS must partition TARGET_COLS exactly"


def group_indices(group: str) -> list:
    return [TARGET_COLS.index(c) for c in PROPERTY_GROUPS[group]]


def spec_label(spec: dict) -> str:
    """{'Electromagnetic': ('ResidualMLP', 'GELU'), ...} -> readable one-liner."""
    return " | ".join(f"{g}: {a} + {b}" for g, (a, b) in spec.items())

EPOCHS = 300
WEIGHT_DECAY = 1e-4   # effectively no L2 shrink with AdamW here (see weight_decay_comparison.py):
                      # raising it to 0.3-10 lowered every property's R2 and did not close the
                      # mechanical train-vs-LOOCV gap; nested CV kept 1e-4 in 19/21 folds.
BASE_LR = 3e-3
DROPOUT = 0.15
REPEATS = 3            # independent re-inits per config, to average out small-sample training noise

# ---------------------------------------------------------------------------
# Regularization (see regularization_comparison.py for the study that chose these)
#
#   dropout       -- dropout rate in every hidden block
#   width         -- multiplier on each architecture's hidden size (capacity)
#   input_noise   -- SD of Gaussian noise added to the STANDARDIZED inputs at every
#                    training step: the net cannot memorize exact sample positions
#   mono_lambda   -- weight of a monotonicity penalty: predicted properties may not
#                    DEcrease when CNT_wt or Graphene_wt increases. The thesis states
#                    this for every property, and the data agree without exception:
#                    41/41 single CNT/graphene addition steps raise all 7 properties.
#                    It gives the net a physical prior instead of making it learn the
#                    trend from 21 points.
#   ensemble      -- number of nets averaged per prediction (different seeds);
#                    reduces the variance a single small-data net has.
# Weight decay is NOT listed: with AdamW it does not help here (weight_decay_comparison.py).
# ---------------------------------------------------------------------------
#
# Chosen by nested CV in regularization_comparison.py: "monotonic l=10 + 5-net
# ensemble" was picked in 21/21 outer folds. Unbiased mean R2 0.773 -> 0.788
# (LossModulus 0.43 -> 0.55, ElasticModulus 0.77 -> 0.79; absorption -0.01), and
# the model stopped predicting unphysical drops (decreasing steps along dense
# CNT/graphene sweeps: 109/2380 -> 3/2380). Dropout 0.3, half width and input
# noise all LOWERED held-out R2 and were not picked.
REGULARIZATION = {
    "dropout": DROPOUT,
    "width": 1.0,
    "input_noise": 0.0,
    "mono_lambda": 10.0,
    "ensemble": 5,
}
# A 5-seed ensemble already averages out re-initialization noise, which is what
# the 3 repeats were for; keeping both would only multiply the runtime by 3.
REPEATS = 1 if REGULARIZATION["ensemble"] > 1 else REPEATS
MONO_STEP_WT = 0.5          # finite-difference step (wt%) for the monotonicity penalty
MONO_COLS = ["CNT_wt", "Graphene_wt"]

# ---------------------------------------------------------------------------
# Extrapolation study settings (7-10 wt% CNT / graphene; magnetic phase fixed at 1 wt%)
#
# Shape penalties need no labels, so they are the only part of the loss that acts
# where there are no measurements. They are evaluated on collocation points that
# reach SHAPE_DOMAIN_MAX_WT, i.e. into the 7-10 wt% range the model must predict.
# ---------------------------------------------------------------------------
SHAPE_DOMAIN_MAX_WT = 10.0

# Which properties the monotonicity penalty ("must not decrease with CNT/graphene")
# applies to:
#   "all"        -- every property (the original model).
#   "selective"  -- only where the literature supports a continued rise above ~7 wt%:
#                   S21 attenuation, elastic and storage modulus. Absorbance, impact
#                   energy, loss modulus and Tg often plateau or decline at high loading
#                   (agglomeration, impedance mismatch), so they are left free to do so.
MONO_MODE = "all"
MONO_TARGETS_SELECTIVE = ["Attenuation_S21_dB", "ElasticModulus_GPa", "StorageModulus_GPa"]

# Training loss.
#   name              -- "mse" | "huber" | "beta_nll"
#   concavity_lambda  -- weight of the diminishing-returns penalty: the second
#                        difference f(x+h) - 2 f(x) + f(x-h) along CNT and graphene may
#                        not be positive (0 = off). Applied to every property, only at
#                        loadings >= CONCAVITY_MIN_WT (below that a percolation step is
#                        convex), on collocation points up to SHAPE_DOMAIN_MAX_WT.
#   huber_delta       -- Huber transition point, in standardized target units.
#   beta              -- beta-NLL exponent (Seitzer et al. 2022); 0.5 is their default.
#   nll_warmup        -- epochs of plain MSE before beta-NLL starts, so the mean fits
#                        first and the variance cannot absorb a poor fit.
# beta-NLL learns ONE variance per output (homoscedastic): with 21 samples and no
# replicates an input-dependent variance has nothing to learn from. Uncertainty that
# grows beyond 7 wt% comes from the disagreement between the ensemble members.
LOSS = {"name": "mse", "concavity_lambda": 0.0, "huber_delta": 1.0, "beta": 0.5, "nll_warmup": 50}
CONCAVITY_STEP_WT = 1.0
CONCAVITY_MIN_WT = 2.0

LOSS_VARIANTS = {
    "MSE":             {"name": "mse",      "concavity_lambda": 0.0},
    "MSE + concavity": {"name": "mse",      "concavity_lambda": 10.0},
    "beta-NLL":        {"name": "beta_nll", "concavity_lambda": 0.0},
    "Huber":           {"name": "huber",    "concavity_lambda": 0.0},
}


def set_loss(variant: str) -> None:
    """Switches LOSS to one of LOSS_VARIANTS (other LOSS keys keep their defaults)."""
    LOSS.update({"name": "mse", "concavity_lambda": 0.0})
    LOSS.update(LOSS_VARIANTS[variant])


TARGET_NAMES_OVERRIDE = None   # set while one network is trained per property (one output column)
MONO_EXCLUDE = set()           # outputs never forced monotonic (e.g. a network's correction to a physics model)


def _target_names(n_cols: int) -> list:
    """Names of the columns a net is trained on, from their count: the property groups
    (2 electromagnetic, 5 mechanical) and the full target list (7) differ in size."""
    if TARGET_NAMES_OVERRIDE is not None and len(TARGET_NAMES_OVERRIDE) == n_cols:
        return TARGET_NAMES_OVERRIDE
    if n_cols == len(TARGET_COLS):
        return TARGET_COLS
    matches = [cols for cols in PROPERTY_GROUPS.values() if len(cols) == n_cols]
    if len(matches) != 1:
        raise ValueError(f"cannot tell which properties {n_cols} output columns are")
    return matches[0]


def _mono_mask(target_names: list) -> list:
    """1.0 for outputs the monotonicity penalty applies to under MONO_MODE, else 0.0."""
    if MONO_MODE == "all":
        return [0.0 if c in MONO_EXCLUDE else 1.0 for c in target_names]
    if MONO_MODE == "selective":
        return [1.0 if c in MONO_TARGETS_SELECTIVE and c not in MONO_EXCLUDE else 0.0 for c in target_names]
    raise ValueError(f"unknown MONO_MODE {MONO_MODE!r}")


def _width(base: int) -> int:
    return max(4, int(round(base * REGULARIZATION["width"])))
MASTER_SEED = 42
USE_MULTIFIDELITY = False   # set True to add DFT/MD modulus as extra input features (see bottom demo)

# ---------------------------------------------------------------------------
# Physics-informed input features
#
# Absorbance and S21 loss do not grow smoothly with filler content. Every
# magnetic-only sample sits at 1-3 dB, and adding just 1 wt% CNT or graphene
# jumps it to 22-25 dB (a percolation-like step), after which it rises only
# slowly. Raw wt% inputs force a small, weight-decayed network to bend a smooth
# curve into that step from 3-4 points, and it cannot: those points were the
# large LOOCV residuals. No activation or architecture in the ablation fixes
# that. Giving the step to the model as an input does (ridge LOOCV R2 on
# Absorbance: 0.34 raw -> 0.90 with these features).
# ---------------------------------------------------------------------------
USE_PHYSICS_FEATURES = True

DATA_FILE = "composite_dataset_extended.csv"   # may hold several rows per Composition (replicates)

# Nested cross-validation. Picking the best of 12 configurations on LOOCV and then
# quoting that same LOOCV score is optimistic: the winner was chosen BECAUSE it did
# well on exactly those folds. Nested CV re-runs the whole selection inside every
# outer fold, so the outer score is measured on data the selection never saw.
# Cost ~ 21 outer x 12 configs x NESTED_INNER_FOLDS fits (~10 min on CPU).
RUN_NESTED_CV = True
NESTED_INNER_FOLDS = 5

# Gaussian Process surrogate: one GP per property, ARD-RBF + white-noise kernel.
# Better suited than a neural net to N=21, and every prediction comes with a
# standard deviation, so the optimizer's proposals carry an honest error bar.
GP_RESTARTS = 5
# Lower bound on the GP noise term, as a fraction of each property's variance.
# Without replicates the noise cannot be learned: left free it collapses to ~0, the
# GP interpolates every measurement exactly and its intervals only covered 57-81%
# of held-out points (should be 95%). 1e-2 (noise SD >= 10% of the property's SD)
# costs ~0.02 mean R2. The remaining overconfidence is removed by calibrating the
# intervals on the LOOCV residuals (gp_calibration), which leaves the means intact.
GP_NOISE_FLOOR = 1e-2
PHYSICS_FEATURE_COLS = ["has_conductive", "magnetic_x_conductive", "log1p_CNT", "log1p_Graphene"]


def physics_features(X_base: np.ndarray) -> np.ndarray:
    """X_base in BASE_INPUT_COLS order -> the PHYSICS_FEATURE_COLS block."""
    fe, femnsi, fenico, cnt, graf = (X_base[:, k] for k in range(1, 6))
    has_conductive = ((cnt + graf) > 0).astype(np.float64)
    magnetic = fe + femnsi + fenico
    return np.column_stack([has_conductive, magnetic * has_conductive,
                            np.log1p(cnt), np.log1p(graf)])


def with_physics_features(X_base: np.ndarray) -> np.ndarray:
    return np.hstack([X_base, physics_features(X_base)]) if USE_PHYSICS_FEATURES else X_base

# ---------------------------------------------------------------------------
# Device (CUDA / GPU) selection
#
# Auto-detects a CUDA GPU and uses it if present, falling back to CPU
# otherwise -- so this script is unchanged in behavior on a CPU-only
# machine and automatically GPU-accelerated on one with a CUDA-capable
# PyTorch install. Every model, every tensor, and every prediction path
# below is routed through DEVICE so nothing accidentally stays on the CPU
# for part of the pipeline. Override with the PYTORCH_DEVICE environment
# variable if you want to force a specific device, e.g. to A/B a
# wall-clock comparison:
#     PYTORCH_DEVICE=cpu  python3 pytorch_ablation_study.py
#     PYTORCH_DEVICE=cuda python3 pytorch_ablation_study.py
# ---------------------------------------------------------------------------
_forced_device = os.environ.get("PYTORCH_DEVICE")
if _forced_device:
    DEVICE = torch.device(_forced_device)
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTIVATIONS = {
    "ReLU": lambda: nn.ReLU(),
    "LeakyReLU": lambda: nn.LeakyReLU(negative_slope=0.01),
    "GELU": lambda: nn.GELU(),
    "SiLU": lambda: nn.SiLU(),
    # Added for the 7-10 wt% extrapolation study (see reports/Activations and losses
    # for extrapolation.md). The four above all continue in a straight line beyond
    # the data (Xu et al. 2021); these differ in what they do out there:
    #   Tanh     -- the only one that levels off (plateau), matching the saturation
    #               the composite literature expects above ~7 wt%; monotone.
    #   ELU      -- monotone, no negative dip (unlike GELU/SiLU), best of the fixed
    #               activations in the one <100-sample comparison (Pourkamali-Anaraki
    #               et al. 2024); linear for positive inputs. (CELU = ELU at alpha=1.)
    #   Softplus -- smooth, strictly increasing, positive slope everywhere, which
    #               suits the monotonicity penalty; beta=0.5 widens the curved region.
    "Tanh": lambda: nn.Tanh(),
    "ELU": lambda: nn.ELU(alpha=1.0),
    "Softplus": lambda: nn.Softplus(beta=0.5),
}


# ---------------------------------------------------------------------------
# Architectures
#   All three take (in_dim, out_dim, hidden_dim, activation_fn(), dropout)
#   and are calibrated (see count_params() + the printed table in main()) to
#   comparable parameter budgets by choosing hidden_dim/depth per class.
# ---------------------------------------------------------------------------

class StandardMLP(nn.Module):
    """Module 1 — baseline: Linear -> BatchNorm -> Activation -> Dropout, x2, then a linear head."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 32, activation_fn=nn.ReLU, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            activation_fn(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            activation_fn(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class ResidualBlock(nn.Module):
    """LayerNorm -> Linear -> Activation -> Dropout -> Linear, with a skip connection."""

    def __init__(self, dim: int, activation_fn, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = activation_fn()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        h = self.act(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return residual + h


class ResidualMLP(nn.Module):
    """Module 2 — ResNet-style: input projection + N residual blocks + LayerNorm + linear head."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 28, activation_fn=nn.ReLU,
                 dropout: float = DROPOUT, n_blocks: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, activation_fn, dropout) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        return self.head(h)


class GatedBlock(nn.Module):
    """
    A Gated Activation Unit (GLU-family): the interchangeable activation
    drives the "value" branch, a sigmoid drives the "gate" branch (gating
    must stay bounded in [0,1] by construction — that part is intentionally
    NOT swapped in the ablation, only the value-branch nonlinearity is),
    out = residual + Linear(activation_fn(a) * sigmoid(b)).
    This is designed to let the network learn multiplicative filler-filler
    interactions (e.g. a CNT/graphene conductive-network term gated by
    whether a magnetic phase is present) rather than only additive ones.
    """

    def __init__(self, dim: int, activation_fn, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, 2 * dim)
        self.act = activation_fn()
        self.gate = nn.Sigmoid()
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        a, b = self.proj(h).chunk(2, dim=-1)   # each (batch, dim)
        gated = self.act(a) * self.gate(b)     # (batch, dim)
        gated = self.drop(gated)
        return residual + self.out_proj(gated)


class GatedMLP(nn.Module):
    """Module 3 — gated multi-layer network: input projection + N gated blocks + linear head."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 20, activation_fn=nn.ReLU,
                 dropout: float = DROPOUT, n_blocks: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([GatedBlock(hidden_dim, activation_fn, dropout) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        return self.head(h)


ARCHITECTURES = {
    # Hidden dims below were solved (not guessed) from each module's exact
    # parameter-count formula so that, at the default in_dim=6/out_dim=6, all
    # three land within ~3% of ~1900 trainable parameters (1950 / 1887 / 1942
    # respectively) -- verified analytically before this file was written,
    # since a raw guess of 32/28/20 (an earlier draft) actually gave a 2.4x
    # spread (1606 / 3786 / 2906) that would have confounded "architecture"
    # with "capacity" in the ablation. The printed parameter-budget table in
    # main() re-confirms this every time you run the script.
    # Width and dropout are read from REGULARIZATION at build time (not frozen as
    # default arguments), so the regularization study can vary them.
    "StandardMLP": lambda in_dim, out_dim, act: StandardMLP(in_dim, out_dim, hidden_dim=_width(36), activation_fn=act,
                                                            dropout=REGULARIZATION["dropout"]),
    "ResidualMLP": lambda in_dim, out_dim, act: ResidualMLP(in_dim, out_dim, hidden_dim=_width(19), activation_fn=act,
                                                            dropout=REGULARIZATION["dropout"], n_blocks=2),
    "GatedMLP":    lambda in_dim, out_dim, act: GatedMLP(in_dim, out_dim, hidden_dim=_width(16), activation_fn=act,
                                                         dropout=REGULARIZATION["dropout"], n_blocks=2),
}


class LinearSkip(nn.Module):
    """Any architecture above plus a direct linear path from the inputs to the outputs:
    y = linear(x) + network(x). The linear path carries the trend, so beyond the data
    the prediction continues it (as ridge regression does) while the network models
    the deviations from it inside the data."""

    def __init__(self, body: nn.Module, in_dim: int, out_dim: int):
        super().__init__()
        self.body = body
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.body(x)


BASE_ARCHITECTURES = dict(ARCHITECTURES)
LINEAR_SKIP_ARCHITECTURES = {
    f"LinearSkip-{name}": (lambda f: lambda in_dim, out_dim, act: LinearSkip(f(in_dim, out_dim, act), in_dim, out_dim))(f)
    for name, f in BASE_ARCHITECTURES.items()
}
ALL_ARCHITECTURES = {**BASE_ARCHITECTURES, **LINEAR_SKIP_ARCHITECTURES}


def spec_param_count(spec: dict, in_dim: int) -> int:
    """Trainable parameters of one net per property group (ensemble members not counted)."""
    return sum(count_params(ARCHITECTURES[a](in_dim, len(PROPERTY_GROUPS[g]), ACTIVATIONS[b]))
               for g, (a, b) in spec.items())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training + LOOCV evaluation harness
# ---------------------------------------------------------------------------

@dataclass
class FoldResult:
    y_true: np.ndarray            # (n_targets,)
    y_pred: np.ndarray            # (n_targets,)
    epochs_to_threshold: int
    final_train_loss: float
    curve: np.ndarray = None      # (EPOCHS, 2) train/held-out MSE, only when tracked


def _shape_anchors(X_train: np.ndarray, seed: int) -> np.ndarray:
    """
    Compositions (BASE_INPUT_COLS, unlabelled) at which the shape penalties are
    checked: the training compositions, jittered copies around them, and copies with
    ONE of CNT / graphene moved anywhere in [0, SHAPE_DOMAIN_MAX_WT] -- the latter
    put collocation points into the 7-10 wt% range the model will be asked about,
    along the same one-filler-at-a-time directions the experiments vary.
    """
    if USE_MULTIFIDELITY:
        raise ValueError("shape penalties need inputs rebuilt from compositions; "
                         "turn USE_MULTIFIDELITY off (DFT/MD columns cannot be recomputed).")
    nb = len(BASE_INPUT_COLS)
    base = X_train[:, :nb].astype(np.float64)
    rng = np.random.default_rng(seed)
    jit = np.repeat(base, 4, axis=0)
    for col in MONO_COLS:
        k = BASE_INPUT_COLS.index(col)
        jit[:, k] = np.clip(jit[:, k] + rng.uniform(-1.5, 1.5, len(jit)), 0.0, SHAPE_DOMAIN_MAX_WT)
    sweeps = []
    for col in MONO_COLS:
        k = BASE_INPUT_COLS.index(col)
        s = np.repeat(base, 2, axis=0)
        s[:, k] = rng.uniform(0.0, SHAPE_DOMAIN_MAX_WT, len(s))
        sweeps.append(s)
    anchors = np.vstack([base, jit] + sweeps)
    anchors[:, 0] = 100.0 - anchors[:, 1:].sum(axis=1)
    return anchors


def _shift(anchors: np.ndarray, col: str, delta: float) -> np.ndarray:
    out = anchors.copy()
    out[:, BASE_INPUT_COLS.index(col)] += delta
    out[:, 0] = 100.0 - out[:, 1:].sum(axis=1)
    return out


def _shape_points(X_train: np.ndarray, x_scaler: StandardScaler, seed: int,
                  mono: bool, concave: bool) -> dict:
    """
    Standardized inputs for the label-free shape penalties.
      mono    -- (low, high): each anchor and the same anchor with +MONO_STEP_WT of
                 CNT or graphene.
      concave -- (minus, mid, plus): anchor +/- CONCAVITY_STEP_WT along CNT or graphene,
                 for anchors whose loading on that axis is >= CONCAVITY_MIN_WT (the
                 0 -> 1 wt% conductive step is convex and is not penalized).
    Epoxy_wt is re-balanced and the physics features recomputed for every point.
    """
    anchors = _shape_anchors(X_train, seed)
    blocks = {}
    to_t = lambda a: torch.tensor(x_scaler.transform(with_physics_features(a)),
                                  dtype=torch.float32, device=DEVICE)
    if mono:
        lows = np.vstack([anchors for _ in MONO_COLS])
        highs = np.vstack([_shift(anchors, col, MONO_STEP_WT) for col in MONO_COLS])
        blocks["mono"] = (to_t(lows), to_t(highs))
    if concave:
        minus, mid, plus = [], [], []
        for col in MONO_COLS:
            k = BASE_INPUT_COLS.index(col)
            a = anchors[anchors[:, k] >= max(CONCAVITY_MIN_WT, CONCAVITY_STEP_WT)]
            minus.append(_shift(a, col, -CONCAVITY_STEP_WT))
            mid.append(a)
            plus.append(_shift(a, col, CONCAVITY_STEP_WT))
        blocks["concave"] = (to_t(np.vstack(minus)), to_t(np.vstack(mid)), to_t(np.vstack(plus)))
    return blocks


def _fit_net(X_train: np.ndarray, y_train: np.ndarray, arch_name: str, activation_name: str,
             seed: int, X_track: np.ndarray = None, y_track: np.ndarray = None):
    """
    Trains ONE network with the current REGULARIZATION, LOSS and MONO_MODE settings.
    Used by both the cross-validation folds and the final full-data model, so what is
    validated is exactly what is later used for prediction.
    Returns (model, x_scaler, y_scaler, curve, epochs_to_threshold, final_train_loss).
    With LOSS["name"] == "beta_nll" the model carries `log_var` (one learned log
    variance per output, standardized units), read by _predict_var.
    """
    set_seed(seed)
    reg = REGULARIZATION

    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)
    X_train_t = torch.tensor(x_scaler.transform(X_train), dtype=torch.float32, device=DEVICE)
    y_train_t = torch.tensor(y_scaler.transform(y_train), dtype=torch.float32, device=DEVICE)

    activation_fn = ACTIVATIONS[activation_name]
    model = ARCHITECTURES[arch_name](X_train.shape[1], y_train.shape[1], activation_fn).to(DEVICE)
    use_nll = LOSS["name"] == "beta_nll"
    if use_nll:
        model.log_var = nn.Parameter(torch.zeros(y_train.shape[1], device=DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    mse = nn.MSELoss()
    if LOSS["name"] == "huber":
        data_loss = nn.HuberLoss(delta=LOSS["huber_delta"])
    elif LOSS["name"] in ("mse", "beta_nll"):
        data_loss = mse
    else:
        raise ValueError(f"unknown loss {LOSS['name']!r}")

    def beta_nll(pred, target):
        var = torch.exp(model.log_var).clamp(min=1e-4)
        nll = 0.5 * (torch.log(var) + (target - pred) ** 2 / var)
        return (var.detach() ** LOSS["beta"] * nll).mean()

    mono_mask = torch.tensor(_mono_mask(_target_names(y_train.shape[1])), dtype=torch.float32,
                             device=DEVICE)
    use_mono = reg["mono_lambda"] > 0 and bool(mono_mask.sum() > 0)
    use_conc = LOSS["concavity_lambda"] > 0
    shape = _shape_points(X_train, x_scaler, seed, use_mono, use_conc) if (use_mono or use_conc) else {}
    # Every penalty point goes through ONE forward pass together with the training
    # rows, so BatchNorm (StandardMLP) sees a single consistent batch.
    extra = [t for key in ("mono", "concave") if key in shape for t in shape[key]]
    sizes = [t.shape[0] for t in extra]

    initial_loss = None
    epochs_to_threshold = EPOCHS  # default if it never crosses the threshold
    crossed = False

    # Optional per-epoch curve for the overfitting check: clean (eval-mode, no
    # dropout, no noise) MSE on the training rows and on the tracked held-out rows.
    curve = None
    if y_track is not None:
        X_track_t = torch.tensor(x_scaler.transform(X_track), dtype=torch.float32, device=DEVICE)
        y_track_t = torch.tensor(y_scaler.transform(y_track), dtype=torch.float32, device=DEVICE)
        curve = np.zeros((EPOCHS, 2))

    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        X_in = X_train_t
        if reg["input_noise"] > 0:
            X_in = X_train_t + reg["input_noise"] * torch.randn_like(X_train_t)
        n_tr = X_in.shape[0]
        out = model(torch.cat([X_in] + extra)) if extra else model(X_in)
        pred = out[:n_tr]
        parts = list(torch.split(out[n_tr:], sizes)) if extra else []

        if use_nll and epoch >= LOSS["nll_warmup"]:
            loss = beta_nll(pred, y_train_t)
        else:
            loss = data_loss(pred, y_train_t)
        total = loss
        if use_mono:
            lo, hi = parts.pop(0), parts.pop(0)
            drop = torch.relu(lo - hi) * mono_mask          # > 0 where a property DEcreases
            total = total + reg["mono_lambda"] * (drop ** 2).sum() / (drop.shape[0] * mono_mask.sum())
        if use_conc:
            minus, mid, plus = parts.pop(0), parts.pop(0), parts.pop(0)
            convex = torch.relu(plus - 2.0 * mid + minus)    # > 0 where the curve bends upward
            total = total + LOSS["concavity_lambda"] * (convex ** 2).mean()
        total.backward()
        optimizer.step()
        scheduler.step()

        if curve is not None:
            model.eval()
            with torch.no_grad():
                curve[epoch, 0] = mse(model(X_train_t), y_train_t).item()
                curve[epoch, 1] = mse(model(X_track_t), y_track_t).item()
            model.train()

        loss_val = loss.item()
        if epoch == 0:
            initial_loss = loss_val
        if not crossed and initial_loss is not None and loss_val < 0.5 * initial_loss:
            epochs_to_threshold = epoch
            crossed = True

    model.eval()
    return model, x_scaler, y_scaler, curve, epochs_to_threshold, loss_val


def _predict_var(model: nn.Module, y_scaler: StandardScaler, n_rows: int) -> np.ndarray:
    """Learned (aleatoric) variance of a beta-NLL model in original units, or zeros."""
    if not hasattr(model, "log_var"):
        return np.zeros((n_rows, len(y_scaler.scale_)))
    var_s = torch.exp(model.log_var).clamp(min=1e-4).detach().cpu().numpy()
    return np.tile(var_s * y_scaler.scale_ ** 2, (n_rows, 1))


def _predict_net(model: nn.Module, x_scaler: StandardScaler, y_scaler: StandardScaler,
                 X: np.ndarray) -> np.ndarray:
    X_t = torch.tensor(x_scaler.transform(X), dtype=torch.float32, device=DEVICE)
    model.eval()
    with torch.no_grad():
        pred_s = model(X_t).cpu().numpy()   # .cpu() is a no-op on CPU, required before .numpy() on GPU
    return y_scaler.inverse_transform(pred_s)


def _member_seed(seed: int, k: int) -> int:
    return seed + 100003 * k


def train_one_fold(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                    arch_name: str, activation_name: str, seed: int,
                    track_y_test: np.ndarray = None) -> FoldResult:
    """
    Fits REGULARIZATION['ensemble'] nets (different seeds) and averages them.

    `arch_name` may also be a per-group spec {group: (arch, activation)}
    (activation_name is then ignored): each PROPERTY_GROUPS group is trained as a
    SEPARATE network on its own columns of y_train, and the predictions are
    assembled back into TARGET_COLS order. y_train must then hold all TARGET_COLS.
    """
    if isinstance(arch_name, dict):
        y_pred = np.zeros((X_test.shape[0], y_train.shape[1]))
        curve_sum, epochs, losses = None, [], []
        for g, (a, act) in arch_name.items():
            idx = group_indices(g)
            f = train_one_fold(X_train, y_train[:, idx], X_test, a, act, seed,
                               None if track_y_test is None else track_y_test[:, idx])
            y_pred[:, idx] = f.y_pred
            epochs.append(f.epochs_to_threshold)
            losses.append(f.final_train_loss)
            if f.curve is not None:   # MSE per group -> weight by its number of outputs
                w = f.curve * len(idx)
                curve_sum = w if curve_sum is None else curve_sum + w
        return FoldResult(
            y_true=y_train.mean(axis=0) * 0,
            y_pred=y_pred,
            epochs_to_threshold=int(np.mean(epochs)),
            final_train_loss=float(np.mean(losses)),
            curve=None if curve_sum is None else curve_sum / y_train.shape[1],
        )

    preds, curves, epochs, losses = [], [], [], []
    for k in range(REGULARIZATION["ensemble"]):
        model, xs, ys, curve, ep, lv = _fit_net(
            X_train, y_train, arch_name, activation_name, _member_seed(seed, k),
            X_track=X_test if track_y_test is not None else None, y_track=track_y_test)
        preds.append(_predict_net(model, xs, ys, X_test))
        curves.append(curve)
        epochs.append(ep)
        losses.append(lv)

    return FoldResult(
        y_true=y_train.mean(axis=0) * 0,   # placeholder, overwritten by caller with the true held-out y
        y_pred=np.mean(preds, axis=0),     # (n_test, n_targets) -- one row per held-out sample
        epochs_to_threshold=int(np.mean(epochs)),
        final_train_loss=float(np.mean(losses)),
        curve=None if track_y_test is None else np.mean(curves, axis=0),
    )


def evaluate_splits(X: np.ndarray, y: np.ndarray, splits: list, arch_name,
                    activation_name: str = None, repeats: int = REPEATS,
                    target_cols: list = None) -> dict:
    """
    Runs any train/test split scheme (a list of (train_idx, test_idx) pairs whose
    test sets partition the dataset) and scores the pooled out-of-fold predictions
    per target. LOOCV is one such scheme; the others in cv_schemes() ask harder
    questions than LOOCV can (see the note there). `arch_name` may be a per-group
    spec (see train_one_fold); `target_cols` names y's columns (default: all).
    """
    target_cols = TARGET_COLS if target_cols is None else target_cols
    n, n_targets = X.shape[0], y.shape[1]
    preds = np.zeros((repeats, n, n_targets))
    for r in range(repeats):
        for k, (tr, te) in enumerate(splits):
            fold = train_one_fold(X[tr], y[tr], X[te], arch_name, activation_name,
                                  seed=(MASTER_SEED + r) * 1000 + k)
            preds[r, te, :] = fold.y_pred
    mean_preds = preds.mean(axis=0)
    return {col: r2_score(y[:, t], mean_preds[:, t]) for t, col in enumerate(target_cols)}


def cv_schemes(df: pd.DataFrame, n: int, n_splits: int = 5, seed: int = MASTER_SEED) -> dict:
    """
    Validation schemes beyond LOOCV, each answering a different question:

      LOOCV                  -- "given 20 near-identical formulations, can it fill
                                the 21st in?" Optimistic: every held-out point sits
                                between neighbours the model has seen.
      Repeated 5-fold        -- removes 4-5 samples at once, so the model must
      (phase-stratified)        generalize with a genuinely thinner training set.
                                Repeated with different shuffles; the spread across
                                repeats is the honest error bar LOOCV cannot give.
      Leave-one-phase-out    -- trains on two magnetic phases, predicts the third.
                                Tests transfer to a phase never seen, which is what
                                "this model understands magnetic fillers" would mean.
      Leave-one-loading-out  -- holds out a whole CNT level (0, 1, 5 or 7 wt%) and
                                predicts it from the others. This is EXTRAPOLATION,
                                the regime the Pareto optimizer actually works in,
                                and the only scheme here that tests it.
      Y-randomization        -- LOOCV with the property values shuffled. R2 must
                                collapse to ~0 or below; if it does not, the
                                pipeline is fitting noise and any score above is
                                meaningless. Standard practice for small-N QSAR.
    """
    idx = np.arange(n)
    phase = df.apply(phase_of_row, axis=1).values
    schemes = {"LOOCV": [(np.delete(idx, i), np.array([i])) for i in idx]}

    rng = np.random.default_rng(seed)
    folds = []
    for lab in np.unique(phase):                       # stratify by magnetic phase
        members = idx[phase == lab]
        rng.shuffle(members)
        for j, m in enumerate(members):
            folds.append((m, j % n_splits))
    assign = np.zeros(n, dtype=int)
    for m, f in folds:
        assign[m] = f
    schemes[f"Repeated {n_splits}-fold (phase-stratified)"] = [
        (idx[assign != f], idx[assign == f]) for f in range(n_splits)
    ]
    schemes["Leave-one-phase-out"] = [
        (idx[phase != p], idx[phase == p]) for p in np.unique(phase)
    ]
    cnt = df["CNT_wt"].values
    schemes["Leave-one-CNT-level-out (extrapolation)"] = [
        (idx[cnt != lvl], idx[cnt == lvl]) for lvl in np.unique(cnt)
    ]
    return schemes


# ---------------------------------------------------------------------------
# Replicate measurements and the noise ceiling
# ---------------------------------------------------------------------------

def load_dataset(path: str):
    """
    Reads the dataset. If a Composition appears on several rows, those rows are
    treated as replicate measurements: the model is trained on the per-composition
    MEAN (so replicates of one formulation can never sit on both sides of a CV
    split), and the per-composition spread is returned for the noise ceiling.
    Returns (df_of_means, replicate_info or None).
    """
    raw = pd.read_csv(path)
    counts = raw.groupby("Composition", sort=False).size()
    if (counts <= 1).all():
        return raw, None
    order = raw["Composition"].drop_duplicates()
    numeric = [c for c in raw.columns if c != "Composition" and c != "Replicate"
               and pd.api.types.is_numeric_dtype(raw[c])]
    means = (raw.groupby("Composition", sort=False)[numeric].mean()
                .reindex(order).reset_index())
    std = raw.groupby("Composition", sort=False)[TARGET_COLS].std(ddof=1).reindex(order)
    return means, {"n": counts.reindex(order).values, "std": std}


def noise_ceiling(df_means: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """
    The best R2 any model can reach on these composition means, given measurement
    noise alone: 1 - (noise variance of a mean) / (variance of the means).
    A model scoring at the ceiling is already as good as the measurements allow;
    a model scoring ABOVE it is fitting noise.
    """
    rows = []
    for col in TARGET_COLS:
        var_mean_noise = np.nanmean(rep["std"][col].values ** 2 / rep["n"])
        total_var = df_means[col].var(ddof=1)
        rows.append({
            "Target": col,
            "Replicate_SD": float(np.sqrt(np.nanmean(rep["std"][col].values ** 2))),
            "Noise_ceiling_R2": float(1.0 - var_mean_noise / total_var),
        })
    return pd.DataFrame(rows)


def write_replicate_template(df: pd.DataFrame, path: str, n_rep: int = 5) -> None:
    """Long-format sheet to fill with the individual measurements of each sample."""
    comp_cols = ["Composition"] + BASE_INPUT_COLS
    rows = []
    for _, r in df[comp_cols].iterrows():
        for k in range(1, n_rep + 1):
            row = r.to_dict()
            row["Replicate"] = k
            row.update({c: "" for c in TARGET_COLS})
            rows.append(row)
    pd.DataFrame(rows)[comp_cols + ["Replicate"] + TARGET_COLS].to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Gaussian Process
# ---------------------------------------------------------------------------

class GPModel:
    """One GP per property on standardized inputs; predict() returns (mean, std)."""

    def __init__(self, restarts: int = GP_RESTARTS, seed: int = MASTER_SEED):
        self.restarts, self.seed = restarts, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPModel":
        self.x_scaler = StandardScaler().fit(X)
        Xs = self.x_scaler.transform(X)
        d = Xs.shape[1]
        self.gps = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for t in range(y.shape[1]):
                kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                          * RBF(np.ones(d), (1e-2, 1e3))
                          + WhiteKernel(max(1e-2, GP_NOISE_FLOOR), (GP_NOISE_FLOOR, 1.0)))
                gp = GaussianProcessRegressor(kernel, normalize_y=True,
                                              n_restarts_optimizer=self.restarts,
                                              random_state=self.seed)
                self.gps.append(gp.fit(Xs, y[:, t]))
        return self

    def predict(self, X: np.ndarray):
        Xs = self.x_scaler.transform(X)
        out = [gp.predict(Xs, return_std=True) for gp in self.gps]
        return (np.column_stack([m for m, _ in out]),
                np.column_stack([s for _, s in out]))


def gp_evaluate_splits(X: np.ndarray, y: np.ndarray, splits: list):
    """Out-of-fold GP mean and std for any split scheme, plus per-target scores.
    Coverage95 is the share of held-out points inside mean +/- 1.96 std: close to
    0.95 means the GP's error bars can be trusted; far below means overconfident."""
    mu, sd = np.zeros_like(y, dtype=float), np.zeros_like(y, dtype=float)
    for tr, te in splits:
        m, s = GPModel().fit(X[tr], y[tr]).predict(X[te])
        mu[te], sd[te] = m, s
    scores = {}
    for t, col in enumerate(TARGET_COLS):
        scores[col] = {
            "R2": r2_score(y[:, t], mu[:, t]),
            "RMSE": mean_squared_error(y[:, t], mu[:, t]) ** 0.5,
            "Coverage95": float(np.mean(np.abs(y[:, t] - mu[:, t]) <= 1.96 * sd[:, t])),
            "Mean_SD": float(sd[:, t].mean()),
        }
    return mu, sd, scores


def gp_calibration(y: np.ndarray, mu: np.ndarray, sd: np.ndarray, level: float = 0.95) -> np.ndarray:
    """
    Per-property factor that widens the GP's intervals until `level` of the LOOCV
    residuals fall inside them (a jackknife / conformal-style recalibration).
    Only ever widens (factor >= 1); the predicted means are untouched. With 21
    points the factor itself is approximate, so treat intervals as indicative.
    """
    ratio = np.abs(y - mu) / np.maximum(sd, 1e-12)
    return _conformal_factor(ratio, level)


def _conformal_factor(ratio: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Split-conformal finite-sample quantile: the ceil((n+1)*level)-th smallest
    standardized residual, not an interpolated percentile. With n = 20-21 the
    interpolated 95th percentile systematically left the two largest residuals
    outside (honest coverage 19/21 = 0.905); this rank guarantees >= `level`
    marginal coverage."""
    n = ratio.shape[0]
    k = min(int(np.ceil((n + 1) * level)), n)
    return np.maximum(np.sort(ratio, axis=0)[k - 1] / norm.ppf((1 + level) / 2), 1.0)


class GPSurrogate:
    """Same design-space interface as TorchSurrogate, backed by a GPModel.
    predict_std() returns CALIBRATED standard deviations (see gp_calibration)."""

    def __init__(self, gp: GPModel, full_target_cols: list, objective_cols: list,
                 calibration: np.ndarray = None):
        self.gp = gp
        self.obj_idx = [full_target_cols.index(c) for c in objective_cols]
        self.calib = (np.ones(len(full_target_cols)) if calibration is None
                      else np.asarray(calibration))[self.obj_idx]

    def _features(self, X_design: np.ndarray) -> np.ndarray:
        X_design = np.atleast_2d(X_design).astype(np.float64)
        epoxy = 100.0 - X_design.sum(axis=1, keepdims=True)
        return with_physics_features(np.hstack([epoxy, X_design]))

    def predict(self, X_design: np.ndarray) -> np.ndarray:
        return self.gp.predict(self._features(X_design))[0][:, self.obj_idx]

    def predict_std(self, X_design: np.ndarray) -> np.ndarray:
        return self.gp.predict(self._features(X_design))[1][:, self.obj_idx] * self.calib


# ---------------------------------------------------------------------------
# Nested cross-validation (configuration selection inside every outer fold)
# ---------------------------------------------------------------------------

def nested_cv(X: np.ndarray, y: np.ndarray, df: pd.DataFrame,
              inner_folds: int = NESTED_INNER_FOLDS) -> tuple:
    """
    Outer loop: LOOCV. Inner loop: phase-stratified k-fold on the outer training
    set, used ONLY to pick the architecture x activation -- separately for each
    PROPERTY_GROUPS group, on that group's own mean R2. The picked per-group spec
    is then retrained on the outer training set (full ensemble) and scored on the
    held-out sample.

    Inner selection ranks the 12 configs with single nets (ensemble = 1) to keep
    the cost at ~21 x 12 x folds x groups fits instead of 5x that; the outer
    prediction that is scored uses the full REGULARIZATION ensemble.
    Returns (per-target R2 dict, list of per-group specs picked per outer fold).
    """
    n = X.shape[0]
    combos = list(itertools.product(ARCHITECTURES.keys(), ACTIVATIONS.keys()))
    preds = np.zeros_like(y, dtype=float)
    picks = []
    t0 = time.time()
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        inner = cv_schemes(df.iloc[tr].reset_index(drop=True), len(tr), n_splits=inner_folds)
        inner_splits = inner[f"Repeated {inner_folds}-fold (phase-stratified)"]
        spec, scores = {}, {}
        n_ens = REGULARIZATION["ensemble"]
        REGULARIZATION["ensemble"] = 1
        try:
            for g, cols in PROPERTY_GROUPS.items():
                idx = group_indices(g)
                best_combo, best_score = None, -np.inf
                for arch, act in combos:
                    r2 = evaluate_splits(X[tr], y[tr][:, idx], inner_splits, arch, act,
                                         repeats=1, target_cols=cols)
                    score = float(np.mean(list(r2.values())))
                    if score > best_score:
                        best_combo, best_score = (arch, act), score
                spec[g], scores[g] = best_combo, best_score
        finally:
            REGULARIZATION["ensemble"] = n_ens
        fold = train_one_fold(X[tr], y[tr], X[i:i + 1], spec, None, seed=MASTER_SEED * 1000 + i)
        preds[i] = fold.y_pred[0]
        picks.append(spec)
        eta = (time.time() - t0) / (i + 1) * (n - i - 1)
        print(f"  outer fold {i + 1:2d}/{n}: "
              + "  ".join(f"{g[:4]} -> {a} + {b} ({scores[g]:+.3f})" for g, (a, b) in spec.items())
              + f"  ~{eta / 60:.1f} min left")
    return {col: r2_score(y[:, t], preds[:, t]) for t, col in enumerate(TARGET_COLS)}, picks


# ---------------------------------------------------------------------------
# Overfitting checks
# ---------------------------------------------------------------------------

def gp_loo_calibrated_coverage(y: np.ndarray, mu: np.ndarray, sd: np.ndarray,
                               level: float = 0.95) -> np.ndarray:
    """
    HONEST coverage of the calibrated GP intervals. Checking the calibrated
    intervals against the same residuals used to calibrate them always returns
    20/21 = 0.952 by construction, which proves nothing. Here each sample's
    calibration factor is computed from the OTHER 20 residuals only, and then that
    sample is checked -- a leave-one-out (jackknife) estimate of true coverage.
    """
    z = norm.ppf((1 + level) / 2)
    ratio = np.abs(y - mu) / np.maximum(sd, 1e-12)
    n = len(y)
    inside = np.zeros_like(ratio, dtype=bool)
    for i in range(n):
        factor = _conformal_factor(np.delete(ratio, i, axis=0), level)
        inside[i] = ratio[i] <= z * factor
    return inside.mean(axis=0)


def epoch_curves(X: np.ndarray, y: np.ndarray, arch_name: str, activation_name: str) -> np.ndarray:
    """LOOCV with per-epoch tracking: returns (n_folds, EPOCHS, 2) train / held-out MSE
    (standardized units). The classic overfitting signature is a held-out curve
    that bottoms out and then climbs while the training curve keeps falling."""
    n = X.shape[0]
    out = np.zeros((n, EPOCHS, 2))
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        fold = train_one_fold(X[tr], y[tr], X[i:i + 1], arch_name, activation_name,
                              seed=MASTER_SEED * 1000 + i, track_y_test=y[i:i + 1])
        out[i] = fold.curve
    return out


def learning_curve(X: np.ndarray, y: np.ndarray, fit_predict, sizes=(8, 11, 14, 17, 20),
                   n_rep: int = 10, seed: int = MASTER_SEED, target_cols: list = None) -> pd.DataFrame:
    """
    Train on random subsets of increasing size, score on the rows left out.
    fit_predict(X_tr, y_tr, X_all) -> predictions for every row.
    Training R2 is in-sample; validation R2 is pooled over the left-out rows of all
    repeats. A training curve far above a validation curve that has stopped rising
    means the model memorizes rather than generalizes.
    """
    target_cols = TARGET_COLS if target_cols is None else target_cols
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    rows = []
    for m in sizes:
        tr_true, tr_pred, va_true, va_pred = [], [], [], []
        for _ in range(n_rep):
            tr = np.sort(rng.choice(n, size=m, replace=False))
            va = np.setdiff1d(np.arange(n), tr)
            p = fit_predict(X[tr], y[tr], X)
            tr_true.append(y[tr]); tr_pred.append(p[tr])
            va_true.append(y[va]); va_pred.append(p[va])
        tt, tp = np.vstack(tr_true), np.vstack(tr_pred)
        vt, vp = np.vstack(va_true), np.vstack(va_pred)
        for t, col in enumerate(target_cols):
            rows.append({"Train_size": m, "Target": col,
                         "Train_R2": r2_score(tt[:, t], tp[:, t]),
                         "Validation_R2": r2_score(vt[:, t], vp[:, t])})
    return pd.DataFrame(rows)


def plot_overfitting(epoch_df: pd.DataFrame, lc_nn: pd.DataFrame, lc_gp: pd.DataFrame, out_dir: str,
                     group: str = None, net_label: str = "Neural net", n_samples: int = None):
    """Loss-vs-epoch and learning curves of ONE property group's models.
    epoch_df: the overfitting_epoch_curve table (Epoch, Train_MSE_mean,
    Heldout_MSE_mean, Heldout_MSE_median)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    ep = epoch_df["Epoch"].values
    tr_m, te_m = epoch_df["Train_MSE_mean"].values, epoch_df["Heldout_MSE_mean"].values
    te_med = epoch_df["Heldout_MSE_median"].values
    ax = axes[0]
    ax.plot(ep, tr_m, label="Training (mean)", color=COLOR_MEASURED)
    ax.plot(ep, te_m, label="Held-out (mean)", color=COLOR_PREDICTED)
    ax.plot(ep, te_med, label="Held-out (median)", color=COLOR_PREDICTED, ls="--", alpha=0.8)
    ax.axvline(int(np.argmin(te_m)) + 1, color="0.5", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (standardized)")
    ax.set_title(f"(a) {net_label}: loss per epoch", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for ax, lc, name, tag in [(axes[1], lc_nn, net_label, "(b)"), (axes[2], lc_gp, "Gaussian process", "(c)")]:
        g = lc.groupby("Train_size")[["Train_R2", "Validation_R2"]].mean()
        ax.plot(g.index, g["Train_R2"], "o-", label="Training R² (in-sample)", color=COLOR_MEASURED)
        ax.plot(g.index, g["Validation_R2"], "o-", label="Validation R² (held-out)", color=COLOR_PREDICTED)
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Mean R²")
        ax.set_ylim(min(-0.2, g.values.min() - 0.05), 1.02)
        ax.set_title(f"{tag} {name}: learning curve", loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="best")
    for ax in axes:
        _clean_axes(ax)
    suffix = f"_{group_tag(group)}" if group else ""
    if group:
        fig.suptitle(f"Overfitting check: {group.lower()} properties", fontsize=12)
    bottom = 0.0
    if n_samples:
        sizes = sorted(lc_nn["Train_size"].unique())
        fig.text(0.5, 0.012, f"All {n_samples} measured samples (IDs 1–{n_samples}). (a) {n_samples} LOOCV "
                 f"folds, each sample held out once. (b), (c) random training subsets of "
                 f"{', '.join(str(int(s)) for s in sizes)} samples, 10 repeats per size, "
                 "validated on the samples left out.", ha="center", fontsize=8, color="0.3")
        bottom = 0.05
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(os.path.join(out_dir, f"overfitting_check{suffix}.png"), dpi=200)
    plt.close(fig)


def run_overfitting_checks(X: np.ndarray, y: np.ndarray, arch_name, activation_name,
                           nn_loocv_r2: dict, gp_loocv_r2: dict, out_dir: str,
                           target_cols: list = None, group: str = None) -> dict:
    """Runs every overfitting check, prints a verdict per check, saves tables + figure.
    With `group`, `y` holds that property group's columns (`target_cols`) only and
    every output file carries the group's suffix.
    `arch_name` may be a per-group spec (activation_name then None)."""
    target_cols = TARGET_COLS if target_cols is None else target_cols
    grouped = isinstance(arch_name, dict)
    label = spec_label(arch_name) if grouped else f"{arch_name} + {activation_name}"
    suffix = f"_{group_tag(group)}" if group else ""
    print("\n" + "=" * 78)
    print(f"OVERFITTING CHECKS — {group + ' properties, ' if group else ''}{label} and Gaussian Process")
    print("=" * 78)
    n_params = (spec_param_count(arch_name, X.shape[1]) if grouped else
                count_params(ARCHITECTURES[arch_name](X.shape[1], y.shape[1], ACTIVATIONS[activation_name])))
    print(f"Capacity: {n_params} trainable NN parameters vs {y.size} measured values "
          f"({X.shape[0]} samples x {y.shape[1]} properties) -> ratio {n_params / y.size:.1f}.")
    print("A ratio above 1 means the net COULD memorize the data; whether it does is what")
    print("the checks below measure (weight decay, dropout and LayerNorm/BatchNorm push against it).")

    # 1) Train vs. held-out gap on the full data
    def nn_fit_predict(X_tr, y_tr, X_all):
        return train_one_fold(X_tr, y_tr, X_all, arch_name, activation_name, seed=MASTER_SEED).y_pred

    def gp_fit_predict(X_tr, y_tr, X_all):
        return GPModel(restarts=2).fit(X_tr, y_tr).predict(X_all)[0]

    nn_in = nn_fit_predict(X, y, X)
    gp_in = gp_fit_predict(X, y, X)
    gap = pd.DataFrame({
        "Target": target_cols,
        "NN_train_R2": [r2_score(y[:, t], nn_in[:, t]) for t in range(y.shape[1])],
        "NN_LOOCV_R2": [nn_loocv_r2[c] for c in target_cols],
        "GP_train_R2": [r2_score(y[:, t], gp_in[:, t]) for t in range(y.shape[1])],
        "GP_LOOCV_R2": [gp_loocv_r2[c] for c in target_cols],
    })
    if group:
        gap.insert(0, "Group", group)
    gap["NN_gap"] = gap["NN_train_R2"] - gap["NN_LOOCV_R2"]
    gap["GP_gap"] = gap["GP_train_R2"] - gap["GP_LOOCV_R2"]
    print("\n[1] Training R2 (in-sample) vs. LOOCV R2 -- the gap is the overfitting:")
    print(gap.round(3).to_string(index=False))
    print("    Rule of thumb: gap < 0.10 fine, 0.10-0.25 mild, > 0.25 overfitting.")

    # 2) Loss vs. epoch
    print("\n[2] Loss vs. epoch over all LOOCV folds (this takes ~1 min) ...")
    curves = epoch_curves(X, y, arch_name, activation_name)
    te_mean = curves[:, :, 1].mean(axis=0)
    best_ep = int(np.argmin(te_mean)) + 1
    rise = te_mean[-1] / te_mean.min()
    print(f"    Held-out MSE is lowest at epoch {best_ep} of {EPOCHS}; at the final epoch it is "
          f"{rise:.2f}x that minimum.")
    if rise > 1.2:
        print(f"    -> OVERFITTING IN TRAINING TIME: held-out error climbs after epoch {best_ep}.")
        print(f"       Train for ~{best_ep} epochs (set EPOCHS) or add early stopping.")
    else:
        print("    -> No late rise: the cosine schedule + weight decay stop the net before it")
        print("       starts memorizing. Training length is not causing overfitting.")

    # 3) Learning curves
    print("\n[3] Learning curves (random subsets, 10 repeats per size) ...")
    lc_nn = learning_curve(X, y, nn_fit_predict, target_cols=target_cols)
    lc_gp = learning_curve(X, y, gp_fit_predict, target_cols=target_cols)
    for name, lc in [("Neural net", lc_nn), ("Gaussian Process", lc_gp)]:
        g = lc.groupby("Train_size")[["Train_R2", "Validation_R2"]].mean()
        g["Gap"] = g["Train_R2"] - g["Validation_R2"]
        print(f"\n    {name} (mean over the {group.lower() + ' ' if group else ''}properties):")
        print("    " + g.round(3).to_string().replace("\n", "\n    "))
    print("\n    Validation R2 still rising at the largest size = more samples would help;")
    print("    a large, non-shrinking gap = the model memorizes.")

    gap.to_csv(os.path.join(out_dir, f"overfitting_train_vs_loocv{suffix}.csv"), index=False)
    epoch_df = pd.DataFrame({"Epoch": np.arange(1, EPOCHS + 1),
                             "Train_MSE_mean": curves[:, :, 0].mean(axis=0),
                             "Heldout_MSE_mean": te_mean,
                             "Heldout_MSE_median": np.median(curves[:, :, 1], axis=0)})
    epoch_df.to_csv(os.path.join(out_dir, f"overfitting_epoch_curve{suffix}.csv"), index=False)
    pd.concat([lc_nn.assign(Model="NeuralNet"), lc_gp.assign(Model="GaussianProcess")]
              ).to_csv(os.path.join(out_dir, f"overfitting_learning_curves{suffix}.csv"), index=False)
    plot_overfitting(epoch_df, lc_nn, lc_gp, out_dir, group=group, net_label=f"NN ({label})",
                     n_samples=X.shape[0])
    print(f"\n    Saved overfitting_*{suffix}.csv and overfitting_check{suffix}.png in {out_dir}")
    return {"gap": gap, "best_epoch": best_ep, "rise": rise, "lc_nn": lc_nn, "lc_gp": lc_gp}


def run_loocv(X: np.ndarray, y: np.ndarray, arch_name: str, activation_name: str,
              repeats: int = REPEATS, target_cols: list = None) -> dict:
    """LOOCV of one (architecture, activation). `y` may hold one property group's
    columns only; `target_cols` names them (default: all TARGET_COLS)."""
    target_cols = TARGET_COLS if target_cols is None else target_cols
    n = X.shape[0]
    n_targets = y.shape[1]
    all_preds = np.zeros((repeats, n, n_targets))
    all_true = np.zeros((repeats, n, n_targets))
    epochs_to_threshold_list = []
    final_losses = []

    for r in range(repeats):
        seed_r = MASTER_SEED + r
        for i in range(n):
            train_idx = [j for j in range(n) if j != i]
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[i:i + 1], y[i:i + 1]

            fold = train_one_fold(X_train, y_train, X_test, arch_name, activation_name, seed=seed_r * 1000 + i)
            all_preds[r, i, :] = fold.y_pred[0]
            all_true[r, i, :] = y_test[0]
            epochs_to_threshold_list.append(fold.epochs_to_threshold)
            final_losses.append(fold.final_train_loss)

    # Average predictions across repeats (reduces training-noise variance), then score once.
    mean_preds = all_preds.mean(axis=0)     # (n, n_targets)
    mean_true = all_true.mean(axis=0)       # (n, n_targets) -- identical across repeats, just averaging for shape

    per_target_r2 = {}
    per_target_rmse = {}
    for t, col in enumerate(target_cols):
        per_target_r2[col] = r2_score(mean_true[:, t], mean_preds[:, t])
        per_target_rmse[col] = mean_squared_error(mean_true[:, t], mean_preds[:, t]) ** 0.5

    return {
        "Architecture": arch_name,
        "Activation": activation_name,
        "Mean_R2": float(np.mean(list(per_target_r2.values()))),
        "Mean_RMSE_normalized": float(np.mean([per_target_rmse[c] / (y[:, t].max() - y[:, t].min())
                                                for t, c in enumerate(target_cols)])),
        "Mean_epochs_to_50pct_loss": float(np.mean(epochs_to_threshold_list)),
        "Mean_final_train_loss": float(np.mean(final_losses)),
        "per_target_R2": per_target_r2,
        "per_target_RMSE": per_target_rmse,
        # Out-of-fold arrays, (n, n_targets) each: every row here was predicted by a
        # model that never saw that row during training. main() pops these out of the
        # results dict (so they don't pollute the ablation table) and uses the winning
        # config's arrays to build the Actual-vs-Predicted table and the
        # addition-impact table -- no retraining needed.
        "OOF_true": mean_true,
        "OOF_pred": mean_preds,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def df_to_markdown(df: pd.DataFrame) -> str:
    """Minimal, dependency-free markdown table writer (avoids requiring `tabulate`)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def generate_discussion(results_df: pd.DataFrame) -> str:
    """Writes data-driven discussion paragraphs from the ACTUAL results table -- never
    fabricated. With a 'Group' column: one paragraph per property group, since each
    group has its own network and its own ablation winner."""
    if "Group" not in results_df.columns:
        return _discussion_for(results_df, "all properties", len(TARGET_COLS))
    paras = [_discussion_for(results_df[results_df["Group"] == g], f"the {g.lower()} properties "
                             f"({', '.join(cols)})", len(cols))
             for g, cols in PROPERTY_GROUPS.items()]
    winners = {g: results_df[results_df["Group"] == g].sort_values("Mean_R2", ascending=False).iloc[0]
               for g in PROPERTY_GROUPS}
    same = len({(w["Architecture"], w["Activation"]) for w in winners.values()}) == 1
    paras.append(
        "Electromagnetic and mechanical properties were modelled by separate networks, each with its own "
        "architecture/activation choice, because the two groups follow different mechanisms and different "
        "response shapes (a percolation-like jump then saturation for absorbance/S21, a gradual rise for the "
        "mechanical set); a single network selected on the mean over all properties favoured the more "
        "numerous mechanical targets at the expense of absorbance. "
        + ("In this run both groups nevertheless selected the same configuration."
           if same else "The two groups selected different configurations in this run.")
    )
    return "\n\n".join(paras)


def _discussion_for(results_df: pd.DataFrame, what: str, n_targets: int) -> str:
    ranked = results_df.sort_values("Mean_R2", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]

    relu_mean = results_df.loc[results_df["Activation"] == "ReLU", "Mean_R2"].mean()
    leaky_mean = results_df.loc[results_df["Activation"] == "LeakyReLU", "Mean_R2"].mean()
    gelu_mean = results_df.loc[results_df["Activation"] == "GELU", "Mean_R2"].mean()
    silu_mean = results_df.loc[results_df["Activation"] == "SiLU", "Mean_R2"].mean()
    smooth_mean = np.mean([gelu_mean, silu_mean])
    relu_family_mean = np.mean([relu_mean, leaky_mean])
    smooth_wins = smooth_mean > relu_family_mean

    arch_means = results_df.groupby("Architecture")["Mean_R2"].mean().sort_values(ascending=False)
    best_arch = arch_means.index[0]

    verdict = "outperformed" if smooth_wins else "did not clearly outperform"
    gap = abs(smooth_mean - relu_family_mean)

    if smooth_wins:
        smooth_note = (
            "This is broadly consistent with the smooth-activation literature (GELU/SiLU were both introduced "
            "to give small, structured, small-sample networks a non-zero gradient signal near zero and a softer "
            "decision boundary than a hard ReLU knee, which tends to matter more precisely in the low-N, "
            "narrow-hidden-layer regime this composite dataset sits in) than it might in a large-data, "
            "wide-network setting where the activation choice is known to matter much less."
        )
    else:
        smooth_note = (
            "This runs counter to the general large-model literature where GELU/SiLU are the default choice, "
            "and is plausibly a small-sample-size artifact: with only 21 points and heavy leave-one-out "
            "variance, a few outlier folds can move the mean R2 by more than the true activation effect, so "
            "this result should be read as directional rather than a strong claim; the per-activation standard "
            "deviation across the three architectures (reported in the full results table) should be quoted "
            "alongside this mean in the manuscript rather than the mean alone."
        )

    if best_arch == "GatedMLP":
        arch_note = (
            "consistent with the hypothesis that the Gated architecture's multiplicative interaction term "
            "captures filler-filler synergy (e.g. CNT/graphene conductive network vs. FeMnSi transformation) "
            "that a purely additive MLP cannot represent"
        )
    else:
        arch_note = (
            "though the architecture gap was smaller than the activation gap in this run, suggesting that at "
            "N=21 the choice of nonlinearity matters at least as much as the choice of connectivity pattern"
        )

    text = (
        f"For {what}, across the 12-configuration grid, {best['Architecture']} with {best['Activation']} "
        f"activation achieved the highest mean LOOCV R2 ({best['Mean_R2']:.3f}) over the {n_targets} "
        f"targets, converging to 50% of "
        f"its initial training loss in an average of {best['Mean_epochs_to_50pct_loss']:.0f} epochs. "
        f"Averaged across architectures, the smooth activations (GELU: {gelu_mean:.3f}, SiLU: {silu_mean:.3f}; "
        f"mean {smooth_mean:.3f}) {verdict} the ReLU-family activations (ReLU: {relu_mean:.3f}, "
        f"LeakyReLU: {leaky_mean:.3f}; mean {relu_family_mean:.3f}) by {gap:.3f} mean R2. "
        f"{smooth_note} "
        f"By architecture, {best_arch} scored highest on average ({arch_means.iloc[0]:.3f} mean R2), "
        f"{arch_note}. "
        f"These results should be reported as an ablation on a small, fixed dataset, not as evidence that any "
        f"one architecture/activation pairing generalizes beyond it; the LOOCV protocol (with a seed "
        f"ensemble) controls for training-run variance but not for the dataset's own small size, which "
        f"remains the dominant source of uncertainty -- the nested-CV section quantifies how much of the "
        f"winner's margin survives an unbiased selection."
    )
    return text


# ---------------------------------------------------------------------------
# Composition-level Pareto optimization, driven by the WINNING ablation
# config, retrained on the full dataset and wrapped as an NSGA-II surrogate.
#
# The NSGA-II implementation below is copied verbatim from
# `ml_pareto_optimization.py` (already executed successfully there against
# the RF/GPR surrogates), so it is reused as-is rather than rewritten --
# only the surrogate model plugged into it changes (a trained PyTorch net
# instead of a RandomForest/GaussianProcess). This makes the two Pareto
# fronts (classical-ML vs. this ablation's winning neural net) directly
# comparable: same design variables (phase type, CNT, graphene -- plus the
# magnetic loading only if the data actually vary it), same bounds, same
# feasibility constraints, same 4 objectives.
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)

PARETO_INPUT_COLS = ["Fe_wt", "FeMnSi_wt", "FeNiCo_wt", "CNT_wt", "Graphene_wt"]
# The electromagnetic and mechanical properties are optimized SEPARATELY: one
# NSGA-II run per property group, each on that group's own network, with its own
# Pareto front, knee point and figure. Mechanical objectives: elastic modulus,
# impact energy and Tg. Storage modulus is left out because it tracks the elastic
# modulus (same stiffness, measured by DMA), and loss modulus because it is a
# damping measure with no "higher is better" direction.
PARETO_OBJECTIVES = {
    "Electromagnetic": ["Absorbance_dB", "Attenuation_S21_dB"],
    "Mechanical": ["ElasticModulus_GPa", "ImpactEnergy_kJm2", "Tg_C"],
}
assert all(set(cols) <= set(PROPERTY_GROUPS[g]) for g, cols in PARETO_OBJECTIVES.items()), \
    "each group's Pareto objectives must belong to that group"


def group_tag(group: str) -> str:
    """File-name suffix for a property group's outputs."""
    return group.lower()

# ---------------------------------------------------------------------------
# Design-space encoding (bug fix — see ml_pareto_optimization.py for the same
# change applied to the RF/GPR pipeline)
#
# Fe_wt, FeMnSi_wt and FeNiCo_wt are NOT continuous in this dataset: each is
# strictly binary {0, 1} and the three are mutually exclusive across all 21
# rows, so together they encode WHICH magnetic phase is present, always at
# 1 wt%. No specimen exists at Fe = 0.5, so the surrogate knows nothing about
# that region and anything it returns there comes from its own smoothness
# prior, not from data. Searching them as continuous variables (the earlier
# behavior) produced "optimal" compositions like Fe = 0.194 that cannot be
# synthesized. They are now one categorical variable over
# {none, Fe, FeMnSi, FeNiCo} at the tested loading; mutual exclusivity is
# structural, so the old "at most one magnetic phase" penalty is gone.
# ---------------------------------------------------------------------------
MAGNETIC_COLS = ["Fe_wt", "FeMnSi_wt", "FeNiCo_wt"]
CONTINUOUS_FILLER_COLS = ["CNT_wt", "Graphene_wt"]
PHASE_NAMES = ["none"] + [c.replace("_wt", "") for c in MAGNETIC_COLS]

PARETO_BOUNDS = {
    "CNT_wt": (0.0, 7.0),
    "Graphene_wt": (0.0, 7.0),
}
# The highest total filler actually tested is 8 wt% (Epoxy_wt = 92). A cap of 9
# let the optimizer spend a wt% the data never covered, and it predicted
# absorbances above every measured value.
MAX_TOTAL_FILLER = 8.0   # fallback only; main() uses the highest total filler actually tested

# ---------------------------------------------------------------------------
# Applicability domain
#
# The 21 tested formulations do not fill the CNT/graphene plane: graphene is
# only ever combined with CNT at CNT = 1 wt%, and CNT has no tested level
# between 1 and 5. So a candidate like CNT 4.9 + graphene 2.1 sits in a corner
# where NOTHING was measured -- the surrogate's answer there comes from its own
# smoothness, not from the experiment, and the optimizer used to walk straight
# into it. Candidates must now stay within MAX_DESIGN_DISTANCE_WT (Euclidean
# wt% over the five filler columns) of a tested formulation. Raise it to
# explore further, but then report the distance column with the result.
# ---------------------------------------------------------------------------
MAX_DESIGN_DISTANCE_WT = 2.0

# ---------------------------------------------------------------------------
# Fe absorbance fix — phase support and LOOCV identifiability
#
# Only ONE of the 21 rows (Epoxy-1CNT-1Graphene) carries no magnetic phase.
# Two consequences, both of which showed up as a wrong Fe absorbance number:
#
#   1. LOOCV: when that row is the held-out fold, every training row has
#      Fe + FeMnSi + FeNiCo = 1, so "magnetic phase present" is collinear with
#      the bias term and cannot be learned. The model predicts the no-magnetic
#      row as if it had a magnetic phase (15.4 dB vs. 5 dB measured), and the
#      predicted Fe addition impact collapses to ~0 dB against a measured
#      +17 dB. No architecture or activation can fix this -- the information
#      is not in the training fold. Such folds are now detected (a rank test)
#      and their predicted deltas reported as NaN instead of a false ~0.
#
#   2. Pareto search: with a single supporting row at CNT=1/Graphene=1, every
#      "none" prediction at other loadings is extrapolation, and it placed
#      "none" above Fe on absorbance -- contradicting the only measurement
#      (+17 dB from adding Fe). The optimizer now only searches phases with
#      at least MIN_PHASE_SUPPORT measured rows. Set it to 1 to restore the
#      old behavior.
# ---------------------------------------------------------------------------
MIN_PHASE_SUPPORT = 3


def audit_design_space(df: pd.DataFrame):
    """
    Reads the magnetic loadings actually present in the data and decides how the
    optimizer may treat them:

      * ONE loading (the thesis: every phase at 1 wt%) -> returns that float. The
        loading is not a variable of the study; only the phase TYPE is searched.
      * SEVERAL loadings (new samples added, e.g. 0.5 / 2 / 3 wt%) -> returns the
        (min, max) tested range. The loading becomes a continuous design variable,
        searched only inside the tested range.

    Never invents a loading the data does not contain.
    """
    print("\n=== Design-space audit (levels actually present in the data) ===")
    for c in MAGNETIC_COLS + CONTINUOUS_FILLER_COLS:
        print(f"  {c:12s}: {sorted(df[c].unique())}")

    if ((df[MAGNETIC_COLS] > 0).sum(axis=1) > 1).any():
        raise ValueError("Some rows have more than one magnetic phase active; they are not exclusive.")
    levels = sorted({float(v) for c in MAGNETIC_COLS for v in df[c].unique() if v > 0})
    if not levels:
        raise ValueError("No magnetic phase present in any row.")

    print(f"\n  -> {', '.join(MAGNETIC_COLS)} are mutually exclusive in all {len(df)} rows; "
          f"phase type is one categorical variable {PHASE_NAMES}.")
    if len(levels) == 1:
        print(f"  -> Magnetic loading is FIXED at {levels[0]:g} wt% in every sample: it is not a")
        print("     design variable here. Only the phase type, CNT_wt and Graphene_wt are optimized.")
        magnetic = levels[0]
    else:
        magnetic = (levels[0], levels[-1])
        print(f"  -> Magnetic loading VARIES across samples ({', '.join(f'{v:g}' for v in levels)} wt%):")
        print(f"     treated as a continuous design variable within the tested range "
              f"[{levels[0]:g}, {levels[-1]:g}] wt%.")
    print("  -> CNT_wt / Graphene_wt stay continuous (CNT has no tested level between 1 and 5,")
    print("     so optimizer values in that gap are interpolation, not observed behavior).")
    return magnetic


def magnetic_is_variable(magnetic) -> bool:
    return isinstance(magnetic, tuple)


def study_scope_text(df: pd.DataFrame, magnetic) -> str:
    """Paragraph stating what the magnetic phase is and is not in this dataset --
    written into the report so the framing travels with the results and cannot
    drift away from what the data supports."""
    counts = df.apply(phase_of_row, axis=1).value_counts()
    n_txt = ", ".join(f"{p}: {int(counts.get(p, 0))}" for p in PHASE_NAMES)
    if not magnetic_is_variable(magnetic):
        en = (f"Study design and scope. In every sample of this dataset the magnetic phase "
              f"(Fe, FeMnSi or FeNiCo) is added at a fixed {magnetic:g} wt%, so the magnetic "
              f"loading is not a variable of the study. The magnetic phase is treated as a "
              f"categorical variable (phase type; samples per type: {n_txt}) and the optimization "
              f"is carried out over the CNT and graphene contents only. No statement about an "
              f"optimum magnetic loading is supported by these data. Varying it requires new "
              f"samples (e.g. 0, 0.5, 2 and 3 wt%); rows with other loadings can be appended to "
              f"the dataset and the analysis then treats the loading as a continuous design "
              f"variable within the tested range.")
    else:
        lo, hi = magnetic
        levels = sorted({float(v) for c in MAGNETIC_COLS for v in df[c].unique() if v > 0})
        lv = ", ".join(f"{v:g}" for v in levels)
        en = (f"Study design and scope. The magnetic phase loading, fixed at 1 wt% in the thesis, "
              f"is varied in this dataset with additional samples ({lv} wt%). It is treated as a "
              f"continuous design variable within the tested range [{lo:g}, {hi:g}] wt%, alongside "
              f"the phase type (categorical; samples per type: {n_txt}) and the CNT and graphene "
              f"contents. Predictions outside the tested loadings are not reported.")
    return en


def searchable_phases(df: pd.DataFrame, min_support: int = MIN_PHASE_SUPPORT) -> list:
    """Phases with enough measured rows for the surrogate to be trusted away
    from those rows. A phase below min_support is left out of the Pareto search
    (see the Fe absorbance note next to MIN_PHASE_SUPPORT)."""
    counts = df.apply(phase_of_row, axis=1).value_counts()
    phases = [p for p in PHASE_NAMES if counts.get(p, 0) >= min_support]
    dropped = [p for p in PHASE_NAMES if p not in phases]
    print(f"\n  Measured rows per magnetic phase: "
          + ", ".join(f"{p}={int(counts.get(p, 0))}" for p in PHASE_NAMES))
    if dropped:
        print(f"  -> Excluded from the Pareto search (< {min_support} measured rows): {dropped}.")
        print(f"     The surrogate's predictions for them away from their few measured loadings")
        print(f"     are extrapolation. Set MIN_PHASE_SUPPORT = 1 to search them anyway.")
    if not phases:
        raise ValueError(f"No magnetic phase has >= {min_support} measured rows.")
    return phases


def _phase_index(genes: np.ndarray, phases: list) -> int:
    return int(np.floor(np.clip(genes[0], 0.0, len(phases) - 1e-9)))


def decode_genes(genes: np.ndarray, magnetic, phases: list = PHASE_NAMES) -> np.ndarray:
    """genes = [phase index into `phases`, CNT_wt, Graphene_wt(, magnetic_wt)] ->
    composition in PARETO_INPUT_COLS order. With a fixed loading (float) the
    active magnetic column is exactly that value; with a tested range (lo, hi) the
    fourth gene sets it, clipped to the range."""
    phase = phases[_phase_index(genes, phases)]
    load = float(np.clip(genes[3], *magnetic)) if magnetic_is_variable(magnetic) else magnetic
    mags = [0.0, 0.0, 0.0]
    if phase != "none":
        mags[PHASE_NAMES.index(phase) - 1] = load
    return np.array([mags[0], mags[1], mags[2], genes[1], genes[2]], dtype=float)


def phase_label(genes: np.ndarray, phases: list = PHASE_NAMES) -> str:
    return phases[_phase_index(genes, phases)]


def gene_bounds(n_phases: int = len(PHASE_NAMES), magnetic=None) -> tuple:
    lb = [0.0, PARETO_BOUNDS["CNT_wt"][0], PARETO_BOUNDS["Graphene_wt"][0]]
    ub = [n_phases - 1e-9, PARETO_BOUNDS["CNT_wt"][1], PARETO_BOUNDS["Graphene_wt"][1]]
    if magnetic_is_variable(magnetic):
        lb.append(magnetic[0])
        ub.append(magnetic[1])
    return np.array(lb), np.array(ub)


def unidentifiable_folds(X_design: np.ndarray) -> np.ndarray:
    """
    Boolean mask over rows: True where holding that row out (as LOOCV does)
    drops the rank of [1, X]. The held-out row then lies outside the span of
    its own training fold, so its out-of-fold prediction is pure extrapolation
    along a direction the model never saw vary. In this dataset that is the
    single no-magnetic row: without it Fe + FeMnSi + FeNiCo = 1 in every
    training row, so the Fe effect cannot be learned in that fold.

    Pass the SAME matrix the network trains on (physics features included), so
    the test reflects what the model can actually see rather than the raw
    composition columns alone.
    """
    X1 = np.hstack([np.ones((len(X_design), 1)), X_design])
    full_rank = np.linalg.matrix_rank(X1)
    return np.array([np.linalg.matrix_rank(np.delete(X1, i, axis=0)) < full_rank
                     for i in range(len(X_design))])


def fast_non_dominated_sort(F: np.ndarray):
    """F: (n_pop, n_obj), ALL OBJECTIVES TO BE MINIMIZED. Returns list of fronts (index arrays)."""
    n = F.shape[0]
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()  # last is empty
    return fronts


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def crowding_distance(F_front: np.ndarray) -> np.ndarray:
    n, m = F_front.shape
    dist = np.zeros(n)
    for k in range(m):
        order = np.argsort(F_front[:, k])
        dist[order[0]] = dist[order[-1]] = np.inf
        f_range = F_front[order[-1], k] - F_front[order[0], k]
        if f_range == 0:
            continue
        for i in range(1, n - 1):
            dist[order[i]] += (F_front[order[i + 1], k] - F_front[order[i - 1], k]) / f_range
    return dist


def tournament_select(pop, ranks, cdist, k=2):
    idx = RNG.integers(0, len(pop), size=k)
    best = idx[0]
    for i in idx[1:]:
        if ranks[i] < ranks[best] or (ranks[i] == ranks[best] and cdist[i] > cdist[best]):
            best = i
    return pop[best]


def sbx_crossover(p1, p2, lb, ub, eta=15.0, prob=0.9):
    if RNG.random() > prob:
        return p1.copy(), p2.copy()
    c1, c2 = p1.copy(), p2.copy()
    for i in range(len(p1)):
        if RNG.random() > 0.5 or abs(p1[i] - p2[i]) < 1e-12:
            continue
        x1, x2 = min(p1[i], p2[i]), max(p1[i], p2[i])
        u = RNG.random()
        beta = 1.0 + (2.0 * (x1 - lb[i]) / max(x2 - x1, 1e-12))
        alpha = 2.0 - beta ** (-(eta + 1))
        betaq = (u * alpha) ** (1 / (eta + 1)) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / (eta + 1))
        c1[i] = np.clip(0.5 * ((x1 + x2) - betaq * (x2 - x1)), lb[i], ub[i])
        c2[i] = np.clip(0.5 * ((x1 + x2) + betaq * (x2 - x1)), lb[i], ub[i])
    return c1, c2


def poly_mutation(c, lb, ub, eta=20.0, prob=0.2):
    c = c.copy()
    for i in range(len(c)):
        if RNG.random() > prob:
            continue
        u = RNG.random()
        delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
        c[i] = np.clip(c[i] + delta * (ub[i] - lb[i]), lb[i], ub[i])
    return c


def nsga2(surrogate_fn, lb, ub, pop_size=80, n_gen=150, constraint_fn=None, archive: list = None):
    """Minimizes surrogate_fn(x) -> array of shape (n_obj,). Returns final pop, objectives.
    If `archive` is a list, every evaluated candidate of every generation is appended
    to it as (genes, raw objectives, constraint violation) -- the explored space."""
    dim = len(lb)
    pop = RNG.uniform(lb, ub, size=(pop_size, dim))

    def evaluate(P):
        F = np.array([surrogate_fn(x) for x in P])
        viol = np.zeros(len(P))
        if constraint_fn is not None:
            viol = np.array([max(constraint_fn(x), 0.0) for x in P])
        if archive is not None:
            archive.append((P.copy(), F.copy(), viol))
        return F + viol[:, None] * 1e2

    F = evaluate(pop)

    for gen in range(n_gen):
        fronts = fast_non_dominated_sort(F)
        ranks = np.empty(len(pop), dtype=int)
        cdist = np.empty(len(pop))
        for r, front in enumerate(fronts):
            ranks[front] = r
            cdist[front] = crowding_distance(F[front])

        offspring = []
        while len(offspring) < pop_size:
            p1 = tournament_select(pop, ranks, cdist)
            p2 = tournament_select(pop, ranks, cdist)
            c1, c2 = sbx_crossover(p1, p2, lb, ub)
            offspring.append(poly_mutation(c1, lb, ub))
            offspring.append(poly_mutation(c2, lb, ub))
        offspring = np.array(offspring[:pop_size])
        F_off = evaluate(offspring)

        comb_pop = np.vstack([pop, offspring])
        comb_F = np.vstack([F, F_off])
        fronts = fast_non_dominated_sort(comb_F)

        new_pop, new_F = [], []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(front)
                new_F.extend(front)
            else:
                cd = crowding_distance(comb_F[front])
                order = np.argsort(-cd)
                remaining = pop_size - len(new_pop)
                chosen = [front[i] for i in order[:remaining]]
                new_pop.extend(chosen)
                break
        pop = comb_pop[new_pop]
        F = comb_F[new_pop]

    return pop, F


class TorchSurrogate:
    """Wraps a trained (model, x_scaler, y_scaler) triple behind a
    scikit-learn-style `.predict(X) -> Y` interface restricted to the 4
    Pareto objectives, so the NSGA-II routines above can drive the search
    over this PyTorch model exactly as they drive it over the RF/GPR
    surrogates in ml_pareto_optimization.py."""

    def __init__(self, model, x_scaler: StandardScaler, y_scaler: StandardScaler,
                 full_input_cols: list, full_target_cols: list, objective_cols: list):
        # `model` may be one network or a list (ensemble); predictions are averaged.
        models = model if isinstance(model, (list, tuple)) else [model]
        # parts: (target indices, ensemble members, x_scaler, y_scaler). One part
        # covering every target here; from_parts() builds one part per property group.
        self.parts = [(list(range(len(full_target_cols))), models, x_scaler, y_scaler)]
        self.full_input_cols = full_input_cols
        self.full_target_cols = list(full_target_cols)
        self.n_targets = len(full_target_cols)
        self.obj_idx = [full_target_cols.index(c) for c in objective_cols]

    @classmethod
    def from_parts(cls, parts: list, full_input_cols: list, full_target_cols: list,
                   objective_cols: list) -> "TorchSurrogate":
        """One separately trained network (ensemble) per property group."""
        obj = cls.__new__(cls)
        obj.parts = parts
        obj.full_input_cols = full_input_cols
        obj.full_target_cols = list(full_target_cols)
        obj.n_targets = len(full_target_cols)
        obj.obj_idx = [full_target_cols.index(c) for c in objective_cols]
        return obj

    def for_objectives(self, objective_cols: list) -> "TorchSurrogate":
        """The same trained networks, answering only `objective_cols`. Networks that
        predict none of them (the other property group's) are not even evaluated."""
        obj = copy.copy(self)
        obj.obj_idx = [self.full_target_cols.index(c) for c in objective_cols]
        obj.parts = [p for p in self.parts if set(p[0]) & set(obj.obj_idx)]
        return obj

    def predict(self, X_design: np.ndarray) -> np.ndarray:
        """X_design: (n, 5) = [Fe_wt, FeMnSi_wt, FeNiCo_wt, CNT_wt, Graphene_wt].
        Epoxy_wt is derived as the balance to 100 wt%, exactly matching how
        Epoxy_wt was constructed in composite_dataset_extended.csv, so every
        candidate NSGA-II evaluates is compositionally valid by construction."""
        X_design = np.atleast_2d(X_design).astype(np.float64)
        epoxy = 100.0 - X_design.sum(axis=1, keepdims=True)
        X_full = np.hstack([epoxy, X_design])  # order: Epoxy_wt, Fe_wt, FeMnSi_wt, FeNiCo_wt, CNT_wt, Graphene_wt
        X_full = with_physics_features(X_full)
        pred = np.zeros((X_full.shape[0], self.n_targets))
        for idx, models, xs, ys in self.parts:
            pred[:, idx] = np.mean([_predict_net(m, xs, ys, X_full) for m in models], axis=0)
        return pred[:, self.obj_idx]


def train_final_model(X: np.ndarray, y: np.ndarray, arch_name: str, activation_name: str,
                       seed: int = MASTER_SEED):
    """Retrains the winning (architecture, activation) config on the FULL
    21-composition dataset (no held-out fold), exactly mirroring how
    build_surrogates() in ml_pareto_optimization.py does `rf.fit(X, Y)` /
    `gpr.fit(X, Y)` on all the data before handing the model to NSGA-II.
    Uses the same _fit_net (same REGULARIZATION) as the validation folds; with
    an ensemble it returns the list of member nets."""
    models, losses = [], []
    for k in range(REGULARIZATION["ensemble"]):
        model, x_scaler, y_scaler, _, _, loss = _fit_net(X, y, arch_name, activation_name,
                                                         _member_seed(seed, k))
        models.append(model)
        losses.append(loss)
    # Scalers depend only on (X, y), so every member's scalers are identical.
    return models, x_scaler, y_scaler, float(np.mean(losses))


def train_final_grouped(X: np.ndarray, y: np.ndarray, spec: dict, seed: int = MASTER_SEED,
                        objective_cols=TARGET_COLS):
    """Full-data retrain with one network (ensemble) per property group, each with
    the architecture its own ablation picked. Returns (TorchSurrogate, mean final loss).
    Use .for_objectives(group columns) to query one group's network only."""
    parts, losses = [], []
    for g, (arch, act) in spec.items():
        idx = group_indices(g)
        models, xs, ys, loss = train_final_model(X, y[:, idx], arch, act, seed=seed)
        parts.append((idx, models, xs, ys))
        losses.append(loss)
    return (TorchSurrogate.from_parts(parts, BASE_INPUT_COLS, TARGET_COLS, objective_cols),
            float(np.mean(losses)))


def design_distance(x_design: np.ndarray, measured: np.ndarray) -> float:
    """Euclidean wt% distance from a candidate to the nearest tested formulation."""
    return float(np.min(np.linalg.norm(measured - x_design.reshape(1, -1), axis=1)))


def annotate_design_distance(result: pd.DataFrame, df: pd.DataFrame,
                             input_cols=PARETO_INPUT_COLS) -> pd.DataFrame:
    """Adds, per Pareto member, the nearest tested formulation and how far it is."""
    measured = df[input_cols].values.astype(float)
    names, dists = [], []
    for row in result[input_cols].values.astype(float):
        d = np.linalg.norm(measured - row.reshape(1, -1), axis=1)
        names.append(df["Composition"].iloc[int(np.argmin(d))])
        dists.append(float(d.min()))
    result["NearestTested"] = names
    result["Distance_wt"] = np.round(dists, 3)
    return result


def optimize_pareto_front_torch(surrogate: TorchSurrogate, magnetic_wt,
                                 objective_cols: list,
                                 phases: list = PHASE_NAMES,
                                 measured_design: np.ndarray = None,
                                 max_total_filler: float = None,
                                 input_cols=PARETO_INPUT_COLS,
                                 return_population: bool = False):
    """Maximizes `objective_cols` (ONE property group; `surrogate` must answer exactly
    those columns, in that order).
    Searches the GENE space [phase index, CNT_wt, Graphene_wt(, magnetic loading)]
    and decodes each candidate before it reaches the surrogate, so the model is only
    ever queried at magnetic loadings inside what was tested (the fixed level, or
    the tested range -- see audit_design_space), and only for the phases in
    `phases` (see searchable_phases()).
    With return_population=True also returns every FEASIBLE candidate evaluated over
    all generations (Pareto members and dominated ones), for plotting the explored space."""
    lb, ub = gene_bounds(len(phases), magnetic_wt)
    cap = MAX_TOTAL_FILLER if max_total_filler is None else max_total_filler

    def surrogate_fn(genes):
        x = decode_genes(genes, magnetic_wt, phases)
        pred = surrogate.predict(x.reshape(1, -1))[0]
        return -pred  # maximize every objective -> minimize their negatives

    def constraint_fn(genes):
        x = decode_genes(genes, magnetic_wt, phases)
        viol = max(x.sum() - cap, 0.0)                           # total filler cap
        if measured_design is not None:                          # applicability domain
            viol += max(design_distance(x, measured_design) - MAX_DESIGN_DISTANCE_WT, 0.0)
        return viol

    archive = [] if return_population else None
    pop, F = nsga2(surrogate_fn, lb, ub, pop_size=80, n_gen=150, constraint_fn=constraint_fn,
                   archive=archive)
    pred_obj = -F

    front_idx = fast_non_dominated_sort(F)[0]
    pareto_genes = pop[front_idx]
    pareto_Y = pred_obj[front_idx]

    decoded = np.array([decode_genes(g, magnetic_wt, phases) for g in pareto_genes])
    labels = [phase_label(g, phases) for g in pareto_genes]

    result = pd.DataFrame(decoded, columns=input_cols)
    result.insert(0, "MagneticPhase", labels)
    for i, c in enumerate(objective_cols):
        result[c] = pareto_Y[:, i]
    result["Epoxy_wt"] = 100.0 - result[input_cols].sum(axis=1)
    result = result.round(3).drop_duplicates().reset_index(drop=True)
    if not return_population:
        return result

    # Every FEASIBLE candidate evaluated over all generations (the final population
    # itself converges onto the front and says little about the explored space).
    genes = np.vstack([a[0] for a in archive])
    objs = -np.vstack([a[1] for a in archive])
    viol = np.concatenate([a[2] for a in archive])
    ok = viol <= 1e-9
    pop_df = pd.DataFrame(np.array([decode_genes(g, magnetic_wt, phases) for g in genes[ok]]),
                          columns=input_cols)
    pop_df.insert(0, "MagneticPhase", [phase_label(g, phases) for g in genes[ok]])
    for i, c in enumerate(objective_cols):
        pop_df[c] = objs[ok, i]
    pop_df = pop_df.round(3).drop_duplicates().reset_index(drop=True)
    return result, pop_df


def select_knee_point(pareto_df: pd.DataFrame, objective_cols: list) -> pd.Series:
    """Compromise-programming knee-point pick: the Pareto-front member with
    the smallest equal-weighted Euclidean distance to the ideal point
    (1,1,...,1) after min-max normalizing each objective to [0,1] across the
    front. This is a standard, defensible way to collapse a multi-point
    Pareto front into the single 'balanced' composition to report/state as
    THE recommendation, without arbitrarily favoring any one objective."""
    obj = pareto_df[objective_cols]
    norm = (obj - obj.min()) / (obj.max() - obj.min() + 1e-9)
    dist = np.sqrt(((norm - 1.0) ** 2).sum(axis=1))
    return pareto_df.loc[dist.idxmin()]


MAGNETIC_PHASE_FEATURE = "Magnetic phase (Fe / FeMnSi / FeNiCo)"

# ---------------------------------------------------------------------------
# Figure style: publication labels, one colour per meaning, fixed filler order
# ---------------------------------------------------------------------------
PRETTY_TARGET = {
    "Absorbance_dB": "Absorbance (dB)",
    "Attenuation_S21_dB": "S21 attenuation (dB)",
    "ElasticModulus_GPa": "Elastic modulus (GPa)",
    "ImpactEnergy_kJm2": "Impact energy (kJ/m²)",
    "StorageModulus_GPa": "Storage modulus (GPa)",
    "LossModulus_MPa": "Loss modulus (MPa)",
    "Tg_C": "Tg (°C)",
}
PRETTY_FILLER = {"CNT_wt": "CNT", "Graphene_wt": "Graphene", MAGNETIC_PHASE_FEATURE: "Magnetic phase",
                 **{c: "Magnetic phase" for c in MAGNETIC_COLS}}
FILLER_ORDER = ["CNT", "Graphene", "Magnetic phase"]
COLOR_MEASURED = "#2a7f8f"
COLOR_PREDICTED = "#f28e2b"
COLOR_GP = "#7b4fa0"


COLOR_PHASE = {"Fe": "#2a7f8f", "FeMnSi": "#c0504d", "FeNiCo": "#7b4fa0", "none": "0.4"}

# Every multi-property figure is drawn once PER PROPERTY GROUP
# (`<name>_electromagnetic.png`, `<name>_mechanical.png`): electromagnetic and
# mechanical properties never share a figure, an axis or a Pareto front.


def pretty(col: str) -> str:
    return PRETTY_TARGET.get(col, PRETTY_FILLER.get(col, col))


def short(col: str) -> str:
    """Label without its unit, for titles: 'Impact energy (kJ/m²)' -> 'Impact energy'."""
    return pretty(col).split(" (")[0]


def _clean_axes(ax, grid_axis: str = "both"):
    ax.grid(True, axis=grid_axis, color="0.92", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _panel_grid(n_panels: int, ncols: int = 3, panel_w: float = 4.0, panel_h: float = 3.5):
    """Figure with n_panels axes laid out ncols wide; unused cells are returned too."""
    ncols = min(ncols, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows), squeeze=False)
    return fig, axes.flatten()


# ---------------------------------------------------------------------------
# Sample identification. Every figure drawn from individual samples labels each
# point with a fixed sample ID (the row number in the dataset, 1..21) and prints
# the ID -> composition key next to the plot, so a reader can tell which sample
# every point is. The same IDs appear in the CSV tables and the report.
# ---------------------------------------------------------------------------

def _panels_with_key(n_panels: int, panel_w: float, panel_h: float, ncols: int = 3,
                     key_w: float = 2.3):
    """n_panels plot axes plus one axes for the sample key: the first free grid cell
    if the grid has one, otherwise a narrow extra column on the right (so two large
    panels are not squeezed by a full-size key cell). Returns (fig, axes, key_ax)."""
    ncols = min(ncols, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    free = nrows * ncols - n_panels
    if free:
        fig, grid = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows), squeeze=False)
        cells = grid.flatten()
        for ax in cells[n_panels:]:
            ax.axis("off")
        return fig, list(cells[:n_panels]), cells[n_panels]
    fig = plt.figure(figsize=(panel_w * ncols + key_w, panel_h * nrows))
    gs = fig.add_gridspec(nrows, ncols + 1, width_ratios=[panel_w] * ncols + [key_w])
    axes = [fig.add_subplot(gs[r, c]) for r in range(nrows) for c in range(ncols)][:n_panels]
    key_ax = fig.add_subplot(gs[:, ncols])
    key_ax.axis("off")
    return fig, axes, key_ax


def sample_id_map(df: pd.DataFrame) -> dict:
    """Composition -> sample ID (1-based dataset row)."""
    return {c: i + 1 for i, c in enumerate(df["Composition"])}


def sample_code(composition: str) -> str:
    """'Epoxy-1Fe-1CNT-1Graphene' -> '1Fe-1CNT-1Graphene' (every sample is epoxy-based)."""
    return composition[len("Epoxy-"):] if composition.startswith("Epoxy-") else composition


def _draw_sample_key(ax, ids, compositions, title: str = "Samples (epoxy, wt%)"):
    """Fills `ax` (an empty panel) with the ID -> composition key, font sized to fit
    both the panel's height and its width."""
    ax.axis("off")
    pairs = sorted(set(zip(ids, compositions)))
    fig = ax.figure
    height_pt = ax.get_position().height * fig.get_figheight() * 72
    width_pt = ax.get_position().width * fig.get_figwidth() * 72
    longest = max([len(title) * 0.95] + [len(sample_code(c)) + 4 for _, c in pairs])
    fs = float(np.clip(min(height_pt / ((len(pairs) + 2.2) * 1.38), width_pt / (longest * 0.62)), 5.5, 8.5))
    ax.text(0.0, 1.0, title, transform=ax.transAxes, va="top", fontsize=fs + 0.5, fontweight="bold")
    body = "\n".join(f"{i:>2d}  {sample_code(c)}" for i, c in pairs)
    ax.text(0.0, 1.0 - 1.9 * fs / height_pt, body, transform=ax.transAxes, va="top",
            fontsize=fs, family="monospace", linespacing=1.38)


def _box_overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _label_points(ax, xs, ys, labels, avoid_xy=None, fontsize: float = 6.5, colors=None):
    """
    Writes each label next to its point. For every point a small greedy search picks,
    among 24 nearby positions, the one overlapping the fewest labels already placed,
    the other points (and `avoid_xy`) and the axes edge, and it avoids positions that
    sit closer to ANOTHER labelled point than to their own (a label must not read as
    belonging to its neighbour). Labels pushed further out get a thin leader line;
    `colors` (one per point) colours each label like its series. Call it after the
    axis limits and the figure layout are final.
    """
    fig = ax.figure
    fig.canvas.draw()                                  # applies aspect/layout -> final pixel positions
    to_px = ax.transData.transform
    pts = to_px(np.column_stack([xs, ys]).astype(float))
    obstacles = pts if avoid_xy is None else np.vstack([pts, to_px(np.asarray(avoid_xy, float))])
    k = fig.dpi / 72.0                                 # points -> pixels
    r = 3.5 * k                                        # marker radius
    ax_box = ax.get_window_extent().extents
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    placed = []
    # Crowded points first: they have the fewest free spots.
    crowd = [np.sum(np.hypot(*(pts - p).T) < 25 * k) for p in pts]
    for idx in np.argsort(crowd)[::-1]:
        px, py = pts[idx]
        lab = str(labels[idx])
        w, h = len(lab) * fontsize * 0.62 * k, fontsize * 0.9 * k
        best = None
        for dist in (4.0, 9.0, 15.0):
            for dx, dy in dirs:
                cx, cy = px + dx * dist * k, py + dy * dist * k
                x0 = cx if dx > 0 else (cx - w if dx < 0 else cx - w / 2)
                y0 = cy if dy > 0 else (cy - h if dy < 0 else cy - h / 2)
                box = (x0, y0, x0 + w, y0 + h)
                cost = sum(_box_overlap(box, b) for b in placed)
                for q in obstacles:
                    cost += _box_overlap(box, (q[0] - r, q[1] - r, q[0] + r, q[1] + r))
                if box[0] < ax_box[0] or box[2] > ax_box[2] or box[1] < ax_box[1] or box[3] > ax_box[3]:
                    cost += w * h
                centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                d = np.hypot(*(pts - centre).T)
                if len(pts) > 1 and np.delete(d, idx).min() < d[idx]:
                    cost += 0.6 * w * h                 # would read as a neighbour's label
                cost += dist * 0.05 * k
                if best is None or cost < best[0]:
                    best = (cost, dx, dy, dist, box)
        _, dx, dy, dist, box = best
        placed.append(box)
        ax.annotate(lab, (xs[idx], ys[idx]), xytext=(dx * dist, dy * dist), textcoords="offset points",
                    ha="left" if dx > 0 else ("right" if dx < 0 else "center"),
                    va="bottom" if dy > 0 else ("top" if dy < 0 else "center"),
                    fontsize=fontsize, color="0.15" if colors is None else colors[idx], zorder=6,
                    arrowprops=(dict(arrowstyle="-", lw=0.4, color="0.55", shrinkA=0, shrinkB=2)
                                if dist > 4 else None))


def compute_feature_importance_torch(surrogate: TorchSurrogate, X: np.ndarray, y: np.ndarray,
                                      feature_cols: list, objective_cols: list,
                                      n_repeats: int = 30, seed: int = 42) -> dict:
    """
    Grouped permutation importance: mean drop in R2 when one design variable is
    shuffled across samples, averaged over n_repeats reshuffles.

    The three magnetic columns are ONE variable (the phase type, one-hot), so they
    are shuffled together as a block. Shuffling Fe_wt on its own -- as an earlier
    version did -- produced rows with no magnetic phase or with two phases at
    once, compositions that were never made; the "Fe importance" then measured
    the model's reaction to impossible inputs, not the role of Fe.

    Computed on the full-data model's own training samples (in-sample), so it
    ranks what the fitted surrogate relies on; it is not a held-out effect size.
    """
    groups = {}
    mag_idx = [feature_cols.index(c) for c in MAGNETIC_COLS if c in feature_cols]
    if mag_idx:
        groups[MAGNETIC_PHASE_FEATURE] = mag_idx
    for k, c in enumerate(feature_cols):
        if c not in MAGNETIC_COLS:
            groups[c] = [k]

    rng = np.random.default_rng(seed)
    baseline_pred = surrogate.predict(X)
    importances = {}
    for oi, obj in enumerate(objective_cols):
        baseline_r2 = r2_score(y[:, oi], baseline_pred[:, oi])
        drop = np.zeros((n_repeats, len(groups)))
        for gi, cols in enumerate(groups.values()):
            for r in range(n_repeats):
                X_perm = X.copy()
                order = rng.permutation(len(X))
                X_perm[:, cols] = X_perm[order][:, cols]      # whole block moves together
                pred_perm = surrogate.predict(X_perm)
                drop[r, gi] = baseline_r2 - r2_score(y[:, oi], pred_perm[:, oi])
        importances[obj] = pd.Series(drop.mean(axis=0), index=list(groups)).sort_values(ascending=False)
    return importances


# ---------------------------------------------------------------------------
# Actual vs. Predicted (out-of-fold) and per-addition impact analysis
# ---------------------------------------------------------------------------

def build_actual_vs_predicted(compositions, y_true: np.ndarray, y_pred: np.ndarray,
                               target_cols=TARGET_COLS):
    """Long-format Actual vs. Predicted table from the winning config's
    out-of-fold LOOCV predictions -- one row per (composition, target).
    These are honest held-out numbers: each prediction came from a model
    fitted on the other 20 compositions only."""
    rows = []
    for i, comp in enumerate(compositions):
        for t, col in enumerate(target_cols):
            rows.append({
                "Sample_ID": i + 1,
                "Composition": comp,
                "Target": col,
                "Actual": y_true[i, t],
                "Predicted": y_pred[i, t],
                "Residual": y_true[i, t] - y_pred[i, t],
                "AbsPctError": abs(y_true[i, t] - y_pred[i, t]) / abs(y_true[i, t]) * 100
                                if y_true[i, t] != 0 else np.nan,
            })
    return pd.DataFrame(rows)


def loocv_metrics_table(y_true: np.ndarray, y_pred: np.ndarray, target_cols=TARGET_COLS,
                        unidentifiable: np.ndarray = None):
    """RMSE / MAE / R2 per target, computed strictly on the aggregated
    out-of-fold predictions (never on a training-set score). R2_identifiable
    repeats R2 without the folds flagged by unidentifiable_folds()."""
    if unidentifiable is None:
        unidentifiable = np.zeros(len(y_true), dtype=bool)
    keep = ~unidentifiable
    rows = []
    for t, col in enumerate(target_cols):
        yt, yp = y_true[:, t], y_pred[:, t]
        rows.append({
            "Target": col,
            "N": len(yt),
            "RMSE": mean_squared_error(yt, yp) ** 0.5,
            "MAE": float(np.mean(np.abs(yt - yp))),
            "R2": r2_score(yt, yp),
            "R2_identifiable": r2_score(yt[keep], yp[keep]),
        })
    return pd.DataFrame(rows)


def find_single_addition_pairs(df: pd.DataFrame, filler_cols=PARETO_INPUT_COLS):
    """
    Finds every pair of tested compositions that differ in EXACTLY ONE filler,
    by a positive amount -- i.e. every place the experimental matrix isolates
    the effect of adding one thing. Example: Epoxy-1Fe -> Epoxy-1Fe-1CNT
    isolates '+1 wt% CNT', and Epoxy-1Fe-1CNT -> Epoxy-1Fe-5CNT isolates
    '+4 wt% CNT'. These pairs are what make a real (measured) impact number
    possible at all, rather than only a model-derived one.
    """
    pairs = []
    F = df[filler_cols].values
    for i in range(len(df)):
        for j in range(len(df)):
            if i == j:
                continue
            diff = F[j] - F[i]
            changed = np.flatnonzero(np.abs(diff) > 1e-9)
            if len(changed) == 1 and diff[changed[0]] > 0:
                k = changed[0]
                pairs.append({
                    "Base": df["Composition"].iloc[i],
                    "Derived": df["Composition"].iloc[j],
                    "Filler": filler_cols[k],
                    "Delta_wt": float(diff[k]),
                    "i": i,
                    "j": j,
                })
    return pairs


def addition_impact_tables(df: pd.DataFrame, pairs: list, y_true: np.ndarray, y_pred: np.ndarray,
                            target_cols=TARGET_COLS, unidentifiable: np.ndarray = None):
    """
    Per-addition impact, measured AND predicted, side by side.

    For each isolated addition (base -> derived), the real impact is the
    measured property difference and the predicted impact is the difference
    between the two out-of-fold predictions. Using out-of-fold predictions on
    both sides keeps the predicted column honest -- neither endpoint was in
    the training data of the model that predicted it.

    Returns (per-pair detail table, per-filler summary table). The summary
    normalizes to 'per +1 wt%' so a +1 wt% step and a +4 wt% step can be
    averaged together meaningfully.

    If either endpoint is flagged in `unidentifiable` (see unidentifiable_folds),
    the predicted delta is NaN: that endpoint's fold never saw the changed
    filler vary, so the prediction is not a test of the model at all.
    """
    if unidentifiable is None:
        unidentifiable = np.zeros(len(df), dtype=bool)
    detail_rows = []
    for p in pairs:
        i, j, d = p["i"], p["j"], p["Delta_wt"]
        skip_pred = bool(unidentifiable[i] or unidentifiable[j])
        for t, col in enumerate(target_cols):
            real_delta = y_true[j, t] - y_true[i, t]
            pred_delta = np.nan if skip_pred else y_pred[j, t] - y_pred[i, t]
            detail_rows.append({
                "Filler": p["Filler"],
                "Base_ID": i + 1,
                "Base": p["Base"],
                "Derived_ID": j + 1,
                "Derived": p["Derived"],
                "Delta_wt": d,
                "Target": col,
                "Real_Delta": real_delta,
                "Predicted_Delta": pred_delta,
                "Real_per_wt": real_delta / d,
                "Predicted_per_wt": pred_delta / d,
            })
    detail = pd.DataFrame(detail_rows)
    detail["Pair"] = [f"{b}→{d}" for b, d in zip(detail["Base_ID"], detail["Derived_ID"])]

    # Pairs = which samples each mean rests on (sample IDs, base -> derived).
    summary = (detail.groupby(["Filler", "Target"], as_index=False)
                     .agg(N_pairs=("Real_per_wt", "size"),
                          Real_per_wt=("Real_per_wt", "mean"),
                          Predicted_per_wt=("Predicted_per_wt", "mean"),
                          Pairs=("Pair", ", ".join)))
    summary["Error_per_wt"] = summary["Predicted_per_wt"] - summary["Real_per_wt"]
    return detail, summary


def phase_of_row(row, magnetic_cols=MAGNETIC_COLS) -> str:
    """Which magnetic phase a composition carries ('none' if it carries none)."""
    vals = np.array([row[c] for c in magnetic_cols], dtype=float)
    return "none" if vals.sum() == 0 else magnetic_cols[int(np.argmax(vals))].replace("_wt", "")


def phase_comparison_tables(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray,
                             target_cols=TARGET_COLS, unidentifiable: np.ndarray = None):
    """
    The magnetic phases can never appear in the single-filler addition table:
    swapping Fe -> FeMnSi changes TWO columns at once, so `find_single_addition_pairs`
    structurally skips every such comparison. But this experimental matrix DOES
    compare phases directly -- several compositions share an identical CNT/graphene
    loading and differ only in which magnetic phase is present.

    This builds those comparisons: a phase x loading table (real and predicted) and
    the pairwise substitutions between phases at matched loading. Without it the
    only magnetic number reported is the single 'none -> Fe' pair, which measures
    "adding a magnetic phase at all", not "Fe specifically".
    """
    phases = df.apply(phase_of_row, axis=1).values
    if unidentifiable is None:
        unidentifiable = np.zeros(len(df), dtype=bool)

    long_rows = []
    for i in range(len(df)):
        for t, col in enumerate(target_cols):
            long_rows.append({
                "Target": col,
                "CNT_wt": df["CNT_wt"].iloc[i],
                "Graphene_wt": df["Graphene_wt"].iloc[i],
                "Phase": phases[i],
                "Sample_ID": i + 1,
                "Composition": df["Composition"].iloc[i],
                "Actual": y_true[i, t],
                "Predicted": y_pred[i, t],
            })
    long_df = pd.DataFrame(long_rows)

    # Pairwise substitutions: same CNT and graphene, different phase.
    sub_rows = []
    for i in range(len(df)):
        for j in range(len(df)):
            if i == j or phases[i] == phases[j]:
                continue
            if (df["CNT_wt"].iloc[i] != df["CNT_wt"].iloc[j]
                    or df["Graphene_wt"].iloc[i] != df["Graphene_wt"].iloc[j]):
                continue
            for t, col in enumerate(target_cols):
                sub_rows.append({
                    "Target": col,
                    "CNT_wt": df["CNT_wt"].iloc[i],
                    "Graphene_wt": df["Graphene_wt"].iloc[i],
                    "From": phases[i],
                    "To": phases[j],
                    "Real_Delta": y_true[j, t] - y_true[i, t],
                    "Predicted_Delta": (np.nan if unidentifiable[i] or unidentifiable[j]
                                        else y_pred[j, t] - y_pred[i, t]),
                })
    sub_df = pd.DataFrame(sub_rows)
    if len(sub_df):
        sub_df["Error"] = sub_df["Predicted_Delta"] - sub_df["Real_Delta"]
    return long_df, sub_df


def detect_phase_ranking_crossover(long_df: pd.DataFrame, target: str) -> str:
    """
    Checks whether the BEST magnetic phase changes across loading levels. If it
    does, the phase effect is not additive -- it interacts with the conductive
    loading, which a single 'impact per wt%' number can never express.
    """
    sub = long_df[long_df["Target"] == target]
    winners = {}
    for (cnt, graf), grp in sub.groupby(["CNT_wt", "Graphene_wt"]):
        grp = grp[grp["Phase"] != "none"]
        if grp["Phase"].nunique() < 2:
            continue
        best = grp.loc[grp["Actual"].idxmax()]
        winners[(cnt, graf)] = best["Phase"]
    if len(set(winners.values())) <= 1:
        return ""
    lines = [f"  RANKING CROSSOVER in {target}: the best magnetic phase changes with loading —"]
    for (cnt, graf), ph in sorted(winners.items()):
        lines.append(f"    CNT={cnt:g}, Graphene={graf:g}  ->  best phase = {ph}")
    lines.append("  The phase effect therefore INTERACTS with the conductive loading; no single")
    lines.append("  'impact per wt%' figure can represent it, and the additive table above cannot")
    lines.append("  show it. Report this interaction explicitly rather than a per-filler average.")
    return "\n".join(lines)


def plot_phase_vs_loading(long_df: pd.DataFrame, out_dir: str, target_cols: list, group: str,
                          sample_ids: dict):
    """One panel per property of ONE group: measured (solid) and predicted (dashed)
    property vs. CNT loading, one colour per magnetic phase, on the graphene = 0
    series where all three phases were measured. Measured points carry their sample
    ID; the last panel is the key."""
    from matplotlib.lines import Line2D

    series = long_df[(long_df["Graphene_wt"] == 0) & (long_df["Phase"] != "none")]
    n = len(target_cols)
    fig, axes, key_ax = _panels_with_key(n, panel_w=4.6 if n <= 2 else 4.0, panel_h=3.9 if n <= 2 else 3.4)
    phases_seen = []
    for ax, col in zip(axes, target_cols):
        sub = series[series["Target"] == col]
        for ph, grp in sub.groupby("Phase"):
            grp = grp.sort_values("CNT_wt")
            c = COLOR_PHASE.get(ph, "0.3")
            ax.plot(grp["CNT_wt"], grp["Actual"], "o-", color=c, lw=1.6, ms=5, zorder=3)
            ax.plot(grp["CNT_wt"], grp["Predicted"], "x--", color=c, lw=1.1, ms=5, alpha=0.8, zorder=3)
            if ph not in phases_seen:
                phases_seen.append(ph)
        ax.set_xticks(sorted(series["CNT_wt"].unique()))
        ax.set_xlabel("CNT (wt%)")
        ax.set_ylabel(pretty(col))
        ax.set_title(short(col), fontsize=10)
        _clean_axes(ax)
    handles = ([Line2D([], [], color=COLOR_PHASE.get(p, "0.3"), lw=2, label=p) for p in phases_seen]
               + [Line2D([], [], color="0.3", marker="o", lw=1.6, label="Measured (labelled with sample ID)"),
                  Line2D([], [], color="0.3", marker="x", ls="--", lw=1.1, label="Predicted (LOOCV)")])
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(f"Magnetic phase vs. CNT loading (graphene = 0): {group.lower()} properties",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.08 if len(axes) <= 3 else 0.05, 1, 1))
    used = series.drop_duplicates("Composition")
    _draw_sample_key(key_ax, [sample_ids[c] for c in used["Composition"]], list(used["Composition"]))
    for ax, col in zip(axes, target_cols):
        sub = series[series["Target"] == col]
        _label_points(ax, sub["CNT_wt"].values, sub["Actual"].values,
                      [sample_ids[c] for c in sub["Composition"]],
                      avoid_xy=sub[["CNT_wt", "Predicted"]].values,
                      colors=[COLOR_PHASE.get(p, "0.3") for p in sub["Phase"]])
    fig.savefig(os.path.join(out_dir, f"pytorch_phase_vs_loading_{group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def _parity_limits(*arrays) -> tuple:
    lo = min(a.min() for a in arrays)
    hi = max(a.max() for a in arrays)
    pad = 0.06 * (hi - lo + 1e-9)
    return lo - pad, hi + pad


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, out_dir: str,
                             target_cols: list, group: str, compositions: list,
                             config_label: str = ""):
    """Parity plots for ONE property group (columns of y_true/y_pred = target_cols,
    rows = `compositions` in dataset order): out-of-fold prediction vs. measurement,
    1:1 line and R²; every point carries its sample ID, the last panel is the key."""
    n = len(target_cols)
    ids = list(range(1, len(compositions) + 1))
    fig, axes, key_ax = _panels_with_key(n, panel_w=4.8 if n <= 2 else 3.9, panel_h=4.7 if n <= 2 else 3.8)
    for t, (ax, col) in enumerate(zip(axes, target_cols)):
        yt, yp = y_true[:, t], y_pred[:, t]
        lo, hi = _parity_limits(yt, yp)
        ax.plot([lo, hi], [lo, hi], color="0.45", ls="--", lw=1, zorder=1)
        ax.scatter(yt, yp, s=38, color=COLOR_PREDICTED, edgecolor="black", linewidths=0.6, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Measured {pretty(col)}", fontsize=9)
        ax.set_ylabel(f"Predicted {pretty(col)}", fontsize=9)
        ax.set_title(short(col), fontsize=10)
        ax.text(0.04, 0.95, f"R² = {r2_score(yt, yp):.3f}", transform=ax.transAxes,
                va="top", fontsize=9)
        _clean_axes(ax)
    title = f"Out-of-fold LOOCV predictions: {group.lower()} properties"
    fig.suptitle(title + (f"\n{config_label}" if config_label else ""), fontsize=11)
    fig.tight_layout()
    _draw_sample_key(key_ax, ids, compositions)
    for t, ax in enumerate(axes):
        _label_points(ax, y_true[:, t], y_pred[:, t], ids)
    fig.savefig(os.path.join(out_dir, f"pytorch_actual_vs_predicted_{group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def plot_gp_actual_vs_predicted(y_true: np.ndarray, mu: np.ndarray, sd: np.ndarray,
                                out_dir: str, target_cols: list, group: str, compositions: list,
                                honest_coverage: np.ndarray = None):
    """GP parity plots for ONE property group with calibrated 95% intervals (LOOCV).
    The coverage printed is `honest_coverage` (gp_loo_calibrated_coverage): counting
    points inside intervals calibrated on those same points is ~1.00 by construction.
    Every point carries its sample ID; the last panel is the key."""
    n = len(target_cols)
    ids = list(range(1, len(compositions) + 1))
    fig, axes, key_ax = _panels_with_key(n, panel_w=4.8 if n <= 2 else 3.9, panel_h=4.7 if n <= 2 else 3.8)
    for t, (ax, col) in enumerate(zip(axes, target_cols)):
        yt, yp, ys = y_true[:, t], mu[:, t], sd[:, t]
        lo, hi = _parity_limits(yt, yp - 1.96 * ys, yp + 1.96 * ys)
        ax.plot([lo, hi], [lo, hi], color="0.45", ls="--", lw=1, zorder=1)
        ax.errorbar(yt, yp, yerr=1.96 * ys, fmt="o", ms=5, color=COLOR_GP, mec="black", mew=0.6,
                    ecolor="0.65", elinewidth=0.9, capsize=2, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        label = f"R² = {r2_score(yt, yp):.3f}"
        if honest_coverage is not None:
            label += f"\n95% coverage = {honest_coverage[t]:.2f}"
        ax.set_xlabel(f"Measured {pretty(col)}", fontsize=9)
        ax.set_ylabel(f"GP predicted {pretty(col)}", fontsize=9)
        ax.set_title(short(col), fontsize=10)
        ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", fontsize=8.5)
        _clean_axes(ax)
    fig.suptitle(f"Gaussian process, out-of-fold LOOCV: {group.lower()} properties\n"
                 "error bars = calibrated 95% predictive interval"
                 + ("; coverage checked leave-one-out" if honest_coverage is not None else ""), fontsize=11)
    fig.tight_layout()
    _draw_sample_key(key_ax, ids, compositions)
    for t, ax in enumerate(axes):
        _label_points(ax, y_true[:, t], mu[:, t], ids)
    fig.savefig(os.path.join(out_dir, f"gp_actual_vs_predicted_{group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def plot_addition_impact(summary: pd.DataFrame, out_dir: str, target_cols: list, group: str,
                         compositions: list):
    """
    Grouped bars per target: measured vs. predicted impact of +1 wt% of each filler.
    Each tick states how many measured pairs the bar rests on; the footnote lists
    those pairs by sample ID (base -> derived) and the key on the right names the
    samples (`compositions` = dataset order, ID = position + 1). The magnetic-phase
    bar rests on the single pair Epoxy-1CNT-1Graphene -> Epoxy-1Fe-1CNT-1Graphene
    ("adding a magnetic phase at all", not a per-wt% slope); its prediction is
    "n/a" because the LOOCV fold holding the no-magnetic sample out has never seen
    a sample without a magnetic phase (see unidentifiable_folds).
    """
    from matplotlib.patches import Patch
    import textwrap

    n = len(target_cols)
    ncols = 3
    nrows = int(np.ceil((n + 1) / ncols))     # +1 cell for the legend and the note
    key_w = 2.1                               # inches on the right for the sample key
    fig_w = 12 + key_w
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, 3.4 * nrows + 1.0), squeeze=False)
    axes = axes.flatten()
    rank = {name: k for k, name in enumerate(FILLER_ORDER)}
    w = 0.38
    for t, col in enumerate(target_cols):
        ax = axes[t]
        sub = summary[summary["Target"] == col].copy()
        sub["Name"] = [PRETTY_FILLER.get(f, f) for f in sub["Filler"]]
        sub = sub.sort_values("Name", key=lambda s: s.map(lambda v: rank.get(v, 99)))
        x = np.arange(len(sub))
        real = sub["Real_per_wt"].values
        pred = sub["Predicted_per_wt"].values
        is_mag = (sub["Name"] == "Magnetic phase").values

        bars = ax.bar(x - w / 2, real, w, color=COLOR_MEASURED, zorder=2)
        for b, m in zip(bars, is_mag):
            if m:   # different meaning: whole effect of one pair, not a mean slope
                b.set_facecolor("white")
                b.set_edgecolor(COLOR_MEASURED)
                b.set_hatch("////")
        ax.bar(x + w / 2, np.nan_to_num(pred), w, color=COLOR_PREDICTED, zorder=2)

        vals = np.r_[real, pred[~np.isnan(pred)]]
        lo, hi = min(0.0, np.nanmin(vals)), np.nanmax(vals)
        ax.set_ylim(lo, hi * 1.12 if hi > 0 else 1.0)
        for k in np.where(np.isnan(pred))[0]:
            ax.text(x[k] + w / 2, hi * 0.02, "n/a", ha="center", va="bottom", fontsize=8, color="0.35")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{nm}{'†' if m else ''}\n(n = {int(k)})"
                            for nm, m, k in zip(sub["Name"], is_mag, sub["N_pairs"])], fontsize=8)
        ax.set_title(pretty(col), fontsize=10)
        ax.set_ylabel("Change per +1 wt%", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(axis="y", color="0.92", lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for ax in axes[n:]:
        ax.axis("off")
    if n < len(axes):
        legend_ax = axes[n]
        legend_ax.legend(handles=[
            Patch(facecolor=COLOR_MEASURED, label="Measured (mean over pairs)"),
            Patch(facecolor=COLOR_PREDICTED, label="Predicted (out-of-fold LOOCV)"),
            Patch(facecolor="white", edgecolor=COLOR_MEASURED, hatch="////",
                  label="Measured, single pair (†)"),
        ], loc="upper left", frameon=False, fontsize=9)
        note = ("n = number of measured single-addition pairs. "
                "† One pair (Epoxy-1CNT-1Graphene → Epoxy-1Fe-1CNT-1Graphene): the whole effect "
                "of adding the 1 wt% magnetic phase, not a per-wt% slope. "
                "n/a: not predictable by LOOCV, because no other sample lacks a magnetic phase.")
        legend_ax.text(0.03, 0.62, textwrap.fill(note, 52), transform=legend_ax.transAxes,
                       fontsize=8, va="top", color="0.25")
    fig.suptitle(f"Effect of each filler addition on the {group.lower()} properties: "
                 "measured vs. predicted", fontsize=12)

    # Which sample pairs every bar rests on (the same pairs for every property).
    lines, used_ids = [], set()
    if "Pairs" in summary.columns:
        first = summary[summary["Target"] == target_cols[0]].copy()
        first["Name"] = [PRETTY_FILLER.get(f, f) for f in first["Filler"]]
        first = first.sort_values("Name", key=lambda s: s.map(lambda v: rank.get(v, 99)))
        for nm, prs in zip(first["Name"], first["Pairs"]):
            lines.append(f"{nm} pairs (sample ID, base → derived): {prs}")
            used_ids |= {int(v) for p in prs.split(", ") for v in p.split("→")}
    n_lines = sum(len(textwrap.wrap(l, 190)) for l in lines)
    foot_h = (n_lines * 7.2 * 1.3 + 8) / (fig.get_figheight() * 72)     # footnote height, figure fraction
    right = 1 - key_w / fig_w
    fig.tight_layout(rect=(0, foot_h + 0.01, right, 1))
    if lines:
        fig.text(0.01, 0.008, "\n".join(textwrap.fill(l, 190) for l in lines), fontsize=7.2,
                 color="0.25", va="bottom", ha="left")
    ids = sorted(used_ids) if used_ids else list(range(1, len(compositions) + 1))
    key_ax = fig.add_axes([right + 0.01, foot_h + 0.03, 0.98 - right, 0.88 - foot_h])
    _draw_sample_key(key_ax, ids, [compositions[i - 1] for i in ids])
    fig.savefig(os.path.join(out_dir, f"pytorch_addition_impact_{group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def plot_feature_importance_torch(importances: dict, out_dir: str, group: str, n_samples: int = None):
    """Grouped permutation importance for ONE property group, one panel per property.
    In every panel the variable with the largest effect is on top (descending);
    all panels share one x-scale so they compare directly."""
    renamed = {obj: s.rename(index=lambda c: PRETTY_FILLER.get(c, c)) for obj, s in importances.items()}
    all_vals = np.concatenate([s.values for s in renamed.values()])
    xmin, xmax = min(0.0, all_vals.min()), all_vals.max() * 1.2

    fig, axes = _panel_grid(len(renamed), panel_w=3.9, panel_h=2.6)
    for ax, (obj, s) in zip(axes, renamed.items()):
        s = s.sort_values(ascending=False)            # largest effect first ...
        y = np.arange(len(s))[::-1]                   # ... drawn at the top
        ax.barh(y, s.values, height=0.6, color=COLOR_MEASURED, zorder=2)
        for yy, v in zip(y, s.values):
            ax.text(v + 0.015 * (xmax - xmin), yy, f"{v:.2f}", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(s.index, fontsize=9)
        ax.set_xlim(xmin, xmax)
        ax.set_title(pretty(obj), fontsize=10)
        ax.set_xlabel("Mean decrease in R²", fontsize=8.5)
        ax.tick_params(axis="x", labelsize=8)
        _clean_axes(ax, grid_axis="x")
    for ax in axes[len(renamed):]:
        ax.axis("off")
    fig.suptitle(f"Permutation importance of the design variables: {group.lower()} properties",
                 fontsize=12)
    samples = (f"Computed on all {n_samples} measured samples (IDs 1–{n_samples}), "
               if n_samples else "")
    import textwrap
    note = textwrap.fill(samples + "each variable permuted 30 times. Magnetic phase = Fe / FeMnSi / FeNiCo "
                         "type, permuted as one variable so that every permuted sample remains a valid "
                         "composition.", int(fig.get_figwidth() * 72 / (8 * 0.53)))
    fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, (note.count("\n") + 1) * 8 * 1.3 / (fig.get_figheight() * 72) + 0.02, 1, 1))
    fig.savefig(os.path.join(out_dir, f"pytorch_feature_importance_{group_tag(group)}.png"), dpi=200)
    plt.close(fig)


def plot_pareto_group(group: str, objective_cols: list, nn_front: pd.DataFrame, out_dir: str,
                      population: pd.DataFrame = None, measured: pd.DataFrame = None,
                      gp_front: pd.DataFrame = None, nn_knee: pd.Series = None,
                      compositions: list = None):
    """
    Pareto front of ONE property group. Two objectives -> one panel; three -> the
    three pairwise projections. Layers, back to front: every feasible candidate the
    NN search evaluated, the measured samples (labelled with their sample ID, key on
    the right; `compositions` = names of the `measured` rows in dataset order), the
    GP front, the NN front, and the NN knee point.
    """
    pairs = list(itertools.combinations(objective_cols, 2))
    n = len(pairs)
    key_w = 2.1 if (measured is not None and compositions is not None) else 0.0
    fig_w = (6.0 if n == 1 else 4.9 * n) + key_w
    fig, axes = plt.subplots(1, n, figsize=(fig_w, 5.0 if n == 1 else 4.6), squeeze=False)
    axes = axes.flatten()
    for k, (ax, (xc, yc)) in enumerate(zip(axes, pairs)):
        if population is not None and len(population):
            ax.scatter(population[xc], population[yc], s=7, color="0.6", alpha=0.35, linewidths=0,
                       label=f"Explored candidates (n = {len(population)})", zorder=1)
        if measured is not None:
            ax.scatter(measured[xc], measured[yc], s=40, marker="X", color="black", linewidths=0,
                       label=f"Measured samples (n = {len(measured)})", zorder=2)
        if gp_front is not None and len(gp_front):
            ax.scatter(gp_front[xc], gp_front[yc], s=34, marker="s", facecolor="none",
                       edgecolor=COLOR_GP, linewidths=1.1,
                       label=f"GP Pareto front (n = {len(gp_front)})", zorder=3)
        single = nn_knee is not None and len(nn_front) == 1
        if not single:   # a one-member front IS the knee point: draw it once, as the star
            ax.scatter(nn_front[xc], nn_front[yc], s=70, color=COLOR_PREDICTED, edgecolor="black",
                       linewidths=0.7, label=f"NN Pareto front (n = {len(nn_front)})", zorder=4)
        if nn_knee is not None:
            ax.scatter([nn_knee[xc]], [nn_knee[yc]], s=260, marker="*", color=COLOR_PREDICTED,
                       edgecolor="black", linewidths=0.9, zorder=5,
                       label=("NN Pareto front = knee point (n = 1)" if single
                              else "NN knee point (recommended)"))
        ax.set_xlabel(pretty(xc))
        ax.set_ylabel(pretty(yc))
        if n > 1:
            ax.set_title(f"({'abc'[k]}) {short(xc)} vs. {short(yc)}", loc="left", fontsize=10)
        _clean_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = len(labels) if n > 1 else 2
    right = 1 - key_w / fig_w                       # plots end here; the sample key sits to the right
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(right / 2, 0.04 if n > 1 else 0.0),
                     ncol=ncol, frameon=False, fontsize=9)
    leg_handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
    if population is not None and len(population) and leg_handles:
        leg_handles[0].set_sizes([28])      # the faint cloud marker is invisible at legend size
        leg_handles[0].set_alpha(0.8)
    fig.suptitle(f"Pareto front: {group.lower()} properties", fontsize=12)
    bottom = 0.16 if n == 1 else 0.1
    if n > 1:
        fig.text(right / 2, 0.015, f"Two-dimensional projections of the {len(objective_cols)}-objective front: "
                 "a member can look dominated in one projection and still be non-dominated overall.",
                 ha="center", fontsize=8, color="0.3")
        bottom = 0.13
    fig.tight_layout(rect=(0, bottom, right, 1))
    if key_w:
        ids = list(range(1, len(compositions) + 1))
        key_ax = fig.add_axes([right + 0.01, bottom, 0.98 - right, 0.86 - bottom])
        _draw_sample_key(key_ax, ids, compositions, title="Measured samples")
        for ax, (xc, yc) in zip(axes, pairs):
            _label_points(ax, measured[xc].values, measured[yc].values, ids, fontsize=6)
    fig.savefig(os.path.join(out_dir, f"pareto_front_{group_tag(group)}.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    df, replicates = load_dataset(os.path.join(here, DATA_FILE))
    print("\n=== Replicate measurements ===")
    if replicates is None:
        template = os.path.join(here, "replicate_measurements_template.csv")
        if not os.path.exists(template):
            write_replicate_template(df, template)
        print("  No replicates in the dataset (one row per composition), so the measurement")
        print("  noise -- and therefore the best R2 any model could honestly reach -- is unknown.")
        print(f"  Fill {os.path.basename(template)} with each sample's individual measurements")
        print(f"  and set DATA_FILE to it; the model then trains on per-composition means and")
        print("  reports a noise ceiling next to every R2.")
    else:
        print(f"  Replicates found: {int(replicates['n'].min())}-{int(replicates['n'].max())} "
              f"per composition. Training on per-composition means.")
    magnetic_wt = audit_design_space(df)
    max_total_filler = float(df[PARETO_INPUT_COLS].sum(axis=1).max())   # highest total actually tested
    scope_en = study_scope_text(df, magnetic_wt)
    print("\n=== Study design and scope (also written to ablation_results.md) ===")
    print(scope_en)

    print("=== Device ===")
    if DEVICE.type == "cuda":
        print(f"  Using GPU: {torch.cuda.get_device_name(DEVICE)} (CUDA)")
        print(f"  CUDA device count visible: {torch.cuda.device_count()}, "
              f"capability: {torch.cuda.get_device_capability(DEVICE)}")
    else:
        print(f"  Using CPU (device={DEVICE}). "
              f"{'CUDA not available on this machine/torch build.' if not torch.cuda.is_available() else ''}")
    print(f"  (Force a device with the PYTORCH_DEVICE env var, e.g. PYTORCH_DEVICE=cpu)\n")

    input_cols = BASE_INPUT_COLS + (MULTIFIDELITY_COLS if USE_MULTIFIDELITY else [])
    X = df[input_cols].values.astype(np.float64)
    if USE_PHYSICS_FEATURES:
        X = np.hstack([X, physics_features(df[BASE_INPUT_COLS].values.astype(np.float64))])
        input_cols = input_cols + PHYSICS_FEATURE_COLS
    y = df[TARGET_COLS].values.astype(np.float64)
    print(f"Loaded {X.shape[0]} compositions, {X.shape[1]} input features, {y.shape[1]} targets.")
    print(f"Input features: {input_cols}")
    print(f"Multi-fidelity DFT/MD priors included as inputs: {USE_MULTIFIDELITY}")
    print(f"Physics-informed features included as inputs: {USE_PHYSICS_FEATURES}")
    print(f"Regularization: {REGULARIZATION}, weight decay {WEIGHT_DECAY:g}, repeats {REPEATS}\n")

    # Parameter-budget calibration check -- each property group has its own net
    print("=== Parameter budget per architecture and property group (one net per group) ===")
    for name, builder in ARCHITECTURES.items():
        per_group = ", ".join(f"{g}: {count_params(builder(X.shape[1], len(cols), nn.ReLU)):5d}"
                              for g, cols in PROPERTY_GROUPS.items())
        print(f"  {name:14s}: {per_group} parameters")
    print()

    # Ablation: every architecture x activation is evaluated SEPARATELY for each
    # property group (a network trained on that group's properties only).
    results = []
    oof_store = {}   # (group, arch, activation) -> out-of-fold predictions for that group's columns
    combos = list(itertools.product(ARCHITECTURES.keys(), ACTIVATIONS.keys()))
    for k, (arch_name, activation_name) in enumerate(combos, 1):
        t0 = time.time()
        line = []
        for g, cols in PROPERTY_GROUPS.items():
            res = run_loocv(X, y[:, group_indices(g)], arch_name, activation_name,
                            repeats=REPEATS, target_cols=cols)
            # Keep the out-of-fold arrays out of the scalar ablation table; the
            # winners' arrays feed the Actual-vs-Predicted and impact tables below.
            res.pop("OOF_true")
            oof_store[(g, arch_name, activation_name)] = res.pop("OOF_pred")
            res["Group"] = g
            results.append(res)
            line.append(f"{g} R2={res['Mean_R2']:+.3f}")
        print(f"[{k:2d}/{len(combos)}] {arch_name:12s} + {activation_name:10s} -> "
              f"{'   '.join(line)}  ({time.time() - t0:.1f}s)")

    results_df = pd.DataFrame(results)
    display_cols = ["Group", "Architecture", "Activation", "Mean_R2", "Mean_RMSE_normalized",
                    "Mean_epochs_to_50pct_loss", "Mean_final_train_loss"]
    ranked_df = (results_df.sort_values(["Group", "Mean_R2"], ascending=[True, False])
                           .reset_index(drop=True))
    ranked_display = ranked_df[display_cols].round(4)

    best_spec, best_rows = {}, {}
    for g, cols in PROPERTY_GROUPS.items():
        sub = ranked_df[ranked_df["Group"] == g]
        print(f"\n=== Ranked ablation — {g} network ({', '.join(cols)}) ===")
        print(sub[display_cols[1:]].round(4).to_string(index=False))
        best_rows[g] = sub.iloc[0]
        best_spec[g] = (sub.iloc[0]["Architecture"], sub.iloc[0]["Activation"])
    best_label = spec_label(best_spec)
    best_per_target_r2 = {c: v for row in best_rows.values() for c, v in row["per_target_R2"].items()}
    print(f"\nBest configuration per property group -> {best_label}")
    for g, row in best_rows.items():
        print(f"  {g}: mean LOOCV R2 = {row['Mean_R2']:.3f}")
    print("\n=== Discussion (auto-generated from the results above) ===")
    ablation_discussion = generate_discussion(results_df)
    print(ablation_discussion)

    # -----------------------------------------------------------------
    # Actual vs. Predicted (out-of-fold) for the winning configuration
    # -----------------------------------------------------------------
    # One timestamped folder per run, so earlier results are never overwritten.
    run_stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.join(here, "results_pytorch", f"run_{run_stamp}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nResults folder for this run: {out_dir}")

    # Assemble the winners' out-of-fold predictions: each group's columns come from
    # that group's own winning network.
    oof_true = y.copy()
    oof_pred = np.zeros_like(y)
    for g, (a, b) in best_spec.items():
        oof_pred[:, group_indices(g)] = oof_store[(g, a, b)]
    compositions = df["Composition"].values

    # Folds whose held-out row is outside its training span (the single
    # no-magnetic row -- see the note next to MIN_PHASE_SUPPORT).
    unident = unidentifiable_folds(X)

    avp = build_actual_vs_predicted(compositions, oof_true, oof_pred)
    avp["Unidentifiable_fold"] = np.repeat(unident, len(TARGET_COLS))
    loocv_metrics = loocv_metrics_table(oof_true, oof_pred, unidentifiable=unident)
    if replicates is not None:
        loocv_metrics = loocv_metrics.merge(noise_ceiling(df, replicates), on="Target")

    print("\n" + "=" * 78)
    print(f"ACTUAL vs. PREDICTED — out-of-fold LOOCV, {best_label}")
    print("=" * 78)
    for col in TARGET_COLS:
        sub = avp[avp["Target"] == col][["Composition", "Actual", "Predicted", "Residual"]]
        m = loocv_metrics[loocv_metrics["Target"] == col].iloc[0]
        print(f"\n--- {col} ---")
        print(sub.round(3).to_string(index=False))
        print(f"RMSE = {m['RMSE']:.4f}   MAE = {m['MAE']:.4f}   R2 = {m['R2']:+.4f}")

    print("\n=== Out-of-fold metrics per target ===")
    print(loocv_metrics.round(4).to_string(index=False))
    if unident.any():
        print(f"\nNOTE: {', '.join(compositions[unident])} cannot be tested by LOOCV. Holding it out")
        print("leaves a training fold where every row carries exactly one magnetic phase, so the")
        print("effect of the magnetic phase (Fe) is invisible to that fold's model. Its large")
        print("Absorbance residual is a gap in the data, not a model failure. R2_identifiable")
        print("leaves it out. Adding more no-magnetic compositions is the only real fix.")

    avp.to_csv(os.path.join(out_dir, "pytorch_actual_vs_predicted.csv"), index=False)
    loocv_metrics.to_csv(os.path.join(out_dir, "pytorch_loocv_metrics.csv"), index=False)
    for g, cols in PROPERTY_GROUPS.items():
        idx = group_indices(g)
        plot_actual_vs_predicted(oof_true[:, idx], oof_pred[:, idx], out_dir, cols, g, list(compositions),
                                 config_label=f"{best_spec[g][0]} + {best_spec[g][1]}")

    # -----------------------------------------------------------------
    # Validation beyond LOOCV, for the winning configuration
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"VALIDATION SCHEMES BEYOND LOOCV — {best_label}")
    print("=" * 78)
    print("Each scheme asks a different question; see cv_schemes() for what each one means.")
    print("LOOCV is the most optimistic of them: it always leaves 20 near neighbours in.\n")

    # Means are taken WITHIN each property group, never across both.
    mean_cols = [f"Mean_R2_{g}" for g in PROPERTY_GROUPS]

    def group_means(r2: dict) -> dict:
        return {f"Mean_R2_{g}": float(np.mean([r2[c] for c in cols]))
                for g, cols in PROPERTY_GROUPS.items()}

    def fmt_means(r2: dict) -> str:
        return " / ".join(f"{r2[f'Mean_R2_{g}']:+.3f}" for g in PROPERTY_GROUPS)

    group_names = " / ".join(PROPERTY_GROUPS)
    schemes = cv_schemes(df, X.shape[0])
    scheme_rows = []
    for name, splits in schemes.items():
        t0 = time.time()
        r2 = evaluate_splits(X, y, splits, best_spec)
        r2.update(Model="NeuralNet", Scheme=name, Folds=len(splits), **group_means(r2))
        scheme_rows.append(r2)
        _, _, gp_scores = gp_evaluate_splits(X, y, splits)
        g = {c: gp_scores[c]["R2"] for c in TARGET_COLS}
        g.update(Model="GaussianProcess", Scheme=name, Folds=len(splits), **group_means(g))
        scheme_rows.append(g)
        print(f"  {name:42s} ({len(splits):2d} folds, {time.time()-t0:5.1f}s)  "
              f"mean R2 ({group_names})  NN = {fmt_means(r2)}   GP = {fmt_means(g)}")

    # Y-randomization: same LOOCV, shuffled targets. R2 must collapse.
    rng = np.random.default_rng(MASTER_SEED)
    y_shuffled = y[rng.permutation(len(y))]
    r2_rand = evaluate_splits(X, y_shuffled, schemes["LOOCV"], best_spec, repeats=1)
    r2_rand.update(Model="NeuralNet", Scheme="Y-randomization (LOOCV, shuffled targets)",
                   Folds=len(schemes["LOOCV"]), **group_means(r2_rand))
    scheme_rows.append(r2_rand)
    _, _, gp_rand = gp_evaluate_splits(X, y_shuffled, schemes["LOOCV"])
    g_rand = {c: gp_rand[c]["R2"] for c in TARGET_COLS}
    g_rand.update(Model="GaussianProcess", Scheme="Y-randomization (LOOCV, shuffled targets)",
                  Folds=len(schemes["LOOCV"]), **group_means(g_rand))
    scheme_rows.append(g_rand)
    print(f"  {'Y-randomization (shuffled targets)':42s} "
          f"({len(schemes['LOOCV']):2d} folds)  mean R2 ({group_names})  NN = {fmt_means(r2_rand)}"
          f"   GP = {fmt_means(g_rand)}   <- must be ~0 or negative")

    scheme_df = pd.DataFrame(scheme_rows)[["Model", "Scheme", "Folds"] + mean_cols + TARGET_COLS]
    print("\nPer-target R2 by validation scheme:")
    print(scheme_df.round(3).to_string(index=False))
    scheme_df.to_csv(os.path.join(out_dir, "pytorch_validation_schemes.csv"), index=False)
    print("\nReport the strictest relevant scheme in the manuscript, not LOOCV alone:")
    print("  - a claim about a NEW composition at a tested loading -> repeated 5-fold")
    print("  - a claim about an UNTESTED loading (what the optimizer does) -> leave-one-CNT-level-out")
    print("  - a claim that the model understands magnetic fillers -> leave-one-phase-out")

    # -----------------------------------------------------------------
    # Gaussian Process: LOOCV detail with calibrated uncertainty
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("GAUSSIAN PROCESS — LOOCV with predictive uncertainty")
    print("=" * 78)
    gp_mu, gp_sd, gp_scores = gp_evaluate_splits(X, y, schemes["LOOCV"])
    gp_calib = gp_calibration(y, gp_mu, gp_sd)
    gp_sd_cal = gp_sd * gp_calib
    honest_cov = gp_loo_calibrated_coverage(y, gp_mu, gp_sd)
    gp_metrics = pd.DataFrame([{"Target": c, **gp_scores[c],
                                "Calibration_factor": gp_calib[t],
                                "Coverage95_calibrated_LOO": honest_cov[t]}
                               for t, c in enumerate(TARGET_COLS)])
    print(gp_metrics.round(3).to_string(index=False))
    print("\nCoverage95 = share of held-out samples inside the raw GP's 95% interval (below")
    print("0.95 = overconfident). The calibration factor widens the intervals (means unchanged).")
    print("Coverage95_calibrated_LOO checks the calibrated intervals honestly: each sample's")
    print("factor is computed WITHOUT that sample. (Checking against the same residuals used to")
    print("calibrate would always give 20/21 = 0.952 and prove nothing.)")
    gp_metrics.to_csv(os.path.join(out_dir, "gp_loocv_metrics.csv"), index=False)
    gp_avp = pd.DataFrame([{"Composition": compositions[i], "Target": c, "Actual": y[i, t],
                            "GP_mean": gp_mu[i, t], "GP_sd_raw": gp_sd[i, t],
                            "GP_sd_calibrated": gp_sd_cal[i, t],
                            "Inside_95_calibrated": abs(y[i, t] - gp_mu[i, t]) <= 1.96 * gp_sd_cal[i, t]}
                           for i in range(len(y)) for t, c in enumerate(TARGET_COLS)])
    gp_avp.to_csv(os.path.join(out_dir, "gp_actual_vs_predicted.csv"), index=False)
    for g, cols in PROPERTY_GROUPS.items():
        idx = group_indices(g)
        plot_gp_actual_vs_predicted(y[:, idx], gp_mu[:, idx], gp_sd_cal[:, idx], out_dir, cols, g,
                                    list(compositions), honest_coverage=np.asarray(honest_cov)[idx])

    # Overfitting checks per property group, on that group's own network.
    gp_loocv_r2 = {c: gp_scores[c]["R2"] for c in TARGET_COLS}
    overfit = {g: run_overfitting_checks(X, y[:, group_indices(g)], a, b, best_per_target_r2,
                                         gp_loocv_r2, out_dir, target_cols=PROPERTY_GROUPS[g], group=g)
               for g, (a, b) in best_spec.items()}

    # -----------------------------------------------------------------
    # Nested CV: removes the optimism of choosing the winner on the same folds
    # -----------------------------------------------------------------
    nested_df = None
    if RUN_NESTED_CV:
        print("\n" + "=" * 78)
        print(f"NESTED CV — outer LOOCV, inner {NESTED_INNER_FOLDS}-fold selection over "
              f"{len(ARCHITECTURES) * len(ACTIVATIONS)} configs, separately per property group")
        print("=" * 78)
        nested_r2, picks = nested_cv(X, y, df)
        pick_counts = (pd.DataFrame([{"Group": g, "Config": f"{a} + {b}"}
                                     for spec in picks for g, (a, b) in spec.items()])
                         .value_counts().rename("Outer_folds").reset_index()
                         .sort_values(["Group", "Outer_folds"], ascending=[True, False]))
        group_of = {c: g for g, cols in PROPERTY_GROUPS.items() for c in cols}
        nested_df = pd.DataFrame({
            "Group": [group_of[c] for c in TARGET_COLS],
            "Target": TARGET_COLS,
            "Selected_config_LOOCV_R2 (optimistic)": [best_per_target_r2[c] for c in TARGET_COLS],
            "Nested_R2 (unbiased)": [nested_r2[c] for c in TARGET_COLS],
        })
        nested_df["Optimism"] = (nested_df.iloc[:, 2] - nested_df.iloc[:, 3])
        print("\n" + nested_df.round(3).to_string(index=False))
        for g in PROPERTY_GROUPS:
            s = nested_df[nested_df["Group"] == g]
            print(f"\n{g}: mean R2 selected {s.iloc[:, 2].mean():+.3f}  ->  nested {s.iloc[:, 3].mean():+.3f}")
        print("\nConfig picked in each outer fold, per group (stable picks = the ranking is real):")
        print(pick_counts.to_string(index=False))
        nested_df.to_csv(os.path.join(out_dir, "nested_cv.csv"), index=False)
        pick_counts.to_csv(os.path.join(out_dir, "nested_cv_picks.csv"), index=False)

    # -----------------------------------------------------------------
    # Impact of each individual filler addition — real vs. predicted
    # -----------------------------------------------------------------
    pairs = find_single_addition_pairs(df)
    impact_detail, impact_summary = addition_impact_tables(df, pairs, oof_true, oof_pred,
                                                           unidentifiable=unident)

    print("\n" + "=" * 78)
    print("IMPACT OF EACH ADDITION — measured vs. predicted, per +1 wt%")
    print(f"({len(pairs)} isolated single-filler addition steps found in the composition matrix)")
    print("=" * 78)

    # A filler with no isolated pair gets no row below. Say so explicitly, because a
    # missing row means "this experiment matrix never isolates that filler", NOT "that
    # filler has no effect" -- a distinction easy to misread from a table alone.
    covered = set(impact_summary["Filler"].unique()) if len(impact_summary) else set()
    uncovered = [c for c in PARETO_INPUT_COLS if c not in covered]
    if uncovered:
        print(f"\nNOTE: no isolated addition step exists for {', '.join(uncovered)}, so they cannot")
        print("get a measured impact number from this dataset. Isolating a filler requires two")
        print("tested compositions differing in that filler ALONE; with no filler-free epoxy")
        print("baseline in the matrix, swapping one magnetic phase for another always changes two")
        print("columns at once. Their absence below is a gap in the experimental design, NOT")
        print("evidence of zero impact. Adding a neat-epoxy control would close this.")

    # With one fixed loading, the magnetic "per +1 wt%" figure IS the whole measured
    # effect of adding that phase at its tested level -- not a slope that can be
    # extrapolated to 2 wt%. With several tested loadings it is a real slope.
    if not magnetic_is_variable(magnetic_wt):
        print(f"\nNOTE: {', '.join(MAGNETIC_COLS)} are binary in this dataset, so their rows below")
        print(f"are the effect of adding that phase at its tested {magnetic_wt:g} wt% loading, not a")
        print("per-wt% slope — do not extrapolate them to other loadings.")
    else:
        print(f"\nNOTE: magnetic loadings vary in this dataset ({magnetic_wt[0]:g}-{magnetic_wt[1]:g} wt%),")
        print("so magnetic rows below are per-wt% slopes within that tested range only.")
    print("\nNOTE: a magnetic row here rests on pairs whose baseline carries NO magnetic phase,")
    print("so it measures 'adding a magnetic phase at all' rather than that phase's merit versus")
    print("the others. Whether Fe beats FeMnSi or FeNiCo is a different question this additive")
    print("table cannot answer — see the phase-comparison section below, which compares the")
    print("phases directly at matched CNT/graphene loading.")
    if unident.any():
        print("\nNOTE: Predicted_per_wt is NaN for every pair touching "
              f"{', '.join(compositions[unident])}.")
        print("That fold's model never saw a row without a magnetic phase, so it cannot predict what")
        print("adding Fe does. The old ~0 dB figure against a measured +17 dB was this artifact, not")
        print("a real miss. The Real column still gives the measured Fe effect.")
    for col in TARGET_COLS:
        sub = (impact_summary[impact_summary["Target"] == col]
               .sort_values("Real_per_wt", ascending=False)
               [["Filler", "N_pairs", "Real_per_wt", "Predicted_per_wt", "Error_per_wt"]])
        print(f"\n--- {col} (Δ per +1 wt% of each filler) ---")
        print(sub.round(4).to_string(index=False))

    impact_detail.to_csv(os.path.join(out_dir, "pytorch_addition_impact_pairs.csv"), index=False)
    impact_summary.to_csv(os.path.join(out_dir, "pytorch_addition_impact_summary.csv"), index=False)
    for g, cols in PROPERTY_GROUPS.items():
        plot_addition_impact(impact_summary, out_dir, cols, g, list(compositions))

    # -----------------------------------------------------------------
    # Magnetic phase comparison at matched loading
    #
    # The table above can only ever show ONE magnetic number (the single
    # none -> Fe pair), because swapping one phase for another changes two
    # columns at once and is skipped by the single-filler pair finder. That
    # single number measures "adding a magnetic phase at all", not "Fe" --
    # and it hides the phase-vs-phase comparisons this matrix actually
    # contains at matched CNT/graphene loading.
    # -----------------------------------------------------------------
    phase_long, phase_sub = phase_comparison_tables(df, oof_true, oof_pred, unidentifiable=unident)

    print("\n" + "=" * 78)
    print("MAGNETIC PHASE COMPARISON AT MATCHED CNT/GRAPHENE LOADING")
    print("=" * 78)
    print("Compositions sharing an identical CNT/graphene loading, differing only in phase.")
    print("This is the comparison the per-filler table structurally cannot make.\n")

    for col in TARGET_COLS:
        sub = phase_long[phase_long["Target"] == col]
        real_piv = sub.pivot_table(index=["CNT_wt", "Graphene_wt"], columns="Phase", values="Actual")
        pred_piv = sub.pivot_table(index=["CNT_wt", "Graphene_wt"], columns="Phase", values="Predicted")
        # Only loadings where at least two phases were actually measured.
        keep = real_piv.notna().sum(axis=1) >= 2
        if not keep.any():
            continue
        print(f"--- {col}: REAL ---")
        print(real_piv[keep].round(2).to_string())
        print(f"--- {col}: PREDICTED ---")
        print(pred_piv[keep].round(2).to_string())
        note = detect_phase_ranking_crossover(phase_long, col)
        if note:
            print(note)
        print()

    if len(phase_sub):
        print("Pairwise phase substitutions at matched loading (real vs. predicted):")
        for col in TARGET_COLS:
            s = phase_sub[(phase_sub["Target"] == col) & (phase_sub["Real_Delta"] != 0)]
            if not len(s):
                continue
            s = s[["CNT_wt", "Graphene_wt", "From", "To", "Real_Delta", "Predicted_Delta", "Error"]]
            print(f"\n--- {col} ---")
            print(s.round(3).to_string(index=False))

    phase_long.to_csv(os.path.join(out_dir, "pytorch_phase_comparison.csv"), index=False)
    phase_sub.to_csv(os.path.join(out_dir, "pytorch_phase_substitutions.csv"), index=False)
    for g, cols in PROPERTY_GROUPS.items():
        plot_phase_vs_loading(phase_long, out_dir, cols, g, sample_id_map(df))

    # -----------------------------------------------------------------
    # Composition-level Pareto optimization, SEPARATELY per property group
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("PARETO OPTIMIZATION — one independent search per property group")
    print("=" * 78)
    print("Electromagnetic and mechanical properties are optimized separately: each group's own")
    print("network (and its own Gaussian process) is the surrogate, with its own Pareto front,")
    print("its own recommended composition and its own figure.")
    for g, cols in PARETO_OBJECTIVES.items():
        print(f"  {g}: {best_spec[g][0]} + {best_spec[g][1]}; objectives (maximized): {', '.join(cols)}")
    print(f"Retraining on the full {len(df)}-composition dataset (the 5 filler columns + derived "
          "Epoxy_wt only -- DFT/MD moduli are simulation OUTPUTS, not design variables you can set "
          "for a new candidate, so they are excluded from this stage regardless of USE_MULTIFIDELITY) ...")

    X_design_full = with_physics_features(df[BASE_INPUT_COLS].values.astype(np.float64))   # Epoxy_wt + 5 fillers (+ physics features)
    y_design_full = df[TARGET_COLS].values.astype(np.float64)
    surrogate, final_loss = train_final_grouped(X_design_full, y_design_full, best_spec, seed=MASTER_SEED)
    print(f"Final full-data training loss (normalized MSE, {EPOCHS} epochs, mean over groups): {final_loss:.4f}")
    gp_full = GPModel().fit(X_design_full, y_design_full)

    phases = searchable_phases(df)
    measured_design = df[PARETO_INPUT_COLS].values.astype(np.float64)
    print(f"\n  Applicability domain: candidates must stay within "
          f"{MAX_DESIGN_DISTANCE_WT} wt% (Euclidean, 5 filler columns) of a tested formulation.")
    print("  Graphene was only ever combined with CNT at CNT = 1 wt%, so the CNT>1 & graphene>1")
    print("  corner is unmeasured; without this limit the optimizer proposes compositions there.")
    print(f"  Total filler cap: {max_total_filler:g} wt% (highest total actually tested).")

    def knee_text(k: pd.Series, obj_cols: list, with_sd: bool = False) -> list:
        lines = [f"Magnetic phase = {k['MagneticPhase']}"
                 + (f" at {k[MAGNETIC_COLS].max():.2f} wt%" if k["MagneticPhase"] != "none" else ""),
                 f"CNT_wt = {k['CNT_wt']:.3f}, Graphene_wt = {k['Graphene_wt']:.3f}, "
                 f"Epoxy_wt = {k['Epoxy_wt']:.2f}",
                 f"Nearest tested formulation: {k['NearestTested']} ({k['Distance_wt']:.2f} wt% away)"]
        for c in obj_cols:
            lines.append(f"{c} = {k[c]:.2f}" + (f" ± {1.96 * k[c + '_SD']:.2f}" if with_sd else ""))
        return lines

    X_design_5 = df[PARETO_INPUT_COLS].values.astype(np.float64)
    pareto = {}
    for g, obj_cols in PARETO_OBJECTIVES.items():
        tag = group_tag(g)
        print("\n" + "-" * 78)
        print(f"{g.upper()} PROPERTIES — objectives: {', '.join(obj_cols)}")
        print("-" * 78)

        # Neural-net surrogate: only this group's network is queried.
        front, pop = optimize_pareto_front_torch(surrogate.for_objectives(obj_cols), magnetic_wt, obj_cols,
                                                 phases, measured_design,
                                                 max_total_filler=max_total_filler, return_population=True)
        pop.to_csv(os.path.join(out_dir, f"pytorch_explored_candidates_{tag}.csv"), index=False)
        front = annotate_design_distance(front, df)
        front.to_csv(os.path.join(out_dir, f"pytorch_pareto_front_{tag}.csv"), index=False)
        print(f"NN Pareto front: {len(front)} non-dominated compositions -> pytorch_pareto_front_{tag}.csv")
        if len(front) < 5:
            print(f"NOTE: only {len(front)} member(s). With the monotonicity prior these objectives all "
                  "rise with CNT and graphene, so they barely conflict inside the tested range: one "
                  "composition can be near-best on all of them at once. This is a property of the data "
                  "(every measured CNT/graphene addition raised every property), not a search failure. "
                  f"The {len(pop)} explored feasible candidates are in pytorch_explored_candidates_{tag}.csv.")
        top10 = front.sort_values(obj_cols[0], ascending=False).head(10)
        print(top10.to_string(index=False))
        print("\nMagnetic phase composition of the front:")
        print(front["MagneticPhase"].value_counts().to_string())

        knee = select_knee_point(front, obj_cols)
        print(f"\nRECOMMENDED COMPOSITION — {g.lower()} properties (NN knee point; predicted, NOT measured):")
        for line in knee_text(knee, obj_cols):
            print("  " + line)
        for c in obj_cols:
            lo, hi = df[c].min(), df[c].max()
            if not (lo <= knee[c] <= hi):
                print(f"  WARNING: predicted {c} = {knee[c]:.2f} is outside the measured range "
                      f"[{lo:.2f}, {hi:.2f}] -- extrapolation, verify by experiment.")

        # Gaussian-process surrogate: same optimizer and constraints, with uncertainty.
        gp_sur = GPSurrogate(gp_full, TARGET_COLS, obj_cols, calibration=gp_calib)
        gp_front = optimize_pareto_front_torch(gp_sur, magnetic_wt, obj_cols, phases, measured_design,
                                               max_total_filler=max_total_filler)
        gp_front = annotate_design_distance(gp_front, df)
        gp_sd_front = gp_sur.predict_std(gp_front[PARETO_INPUT_COLS].values)
        for k, c in enumerate(obj_cols):
            gp_front[c + "_SD"] = np.round(gp_sd_front[:, k], 3)
        gp_front.to_csv(os.path.join(out_dir, f"gp_pareto_front_{tag}.csv"), index=False)
        gp_knee = select_knee_point(gp_front, obj_cols)
        print(f"\nGP Pareto front: {len(gp_front)} non-dominated compositions -> gp_pareto_front_{tag}.csv")
        print(f"GP knee point — {g.lower()} properties, predicted mean ± 1.96 SD:")
        for line in knee_text(gp_knee, obj_cols, with_sd=True):
            print("  " + line)
        print("  A wide interval means the GP is unsure there: test that sample before trusting it.")

        # Which design variable drives each property of this group.
        grp_cols = PROPERTY_GROUPS[g]
        importances = compute_feature_importance_torch(surrogate.for_objectives(grp_cols), X_design_5,
                                                       df[grp_cols].values.astype(np.float64),
                                                       PARETO_INPUT_COLS, grp_cols)
        print(f"\nPermutation importance — {g.lower()} properties:")
        for obj, series in importances.items():
            print(f"  {obj}: " + ", ".join(f"{k} {v:.3f}" for k, v in series.items()))

        plot_pareto_group(g, obj_cols, front, out_dir, population=pop, measured=df[obj_cols],
                          gp_front=gp_front, nn_knee=knee, compositions=list(df["Composition"]))
        plot_feature_importance_torch(importances, out_dir, g, n_samples=len(df))
        print(f"-> pareto_front_{tag}.png, pytorch_feature_importance_{tag}.png")
        pareto[g] = {"front": front, "pop": pop, "top10": top10, "knee": knee,
                     "gp_front": gp_front, "gp_knee": gp_knee}

    # -----------------------------------------------------------------
    # Write the report: shared setup first, then one self-contained part per
    # property group (electromagnetic and mechanical results are never mixed)
    # -----------------------------------------------------------------
    if magnetic_is_variable(magnetic_wt):
        design_vars = (f"magnetic phase type (categorical: {', '.join(phases)}), magnetic loading "
                       f"({magnetic_wt[0]:g}-{magnetic_wt[1]:g} wt%, the tested range), CNT_wt and Graphene_wt")
    else:
        design_vars = (f"magnetic phase type (categorical: {', '.join(phases)}; loading fixed at "
                       f"{magnetic_wt:g} wt% as in every tested sample, so NOT optimized), CNT_wt and Graphene_wt")

    def rows_of(table: pd.DataFrame, cols: list) -> pd.DataFrame:
        return table[table["Target"].isin(cols)]

    def md_knee(k: pd.Series, obj_cols: list, with_sd: bool = False) -> str:
        return "\n".join(f"- {line}" for line in knee_text(k, obj_cols, with_sd)) + "\n"

    with open(os.path.join(out_dir, "ablation_results.md"), "w", encoding="utf-8") as f:
        f.write(f"# PyTorch Architecture x Activation Ablation — Ranked Results\n\n")
        f.write(f"Run: {run_stamp}  |  dataset: `{DATA_FILE}` "
                f"({X.shape[0]} compositions, {X.shape[1]} inputs, {y.shape[1]} targets, "
                f"replicates: {'yes' if replicates is not None else 'none'})\n\n")
        f.write(f"Regularization: {REGULARIZATION}, weight decay {WEIGHT_DECAY:g}, "
                f"repeats {REPEATS} (chosen by nested CV in `regularization_comparison.py`).\n\n")
        f.write("## Study design and scope\n\n")
        f.write(scope_en + "\n\n")
        f.write("## Samples\n\n")
        f.write("Every table and figure refers to the samples by these IDs (dataset row order).\n\n")
        f.write(df_to_markdown(df[["Composition"] + BASE_INPUT_COLS]
                               .assign(Sample_ID=np.arange(1, len(df) + 1))
                               [["Sample_ID", "Composition"] + BASE_INPUT_COLS]))
        f.write("\n\n## Property groups: evaluated separately\n\n")
        f.write("Electromagnetic and mechanical properties are treated as two separate studies: separate "
                "networks, a separate architecture x activation ablation, separate validation, and a "
                "separate Pareto optimization with its own recommended composition. No table, figure or "
                "Pareto front combines the two groups.\n\n")
        for g, cols in PROPERTY_GROUPS.items():
            a, b = best_spec[g]
            f.write(f"- **{g}** ({', '.join(cols)}): **{a} + {b}**, mean LOOCV R2 "
                    f"{best_rows[g]['Mean_R2']:.3f}\n")
        f.write("\nSelecting a single network on the mean R2 over all seven properties had favoured the more "
                "numerous mechanical targets and lowered absorbance accuracy, which motivated the separate "
                "per-group selection.\n\n")
        f.write("### Pareto optimization setup (both groups)\n\n")
        f.write(f"NSGA-II over: {design_vars}; Epoxy_wt is the balance to 100%. Constraints: one magnetic "
                f"phase at most, total filler <= {max_total_filler:g} wt% (highest tested), and every "
                f"candidate within {MAX_DESIGN_DISTANCE_WT} wt% of a tested formulation. Magnetic phases "
                f"searched: {phases} (phases with fewer than {MIN_PHASE_SUPPORT} measured rows are excluded, "
                "because the surrogate only extrapolates for them). Each group is optimized on its own "
                "objectives only:\n\n")
        for g, cols in PARETO_OBJECTIVES.items():
            f.write(f"- **{g}**: {', '.join(cols)} (maximized)\n")
        f.write("\nStorage modulus is not a mechanical objective because it tracks the elastic modulus; loss "
                "modulus is not one because it is a damping measure with no 'higher is better' direction.\n")
        f.write("\n## Discussion (ablation)\n\n")
        f.write(ablation_discussion)
        f.write("\n")

        for g, cols in PROPERTY_GROUPS.items():
            tag = group_tag(g)
            obj_cols = PARETO_OBJECTIVES[g]
            p = pareto[g]
            f.write(f"\n\n# {g} properties ({', '.join(cols)})\n\n")
            f.write(f"Winning configuration: **{best_spec[g][0]} + {best_spec[g][1]}**. Figures: "
                    f"`pytorch_actual_vs_predicted_{tag}.png`, `gp_actual_vs_predicted_{tag}.png`, "
                    f"`overfitting_check_{tag}.png`, `pytorch_addition_impact_{tag}.png`, "
                    f"`pytorch_phase_vs_loading_{tag}.png`, `pareto_front_{tag}.png`, "
                    f"`pytorch_feature_importance_{tag}.png`.\n\n")

            f.write("## Ablation, ranked\n\n")
            f.write(df_to_markdown(ranked_display[ranked_display["Group"] == g].drop(columns="Group")))

            f.write("\n\n## Validation schemes (winning configuration)\n\n")
            f.write("LOOCV is the most optimistic scheme here. The stricter ones are what should be quoted "
                    "for claims about new compositions or untested loadings; Y-randomization must collapse "
                    "to ~0.\n\n")
            f.write(df_to_markdown(scheme_df[["Model", "Scheme", "Folds", f"Mean_R2_{g}"] + cols].round(3)))

            if nested_df is not None:
                f.write("\n\n## Nested CV (selection bias removed)\n\n")
                f.write("The configuration is re-selected inside every outer LOOCV fold, so the nested R2 is "
                        "the unbiased figure to quote for the ablation winner.\n\n")
                f.write(df_to_markdown(nested_df[nested_df["Group"] == g].drop(columns="Group").round(3)))
                f.write("\n\nConfigs picked across outer folds:\n\n")
                f.write(df_to_markdown(pick_counts[pick_counts["Group"] == g].drop(columns="Group")))

            o = overfit[g]
            f.write("\n\n## Overfitting checks\n\n")
            f.write("Training (in-sample) R2 vs. LOOCV R2 -- the gap is the overfitting "
                    "(< 0.10 fine, 0.10-0.25 mild, > 0.25 overfitting):\n\n")
            f.write(df_to_markdown(o["gap"].drop(columns="Group").round(3)))
            f.write(f"\n\nNeural-net held-out loss is lowest at epoch {o['best_epoch']} of {EPOCHS}; "
                    f"final-epoch held-out loss is {o['rise']:.2f}x that minimum "
                    f"({'rises: consider fewer epochs / early stopping' if o['rise'] > 1.2 else 'no late rise'}). "
                    f"Learning curves: `overfitting_learning_curves_{tag}.csv`.\n")

            f.write("\n\n## Gaussian process (LOOCV, calibrated uncertainty)\n\n")
            f.write(df_to_markdown(rows_of(gp_metrics, cols).round(3)))
            if replicates is not None:
                f.write("\n\n## Noise ceiling from replicates\n\n")
                f.write(df_to_markdown(rows_of(noise_ceiling(df, replicates), cols).round(3)))

            f.write("\n\n## Actual vs. predicted (out-of-fold LOOCV)\n\n")
            f.write("Every prediction below came from a model fitted on the other 20 compositions only.\n\n")
            f.write(df_to_markdown(rows_of(loocv_metrics, cols).round(4)))
            for col in cols:
                sub = avp[avp["Target"] == col][["Sample_ID", "Composition", "Actual", "Predicted", "Residual"]]
                f.write(f"\n\n### {col}\n\n")
                f.write(df_to_markdown(sub.round(3)))

            f.write("\n\n## Impact of each addition — measured vs. predicted (per +1 wt%)\n\n")
            f.write(f"Derived from the {len(pairs)} places in the composition matrix where exactly one filler "
                    "changes between two tested formulations, so the effect of that one addition is isolated. "
                    "Real = measured difference; Predicted = difference between the two out-of-fold "
                    "predictions; both normalized to a +1 wt% step. Pairs = the samples each mean rests "
                    "on (sample IDs, base → derived); `pytorch_addition_impact_pairs.csv` lists every "
                    "pair by name.\n\n")
            for col in cols:
                sub = (impact_summary[impact_summary["Target"] == col]
                       .sort_values("Real_per_wt", ascending=False)
                       [["Filler", "N_pairs", "Real_per_wt", "Predicted_per_wt", "Error_per_wt", "Pairs"]])
                f.write(f"\n### {col}\n\n")
                f.write(df_to_markdown(sub.round(4)))
                f.write("\n")

            f.write("\n\n## Magnetic phase comparison at matched CNT/graphene loading\n\n")
            f.write("Swapping one magnetic phase for another changes two columns at once, so these "
                    "comparisons never appear in the additive table above. They are the only way this "
                    "dataset can say whether Fe, FeMnSi or FeNiCo is actually better.\n")
            for col in cols:
                s = phase_long[phase_long["Target"] == col]
                piv = s.pivot_table(index=["CNT_wt", "Graphene_wt"], columns="Phase", values="Actual")
                keep = piv.notna().sum(axis=1) >= 2
                if not keep.any():
                    continue
                # Each cell: measured value and, in brackets, the sample it comes from.
                cell = s.assign(Cell=[f"{v:.2f} (#{i})" for v, i in zip(s["Actual"], s["Sample_ID"])])
                piv_txt = cell.pivot_table(index=["CNT_wt", "Graphene_wt"], columns="Phase",
                                           values="Cell", aggfunc="first").fillna("")
                f.write(f"\n### {col} (measured; #n = sample ID)\n\n")
                f.write(df_to_markdown(piv_txt.loc[piv[keep].index].reset_index()))
                note = detect_phase_ranking_crossover(phase_long, col)
                if note:
                    f.write("\n\n" + note.replace("  ", "") + "\n")
                f.write("\n")

            f.write(f"\n\n## Pareto optimization — {', '.join(obj_cols)}\n\n")
            f.write(f"Neural-net front: {len(p['front'])} non-dominated compositions "
                    f"(`pytorch_pareto_front_{tag}.csv`; all {len(p['pop'])} explored feasible candidates in "
                    f"`pytorch_explored_candidates_{tag}.csv`). Gaussian-process front: "
                    f"{len(p['gp_front'])} compositions (`gp_pareto_front_{tag}.csv`).\n")
            if len(p["front"]) < 5:
                f.write("\nThe neural-net front is small because, under the monotonicity prior, these "
                        "objectives all rise with CNT and graphene and barely conflict inside the tested "
                        "range. This reflects the data (every measured CNT/graphene addition raised every "
                        "property), not a search failure.\n")
            f.write("\n### Recommended composition (NN knee point, predicted)\n\n")
            f.write(md_knee(p["knee"], obj_cols))
            f.write("\n### Gaussian-process knee point (mean ± 1.96 SD)\n\n")
            f.write(md_knee(p["gp_knee"], obj_cols, with_sd=True))
            f.write(f"\n### Top 10 NN Pareto compositions by predicted {obj_cols[0]}\n\n")
            f.write(df_to_markdown(p["top10"].round(3)))
            f.write("\n")

    results_df.to_csv(os.path.join(out_dir, "ablation_results_full.csv"), index=False)

    print(f"\nWrote ablation_results.md (shared setup, then one part per property group) "
          f"and ablation_results_full.csv")
    print(f"All figures + tables in {out_dir}/ -- every figure exists once per group "
          f"({', '.join(group_tag(g) for g in PROPERTY_GROUPS)}):")
    print("  pytorch_actual_vs_predicted_<group>.png, gp_actual_vs_predicted_<group>.png,")
    print("  overfitting_check_<group>.png, pytorch_addition_impact_<group>.png,")
    print("  pytorch_phase_vs_loading_<group>.png, pareto_front_<group>.png,")
    print("  pytorch_feature_importance_<group>.png, pytorch_pareto_front_<group>.csv,")
    print("  gp_pareto_front_<group>.csv, plus the shared per-target CSV tables")
    print(f"Total runtime: {time.time() - t_start:.1f}s "
          f"({len(combos)} configs x {len(PROPERTY_GROUPS)} property groups x {REPEATS} repeats x "
          f"{X.shape[0]} LOOCV folds x {REGULARIZATION['ensemble']} ensemble nets = "
          f"{len(combos) * len(PROPERTY_GROUPS) * REPEATS * X.shape[0] * REGULARIZATION['ensemble']} "
          f"network fits in the ablation alone, plus 1 final full-data retrain and "
          f"{2 * len(PARETO_OBJECTIVES)} NSGA-II runs of 80-pop x 150-gen)")


if __name__ == "__main__":
    main()
