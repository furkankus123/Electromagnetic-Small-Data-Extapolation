"""
The model versions of the extrapolation study. Each new model adds ONE fix to the one
before it, so the effect of every fix can be read off model by model.

  selection        "combined_7wt" -- selection score = mean(LOOCV over all 21, 7 wt% forward split);
                                     the 7 wt% samples are used for selection AND reported as test.
                   "independent"  -- the 4 samples at 7 wt% are a TEST set never used for selection.
                                     Validation = LOOCV over the 17 samples <= 6 wt% plus an inner
                                     forward split (train <= 4 wt%, validate on the 5 wt% samples);
                                     selection score = mean of those two. Test = train on the 17,
                                     predict the 7 wt% samples, reported once.
  validation_set   "all"          -- LOOCV error over every validation sample.
                   "target_like"  -- LOOCV error only over samples like the ones being predicted
                                     (magnetic phase + CNT and/or graphene), normalized by THEIR
                                     standard deviation; the samples without carbon filler or without
                                     magnetic phase no longer inflate R2.
  huber_delta      Huber transition point in standardized units (1.0 = acts as MSE/2 here).
  seeds            training repeats with different seeds; scores are averaged and their SD reported.
  reuse_stage1_from  model whose stage 1 is identical (same selection, validation and seeds; stage 1
                   uses MSE, so the Huber delta does not affect it) -- reused to save time.
"""

MODEL_CONFIGS = {
    "model_0_baseline": {
        "selection": "combined_7wt", "validation_set": "all", "huber_delta": 1.0, "seeds": 1,
        "fix": "Baseline (the version of 2026-10-14).",
    },
    "model_1_independent_test": {
        "selection": "independent", "validation_set": "all", "huber_delta": 1.0, "seeds": 1,
        "fix": "Fix 1: the 7 wt% samples are an untouched test set; selection uses LOOCV on the 17 "
               "samples <= 6 wt% plus an inner forward split (<= 4 wt% -> 5 wt%).",
    },
    "model_2_target_like_validation": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 1.0, "seeds": 1,
        "fix": "Fix 2: + validation error only on samples like the predicted ones (magnetic phase + "
               "CNT/graphene); per-sample validation predictions saved.",
    },
    "model_3_huber_delta_0.3": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 1,
        "reuse_stage1_from": "model_2_target_like_validation",
        "fix": "Fix 3: + Huber delta 0.3 instead of 1.0, so Huber really limits large errors.",
    },
    "model_4_three_seeds": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "fix": "Fix 4: + every score averaged over 3 training seeds, with its SD.",
        "extra_ranks": {"Electromagnetic": [3]},     # final networks of the 3rd-best pair too (article)
    },
    # ---- Mechanical only: three ways to improve it; electromagnetic stays as in model 4 ----
    # Same validation scheme as model 4. Loss fixed to MSE (chosen by every honestly selected
    # model), so the search is the 7 activations.
    "model_5_mech_linear_skip": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Mechanical"], "losses": ["MSE"], "architectures": "linear_skip",
        "fix": "Mechanical only: every architecture gets a direct linear path from inputs to outputs "
               "(y = linear(x) + network(x)), so beyond the data the trend continues as in ridge regression.",
    },
    "model_6_mech_per_property": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Mechanical"], "losses": ["MSE"], "per_property": True,
        "reuse_stage1_from": "model_4_three_seeds",
        "fix": "Mechanical only: one network per mechanical property instead of one for all five "
               "(architecture as chosen in model 4).",
    },
    "model_7_mech_ridge_average": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Mechanical"], "losses": ["MSE"], "ridge_blend": 0.5,
        "reuse_stage1_from": "model_4_three_seeds",
        "fix": "Mechanical only: every prediction = 50 % network + 50 % ridge regression (weights fixed "
               "in advance), in validation, test and the final model.",
    },
    # ---- designed AFTER the 7 wt% test errors were seen: its test is exploratory, not independent ----
    "model_8_mech_halpin_tsai": {
        "selection": "independent", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Mechanical"], "losses": ["MSE"], "architectures": "linear_skip",
        "halpin_tsai": True, "reuse_stage1_from": "model_5_mech_linear_skip",
        "exploratory_test": True,
        "fix": "Mechanical only: model 5 (linear path + network) with a Halpin-Tsai starting point for elastic "
               "and storage modulus; the network learns only the difference from it (effective CNT and graphene "
               "aspect ratios fitted on the training samples). Designed after the 7 wt% test was seen, so its "
               "test result is exploratory.",
    },
    # ---- Series-wise forward validation (2026-10-22) ----
    # Validation = LOOCV on the target-like samples <= 6 wt% + the NEXT LOADING STEP OF EVERY SERIES:
    # each of 8 samples (#3, #6, #16, #20 at 5 wt%; #10-#13 along Fe + 1 CNT + graphene) is predicted by
    # a model trained without it and without the higher-loading samples of its own series (the other
    # series keep theirs). The 7 wt% samples stay an untouched test set.
    "model_9_em_series_forward": {
        "selection": "series_forward", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Electromagnetic"], "losses": ["MSE"],
        "fix": "Electromagnetic networks re-selected with series-wise forward validation.",
    },
    "model_10_em_percolation": {
        "selection": "series_forward", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Electromagnetic"], "losses": ["MSE"], "physics_prior": "percolation",
        "reuse_stage1_from": "model_9_em_series_forward", "exploratory_test": True,
        "fix": "Model 9 + percolation base curve for absorbance and S21 (the network learns the difference). "
               "Proposed after the 7 wt% results were seen: test exploratory.",
    },
    "model_11_mech_series_forward": {
        "selection": "series_forward", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Mechanical"], "losses": ["MSE"], "architectures": "linear_skip",
        "fix": "Mechanical linear path + network (as model 5) re-selected with series-wise forward validation.",
    },
    "model_12_mech_halpin_tsai": {
        "selection": "series_forward", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 3,
        "groups": ["Mechanical"], "losses": ["MSE"], "architectures": "linear_skip",
        "physics_prior": "halpin_tsai", "reuse_stage1_from": "model_11_mech_series_forward",
        "exploratory_test": True,
        "fix": "Model 11 + Halpin-Tsai base curve for elastic and storage modulus. Proposed after the 7 wt% "
               "results were seen: test exploratory.",
    },
    "model_13_gp_physics": {
        "selection": "series_forward", "validation_set": "target_like", "huber_delta": 0.3, "seeds": 1,
        "script": "gp_physics.py", "exploratory_test": True,
        "fix": "Gaussian process on the physics base curve (percolation for absorbance/S21, Halpin-Tsai for "
               "the moduli, linear for impact energy, loss modulus and Tg), with uncertainty including the "
               "fitted physics parameters (bootstrap); compared with a plain Gaussian process.",
    },
}
DEFAULT_MODEL = "model_0_baseline"
ARTICLE = {"Electromagnetic": [("model_4_three_seeds", 1), ("model_4_three_seeds", 2), ("model_4_three_seeds", 3)],
           # a progression: plain network -> + linear path -> + Halpin-Tsai base curve (all model-4 validation)
           "Mechanical": [("model_4_three_seeds", 1), ("model_5_mech_linear_skip", 1),
                          ("model_8_mech_halpin_tsai", 1)]}
