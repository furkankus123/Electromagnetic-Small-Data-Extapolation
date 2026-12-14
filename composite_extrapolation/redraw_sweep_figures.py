"""Redraws the 0-10 wt% sweep figures of a finished extrapolation run from its saved
predictions (no retraining). Usage: py -3.12 redraw_sweep_figures.py run_<timestamp>"""
import os
import sys

import pandas as pd

import extrapolation_study as es

ab = es.ab
run = os.path.join(es.HERE, "results_extrapolation", sys.argv[1])
df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
df["Phase"] = df.apply(ab.phase_of_row, axis=1)
ids = ab.sample_id_map(df)
sweeps = pd.read_csv(os.path.join(run, "predictions_one_filler_at_a_time.csv"))
steps = pd.read_csv(os.path.join(run, f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv"))
best = es.best_compositions(steps, ["Series", "Phase", "Loading_wt", "CNT_wt", "Graphene_wt"])
for g, cols in ab.PROPERTY_GROUPS.items():
    for mode in es.MONO_MODES:
        for kind in ("cnt", "graphene"):
            es.fig_sweeps(sweeps, df, ids, cols, g, mode, kind, run, best[(mode, g)]["knee"])
print("redrawn in", run)
