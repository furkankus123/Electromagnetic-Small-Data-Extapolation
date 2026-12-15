# When Validation Misleads Extrapolation: Physics-Structured Surrogates for Small-Data Epoxy–Carbon–Magnetic Nanocomposites

Code and data for the ICMLT 2027 paper (F. Kuş, Z. Kuş, İ. Mutlu). Twenty-one epoxy composites with 1 wt% Fe, FeMnSi or FeNiCo
and 0–7 wt% single-walled carbon nanotubes (CNT) and graphene. Models are trained on the 17 samples
at ≤6 wt% carbon and tested on the four 7 wt% samples (#4, #7, #17, #21). Electromagnetic (EM) and
mechanical properties are modelled and scored separately.

## Data

`composite_extrapolation/composite_dataset_extended.csv`: one row per sample.

| Column | Meaning |
|---|---|
| `Epoxy_wt`, `Fe_wt`, `FeMnSi_wt`, `FeNiCo_wt`, `CNT_wt`, `Graphene_wt` | composition, wt% |
| `DFT_Modulus_GPa`, `MD_Modulus_GPa` | simulated elastic modulus (CASTEP DFT; LAMMPS MD) |
| `Absorbance_dB`, `Attenuation_S21_dB` | EM targets, relative to the empty waveguide, dB |
| `ElasticModulus_GPa`, `ImpactEnergy_kJm2`, `StorageModulus_GPa`, `LossModulus_MPa`, `Tg_C` | mechanical targets |

Each composition was measured once. The EM values were measured with a NanoVNA-F (50 kHz–900 MHz) in a
WR-90 waveguide fixture, below its TE10 cutoff, so they are fixture-specific relative attenuations,
not standard shielding effectiveness. Copies or subsets of this table sit in the other folders that need it.

## What reproduces what

| Paper item | Script | Hardware / time |
|---|---|---|
| E1–E3 networks, M1, ridge (Scheme A selection) | `composite_extrapolation/extrapolation_study.py` with `EXTRAP_MODEL=model_4_three_seeds` | GPU, about 4 h |
| M2 linear path + network | same, `EXTRAP_MODEL=model_5_mech_linear_skip` | GPU |
| M3 Halpin–Tsai + network | same, `EXTRAP_MODEL=model_8_mech_halpin_tsai` | GPU |
| Gaussian process, percolation curve | same, `EXTRAP_MODEL=model_13_gp_physics` (runs `gp_physics.py`) | needs PyTorch installed |
| Series-wise forward validation (Scheme B) | `model_9`–`model_13`, then `series_forward_report.py` | GPU |
| M4 ridge + DFT input | `composite_extrapolation/dft_multifidelity.py` | CPU, seconds |
| M5 pooled-loading ridge | `mechanical_adaptive_pooling_test/test_model.py` | CPU, seconds |
| Nested multiplicative (mechanical) and two-regime (EM) models | `fair_nested_check_2026_11_26/fair_nested_check.py` | CPU, about 6 min |
| 17-family screen (51 variants), Fig. 3 | `paper_analysis/analysis/screen_17_families.py` | CPU, minutes |
| Bootstrap intervals, paired win-shares, rank correlations | `paper_analysis/analysis/test_uncertainty.py` | CPU, minutes |
| Figures 1 and 3 | `paper_analysis/make_figures.py` | CPU, seconds |
| Figure 2 (M1–M4 curves along Fe + 1 wt% CNT + graphene) | `paper_analysis/make_fig2.py` | CPU, seconds |

`composite_extrapolation/model_configs.py` lists every model version and its settings.
`run_queue.py` (or `run_pipeline.bat` on Windows) runs all versions in sequence and resumes after an
interruption. `EXTRAP_QUICK=1` runs a fast smoke test.

The saved test predictions and the 0–10 wt% prediction curves (M1–M4) of the trained models are included under
`composite_extrapolation/results_extrapolation/`, so the uncertainty analysis and the figures run
without retraining.

## Quick start (no GPU)

```bash
pip install -r requirements.txt
cd paper_analysis/analysis
python test_uncertainty.py        # writes test_score_intervals.csv, paired_comparisons.csv, rank_correlations.csv
python screen_17_families.py      # writes screen_17_families.csv
cd ..
python make_figures.py            # writes figures/ (Figs. 1, 3)
python make_fig2.py               # writes figures/fig_mech_curves.png (Fig. 2)
```

The network study needs PyTorch (see `requirements.txt`); it was run with Python 3.12, PyTorch 2.6
(CUDA 12.4) and scikit-learn 1.9 on one RTX 4070. All seeds derive from a master seed of 42, so a rerun
gives the same numbers. The CPU analyses were run with Python 3.13.

## Layout

```
composite_extrapolation/          network study, physics models (Halpin–Tsai, percolation, GP), M4
  results_extrapolation/          saved test predictions used by the analysis
composite_full_model_2026_11_25/  multiplicative and two-regime model definitions
fair_nested_check_2026_11_26/     nested re-selection of those models on a pre-declared grid
mechanical_adaptive_pooling_test/ M5 pooled-loading ridge
paper_analysis/                   uncertainty analysis, 17-family screen, figures
```

## License

MIT (see `LICENSE`).
