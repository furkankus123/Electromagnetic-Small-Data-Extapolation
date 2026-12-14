# Ridge + DFT modulus: mechanical properties (exploratory)

Ridge regression on the composition features plus the DFT modulus. Compositions without a DFT simulation get a DFT value from a straight line through their series (dft_extension.png); the 7 wt% test samples get it from the samples <= 6 wt% only. Exploratory: proposed after the 7 wt% results were seen.

| | Ridge + DFT | Ridge (composition only) |
| --- | --- | --- |
| Validation score, Scheme A | 1.376 | 1.242 |
| Validation score, Scheme B | 0.588 | 0.754 |
| LOOCV R² (target-like) | 0.736 | 0.584 |
| TEST nRMSE (7 wt%) | 0.533 | 0.652 |
| 95 % band coverage on the test | 1.00 | — |

Test mean absolute error: Elastic modulus (GPa) 0.09, Impact energy (kJ/m²) 2.41, Storage modulus (GPa) 0.16, Loss modulus (MPa) 12.17, Tg (°C) 4.41.

Best extrapolated composition (7–10 wt%): **Epoxy-1Fe-1CNT-10Graphene** — Elastic modulus (GPa) 4.84 [4.31, 5.38], Impact energy (kJ/m²) 62.09 [57.31, 66.88], Tg (°C) 76.18 [68.84, 83.51].

![DFT extension](dft_extension.png)

