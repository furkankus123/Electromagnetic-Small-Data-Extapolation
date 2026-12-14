"""
Percolation-shaped starting point for the electromagnetic properties (absorbance, S21): the
network then learns only the deviation from it.

Shielding in dB grows with the logarithm of the conductivity, and above the percolation
threshold the conductivity grows as a power of (phi - phi_c). Together:

  y = b_phase + A * log(1 + max(phi - phi_c, 0) / phi_s),   phi = phi_CNT + w * phi_graphene

phi = conductive volume fraction (wt% converted with the densities of halpin_tsai.py), w = how
effective graphene is relative to CNT, phi_c = percolation threshold, phi_s = scale. The data
show that the jump needs BOTH a magnetic phase and a carbon filler (Fe alone ~1 dB, CNT +
graphene without a magnetic phase ~3 dB, both ~25 dB), so the height A is fitted separately for
samples with and without a magnetic phase; b_phase is the level without carbon filler for each
magnetic phase. phi_c, phi_s and w are chosen on a grid, A and b by least squares, on the
training samples of every validation fold only.
"""
import numpy as np

from halpin_tsai import BASE_COLS, volume_fractions, phase_of

TARGETS = ["Absorbance_dB", "Attenuation_S21_dB"]
PHI_C_GRID = np.array([0.0, 0.0005, 0.001, 0.002, 0.003, 0.004])     # 0 ... 0.4 vol%
PHI_S_GRID = np.logspace(-6, -1.5, 19)
W_GRID = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
RIDGE = 1e-3                                                         # keeps sparse phases well-posed


def _design(phi_c_cnt, phi_g, ph, phi_c, phi_s, w):
    L = np.log1p(np.maximum(phi_c_cnt + w * phi_g - phi_c, 0.0) / phi_s)
    mag = (ph < 3).astype(float)
    cols = [(ph == p).astype(float) for p in range(4)] + [L * mag, L * (1 - mag)]
    return np.column_stack(cols)


class PercolationPrior:
    def fit(self, Xb, Y):
        phi = volume_fractions(Xb)
        ph = phase_of(Xb)
        self.params = []
        for k in range(Y.shape[1]):
            y = Y[:, k]
            best = None
            for phi_c in PHI_C_GRID:
                for phi_s in PHI_S_GRID:
                    for w in W_GRID:
                        D = _design(phi[:, 4], phi[:, 5], ph, phi_c, phi_s, w)
                        coef = np.linalg.solve(D.T @ D + RIDGE * np.eye(D.shape[1]), D.T @ y)
                        sse = float(np.sum((D @ coef - y) ** 2))
                        if best is None or sse < best[0]:
                            best = (sse, phi_c, phi_s, w, coef)
            _, phi_c, phi_s, w, coef = best
            self.params.append({"phi_c": float(phi_c), "phi_s": float(phi_s), "w_graphene": float(w),
                                "level_without_carbon": [float(c) for c in coef[:4]],
                                "height_with_magnetic": float(coef[4]), "height_without_magnetic": float(coef[5])})
        return self

    def predict(self, Xb):
        phi = volume_fractions(Xb)
        ph = phase_of(Xb)
        out = []
        for p in self.params:
            D = _design(phi[:, 4], phi[:, 5], ph, p["phi_c"], p["phi_s"], p["w_graphene"])
            coef = np.array(p["level_without_carbon"] + [p["height_with_magnetic"], p["height_without_magnetic"]])
            out.append(D @ coef)
        return np.column_stack(out)

    @classmethod
    def from_params(cls, params):
        o = cls()
        o.params = params
        return o


Prior = PercolationPrior
