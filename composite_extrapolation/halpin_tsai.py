"""
Halpin-Tsai starting point for the moduli (elastic and storage modulus) of the mechanical
models: the network then learns only the deviation from it.

  E_c = E_m * [3/8 * (1 + zeta_L*eta_L*phi) / (1 - eta_L*phi) + 5/8 * (1 + 2*eta_T*phi) / (1 - eta_T*phi)]
  eta = (E_f/E_m - 1) / (E_f/E_m + zeta),   zeta_L = 2*AR (CNT, fibres) or 2*AR/3 (graphene, platelets)

the randomly-oriented Halpin-Tsai form used for CNT/epoxy and graphene/epoxy. CNT and
graphene act one after the other (graphene stiffens the CNT-filled matrix). wt% is converted
to vol% with the densities below.

Real fillers in epoxy never reach their ideal stiffening (agglomeration, waviness, imperfect
load transfer), so the ASPECT RATIOS are not given but FITTED: an effective aspect ratio for
CNT and one for graphene, together with the modulus of the matrix + magnetic phase without
carbon filler (one per magnetic phase). They are fitted on the training samples of every
validation fold only. The filler moduli matter little once they are ~100x the matrix.

Edit FILLERS / DENSITY to your materials' data-sheet values.
"""
import numpy as np

# Literature defaults (replace with your data-sheet values)
DENSITY = {"Epoxy_wt": 1.20, "Fe_wt": 7.87, "FeMnSi_wt": 7.40, "FeNiCo_wt": 8.36,
           "CNT_wt": 1.80, "Graphene_wt": 2.20}                      # g/cm3
FILLERS = {"CNT_wt": {"E_GPa": 1000.0, "shape": "fibre"},          # multi-walled CNT
           "Graphene_wt": {"E_GPa": 1000.0, "shape": "platelet"}}  # graphene nanoplatelets
AR_GRID = np.logspace(0, 3.5, 36)                                 # effective aspect ratio 1 ... ~3000
BASE_COLS = ["Epoxy_wt", "Fe_wt", "FeMnSi_wt", "FeNiCo_wt", "CNT_wt", "Graphene_wt"]
MODULI = ["ElasticModulus_GPa", "StorageModulus_GPa"]
PHASES = ["Fe_wt", "FeMnSi_wt", "FeNiCo_wt"]


def volume_fractions(Xb):
    """Xb: rows of BASE_COLS in wt% -> the same columns in volume fractions."""
    v = Xb / np.array([DENSITY[c] for c in BASE_COLS])
    return v / v.sum(axis=1, keepdims=True)


def _ratio(phi, ar, Ef, Em, shape):
    """E_composite / E_matrix for one filler."""
    zeta_l = 2.0 * ar if shape == "fibre" else 2.0 * ar / 3.0
    r = Ef / Em
    eta_l, eta_t = (r - 1) / (r + zeta_l), (r - 1) / (r + 2.0)
    return 3 / 8 * (1 + zeta_l * eta_l * phi) / (1 - eta_l * phi) + 5 / 8 * (1 + 2 * eta_t * phi) / (1 - eta_t * phi)


def phase_of(Xb):
    """Index of the magnetic phase per row (0 Fe, 1 FeMnSi, 2 FeNiCo, 3 none)."""
    mag = Xb[:, 1:4]
    return np.where(mag.sum(axis=1) > 0, mag.argmax(axis=1), 3)


class HalpinTsaiPrior:
    """Fitted per modulus: effective CNT and graphene aspect ratios and the modulus without carbon
    filler for each magnetic phase. predict() gives the Halpin-Tsai modulus of any composition."""

    def fit(self, Xb, Y):
        """Xb: (n, 6) wt% in BASE_COLS order; Y: (n, k) the k moduli (MODULI order)."""
        phi = volume_fractions(Xb)
        ph = phase_of(Xb)
        self.params = []
        for k in range(Y.shape[1]):
            y = Y[:, k]
            em = float(np.median(y[(Xb[:, 4] + Xb[:, 5]) == 0])) if np.any((Xb[:, 4] + Xb[:, 5]) == 0) \
                else float(y.min())
            best = None
            for ar_c in AR_GRID:
                rc = _ratio(phi[:, 4], ar_c, FILLERS["CNT_wt"]["E_GPa"], em, "fibre")
                for ar_g in AR_GRID:
                    rr = rc * _ratio(phi[:, 5], ar_g, FILLERS["Graphene_wt"]["E_GPa"], em, "platelet")
                    lb = np.log(y / rr)
                    base = np.array([lb[ph == p].mean() if np.any(ph == p) else np.nan for p in range(4)])
                    base[np.isnan(base)] = np.nanmean(base)       # a phase not in these samples
                    sse = float(np.sum((lb - base[ph]) ** 2))
                    if best is None or sse < best[0]:
                        best = (sse, ar_c, ar_g, base, em)
            _, ar_c, ar_g, base, em = best
            self.params.append({"ar_cnt": float(ar_c), "ar_graphene": float(ar_g), "em_GPa": em,
                                "base_GPa": [float(np.exp(b)) for b in base]})
        return self

    def predict(self, Xb):
        phi = volume_fractions(Xb)
        ph = phase_of(Xb)
        out = []
        for p in self.params:
            r = (_ratio(phi[:, 4], p["ar_cnt"], FILLERS["CNT_wt"]["E_GPa"], p["em_GPa"], "fibre")
                 * _ratio(phi[:, 5], p["ar_graphene"], FILLERS["Graphene_wt"]["E_GPa"], p["em_GPa"], "platelet"))
            out.append(np.array(p["base_GPa"])[ph] * r)
        return np.column_stack(out)

    @classmethod
    def from_params(cls, params):
        o = cls()
        o.params = params
        return o


TARGETS = MODULI
Prior = HalpinTsaiPrior
