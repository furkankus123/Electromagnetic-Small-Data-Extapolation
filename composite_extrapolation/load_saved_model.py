"""
Loads a saved ensemble (a run's weights/<group>_<pair>/ folder) and predicts new compositions
without retraining.

  py -3.12 load_saved_model.py <weights folder> <Fe|FeMnSi|FeNiCo|none> <CNT wt%> <graphene wt%>
  e.g. py -3.12 load_saved_model.py saved_models/model_0_baseline/weights/electromagnetic_P1 Fe 10 0

In Python:
  from load_saved_model import SavedEnsemble
  ens = SavedEnsemble(folder); mean, sd = ens.predict_composition("Fe", 10.0, 0.0)
The band of a prediction is mean ± 1.96 SD, as in the reports.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")       # units such as kJ/m², °C
_spec = importlib.util.spec_from_file_location("ablation", os.path.join(HERE, "pytorch_ablation_study.py"))
ab = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("ablation", ab)
_spec.loader.exec_module(ab)


class SavedEnsemble:
    def __init__(self, folder: str):
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.targets = self.meta["targets"]
        # one ensemble for all targets, or one per target ("per_property")
        groups = (list(self.meta["per_property"].values()) if self.meta.get("per_property")
                  else [self.meta["members"]])
        self.parts = [[self._load(folder, name, 1 if self.meta.get("per_property") else len(self.targets))
                       for name in names] for names in groups]

    def _load(self, folder, name, n_out):
        d = torch.load(os.path.join(folder, name), map_location=ab.DEVICE, weights_only=False)
        model = ab.ALL_ARCHITECTURES[self.meta["architecture"]](self.meta["n_inputs"], n_out,
                                                                ab.ACTIVATIONS[self.meta["activation"]])
        if d["has_log_var"]:
            model.log_var = nn.Parameter(torch.zeros(n_out))
        model.load_state_dict(d["state_dict"])
        model.to(ab.DEVICE).eval()
        return model, d

    @staticmethod
    def _predict_members(members, X):
        mus, alea = [], []
        for model, d in members:
            xt = torch.tensor((X - d["x_mean"]) / d["x_scale"], dtype=torch.float32, device=ab.DEVICE)
            with torch.no_grad():
                mus.append(model(xt).cpu().numpy() * d["y_scale"] + d["y_mean"])
            if d["has_log_var"]:
                var_s = torch.exp(model.log_var).clamp(min=1e-4).detach().cpu().numpy()
                alea.append(np.tile(var_s * d["y_scale"] ** 2, (len(X), 1)))
            else:
                alea.append(np.zeros_like(mus[-1]))
        mus = np.array(mus)
        var = np.mean(alea, axis=0) + (mus.var(axis=0, ddof=1) if len(mus) > 1 else 0.0)
        return mus.mean(axis=0), np.sqrt(var)

    def predict(self, X_base: np.ndarray):
        """X_base: rows of BASE_INPUT_COLS (epoxy, Fe, FeMnSi, FeNiCo, CNT, graphene in wt%)."""
        X = ab.with_physics_features(np.atleast_2d(np.asarray(X_base, float)))
        out = [self._predict_members(p, X) for p in self.parts]
        mu, sd = np.hstack([o[0] for o in out]), np.hstack([o[1] for o in out])
        r = self.meta.get("ridge")
        if r:                       # network-ridge average; the band is the network part's
            ridge = ((X - np.array(r["x_mean"])) / np.array(r["x_scale"])) @ np.array(r["coef"]).T \
                + np.array(r["intercept"])
            mu = (1 - r["weight"]) * mu + r["weight"] * ridge
            sd = (1 - r["weight"]) * sd
        h = self.meta.get("physics_prior") or self.meta.get("halpin_tsai")
        if h:                       # the networks predict the difference from a physics base curve
            import importlib
            import halpin_tsai
            halpin_tsai.DENSITY.update(h["density"])
            halpin_tsai.FILLERS.update(h["fillers"])
            mod = importlib.import_module(h.get("module", "halpin_tsai"))
            prior = mod.Prior.from_params(h["params"]).predict(np.atleast_2d(np.asarray(X_base, float)))
            mu = mu.copy()
            for k, t in enumerate(h["targets"]):
                mu[:, self.targets.index(t)] += prior[:, k]
        return mu, sd

    def predict_composition(self, phase: str, cnt: float, graphene: float, magnetic_wt: float = 1.0):
        row = dict.fromkeys(ab.BASE_INPUT_COLS, 0.0)
        if phase != "none":
            row[f"{phase}_wt"] = magnetic_wt
        row["CNT_wt"], row["Graphene_wt"] = cnt, graphene
        row["Epoxy_wt"] = 100.0 - sum(v for k, v in row.items() if k != "Epoxy_wt")
        mean, sd = self.predict(np.array([[row[c] for c in ab.BASE_INPUT_COLS]]))
        return mean[0], sd[0]


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    ens = SavedEnsemble(sys.argv[1])
    mean, sd = ens.predict_composition(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    m = ens.meta
    print(f"{m['model']} | {m['group']} | {m['pair']}: {m['architecture']} + {m['activation']}, loss {m['loss']}")
    for t, mu, s in zip(ens.targets, mean, sd):
        print(f"  {ab.pretty(t):24s} {mu:8.2f}  [{mu - 1.96 * s:.2f}, {mu + 1.96 * s:.2f}]")
