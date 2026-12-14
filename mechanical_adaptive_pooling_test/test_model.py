"""Standalone CPU validation and composition prediction for the thesis model."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
PHASES = ["Fe", "FeMnSi", "FeNiCo"]
METALS = [p + "_wt" for p in PHASES]
TARGETS = ["ElasticModulus_GPa", "ImpactEnergy_kJm2", "StorageModulus_GPa",
           "LossModulus_MPa", "Tg_C"]


def features(frame):
    phase = frame[METALS].to_numpy(float)
    c, g = frame.CNT_wt.to_numpy(float), frame.Graphene_wt.to_numpy(float)
    total, both = c + g, (c > 0) & (g > 0)
    linear = np.column_stack([phase, total, c-g, total[:, None]*phase, total*both,
                              c > 0, g > 0, both])
    extended = np.column_stack([linear, phase*(total > 0)[:, None], np.log1p(c), np.log1p(g)])
    return linear, extended


class ThesisStudy:
    def __init__(self, frame):
        self.x = features(frame)
        self.y = frame[TARGETS].to_numpy(float)
        self.loading = frame[["CNT_wt", "Graphene_wt"]].max(axis=1).to_numpy()
        self.total = (frame.CNT_wt + frame.Graphene_wt).to_numpy()
        self.eligible = (frame[METALS].sum(axis=1).to_numpy() > 0) & (self.total > 0)
        self.series = []
        for phase, swept, level in [(p, "CNT_wt", 0) for p in PHASES] + [
                ("Fe", "Graphene_wt", 0), ("Fe", "Graphene_wt", 1)]:
            other = "Graphene_wt" if swept == "CNT_wt" else "CNT_wt"
            series = frame[(frame[phase+"_wt"] == 1) & (frame[other] == level)]
            self.series.append(series.sort_values(swept).index.to_numpy())

    def folds(self, pool):
        loo = [(np.setdiff1d(pool, [i]), [i]) for i in pool[self.eligible[pool]]]
        lower = pool[self.loading[pool] <= 4]
        five = pool[self.loading[pool] == 5]
        forward_a = [(lower, five)] if len(lower) and len(five) else []
        forward_b = []
        for group in self.series:
            ids = group[np.isin(group, pool)]
            for j in range(1, len(ids)):
                if self.total[ids[j-1]] > self.total[group[0]]:
                    forward_b.append((np.setdiff1d(pool, ids[j:]), [ids[j]]))
        return {"LOO": loo, "Forward_A": forward_a, "Forward_B": forward_b}

    def fit(self, pool):
        folds = self.folds(pool)
        sd = self.y[pool[self.eligible[pool]]].std(axis=0)
        best = np.inf
        for index, x in enumerate(self.x):
            for alpha in (0.1, 1., 10.):
                loss = 0.
                for name, weight in [("LOO", .5), ("Forward_A", .25), ("Forward_B", .25)]:
                    n = sum(len(te) for _, te in folds[name])
                    for tr, te in folds[name]:
                        pred = Ridge(alpha=alpha).fit(x[tr], self.y[tr]).predict(x[te])
                        loss += weight/n * np.mean(((pred-self.y[te])/sd)**2, axis=1).sum()
                if loss < best:
                    best, chosen, penalty = loss, index, alpha
        model = Ridge(alpha=penalty).fit(self.x[chosen][pool], self.y[pool])
        return model, chosen

    def validate(self, frame):
        pool = np.flatnonzero(self.loading < 7)
        test = np.flatnonzero(self.loading >= 7)
        folds = self.folds(pool)
        folds["Test"] = [(pool, test)]
        rows, scores = [], {}
        for name, pairs in folds.items():
            errors = []
            for tr, te in pairs:
                model, index = self.fit(tr)
                pred = model.predict(self.x[index][te])
                errors.extend(pred - self.y[te])
                for j, i in enumerate(te):
                    for k, prop in enumerate(TARGETS):
                        rows.append((name, i+1, frame.Composition.iloc[i], prop, self.y[i,k],
                                     pred[j,k], index, model.alpha))
            scale = self.y if name == "Test" else self.y[pool[self.eligible[pool]]]
            scores[name] = np.mean(np.sqrt(np.mean(np.square(errors), axis=0))/scale.std(axis=0))
        for key in ("A", "B"):
            scores["Scheme_"+key] = .5*(scores["LOO"] + scores["Forward_"+key])
        scores["Selection"] = .5*(scores["Scheme_A"] + scores["Scheme_B"])
        columns = ["Split", "Sample_ID", "Composition", "Property", "Measured", "Predicted",
                   "Feature_design", "Ridge_alpha"]
        return pd.DataFrame(rows, columns=columns), pd.Series(scores, name="nRMSE")


def read_compositions():
    frame = pd.read_csv(HERE/"compositions_to_test.csv")
    if frame.empty or not {"Phase", "CNT_wt", "Graphene_wt"} <= set(frame.columns):
        raise ValueError("Enter at least one composition with Phase, CNT_wt and Graphene_wt.")
    if not frame.Phase.isin(PHASES).all():
        raise ValueError("Phase must be Fe, FeMnSi or FeNiCo (1 wt%).")
    for key in ["CNT_wt", "Graphene_wt"]:
        frame[key] = pd.to_numeric(frame[key])
        if not frame[key].between(0, 10).all():
            raise ValueError(f"{key} must be a number between 0 and 10 wt%.")
    for p in PHASES:
        frame[p+"_wt"] = (frame.Phase == p).astype(float)
    frame["Epoxy_wt"] = 99-frame.CNT_wt-frame.Graphene_wt
    return frame


def label_input(row, samples):
    phase = samples.loc[samples[row.Phase+"_wt"] == 1]
    hit = phase[(phase.CNT_wt == row.CNT_wt) & (phase.Graphene_wt == row.Graphene_wt)]
    if len(hit):
        return f"Fitted composition, thesis sample #{hit.index[0]+1}"
    for swept, fixed in [("CNT_wt","Graphene_wt"), ("Graphene_wt","CNT_wt")]:
        levels = phase.loc[phase[fixed] == row[fixed], swept]
        if levels.min() < row[swept] < levels.max():
            return "Interpolated on a measured series"
    return "Extrapolated or outside a measured series"


def main():
    samples = pd.read_csv(HERE/"thesis_samples.csv")
    requests = read_compositions()
    study = ThesisStudy(samples)
    validation, scores = study.validate(samples)
    # Compare against the original run before producing a successful result.
    reference = pd.read_csv(HERE/"reference_scores.csv", index_col="Metric").nRMSE
    np.testing.assert_allclose(scores.loc[reference.index], reference, rtol=1e-7)
    model, index = study.fit(np.arange(len(samples)))
    saved = json.loads((HERE/"mechanical_model.json").read_text(encoding="utf8"))
    if saved["targets"] != TARGETS or saved["ridge_alpha"] != model.alpha:
        raise ValueError("Refitted model differs from the packaged model.")
    np.testing.assert_allclose(model.coef_, saved["coefficients"], atol=1e-8)
    np.testing.assert_allclose(model.intercept_, saved["intercept"], atol=1e-8)

    request_x = features(requests)[index]
    pred = request_x @ np.array(saved["coefficients"]).T + saved["intercept"]
    np.testing.assert_allclose(pred, model.predict(request_x))
    requests["Prediction_context"] = requests.apply(label_input, axis=1, samples=samples)
    for k, prop in enumerate(TARGETS):
        requests[prop] = pred[:, k]
    folder = HERE/"results"/datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S_%f")
    folder.mkdir(parents=True)
    scores.rename_axis("Metric").to_csv(folder/"validation_scores.csv")
    validation.to_csv(folder/"held_out_predictions.csv", index=False)
    requests.to_csv(folder/"composition_predictions.csv", index=False)
    print("Reference scores and fitted coefficients verified.")
    print(scores.round(4).to_string())
    print("Results:", folder)


if __name__ == "__main__":
    main()
