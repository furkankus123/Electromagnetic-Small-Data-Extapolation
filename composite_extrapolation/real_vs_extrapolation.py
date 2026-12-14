"""
Real data vs. extrapolation, kept apart and then compared -- per property group
(electromagnetic and mechanical never share a figure, a Pareto front or a best pick).

  1. Real data      : the 21 measured samples (0-7 wt%). Best composition = knee point of
                      the measured non-dominated samples.
  2. Extrapolation  : the model's predictions for 7-10 wt% in 0.5 wt% steps (each step its
                      own composition), excluding compositions that were actually tested.
                      Best composition = knee point of the predicted non-dominated candidates.
  3. Comparison     : the two best compositions side by side -- measured value vs. predicted
                      value [95 % band], the change, and the model's own extrapolation error
                      on the forward split (trained on <= 6 wt%, predicting the 7 wt% samples).

No retraining: reads a finished extrapolation_study.py run.
Usage: py -3.12 real_vs_extrapolation.py [run_<timestamp>]   (default: the newest run)
Writes into <run>/real_vs_extrapolation/: 3 figures per group, CSV tables, a report.
"""
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import extrapolation_study as es

ab = es.ab
RESULTS = os.path.join(es.HERE, "results_extrapolation")
MODELS = ["P1", "P2"]                       # the two best activation x loss pairs of each group
COLOR_REAL = "#2a7f8f"                      # measured / real data
COLOR_EXTRAP = "#d6872b"                    # extrapolated / predicted
COLOR_GRAY = "0.72"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load(run):
    df, _ = ab.load_dataset(os.path.join(es.HERE, ab.DATA_FILE))
    df["Phase"] = df.apply(ab.phase_of_row, axis=1)
    ids = ab.sample_id_map(df)
    df["Sample_ID"] = df["Composition"].map(ids)
    steps = pd.read_csv(os.path.join(run, f"predictions_7_to_10_every_{es.EXTRAP_STEP_WT:g}wt.csv"))
    curves = pd.read_csv(os.path.join(run, "predictions_0_to_10_curves.csv"))
    fwd = pd.read_csv(os.path.join(run, "forward_split_predictions.csv"))
    return df, ids, steps, curves, fwd


def series_of(phase, cnt, graphene):
    """Which one-additive series a composition lies on (None if on none)."""
    for sid, ph, swept, other in es.SERIES:
        o = graphene if swept == "CNT_wt" else cnt
        if ph == phase and np.isclose(o, other):
            return sid, swept
    return None, None


def best_real(df, g):
    obj = ab.PARETO_OBJECTIVES[g]
    keep = es.non_dominated(df[obj].values)
    front = df[keep].reset_index(drop=True)
    knee = ab.select_knee_point(front, obj)
    return {"objectives": obj, "candidates": df, "front": front, "knee": knee, "nondominated": keep}


def best_extrap(steps, g, model):
    """Predicted candidates 7-10 wt% (tested compositions removed), knee of their front."""
    untested = steps[steps["Distance_to_tested_wt"] > 1e-9]
    key = ["Series", "Phase", "Loading_wt", "CNT_wt", "Graphene_wt"]
    b = es.best_compositions(untested, key, [model])[(model, g)]
    b["nondominated"] = es.non_dominated(b["candidates"][b["objectives"]].values)
    return b


def forward_error(fwd, g, model_label, col):
    """Mean absolute error of the model on the forward split (7 wt% samples, trained on <= 6 wt%)."""
    q = fwd[(fwd["Group"] == g) & (fwd["Model"] == model_label) & (fwd["Target"] == col)]
    return float(np.mean(np.abs(q["Predicted"] - q["Measured"]))), sorted(q["Sample_ID"].unique())


def model_label(steps, g, mid):
    return steps[(steps["Group"] == g) & (steps["Model"] == mid)]["Model_label"].iloc[0]


def predicted_at(steps_or_curves, g, mid, series, loading, col):
    q = steps_or_curves[(steps_or_curves["Group"] == g) & (steps_or_curves["Model"] == mid)
                        & (steps_or_curves["Series"] == series) & (steps_or_curves["Target"] == col)]
    return q.iloc[(q["Loading_wt"] - loading).abs().argmin()]


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def objective_pairs(obj):
    return [(obj[i], obj[j]) for i in range(len(obj)) for j in range(i + 1, len(obj))]


def finish(fig, handles, labels, title, note, ncol=3):
    es._finish(fig, handles, labels, title, note, ncol=ncol)


def values_text(knee, cols, band=False):
    """'Elastic modulus 4.50 GPa, Tg 65.00 °C' (with [95 %] bands for predictions)."""
    out = []
    for c in cols:
        unit = ab.pretty(c).split(" (")[1].rstrip(")")
        v = f"{knee[c]:.2f}" + (f" [{knee[c + '_lo']:.2f}, {knee[c + '_hi']:.2f}]" if band else "")
        out.append(f"{ab.short(c)} {v} {unit}")
    return ", ".join(out)


def star_value_text(knee, cols, fmt_lo_hi=False):
    lines = []
    for c in cols:
        if fmt_lo_hi:
            lines.append(f"{ab.short(c)}: {knee[c]:.2f} [{knee[c + '_lo']:.2f}, {knee[c + '_hi']:.2f}]")
        else:
            lines.append(f"{ab.short(c)}: {knee[c]:g}")
    return "\n".join(lines)


def boxed(ax, text, loc="lower right", color="black"):
    x, ha = (0.98, "right") if "right" in loc else (0.02, "left")
    y, va = (0.03, "bottom") if "lower" in loc else (0.97, "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7.2, color=color,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=0.8, alpha=0.92), zorder=8)


def corner_away_from(ax, x, y):
    """The lower corner farther from (x, y) in axes coordinates."""
    px, _ = ax.transAxes.inverted().transform(ax.transData.transform((x, y)))
    return "lower left" if px > 0.5 else "lower right"


# ---------------------------------------------------------------------------
# Figure 1 -- real data only
# ---------------------------------------------------------------------------

def fig_real(df, ids, g, best, out_dir):
    obj, knee = best["objectives"], best["knee"]
    pairs = objective_pairs(obj)
    fig, axes, key_ax = ab._panels_with_key(len(pairs), panel_w=4.6, panel_h=5.2, key_w=3.2)
    nd = best["nondominated"]
    for ax, (cx, cy) in zip(axes, pairs):
        ax.scatter(df.loc[~nd, cx], df.loc[~nd, cy], s=34, color=COLOR_GRAY, edgecolor="0.35", lw=0.5,
                   zorder=3, label="Measured sample (dominated)")
        ax.scatter(df.loc[nd, cx], df.loc[nd, cy], s=48, color=COLOR_REAL, edgecolor="black", lw=0.7,
                   zorder=4, label="Measured sample, non-dominated")
        ax.scatter([knee[cx]], [knee[cy]], marker="*", s=420, color=COLOR_REAL, edgecolor="black", lw=0.9,
                   zorder=6, clip_on=False, label=f"Best measured: #{knee['Sample_ID']} {knee['Composition']}\n({values_text(knee, obj)})")
        ax.set_xlabel(ab.pretty(cx), fontsize=9)
        ax.set_ylabel(ab.pretty(cy), fontsize=9)
        ax.set_title(f"{ab.short(cy)} vs. {ab.short(cx)}", fontsize=10)
        ab._clean_axes(ax)
        ax.margins(0.08)
    finish(fig, *axes[0].get_legend_handles_labels(),
           f"1 · Real data — {g.lower()} properties of the 21 measured samples (0–7 wt%)\n"
           f"Best measured composition: #{knee['Sample_ID']} {knee['Composition']}",
           "Every point is a measured sample, labelled with its sample ID (key on the right). Non-dominated: no "
           "other sample is at least as good on every objective and better on one (all objectives maximized). "
           "Star: the most balanced non-dominated sample (knee point: closest to the ideal after scaling each "
           f"objective to 0–1). Objectives: {', '.join(ab.pretty(c) for c in obj)}.", ncol=1)
    ab._draw_sample_key(key_ax, list(df["Sample_ID"]), list(df["Composition"]))   # after the layout is final
    for ax, (cx, cy) in zip(axes, pairs):
        ab._label_points(ax, df[cx].values.astype(float), df[cy].values.astype(float),
                         [str(i) for i in df["Sample_ID"]],
                         colors=[COLOR_REAL if k else "0.35" for k in nd], fontsize=6.5)
    path = os.path.join(out_dir, f"1_real_data_best_{ab.group_tag(g)}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2 -- extrapolation only
# ---------------------------------------------------------------------------

def fig_extrap(steps, g, best, label, out_dir):
    obj, knee, cand = best["objectives"], best["knee"], best["candidates"]
    pairs = objective_pairs(obj)
    ncols = min(3, len(pairs))
    fig, axes = plt.subplots(1, ncols, figsize=(max(5.0 * ncols + 0.4, 9.0), 4.8), squeeze=False)
    axes = axes.flatten()
    nd = best["nondominated"]
    for ax, (cx, cy) in zip(axes, pairs):
        for sid, *_ in es.SERIES:
            q = cand[cand["Series"] == sid].sort_values("Loading_wt")
            if q.empty:
                continue
            c = es.SERIES_COLOR[sid]
            marker = "s" if "Graphene" in sid else "o"
            ax.plot(q[cx], q[cy], "-", color=c, lw=1.0, alpha=0.6, zorder=2)
            ax.scatter(q[cx], q[cy], s=12 + 5 * (q["Loading_wt"] - 7) ** 2, marker=marker, color=c,
                       edgecolor="0.25", lw=0.4, alpha=0.9, zorder=3)
            if ax is axes[0]:
                ax.scatter([], [], s=30, marker=marker, color=c, edgecolor="0.25", lw=0.4,
                           label=es.SERIES_LABEL[sid])
            end = q.iloc[-1]
            ax.annotate(f"{end['Loading_wt']:g} wt%", (end[cx], end[cy]), xytext=(4, -9),
                        textcoords="offset points", fontsize=6, color=c)
        f = cand[nd]
        ax.scatter(f[cx], f[cy], s=90, facecolor="none", edgecolor="black", lw=0.9, zorder=4,
                   label="Predicted non-dominated candidate")
        ax.errorbar([knee[cx]], [knee[cy]], xerr=[[knee[cx] - knee[cx + "_lo"]], [knee[cx + "_hi"] - knee[cx]]],
                    yerr=[[knee[cy] - knee[cy + "_lo"]], [knee[cy + "_hi"] - knee[cy]]],
                    fmt="none", ecolor="black", elinewidth=0.8, capsize=3, zorder=5)
        ax.scatter([knee[cx]], [knee[cy]], marker="*", s=420, color=COLOR_EXTRAP, edgecolor="black", lw=0.9,
                   zorder=6, clip_on=False, label=f"Best extrapolated: {knee['Composition']}\n({values_text(knee, obj, True)})")
        ax.set_xlabel(f"Predicted {ab.pretty(cx)}", fontsize=9)
        ax.set_ylabel(f"Predicted {ab.pretty(cy)}", fontsize=9)
        ax.set_title(f"{ab.short(cy)} vs. {ab.short(cx)}", fontsize=10)
        ab._clean_axes(ax)
        ax.margins(0.1)
    h, l = axes[0].get_legend_handles_labels()
    finish(fig, h, l,
           f"2 · Extrapolation — predicted {g.lower()} properties, 7–10 wt% in {es.EXTRAP_STEP_WT:g} wt% steps "
           f"({label})\nBest extrapolated composition: {knee['Composition']}",
           "Every point is one predicted composition (ensemble mean); points of a series are joined in order of "
           "increasing content and grow with content (7 → 10 wt%). Compositions that were tested (7 wt% CNT or "
           "graphene alone) are excluded: they belong to the real data. Circles: non-dominated predictions. Star "
           "with error bars: the knee point and its 95 % band. Magnetic phase 1 wt%. No sample was measured "
           "above 7 wt%: these are predictions, not results.", ncol=2)
    path = os.path.join(out_dir, f"2_extrapolation_best_{ab.group_tag(g)}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3 -- comparison
# ---------------------------------------------------------------------------

def fig_compare(df, ids, curves, g, cols, real, extrap, label, fwd_err, out_dir):
    """Top row: each property along the series of the two best compositions -- measured points
    (0-7 wt%) and the model curve (0-10 wt%), both best compositions marked. Bottom row: the
    two best compositions' values side by side, with the change and the model's forward-split
    error (how wrong the model was when it extrapolated to known 7 wt% samples)."""
    rk, ek = real["knee"], extrap["knee"]
    r_sid, r_sw = series_of(rk["Phase"], rk["CNT_wt"], rk["Graphene_wt"])
    e_sid, e_sw = ek["Series"], ("CNT_wt" if "xCNT" in ek["Series"] else "Graphene_wt")
    series = [(r_sid, r_sw)] + ([(e_sid, e_sw)] if e_sid != r_sid else [])
    n = len(cols)
    fig, axes = plt.subplots(2, n, figsize=(max(3.5 * n + 0.6, 10.0), 7.8), squeeze=False,
                             gridspec_kw={"height_ratios": [1.15, 1]})
    for j, col in enumerate(cols):
        ax = axes[0, j]
        for sid, sw in series:
            ph, other = next((s[1], s[3]) for s in es.SERIES if s[0] == sid)
            c = es.SERIES_COLOR[sid] if len(series) > 1 else "0.35"
            q = es._curve(curves, g, "P1", sid, col)
            meas_max = 7.0 if sid != "Fe-1CNT-xGraphene" else 5.0
            fit, ext = q[q["Loading_wt"] <= meas_max], q[q["Loading_wt"] >= meas_max]
            ax.fill_between(q["Loading_wt"], q["Lower"], q["Upper"], color=c, alpha=0.12, lw=0, zorder=1)
            ax.plot(fit["Loading_wt"], fit["Mean"], "-", color=c, lw=1.4, zorder=2,
                    label=f"Model, within measured range: {es.SERIES_LABEL[sid]}")
            ax.plot(ext["Loading_wt"], ext["Mean"], "--", color=c, lw=1.6, zorder=2,
                    label=f"Model, beyond measured range: {es.SERIES_LABEL[sid]}")
            m, idl = es._measured_on_series(df, ids, ph, sw, other)
            ax.scatter(m[sw], m[col], s=30, color=COLOR_REAL, edgecolor="black", lw=0.5, zorder=4,
                       label="Measured sample")
        ax.scatter([rk[r_sw]], [rk[col]], marker="D", s=95, color=COLOR_REAL, edgecolor="black", lw=1.0,
                   zorder=6, clip_on=False, label=f"Best measured: #{rk['Sample_ID']} {rk['Composition']}")
        e_val = ek[col] if col in ek.index and np.isfinite(ek.get(col, np.nan)) else \
            predicted_at(curves, g, "P1", e_sid, ek["Loading_wt"], col)["Mean"]
        ax.scatter([ek["Loading_wt"]], [e_val], marker="*", s=300, color=COLOR_EXTRAP, edgecolor="black",
                   lw=0.9, zorder=6, clip_on=False, label=f"Best extrapolated: {ek['Composition']}")
        ax.axvspan(7.0, ab.SHAPE_DOMAIN_MAX_WT, color="0.94", zorder=0)
        ax.set_xlim(0, ab.SHAPE_DOMAIN_MAX_WT)
        ax.set_xticks(range(0, int(ab.SHAPE_DOMAIN_MAX_WT) + 1))
        xl = {"CNT_wt": "CNT", "Graphene_wt": "Graphene"}
        ax.set_xlabel(" / ".join(dict.fromkeys(xl[s] for _, s in series)) + " content (wt%)", fontsize=8.5)
        ax.set_ylabel(ab.pretty(col), fontsize=9)
        star = " ★" if col in real["objectives"] else ""
        ax.set_title(f"{ab.short(col)}{star}", fontsize=10)
        ax.tick_params(labelsize=8)
        ab._clean_axes(ax)

        # bottom: bars
        bx = axes[1, j]
        p = predicted_at(curves, g, "P1", e_sid, ek["Loading_wt"], col)
        vals = [rk[col], p["Mean"]]
        bx.scatter([0], [vals[0]], marker="D", s=110, color=COLOR_REAL, edgecolor="black", lw=0.9, zorder=5)
        bx.errorbar([1], [p["Mean"]], yerr=[[p["Mean"] - p["Lower"]], [p["Upper"] - p["Mean"]]], fmt="none",
                    ecolor="black", capsize=4, lw=0.9, zorder=4, label="95 % band of the ensemble")
        bx.scatter([1], [p["Mean"]], marker="*", s=260, color=COLOR_EXTRAP, edgecolor="black", lw=0.9, zorder=5)
        err = fwd_err[col]
        bx.errorbar([1.3], [p["Mean"]], yerr=[[err], [err]], fmt="none", ecolor="#c0504d", capsize=3, lw=1.1,
                    zorder=4, label="± model error on the forward split")
        bx.plot([0, 1], vals, ":", color="0.5", lw=0.9, zorder=2)
        lo = min(vals[0], p["Lower"], p["Mean"] - err)
        hi = max(vals[0], p["Upper"], p["Mean"] + err)
        pad = (hi - lo) * 0.12 + 1e-9
        bx.set_ylim(lo - pad, hi + pad)
        for x, v, c in ((0, vals[0], COLOR_REAL), (1, vals[1], COLOR_EXTRAP)):
            bx.annotate(f"{v:.2f}", (x, v), xytext=(-11, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=8.5, fontweight="bold", color=c,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
        d = p["Mean"] - rk[col]
        pct = 100 * d / rk[col]
        sig = "beyond" if abs(d) > err else "within"
        bx.set_title(f"Change: {d:+.2f} ({pct:+.1f} %)\n{sig} the model's error (±{err:.2f})", fontsize=8.2,
                     color="black" if abs(d) > err else "#c0504d")
        bx.set_xticks([0, 1])
        bx.set_xticklabels(["Best measured\n(measured)",
                            "Best extrapolated\n(predicted)"], fontsize=7.5)
        bx.set_xlim(-0.75, 1.55)
        bx.set_ylabel(ab.pretty(col), fontsize=8.5)
        bx.tick_params(axis="y", labelsize=7.5)
        ab._clean_axes(bx, grid_axis="y")
    h, l = axes[0, 0].get_legend_handles_labels()
    seen = dict(zip(l, h))
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    seen.update(zip(l2, h2))
    finish(fig, list(seen.values()), list(seen.keys()),
           f"3 · Comparison — best measured vs. best extrapolated {g.lower()} composition ({label})\n"
           f"#{rk['Sample_ID']} {rk['Composition']} (measured)  →  {ek['Composition']} (predicted)",
           "Top: each property along the series of the two best compositions; shaded region = 7–10 wt%, beyond "
           "every tested sample. Bottom: the two best compositions' values (numbers next to the markers). Black whiskers: 95 % "
           "band of the ensemble. Red whiskers: the model's mean absolute error when it predicted the four 7 wt% "
           f"samples (#{', #'.join(str(i) for i in fwd_err['_ids'])}) after training only on ≤ 6 wt% — a change "
           "smaller than this is not distinguishable from model error. ★ in a title = objective used to pick "
           "the best composition.", ncol=2)
    path = os.path.join(out_dir, f"3_real_vs_extrapolation_{ab.group_tag(g)}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def md(t: pd.DataFrame) -> str:
    return t.to_markdown(index=False)


def main():
    runs = sorted((d for d in os.listdir(RESULTS) if d.startswith(("run_", "model_"))),
                  key=lambda d: os.path.getmtime(os.path.join(RESULTS, d)))
    run = os.path.join(RESULTS, sys.argv[1] if len(sys.argv) > 1 else runs[-1])
    out_dir = os.path.join(run, "real_vs_extrapolation")
    os.makedirs(out_dir, exist_ok=True)
    df, ids, steps, curves, fwd = load(run)
    lines = ["# Real data vs. extrapolation — best compositions\n",
             f"Source run: `{os.path.basename(run)}`. Each property group is treated separately; electromagnetic "
             "and mechanical properties never share a figure, a ranking or a best composition.\n",
             "Every group is analysed in three steps, each with its own figure:\n",
             "1. **Real data** — the 21 measured samples (0–7 wt%). The best composition is a sample that was "
             "actually made and measured.",
             "2. **Extrapolation** — model predictions for 7–10 wt% in "
             f"{es.EXTRAP_STEP_WT:g} wt% steps, each step its own composition; compositions that were tested "
             "are left out so this set contains predictions only. The best composition is a prediction.",
             "3. **Comparison** — the two best compositions side by side, with the change and the model's "
             "extrapolation error measured on the forward split.\n",
             "In steps 1 and 2 the best composition is chosen the same way: keep the non-dominated candidates "
             "(no other candidate is at least as good on every objective and better on one; all objectives "
             "maximized), then take the most balanced one (knee point: closest to the ideal point after "
             "scaling each objective to 0–1).\n"]
    summary = []
    for g, cols in [(g, c) for g, c in ab.PROPERTY_GROUPS.items() if g in set(steps["Group"])]:
        tag = ab.group_tag(g)
        obj = ab.PARETO_OBJECTIVES[g]
        real = best_real(df, g)
        rk = real["knee"]
        ex = {m: best_extrap(steps, g, m) for m in MODELS}
        labels = {m: model_label(steps, g, m) for m in MODELS}
        fwd_err = {}
        for col in cols:
            fwd_err[col], fwd_err["_ids"] = forward_error(fwd, g, labels["P1"], col)
        figs = [fig_real(df, ids, g, real, out_dir),
                fig_extrap(steps, g, ex["P1"], labels["P1"], out_dir),
                fig_compare(df, ids, curves, g, cols, real, ex["P1"], labels["P1"], fwd_err, out_dir)]

        # ---- tables
        rt = df.loc[real["nondominated"], ["Sample_ID", "Composition"] + obj].sort_values(obj[0], ascending=False)
        rt.insert(2, "Best", np.where(rt["Sample_ID"] == rk["Sample_ID"], "★ best", ""))
        rt.to_csv(os.path.join(out_dir, f"1_real_data_nondominated_{tag}.csv"), index=False)
        et_all = []
        for m in MODELS:
            b = ex[m]
            f = b["candidates"][b["nondominated"]].copy()
            f.insert(0, "Model", labels[m])
            f["Best"] = np.where(f["Composition"] == b["knee"]["Composition"], "★ best", "")
            et_all.append(f)
        pd.concat(et_all).to_csv(os.path.join(out_dir, f"2_extrapolation_nondominated_{tag}.csv"), index=False)
        cmp_rows = []
        ek = ex["P1"]["knee"]
        for col in cols:
            r = {"Property": ab.pretty(col), "Objective": "yes" if col in obj else "no",
                 f"Best measured #{rk['Sample_ID']} {rk['Composition']} (measured)": f"{rk[col]:.2f}"}
            for m in MODELS:
                k = ex[m]["knee"]
                p = predicted_at(steps, g, m, k["Series"], k["Loading_wt"], col)
                r[f"Best extrapolated {k['Composition']}, {labels[m]} (predicted [95 %])"] = \
                    f"{p['Mean']:.2f} [{p['Lower']:.2f}, {p['Upper']:.2f}]"
                if m == "P1":
                    d = p["Mean"] - rk[col]
                    r["Change, Pair 1 vs. measured"] = f"{d:+.2f} ({100 * d / rk[col]:+.1f} %)"
            r["Model error on the forward split (MAE, Pair 1)"] = f"±{fwd_err[col]:.2f}"
            d = predicted_at(steps, g, "P1", ek["Series"], ek["Loading_wt"], col)["Mean"] - rk[col]
            r["Change larger than model error?"] = "yes" if abs(d) > fwd_err[col] else "no"
            cmp_rows.append(r)
        cmp = pd.DataFrame(cmp_rows)
        cmp.to_csv(os.path.join(out_dir, f"3_real_vs_extrapolation_{tag}.csv"), index=False)

        # ---- report section
        lines.append(f"\n# {g} properties\n")
        lines.append(f"Objectives used to pick the best composition: {', '.join(ab.pretty(c) for c in obj)}.\n")
        lines.append("## Step 1 — Real data (measured samples)\n")
        lines.append(f"Best measured composition: **#{rk['Sample_ID']} {rk['Composition']}** "
                     f"({int(real['nondominated'].sum())} of 21 samples are non-dominated).\n")
        lines.append(md(rt.round(2).rename(columns={"Sample_ID": "Sample ID",
                                                    **{c: f"{ab.pretty(c)}, measured" for c in obj}})) + "\n")
        lines.append(f"\n![Real data](1_real_data_best_{tag}.png)\n")
        lines.append(f"## Step 2 — Extrapolation (predicted, 7–10 wt%)\n")
        for m in MODELS:
            b = ex[m]
            k = b["knee"]
            lines.append(f"- {labels[m]}: best extrapolated composition **{k['Composition']}** "
                         f"({int(b['nondominated'].sum())} of {len(b['candidates'])} predicted candidates are "
                         f"non-dominated; {k['Distance_to_tested_wt']:.2f} wt% from the nearest tested sample).")
        same = len({ex[m]["knee"]["Composition"] for m in MODELS}) == 1
        lines.append(f"\nThe two pairs {'agree' if same else 'disagree'} on the best extrapolated composition.\n")
        f1 = et_all[0][["Composition"] + obj + ["Best"]].copy()
        for c in obj:
            f1[c] = [f"{a:.2f} [{lo:.2f}, {hi:.2f}]" for a, lo, hi in
                     zip(et_all[0][c], et_all[0][c + "_lo"], et_all[0][c + "_hi"])]
        f1.columns = ["Composition"] + [f"{ab.pretty(c)}, predicted [95 %]" for c in obj] + ["Best"]
        lines.append(f"Non-dominated predicted candidates, {labels['P1']}:\n")
        lines.append(md(f1) + "\n")
        lines.append(f"\n![Extrapolation](2_extrapolation_best_{tag}.png)\n")
        lines.append("## Step 3 — Comparison\n")
        lines.append(md(cmp) + "\n")
        lines.append(f"\nModel error on the forward split = mean absolute error of {labels['P1']} on samples "
                     f"#{', #'.join(str(i) for i in fwd_err['_ids'])} (7 wt%) after training only on samples "
                     "with ≤ 6 wt%. A predicted change smaller than this error cannot be told apart from model "
                     "error.\n")
        lines.append(f"\n![Comparison](3_real_vs_extrapolation_{tag}.png)\n")
        n_beyond = sum(r["Change larger than model error?"] == "yes" for r in cmp_rows)
        summary.append({"Property group": g,
                        "Best measured (real data)": f"#{rk['Sample_ID']} {rk['Composition']}",
                        "Best extrapolated (Pair 1)": ex["P1"]["knee"]["Composition"],
                        "Best extrapolated (Pair 2)": ex["P2"]["knee"]["Composition"],
                        "Properties whose change exceeds the model error": f"{n_beyond} of {len(cols)}"})
        print(g, "->", *[os.path.basename(p) for p in figs])
    lines.insert(len(lines) - 0, "")
    intro_end = next(i for i, s in enumerate(lines) if s.startswith("\n# "))
    lines[intro_end:intro_end] = ["## Summary\n", md(pd.DataFrame(summary)) + "\n"]
    lines.append("\n# Caveats\n")
    lines.append("- Real-data best compositions are measured; extrapolated ones are model predictions with no "
                 "measurement above 7 wt%. Make and test the extrapolated composition before claiming it.")
    lines.append("- The forward-split error comes from only four samples, so it is a rough guide to "
                 "extrapolation error, and it was measured 1 wt% beyond the training data; at 10 wt% (3 wt% "
                 "beyond the data) the error is likely larger.")
    lines.append("- The 95 % bands show disagreement between ensemble members, not total uncertainty.")
    with open(os.path.join(out_dir, "real_vs_extrapolation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("written to", out_dir)


if __name__ == "__main__":
    main()
