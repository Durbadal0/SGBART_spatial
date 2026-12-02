"""prediction.py: in-sample (training-data) prediction summaries for the SG-BART fit.

    python3 prediction.py

Uses the pooled posterior mean probabilities pi_ik of the main chains (../fits/main/c*).
Writes tables/tab_pred.tex (discrimination, Brier score, sensitivity and specificity at
the observed prevalence, top-10% capture), figures fig_pred_dist, fig_gain and
fig_county_obsfit, and cache/prediction.json.
"""
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import alib
import style
from analysis import load, data, write_table, pooled_fit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
F = os.path.join(HERE, "figures"); C = os.path.join(HERE, "cache")
style.setup()
OUT = style.OUTCOMES; K = len(OUT)


def main():
    """Prediction table, then the three figures."""
    ch = load(sorted(glob.glob(os.path.join(ROOT, "fits", "main", "c*"))))
    Y, area, cty, edges, gr = data()
    fit = pooled_fit(ch)
    assert np.all(fit["row"] == np.arange(1, len(Y) + 1))
    pi = fit["pi"]
    n = len(Y)
    rows, cache = [], []
    for k in range(K):
        y = Y[:, k]; p = pi[:, k]
        t = y.mean()                                   # threshold = observed prevalence
        pred = p >= t
        sens = (pred & (y == 1)).sum() / y.sum(); spec = (~pred & (y == 0)).sum() / (y == 0).sum()
        ntop = int(round(0.1 * n))
        top = np.argsort(-p)[:ntop]
        cap = y[top].sum() / y.sum()
        ceil = min(1.0, ntop / y.sum())                  # best possible capture with perfect ranking
        d = dict(obs=100 * t, pred=100 * p.mean(), auc=alib.auc(p, y), ap=alib.pr_auc(p, y), brier=alib.brier(p, y),
                 bss=alib.brier_skill(p, y, t), sens=sens, spec=spec, top10=cap, top10_max=ceil)
        cache.append(d)
        rows.append([OUT[k], f"{d['obs']:.1f}", f"{d['pred']:.1f}", f"{d['auc']:.3f}", f"{d['ap']:.3f}", f"{d['brier']:.3f}",
                     f"{d['bss']:.2f}", f"{d['sens']:.2f}", f"{d['spec']:.2f}", f"{100 * cap:.0f}", f"{100 * ceil:.0f}"])
    write_table("tab_pred", ["Contaminant", "Observed \\%", "Predicted \\%", "AUC", "AP", "Brier", "BSS", "Sens.", "Spec.",
                             "Top-10\\% capture", "Max possible"], rows)

    # predicted probability by observed status
    fig, axs = plt.subplots(3, 3, figsize=(6.6, 4.6), sharex=True)
    bins = np.linspace(0, 1, 41)
    for k, ax in enumerate(axs.ravel()):
        y = Y[:, k]; p = pi[:, k]
        ax.hist(p[y == 0], bins=bins, density=True, color=style.SLOT[0], alpha=0.55, label="not detected")
        ax.hist(p[y == 1], bins=bins, density=True, color=style.SLOT[1], alpha=0.55, label="detected")
        ax.set_title(f"{OUT[k]}", fontsize=8); ax.set_yticks([]); ax.grid(axis="y", visible=False)
    for ax in axs[-1]:
        ax.set_xlabel("Predicted probability")
    axs[0, 0].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_pred_dist"))

    # cumulative gain: share of detections found when screening the top x% of systems
    fig, axs = plt.subplots(3, 3, figsize=(6.6, 4.9), sharex=True, sharey=True)
    for k, ax in enumerate(axs.ravel()):
        y = Y[:, k]; o = np.argsort(-pi[:, k])
        g = np.r_[0, np.cumsum(y[o]) / y.sum()]; x = np.r_[0, np.arange(1, n + 1) / n]
        ax.plot([0, 1], [0, 1], color=style.MUTED, lw=0.8)
        ax.plot(x, np.minimum(x * n / y.sum(), 1), color=style.MUTED, lw=0.8, ls="--")
        ax.plot(x, g, color=style.OURS, lw=1.3)
        ax.axvline(0.1, color=style.INK2, lw=0.7, ls=":")
        ax.set_title(f"{OUT[k]}  ({100 * cache[k]['top10']:.0f}% of max {100 * cache[k]['top10_max']:.0f}%)", fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("Share of systems screened")
    fig.supylabel("Share of detections found", fontsize=8, color=style.INK2)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_gain"))

    # observed vs predicted county detection share (counties with >= 5 systems)
    L = len(cty["lon"]); cnt = np.bincount(area - 1, minlength=L); keep = cnt >= 5
    fig, axs = plt.subplots(3, 3, figsize=(6.4, 5.6), sharex=True, sharey=True)
    ccache = []
    for k, ax in enumerate(axs.ravel()):
        ob = np.bincount(area - 1, weights=Y[:, k], minlength=L)[keep] / cnt[keep]
        pr = np.bincount(area - 1, weights=pi[:, k], minlength=L)[keep] / cnt[keep]
        r = np.corrcoef(ob, pr)[0, 1]; ccache.append(float(r))
        ax.plot([0, 1], [0, 1], color=style.MUTED, lw=0.8)
        ax.scatter(pr, ob, s=1.5 * np.sqrt(cnt[keep]), color=style.OURS, alpha=0.45, linewidths=0, clip_on=False)
        ax.set_title(f"{OUT[k]}  (r = {r:.2f})", fontsize=7.5)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    for ax in axs[-1]:
        ax.set_xlabel("Predicted share")
    for ax in axs[:, 0]:
        ax.set_ylabel("Observed share")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_county_obsfit"))
    json.dump(dict(pred=cache, county_r=ccache, n_counties_ge5=int(keep.sum())), open(os.path.join(C, "prediction.json"), "w"),
              indent=1, default=float)
    print("prediction: done; counties >=5 systems:", int(keep.sum()))


if __name__ == "__main__":
    main()
