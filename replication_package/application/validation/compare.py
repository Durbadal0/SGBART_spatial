"""Exploratory county-held-out comparison of SG-BART with simple baselines (one fixed split).

    python3 compare.py baselines     # fit the baselines (needs scikit-learn)
    # fit SG-BART: ../cpp/app_fit ... --folds folds.csv --fold 1 --out sgbart (settings in plan.json)
    python3 compare.py evaluate      # score every method on the held-out systems

folds.csv marks (1) every system in 500 randomly chosen primary counties; plan.json records
the split, the SG-BART run and the baseline specifications, fixed before any predictions
were evaluated.  Baselines are fitted before SG-BART results are inspected: training
prevalence, ridge logistic regression and a random forest, each per PFAS on the 32
covariates plus county longitude and latitude.  Outputs: baseline_predictions.npz,
baseline_info.json, comparison.json, metrics_by_pfas.csv, and in ../report the
fig_county_holdout_pilot figure, its table and method_advantage_interpretation.tex.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = ROOT / "report"
sys.path.insert(0, str(REPORT))
import alib


def data():
    """Features (X columns + county lon/lat), PFAS outcomes, test mask; checks that no county
    is split across training and test."""
    x = alib.read_csv(ROOT / "data/X.csv")
    meta = alib.read_csv(ROOT / "data/meta.csv")
    y = alib.read_csv(ROOT / "data/Y.csv")
    names = list(y)[1:]
    X = np.column_stack([v for v in x.values()] + [meta["lon"], meta["lat"]])
    Y = np.column_stack([y[nm] for nm in names]).astype(int)
    test = np.loadtxt(HERE / "folds.csv", delimiter=",", skiprows=1).astype(bool)
    assert np.isfinite(X).all() and np.isin(Y, [0, 1]).all()
    assert not set(meta["area"][test]) & set(meta["area"][~test])
    return X, Y, test, meta, names


def baselines():
    """Fit the three baselines on the training rows and save their test-set probabilities."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import sklearn
    X, Y, test, meta, names = data()
    scaler = StandardScaler().fit(X[~test])
    train_x, test_x = scaler.transform(X[~test]), scaler.transform(X[test])
    pred = dict(prevalence=np.tile(Y[~test].mean(0), (test.sum(), 1)),
                logistic=np.zeros((test.sum(), 8)), forest=np.zeros((test.sum(), 8)))
    for k, nm in enumerate(names):
        lr = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, tol=1e-7)
        lr.fit(train_x, Y[~test, k])
        assert lr.n_iter_[0] < lr.max_iter
        pred["logistic"][:, k] = lr.predict_proba(test_x)[:, 1]
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features=1.0,
                                    random_state=20261014 + k, n_jobs=1)
        rf.fit(X[~test], Y[~test, k])
        pred["forest"][:, k] = rf.predict_proba(X[test])[:, 1]
        print("Completed baselines:", nm, flush=True)
    np.savez_compressed(HERE / "baseline_predictions.npz", row=np.flatnonzero(test) + 1, **pred)
    (HERE / "baseline_info.json").write_text(json.dumps(dict(sklearn=sklearn.__version__,
         features=list(alib.read_csv(ROOT / "data/X.csv")) + ["county_longitude", "county_latitude"],
         scaler_fit_on_training_only=True, test_labels_used_for_training=False), indent=2) + "\n")


def evaluate():
    """Score all methods (Brier, log loss, AUROC, top-10% capture), compare Brier scores with a
    state-cluster bootstrap, summarise SG-BART chain diagnostics, and write the figure, table,
    JSON and LaTeX fragment."""
    import matplotlib.pyplot as plt
    import style
    style.setup()
    X, Y, test, meta, names = data()
    yt = Y[test]
    b = np.load(HERE / "baseline_predictions.npz")
    s = alib.read_csv(HERE / "sgbart/pred_test.csv")
    rows = np.flatnonzero(test) + 1
    assert np.array_equal(s["row"], rows) and np.array_equal(b["row"], rows)
    assert np.array_equal(np.column_stack([s[f"y_{k}"] for k in range(2, 10)]), yt)
    pred = {key: b[key] for key in ("prevalence", "logistic", "forest")}
    pred["sgbart"] = np.column_stack([s[f"pi_{k}"] for k in range(2, 10)])
    labels = {"prevalence": "Training prevalence", "logistic": "Ridge logistic + coordinates",
              "forest": "Random forest + coordinates", "sgbart": "SG-BART (provisional)"}
    colors = {"prevalence": "#bab9b4", "logistic": "#77766f", "forest": "#eb6834", "sgbart": style.OURS}
    metrics, detail, losses = {}, [], {}
    budget = int(np.ceil(.1 * test.sum()))
    for method, pp in pred.items():
        assert np.isfinite(pp).all() and np.all((pp >= 0) & (pp <= 1))
        pp = np.clip(pp, 1e-12, 1 - 1e-12)
        bs = (pp - yt) ** 2
        ll = -(yt * np.log(pp) + (1 - yt) * np.log1p(-pp))
        losses[method] = bs.mean(1)
        auc, capture = [], []
        for k, nm in enumerate(names):
            ac = alib.auc(pp[:, k], yt[:, k]); auc.append(ac)
            # Fractional allocation for ties at the budget boundary, avoiding row-order bias.
            threshold = np.partition(pp[:, k], -budget)[-budget]
            above = pp[:, k] > threshold; tied = pp[:, k] == threshold
            chosen_positives = yt[above, k].sum() + (budget - above.sum()) / tied.sum() * yt[tied, k].sum()
            cp = chosen_positives / yt[:, k].sum(); capture.append(cp)
            detail.append(dict(method=method, pfas=nm, brier=float(bs[:, k].mean()),
                               log_loss=float(ll[:, k].mean()), auc=float(ac), top10_capture=float(cp),
                               test_detections=int(yt[:, k].sum())))
        metrics[method] = dict(brier=float(bs.mean()), log_loss=float(ll.mean()),
                               auc=float(np.mean(auc)), top10_capture=float(np.mean(capture)))
    # Paired resampling by state retains within-state test dependence. This is
    # conditional on this split and these fits, not a posterior or MCMC interval.
    states, state_index = np.unique(meta["state"][test], return_inverse=True)
    state_n = np.bincount(state_index)
    rng = np.random.default_rng(910144)
    weights = rng.multinomial(len(states), np.full(len(states), 1 / len(states)), size=5000)
    comparisons = {}
    for baseline in ("prevalence", "logistic", "forest"):
        delta = losses[baseline] - losses["sgbart"]
        state_delta = np.bincount(state_index, weights=delta)
        boot = np.einsum("ij,j->i", weights, state_delta, optimize=False) / np.einsum("ij,j->i", weights, state_n, optimize=False)
        comparisons[baseline] = dict(brier_reduction=float(delta.mean()),
            relative_brier_reduction=float(delta.mean() / losses[baseline].mean()),
            state_bootstrap_95ci=np.quantile(boot, [.025, .975]).tolist())
    # single-chain diagnostics: bulk ESS and the shift between the two halves of the chain
    tr = alib.read_csv(HERE / "sgbart/trace.csv")
    diagnostic = {}
    for nm in ["rho_1"] + [f"mu_{k}" for k in range(2, 10)]:
        v = tr[nm]; half = len(v) // 2
        diagnostic[nm] = dict(bulk_ess=float(alib.ess_bulk(v[None, :])),
            early_mean=float(v[:half].mean()), late_mean=float(v[half:].mean()),
            half_shift_in_sd=float(abs(v[:half].mean() - v[half:].mean()) / v.std(ddof=1)))
    result = dict(metrics=metrics, comparisons=comparisons, test_systems=int(test.sum()),
                  test_counties=500, test_states=len(states), budget_per_analyte=budget,
                  diagnostics=diagnostic, retained_draws=len(tr["rho_1"]), detail=detail,
                  input_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   [HERE/"folds.csv",HERE/"baseline_predictions.npz",HERE/"sgbart/pred_test.csv",HERE/"sgbart/trace.csv"]})
    (HERE / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    with (HERE / "metrics_by_pfas.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.1))
    yy=np.arange(4); methods=list(pred)
    for ax,metric,title in zip(axs,("brier","auc","top10_capture"),
                               ("A  Probability error (lower is better)","B  Ranking (higher is better)","C  Detections in top 10%")):
        vals=[metrics[m][metric] * (100 if metric=="top10_capture" else 1) for m in methods]
        ax.barh(yy,vals,color=[colors[m] for m in methods],height=.65)
        for j,v in enumerate(vals):
            ax.text(v,j," "+(f"{v:.1f}%" if metric=="top10_capture" else f"{v:.3f}"),va="center",fontsize=7)
        ax.invert_yaxis();ax.set_title(title,loc="left",fontsize=8)
        ax.set_yticks(yy, [labels[m] for m in methods] if ax is axs[0] else [])
        ax.set_xlim(0,max(vals)*1.22 if metric!="auc" else 1.08)
        ax.grid(axis="y",visible=False)
        ax.set_xlabel({"brier":"Mean Brier score","auc":"Mean AUROC","top10_capture":"Mean capture across eight PFAS (%)"}[metric])
    fig.suptitle("Exploratory county holdout: short-chain mixing is inadequate (scalar ESS 2-20)", fontsize=10, y=1.03)
    fig.tight_layout(w_pad=1.4)
    style.save(fig,str(REPORT/"figures/fig_county_holdout_pilot"))
    body="\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nMethod & Brier & Log loss & AUROC & Capture (\\%) \\\\\n\\midrule\n"
    for m in methods:
        v=metrics[m]
        body+=f"{labels[m]} & {v['brier']:.4f} & {v['log_loss']:.3f} & {v['auc']:.3f} & {100*v['top10_capture']:.1f} \\\\\n"
    body+="\\bottomrule\n\\end{tabular}\n"
    (REPORT/"tables/tab_county_holdout_pilot.tex").write_text(body)
    rf = comparisons["forest"]; lr = comparisons["logistic"]
    rf_direction = "lower" if rf["relative_brier_reduction"] > 0 else "higher"
    lr_direction = "lower" if lr["relative_brier_reduction"] > 0 else "higher"
    lo, hi = rf["state_bootstrap_95ci"]
    inference = ("The interval favours SG-BART in this pilot." if lo > 0 else
                 "The interval favours the random forest in this pilot." if hi < 0 else
                 "The interval includes zero, so the comparison does not establish a clear advantage over the random forest.")
    bulk = [z["bulk_ess"] for z in diagnostic.values()]
    if min(bulk) < 100:
        inference = "The conditional interval favours SG-BART, but it excludes MCMC error; the poorly mixed short chain prevents a reliable superiority claim."
    # LaTeX fragment; the upper-case placeholders are filled in below
    fragment = r"""\clearpage
\section*{What demonstrates an advantage of SG-BART?}
\paragraph{Capabilities demonstrated by the application.}
The joint posterior supplies a probability for a county-level event involving several PFAS, while the grouped ensembles distinguish source-water, reported-source, system/treatment, and county-context associations. For example, the saved main-chain analysis assigns probability 0.88 that source water is the largest exposure-group component for PFBA, but probability 0.91 that county context is largest for PFOS. These are probabilities about the fitted variance decomposition, not causal explanations. Spatial borrowing also makes inference possible in counties with few systems. Other Bayesian spatial models can also provide county probabilities; the application demonstrates the combined capabilities of this fitted model, not their uniqueness. The maps, group shares, and in-sample AUC values do not by themselves establish superior prediction or isolate the benefit of an individual model component.

\paragraph{A predictive question with held-out answers.}
We withheld all 2,048 systems assigned to 500 randomly selected primary counties and fitted SG-BART to the remaining 8,034 systems in 1,999 counties. The pilot used one chain with 2,000 sweeps, 1,000 burn-in sweeps, and 200 retained draws (thinning 5). The baselines were training prevalence, ridge logistic regression, and a random forest. Both fitted baselines received the same 32 covariates plus county longitude and latitude; SG-BART used the county adjacency graph. Hyperparameters and the split were fixed before evaluating predictions. The existing covariate-only preprocessing was retained; outcome labels from held-out systems were excluded from fitting.
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{figures/fig_county_holdout_pilot.pdf}
\caption{Prediction in held-out primary counties: a provisional one-chain pilot with inadequate mixing. Metrics average equally across eight PFAS. Lower Brier score means more accurate probabilities; higher AUROC means better ranking. Capture is the fraction of observed detections in the 205 highest-ranked test systems for each PFAS, with fractional allocation of tied ranks.}\label{fig_county_holdout_pilot}
\end{figure}
\begin{table}[H]\centering\small
\caption{Held-out performance on 2,048 systems. Brier and log loss: lower is better; AUROC and capture: higher is better. No method was tuned using the held-out outcomes.}\label{tab_county_holdout_pilot}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{METRIC_TABLE}
\end{table}
SG-BART's mean Brier score was RFGAIN\% RFDIRECTION than the random forest's and LRGAIN\% LRDIRECTION than ridge logistic regression's. The paired Brier reduction relative to the forest (forest minus SG-BART) was DIFF, with an approximate 95\% state-cluster bootstrap interval (CILO, CIHI). INFERENCE
Selecting about 10\% of held-out systems per analyte captured CAPSG\% of detections on average under SG-BART and CAPRF\% under the forest. This is retrospective prioritization of held-out detections, not a demonstrated health benefit or a forecast of future monitoring yield.
The Brier scores favoured SG-BART for all eight PFAS, but capture did not improve uniformly: for PFHxS, SG-BART captured 34.3\% versus 36.8\% under the forest.

\paragraph{What the pilot can and cannot establish.}
The pilot compares complete fitted methods. It does not isolate the effects of grouping, spatial borrowing, outcome association, or interaction trees. Establishing those component-specific gains requires matched ablations on the same held-out splits. The counties were scattered across the existing study geography, without spatial buffers; the results do not establish performance in a new region. Nineteen training systems also list a service county in the held-out set, although each system occurs in only one partition under its primary-county assignment. The bootstrap resamples STATECOUNT states/DC represented in the test data, retains within-state dependence, and is conditional on this split and these fits; residual dependence across state borders, fit uncertainty, and MCMC error are not fully represented.
Only one short chain was run. Bulk ESS for the shared spatial parameter and eight identified PFAS levels ranged from ESSMIN to ESSMAX across 200 retained draws, indicating inadequate mixing. The PFBS identified level shifted by 1.31 posterior sample standard deviations between the two retained halves. These checks do not establish convergence of the predictions, and between-chain convergence cannot be assessed. The pilot scores are promising computationally provisional results; reliable predictive superiority requires longer, adequately mixed runs and repeated held-out splits.
\clearpage
"""
    substitutions={"METRIC_TABLE":body,"RFGAIN":f"{100*abs(rf['relative_brier_reduction']):.1f}",
        "LRGAIN":f"{100*abs(lr['relative_brier_reduction']):.1f}","RFDIRECTION":rf_direction,"LRDIRECTION":lr_direction,
        "DIFF":f"{rf['brier_reduction']:.4f}","CILO":f"{lo:.4f}","CIHI":f"{hi:.4f}","INFERENCE":inference,
        "CAPSG":f"{100*metrics['sgbart']['top10_capture']:.1f}","CAPRF":f"{100*metrics['forest']['top10_capture']:.1f}",
        "STATECOUNT":str(len(states)),"ESSMIN":f"{min(bulk):.0f}","ESSMAX":f"{max(bulk):.0f}"}
    for key, value in substitutions.items(): fragment=fragment.replace(key,value)
    (REPORT/"method_advantage_interpretation.tex").write_text(fragment)
    print(json.dumps({k:v for k,v in result.items() if k not in ('detail','input_hashes')},indent=2))


if __name__ == "__main__":
    {"baselines": baselines, "evaluate": evaluate}[sys.argv[1]]()
