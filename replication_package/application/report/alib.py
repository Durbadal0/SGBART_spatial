"""alib.py: numerical helpers for the UCMR 5 application report (numpy and scipy).

Imported by the scripts in report/ and by ../validation/compare.py.
CSV readers; MCMC diagnostics following Vehtari, Gelman, Simpson, Carpenter and
Buerkner (2021): rank-normalised split R-hat, bulk-ESS and tail-ESS, with
autocorrelations by FFT and Geyer's initial monotone sequence.  Predictive
metrics: AUC (Mann-Whitney with ties), average precision, Brier score and skill,
mean log predictive density, calibration bins.  Association summaries: odds
ratio, tetrachoric correlation, Moran's I.
"""
import csv
import math
import numpy as np
from scipy import stats


# ---------------------------------------------------------------- io
def read_csv(path, numeric=True):
    """numeric=True: dict column -> array (float, NA -> nan; object if not numeric).
    numeric=False: (header, list of rows as strings)."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        rows = [row for row in r if row]
    if not numeric:
        return hdr, rows
    out = {}
    for j, h in enumerate(hdr):
        col = [row[j] for row in rows]
        try:
            out[h] = np.array([float(v) if v not in ("NA", "") else np.nan for v in col])
        except ValueError:
            out[h] = np.array(col, dtype=object)
    return out


def read_kv(path):
    """Two-column key,value CSV (e.g. run_info.csv) as a dict of strings."""
    hdr, rows = read_csv(path, numeric=False)
    return {r[0]: r[1] for r in rows}


# ---------------------------------------------------------------- MCMC diagnostics
def _autocov(x):
    """Autocovariances at lags 0..n-1 (divisor n), by zero-padded FFT."""
    n = len(x)
    x = x - x.mean()
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, m)
    ac = np.fft.irfft(f * np.conj(f), m)[:n]
    return ac / n


def _ess_raw(chains):
    """chains: (M, N) array.  Geyer IMS ESS (Stan's algorithm)."""
    chains = np.asarray(chains, float)
    M, N = chains.shape
    if N < 4 or not np.all(np.isfinite(chains)):
        return np.nan
    acov = np.array([_autocov(c) for c in chains])
    chain_mean = chains.mean(axis=1)
    chain_var = acov[:, 0] * N / (N - 1.0)
    mean_var = chain_var.mean()
    var_plus = mean_var * (N - 1.0) / N
    if M > 1:
        var_plus += chain_mean.var(ddof=1)
    if var_plus <= 0:
        return np.nan
    rho_hat = np.zeros(N)
    t = 0
    rho_hat_even = 1.0
    rho_hat[0] = 1.0
    rho_hat_odd = 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho_hat[1] = rho_hat_odd
    t = 1
    while t < N - 3 and (rho_hat_even + rho_hat_odd) > 0:
        rho_hat_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_hat_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if rho_hat_even + rho_hat_odd >= 0:
            rho_hat[t + 1] = rho_hat_even
            rho_hat[t + 2] = rho_hat_odd
        t += 2
    max_t = t
    if rho_hat_even > 0:
        rho_hat[max_t + 1] = rho_hat_even
    # initial monotone sequence
    t = 1
    while t <= max_t - 2:
        if rho_hat[t + 1] + rho_hat[t + 2] > rho_hat[t - 1] + rho_hat[t]:
            rho_hat[t + 1] = (rho_hat[t - 1] + rho_hat[t]) / 2.0
            rho_hat[t + 2] = rho_hat[t + 1]
        t += 2
    tau = -1.0 + 2.0 * rho_hat[: max_t + 1].sum() + rho_hat[max_t + 1]
    tau = max(tau, 1.0 / math.log10(M * N))
    return M * N / tau


def _split(chains):
    """Split each chain into its first and last halves: (M, N) -> (2M, N // 2)."""
    chains = np.asarray(chains, float)
    N = chains.shape[1] // 2
    return np.vstack([chains[:, :N], chains[:, -N:]])


def _z_scale(x):
    """Rank normalisation: pooled ranks mapped to normal scores (Blom offset 3/8)."""
    r = stats.rankdata(x.ravel(), method="average").reshape(x.shape)
    return stats.norm.ppf((r - 3.0 / 8.0) / (x.size - 2.0 * 3.0 / 8.0 + 1.0))


def _rhat_raw(chains):
    """Classical potential scale reduction factor of an (M, N) array."""
    M, N = chains.shape
    if N < 2:
        return np.nan
    cm = chains.mean(axis=1)
    B = N * cm.var(ddof=1)
    W = chains.var(axis=1, ddof=1).mean()
    if W <= 0:
        return np.nan
    return math.sqrt(((N - 1.0) / N * W + B / N) / W)


def rhat(chains):
    """Rank-normalised split R-hat: max of bulk and folded (tail) versions."""
    chains = np.asarray(chains, float)
    if not np.all(np.isfinite(chains)) or np.ptp(chains) == 0:
        return np.nan
    s = _split(chains)
    bulk = _rhat_raw(_z_scale(s))
    folded = np.abs(s - np.median(s))
    tail = _rhat_raw(_z_scale(folded))
    return max(bulk, tail)


def ess_bulk(chains):
    """Bulk-ESS: ESS of the rank-normalised split chains."""
    chains = np.asarray(chains, float)
    if not np.all(np.isfinite(chains)) or np.ptp(chains) == 0:
        return np.nan
    return _ess_raw(_z_scale(_split(chains)))


def ess_tail(chains):
    """Tail-ESS: the smaller ESS of the 5% and 95% quantile indicators."""
    chains = np.asarray(chains, float)
    if not np.all(np.isfinite(chains)) or np.ptp(chains) == 0:
        return np.nan
    s = _split(chains)
    out = []
    for q in (0.05, 0.95):
        qv = np.quantile(s, q)
        ind = (s <= qv).astype(float)
        out.append(_ess_raw(ind))
    return min(out)


def post_summary(x):
    """Mean, sd, 2.5%, 50% and 97.5% quantiles of the pooled draws."""
    x = np.asarray(x, float).ravel()
    return dict(mean=x.mean(), sd=x.std(ddof=1), q025=np.quantile(x, 0.025),
                q50=np.quantile(x, 0.5), q975=np.quantile(x, 0.975))


# ---------------------------------------------------------------- predictive metrics
def auc(p, y):
    """Area under the ROC curve via the Mann-Whitney statistic (average ranks for ties)."""
    p = np.asarray(p, float); y = np.asarray(y, int)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def brier(p, y):
    """Mean squared error of the probabilities."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    return np.mean((p - y) ** 2)


def logscore(p, y, eps=1e-12):
    """Mean log predictive density (higher is better)."""
    p = np.clip(np.asarray(p, float), eps, 1 - eps); y = np.asarray(y, float)
    return np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier_skill(p, y, p_ref):
    """Brier skill score relative to the constant forecast p_ref."""
    return 1.0 - brier(p, y) / brier(np.full(len(y), p_ref), y)


def pr_auc(p, y):
    """Average precision (area under the precision-recall curve, step interpolation)."""
    p = np.asarray(p, float); y = np.asarray(y, int)
    o = np.argsort(-p, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / (tp + fp)
    n1 = y.sum()
    if n1 == 0:
        return np.nan
    return float(np.sum(prec[y == 1]) / n1)


def calib_bins(p, y, nb=10):
    """Equal-count bins: (mean predicted, observed freq, n, Wilson half-width, Wilson lo, Wilson hi)."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    o = np.argsort(p)
    out = []
    z = 1.96
    for idx in np.array_split(o, nb):
        if len(idx) == 0:
            continue
        m = len(idx)
        mp, of = p[idx].mean(), y[idx].mean()
        den = 1 + z * z / m                      # Wilson score interval
        ctr = (of + z * z / (2 * m)) / den
        h = z * math.sqrt(of * (1 - of) / m + z * z / (4 * m * m)) / den
        out.append((mp, of, m, h, max(0.0, ctr - h), min(1.0, ctr + h)))
    return np.array(out)


def odds_ratio(a, b):
    """Pairwise co-occurrence odds ratio with Haldane correction, and log-OR se."""
    a = np.asarray(a, int); b = np.asarray(b, int)
    n11 = np.sum(a & b) + 0.5; n10 = np.sum(a & (1 - b)) + 0.5
    n01 = np.sum((1 - a) & b) + 0.5; n00 = np.sum((1 - a) & (1 - b)) + 0.5
    lor = math.log(n11 * n00 / (n10 * n01))
    se = math.sqrt(1 / n11 + 1 / n10 + 1 / n01 + 1 / n00)
    return math.exp(lor), lor, se


def tetrachoric(a, b):
    """Maximum-likelihood tetrachoric correlation of two binary vectors."""
    a = np.asarray(a, int); b = np.asarray(b, int)
    n = len(a)
    n11 = np.sum(a & b); n10 = np.sum(a & (1 - b)); n01 = np.sum((1 - a) & b); n00 = n - n11 - n10 - n01
    ta = stats.norm.ppf(1 - a.mean()); tb = stats.norm.ppf(1 - b.mean())
    from scipy.optimize import minimize_scalar

    def nll(r):
        p11 = stats.multivariate_normal.cdf([-ta, -tb], mean=[0, 0], cov=[[1, r], [r, 1]])
        pa = 1 - stats.norm.cdf(ta); pb = 1 - stats.norm.cdf(tb)
        p10 = pa - p11; p01 = pb - p11; p00 = 1 - pa - pb + p11
        ps = np.clip([p11, p10, p01, p00], 1e-15, 1)
        return -(n11 * math.log(ps[0]) + n10 * math.log(ps[1]) + n01 * math.log(ps[2]) + n00 * math.log(ps[3]))

    res = minimize_scalar(nll, bounds=(-0.995, 0.995), method="bounded")
    return res.x


def morans_i(values, edges, L):
    """Moran's I of an areal vector on a binary adjacency (edges 0-based pairs)."""
    x = np.asarray(values, float)
    z = x - x.mean()
    num = 0.0
    for a, b in edges:
        num += 2 * z[a] * z[b]
    W = 2.0 * len(edges)
    return (L / W) * num / np.sum(z ** 2)
