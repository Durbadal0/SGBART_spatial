#!/usr/bin/env python3
"""Figure atlas (PDF + PNGs) for ONE simulation scenario: one DGM, one K, one n.

Usage:  python3 scenario_report.py OUTDIR [PDF]
    OUTDIR  engine output directory for one DGM (holds summary/ and fits/)
    PDF     output file; default scenario_report.pdf beside this script.
            Every figure is also saved as a PNG in scenario_figs/ next to PDF.
Normally run once per scenario by simulation/local/build_reports.py (README.md).

Inputs: OUTDIR/summary/K*_n*/rep*/<method>.{metrics,params,calib,roc,runtime}.csv,
the .done sentinels under OUTDIR/fits/, and, if present, the partial-dependence
CSVs data/pdp/*.pdp{1,2}d.csv beside this script.  Needs numpy + matplotlib only.

Sections: A accuracy and method ranks; B per outcome; C per cluster; H outcome x
cluster cells (macro vs pooled); D parameter recovery and coverage; E marginal
partial dependence and class importance; F x1 x x2 interaction surface;
G reliability and ROC curves.  In A and B a metric is computed on all test
points of an outcome at once (pooled over clusters), then averaged over outcomes.

Environment: S32_CLEAN=1 drops explanatory prose; S32_DROP lists model stems
to omit (default "sgbart", the oracle-scale arm).
"""
import csv
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

try:
    import scenario_math
except ImportError:                       # running from another cwd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scenario_math

# --------------------------------------------------------------------------
# CLEAN mode (S32_CLEAN=1): keep figures, tables, one-line captions and the
# mathematical statement of the scenario; suppress explanatory paragraphs,
# section blurbs, table notes and footnotes.  The cover becomes
# scenario_math.page().
# --------------------------------------------------------------------------
CLEAN = os.environ.get("S32_CLEAN", "0") == "1"

# --------------------------------------------------------------------------
# S32_DROP: comma-separated model stems removed from every table as it is
# read, so all counts, rankings, legends and colour scales exclude them.
# The default drops "sgbart", the oracle arm whose class prior scales come
# from the DGM's true amplitudes a_g (a ceiling, not a competitor).
# Set S32_DROP= (empty) to keep every arm.
# --------------------------------------------------------------------------
DROP_MODELS = set(m.strip() for m in
                  os.environ.get("S32_DROP", "sgbart").split(",")
                  if m.strip())


def drop_models(T):
    """Remove the rows whose `model` is in DROP_MODELS (any table)."""
    if T is None or not DROP_MODELS or "model" not in T.c:
        return T
    return T.where([m not in DROP_MODELS for m in T.c["model"]])


def _note(fig, *a, **kw):
    """Add a figure-level footnote, unless CLEAN is set."""
    if not CLEAN:
        fig.text(*a, **kw)


def _cap(t):
    """Return a caption, cut to its first line under CLEAN.

    Multi-line captions here put the identifying text on line 1 and the
    explanation on the following lines.
    """
    if not CLEAN or not isinstance(t, str):
        return t
    t = t.split("\n")[0].strip()
    while t.endswith(",") or t.endswith(";"):
        t = t[:-1].strip()
    return t


if CLEAN:
    # Under CLEAN, every figure suptitle is cut to its first line.
    _orig_suptitle = matplotlib.figure.Figure.suptitle

    def _clean_suptitle(self, t=None, *a, **kw):
        return _orig_suptitle(self, _cap(t), *a, **kw)

    matplotlib.figure.Figure.suptitle = _clean_suptitle

# --------------------------------------------------------------------------
# Presentation constants
# --------------------------------------------------------------------------
# MODEL_ORDER is the display order of every arm the report knows; main()
# resets MODELS to the arms actually present in the data.
MODEL_ORDER = ["pbart", "glm", "ubart", "ibart", "sgbart", "sgbarteq",
               "rf", "rfpool", "bkmr", "bkmrpool"]
MODELS = list(MODEL_ORDER[:6])
# pbart = pooled BART: the K outcomes stacked into one univariate response that
# ignores the outcome index, so all outcomes of a subject share one probability.
# The two SG-BART arms:
#   sgbarteq  one leaf-prior scale shared by every exposure class.  This is
#             what the sgbart package fits (target_sd_group in sgbart_control()
#             is a single scalar) and is the proposed method, "SG-BART (ours)".
#   sgbart    class g's scale proportional to the DGM's true amplitude a_g; an
#             oracle no analyst could set, shown only as a ceiling.
MLAB = {"pbart": "pBART (pooled)", "glm": "GLM", "ubart": "uBART",
        "ibart": "iBART",
        "sgbart": "SG-BART (oracle scales)", "sgbarteq": "SG-BART (ours)",
        # Non-BART competitors (cpp/competitors.cpp).  RF is a point estimator
        # with no posterior (so absent from section D); its "iid" arm uses the
        # cluster as a categorical predictor.  BKMR is fitted by Gibbs sampling
        # (knot-based predictive process); its "iid" arm has an i.i.d.
        # Gaussian random intercept per cluster.
        "rf": "RF (one-shot)", "rfpool": "RF (pooled)",
        "bkmr": "BKMR", "bkmrpool": "BKMR (pooled)"}
# SG-BART (ours) gets the prominent gold; the oracle a muted green.
MCOL = {"pbart": "#8A8F98", "glm": "#B4656F", "ubart": "#4C86A8",
        "ibart": "#7E57C2",
        "sgbart": "#2E7D32", "sgbarteq": "#E1A730",
        "rf": "#C2185B", "rfpool": "#F48FB1",
        "bkmr": "#00838F", "bkmrpool": "#80DEEA"}
# MLAB split onto two lines, for narrow categorical tick labels.
MTICK = {m: l.replace(" (", "\n(") for m, l in MLAB.items()}
CATS = ["extreme", "high", "moderate"]          # rarest first
# Fallback category labels; main() replaces them with labels that carry each
# category's realised prevalence in this scenario.
CATLAB = {"extreme": "extreme", "high": "high", "moderate": "moderate"}
# Default cluster geometry: the ten Florida Panhandle counties (lon/lat and
# adjacency).  main() replaces all four from the cluster ids in the data via
# cluster_geometry(), e.g. the 48-area 6x8 lattice of the `sparse` DGM.
COUNTIES = ["Escambia", "SantaRosa", "Okaloosa", "Walton", "Holmes",
            "Washington", "Bay", "Jackson", "Calhoun", "Gulf"]
CLON = [-87.32, -86.99, -86.59, -86.17, -85.81, -85.66, -85.63, -85.20, -85.19, -85.25]
CLAT = [30.61, 30.72, 30.73, 30.66, 30.87, 30.58, 30.24, 30.79, 30.42, 29.95]
EDGES = [(1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (4, 7), (5, 6), (5, 8), (6, 7),
         (6, 8), (6, 9), (7, 9), (7, 10), (8, 9), (9, 10)]
# Reference arm per model: probit link, unweighted, cluster effect on / off.
# BART arms spell the "on" level `on` (DAGAR field), competitors `iid`
# (unstructured cluster effect).  main() resolves both from the data; these
# are fallbacks.
FOCUS_ON = {m: f"{m}_probit_none_on" for m in MODEL_ORDER}
FOCUS_OFF = {m: f"{m}_probit_none_off" for m in MODEL_ORDER}
# Relative class-amplitude profile of the `graded` DGM (before CLASS_AMP_SCALE).
# Not used for plotting: section E reads each class's true amplitude from the
# pdp truth column (CLS_TAMP).
GAMP = [0.820, 0.656, 0.492, 0.369, 0.287, 0.205, 0.164, 0.123]


def die(msg):
    """Print an error message and exit with status 1."""
    sys.stderr.write("scenario_report: %s\n" % msg)
    sys.exit(1)


# --------------------------------------------------------------------------
# Minimal columnar table (no pandas)
# --------------------------------------------------------------------------
class Tab:
    """Columns as {name: list of strings}, with numeric and row-subset views."""
    def __init__(self, cols):
        self.c = cols

    def __len__(self):
        return len(next(iter(self.c.values()))) if self.c else 0

    def num(self, name):
        """Column as a float array; '', 'NA' and 'nan' become NaN."""
        return np.array([float(v) if v not in ("", "NA", "nan") else np.nan
                         for v in self.c[name]])

    def s(self, name):
        """Column as an object (string) array."""
        return np.array(self.c[name], dtype=object)

    def where(self, mask):
        """New Tab with the rows where `mask` is true."""
        return Tab({k: [v for v, m in zip(vals, mask) if m]
                    for k, vals in self.c.items()})


def read_csvs(paths):
    """Stack CSVs that share one header into a Tab (None if nothing was read).

    Files with a different header and rows of the wrong length are skipped.
    """
    cols, header = defaultdict(list), None
    n = 0
    for p in paths:
        with open(p, newline="") as fh:
            r = csv.reader(fh)
            try:
                h = next(r)
            except StopIteration:
                continue
            if header is None:
                header = h
            elif h != header:
                sys.stderr.write("  WARN header mismatch, skipping %s\n" % os.path.basename(p))
                continue
            for row in r:
                if len(row) != len(header):
                    continue
                for k, v in zip(header, row):
                    cols[k].append(v)
                n += 1
    if header is None:
        return None
    return Tab(dict(cols))


def f1_from(sens, spec, prev):
    """F1 from sensitivity, specificity and prevalence (all arrays)."""
    tp = sens * prev
    fp = (1.0 - spec) * (1.0 - prev)
    fn = (1.0 - sens) * prev
    den = 2.0 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2.0 * tp / den, np.nan)


def agg(keys, vals, fn=np.nanmean):
    """Group `vals` by the tuple of arrays `keys`; return {key tuple: fn(values)}."""
    d = defaultdict(list)
    for i in range(len(vals)):
        d[tuple(k[i] for k in keys)].append(vals[i])
    return {k: fn(np.array(v, dtype=float)) for k, v in d.items()}


def mean_se(x):
    """Mean and standard error of the finite values of x (NaN when undefined)."""
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1:
        return float(x[0]), np.nan
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))


# --------------------------------------------------------------------------
# Page helpers
# --------------------------------------------------------------------------
def title_page(pdf, meta, math=None):
    """Cover page: scenario metadata and how to read the two SG-BART arms.

    Under CLEAN, and if scenario_math knows the DGM, the cover is instead the
    DGM written out with this scenario's constants (scenario_math.page()).
    """
    if CLEAN and math and math.get("dgm") in scenario_math.ALPHA2:
        scenario_math.page(pdf, **math)
        return
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(.5, .80, "study32 --- one-scenario results atlas", ha="center",
             size=22, weight="bold")
    fig.text(.5, .745, "Spatial sum-of-BARTs under grouped high-dimensional exposures",
             ha="center", size=13, color="#444444")
    y = .655
    for k, v in meta:
        fig.text(.265, y, k, ha="right", size=10, color="#333333")
        fig.text(.285, y, v, ha="left", size=10, weight="bold")
        y -= .035
    # State which SG-BART arm is the proposed method before any numbers.
    fig.text(.5, y - .015,
             "THE TWO SG-BART ARMS.  'SG-BART (ours)' gives every exposure class the SAME leaf-prior scale: this is what the\n"
             "package fits, because sgbart_control()'s target_sd_group is a single scalar applied to all groups. 'SG-BART (oracle\n"
             "scales)' scales class g's prior by the DGM's true amplitude a_g -- knowledge no analyst has, and a setting the package\n"
             "cannot express. It is shown throughout as an upper bound on prior tuning, never as the proposed method.",
             ha="center", va="top", size=8.5, color="#333333")
    fig.text(.5, .125,
             "Metrics are computed on the held-out test set (covariate values drawn at random from the\n"
             "same design), against the KNOWN true probabilities of the data-generating mechanism.\n"
             "'Cluster' = one of the 10 Florida Panhandle counties; 'outcome component' = one of the K outcomes.\n"
             "In sections A and B each metric is POOLED over clusters (computed on all test points at once)\n"
             "and then macro-averaged over the K outcome components. Only section C averages per-county rows.",
             ha="center", size=9, color="#333333")
    fig.text(.5, .05, "Two facts this report respects: with spatial=off iBART and uBART are the SAME model "
                      "(their gap is the Monte-Carlo noise floor);\nweighting means different things under "
                      "probit and logit, so metrics are never averaged over link or weight.",
             ha="center", size=8, color="#777777", style="italic")
    pdf.savefig(fig)
    plt.close(fig)


def section_page(pdf, letter, title, blurb):
    """Section divider: letter, title and (unless CLEAN) an explanatory blurb."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(.08, .62, letter, size=90, weight="bold", color="#DDDDDD")
    fig.text(.22, .66, title, size=24, weight="bold")
    if not CLEAN:
        fig.text(.08, .585, blurb, size=10.5, color="#333333", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def finish(fig, pdf, figdir, name, rect=None):
    """Lay out the figure, add it to the PDF, save it as PNG and close it.

    `rect` is the tight_layout rect, reserving space for figure-level legends
    and footnotes that tight_layout does not account for.
    """
    if CLEAN and rect is not None and not fig.legends:
        # No footnote and no figure legend: shrink the reserved bottom strip.
        rect = [rect[0], min(rect[1], .03), rect[2], rect[3]]
    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=rect)
    pdf.savefig(fig)
    if figdir:
        fig.savefig(os.path.join(figdir, name + ".png"), dpi=130,
                    bbox_inches="tight")
    plt.close(fig)


def _handles(models=None):
    """Legend handles (coloured lines) for `models`, default MODELS."""
    # MODELS is resolved at call time because main() reassigns it.
    if models is None:
        models = MODELS
    return [Line2D([], [], color=MCOL[m], lw=3, label=MLAB[m]) for m in models]


def model_legend(ax, models=None, **kw):
    """Model legend inside an axes."""
    ax.legend(handles=_handles(models), **kw)


def fig_model_legend(fig, models=None, **kw):
    """Model legend attached to the figure, below the axes, so it never covers data."""
    kw.setdefault("loc", "lower center")
    kw.setdefault("ncol", len(models if models is not None else MODELS))
    kw.setdefault("frameon", False)
    kw.setdefault("fontsize", 8.5)
    fig.legend(handles=_handles(models), **kw)


def table_page(pdf, figdir, name, title, colnames, rows, note=None,
               colw=None, fontsize=9, notesize=8):
    """Render a table as its own page (and PNG), with an optional note below."""
    nrow = len(rows)
    # Page height grows with the number of rows and of note lines.
    if CLEAN:
        note = None
    nlines = 0
    if note:
        nlines = sum(max(1, int(math.ceil(len(seg) / 118.0)))
                     for seg in note.split("\n"))
    fig = plt.figure(figsize=(11, min(9.6, 1.6 + .28 * nrow + .17 * nlines)))
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_title(title, size=13, weight="bold", loc="left", pad=16)
    # By default, column widths are proportional to each column's widest entry.
    if colw is None:
        wid = [max([len(str(h))] + [len(str(r[j])) for r in rows]) + 2
               for j, h in enumerate(colnames)]
        tot = float(sum(wid)) or 1.0
        colw = [w / tot for w in wid]
    t = ax.table(cellText=rows, colLabels=colnames, loc="upper center",
                 cellLoc="center", colWidths=colw)
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        if r == 0:
            cell.set_facecolor("#EFEFEF")
            cell.set_text_props(weight="bold")
    if note:
        _note(fig, .06, .03, note, size=notesize, color="#555555", va="bottom", wrap=True)
    pdf.savefig(fig)
    if figdir:
        fig.savefig(os.path.join(figdir, name + ".png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def _label_colour(rgba):
    """Text colour for a value printed on a marker of colour `rgba`.

    White on dark faces, near-black on light ones, by relative luminance.
    """
    r, g, b = rgba[0], rgba[1], rgba[2]
    lum = .299 * r + .587 * g + .114 * b
    return "white" if lum < .55 else "#222222"


def cluster_geometry(ncty):
    """Return (labels, x, y, edges) for a cluster set of size `ncty`.

    10: the ten Florida Panhandle counties, with lon/lat and their adjacency.
    48: the 6x8 rook lattice of the `sparse` DGM, numbered row-major
        (l = (r-1)*8 + c), which is also the DAGAR ordering.
    Other sizes: a near-square grid; rook edges are drawn only when the grid
    is exactly full.  Edges are 1-based (i, j) pairs.
    """
    if ncty == 10:
        return list(COUNTIES), list(CLON), list(CLAT), list(EDGES)
    nr, nc = (6, 8) if ncty == 48 else (int(math.ceil(math.sqrt(ncty))),) * 2
    while nr * nc < ncty:
        nc += 1
    lab, xs, ys = [], [], []
    for l in range(ncty):
        r, c = l // nc, l % nc
        lab.append("r%dc%d" % (r + 1, c + 1))
        xs.append(float(c))
        ys.append(float(nr - 1 - r))          # row 1 at the top
    ed = []
    if ncty == nr * nc:                        # a full grid: draw the rook edges
        for l in range(ncty):
            r, c = l // nc, l % nc
            if c + 1 < nc:
                ed.append((l + 1, l + 2))
            if r + 1 < nr:
                ed.append((l + 1, l + nc + 1))
    return lab, xs, ys, ed


def county_map(ax, vals, title, cmap="viridis", fmt="%.3f", lo=None, hi=None):
    """Draw one value per cluster as a coloured, labelled marker on the cluster graph."""
    for a, b in EDGES:
        ax.plot([CLON[a - 1], CLON[b - 1]], [CLAT[a - 1], CLAT[b - 1]],
                color="#BBBBBB", lw=.8, zorder=1)
    v = np.asarray(vals, dtype=float)
    lo = np.nanmin(v) if lo is None else lo
    hi = np.nanmax(v) if hi is None else hi
    rng = (hi - lo) or 1.0
    cm = plt.get_cmap(cmap)
    ncty = len(CLON)
    # Shrink markers and text when there are many clusters (e.g. 48 areas).
    msz = 520.0 if ncty <= 12 else max(60.0, 520.0 * 12.0 / ncty)
    vsz = 6.4 if ncty <= 12 else max(3.6, 6.4 * (msz / 520.0) ** .5)
    lsz = 5.6 if ncty <= 12 else max(3.2, 5.6 * (msz / 520.0) ** .5)
    yspan = (max(CLAT) - min(CLAT)) or 1.0
    for i in range(ncty):
        ok = np.isfinite(v[i])
        rgba = cm((v[i] - lo) / rng) if ok else (.87, .87, .87, 1.0)
        ax.scatter(CLON[i], CLAT[i], s=msz, color=rgba, edgecolor="#333333",
                   zorder=2, linewidths=.6)
        ax.text(CLON[i], CLAT[i], fmt % v[i] if ok else "-",
                ha="center", va="center", size=vsz,
                color=_label_colour(rgba) if ok else "#222222",
                weight="bold", zorder=3)
        if ncty <= 12:
            ax.text(CLON[i], CLAT[i] - .13, COUNTIES[i], ha="center", size=lsz,
                    color="#444444", zorder=3)
    ax.set_title(title, size=9.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylim(min(CLAT) - .13 * yspan - (.13 if ncty <= 12 else 0),
                max(CLAT) + .12 * yspan)
    ax.set_xlim(min(CLON) - .06 * ((max(CLON) - min(CLON)) or 1.0),
                max(CLON) + .06 * ((max(CLON) - min(CLON)) or 1.0))
    if ncty > 12:
        # Lattice in grid units: equal aspect keeps neighbouring markers apart
        # so the horizontal rook edges stay visible.
        ax.set_aspect("equal", adjustable="box")
    for sp in ax.spines.values():
        sp.set_visible(False)


def map_colorbar(fig, axes, lo, hi, cmap, label):
    """One shared colorbar for a row of county_map panels."""
    sm = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(lo, hi),
                               cmap=plt.get_cmap(cmap))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=list(axes), fraction=.021, pad=.012)
    cb.set_label(label, size=8)
    cb.ax.tick_params(labelsize=7)
    return cb


# ==========================================================================
def main():
    """Read one scenario's summary CSVs and write the atlas PDF and PNGs."""
    if len(sys.argv) < 2:
        die("usage: scenario_report.py OUTDIR [PDF]")
    out = os.path.abspath(sys.argv[1])
    if os.path.isdir(os.path.join(out, "cpp", "summary")):
        out = os.path.join(out, "cpp")
    if not os.path.isdir(os.path.join(out, "summary")):
        die("%s/summary not found -- point me at the engine --outdir" % out)
    here = os.path.dirname(os.path.abspath(__file__))          # .../report
    pdf_path = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 \
        else os.path.join(here, "scenario_report.pdf")
    figdir = os.path.join(os.path.dirname(pdf_path), "scenario_figs")
    os.makedirs(figdir, exist_ok=True)

    print("reading  : %s/summary" % out)
    if DROP_MODELS:
        print("dropping : %s" % ", ".join(sorted(DROP_MODELS)))
    M = read_csvs(sorted(glob.glob(os.path.join(out, "summary", "**", "*.metrics.csv"),
                                   recursive=True)))
    M = drop_models(M)
    if M is None or len(M) == 0:
        die("no metrics CSVs under %s/summary" % out)
    P = read_csvs(sorted(glob.glob(os.path.join(out, "summary", "**", "*.params.csv"),
                                   recursive=True)))
    P = drop_models(P)
    R = read_csvs(sorted(glob.glob(os.path.join(out, "summary", "**", "*.runtime.csv"),
                                   recursive=True)))
    R = drop_models(R)
    CAL = read_csvs(sorted(glob.glob(os.path.join(out, "summary", "**", "*.calib.csv"),
                                     recursive=True)))
    CAL = drop_models(CAL)
    # ROC curves are drawn only for the reference arm, so read only those files.
    ROC = read_csvs(sorted(glob.glob(os.path.join(out, "summary", "**",
                                                  "*_probit_none_on.roc.csv"),
                                     recursive=True)))
    ROC = drop_models(ROC)
    pdpdir = os.path.join(here, "data", "pdp")
    P1 = read_csvs(sorted(glob.glob(os.path.join(pdpdir, "*.pdp1d.csv"))))
    P1 = drop_models(P1)
    P2 = read_csvs(sorted(glob.glob(os.path.join(pdpdir, "*.pdp2d.csv"))))
    P2 = drop_models(P2)

    Ks = sorted(set(int(v) for v in M.c["K"]))
    Ns = sorted(set(int(v) for v in M.c["n"]))
    if len(Ks) != 1 or len(Ns) != 1:
        print("  NOTE: data span K=%s n=%s; this atlas describes ONE scenario --"
              " using K=%d, n=%d" % (Ks, Ns, max(Ks), max(Ns)))
    K, N = max(Ks), max(Ns)
    M = M.where([int(a) == K and int(b) == N for a, b in zip(M.c["K"], M.c["n"])])
    if P is not None:
        P = P.where([int(a) == K and int(b) == N for a, b in zip(P.c["K"], P.c["n"])])
    if R is not None:
        R = R.where([int(a) == K and int(b) == N for a, b in zip(R.c["K"], R.c["n"])])
    if CAL is not None:
        CAL = CAL.where([int(a) == K and int(b) == N for a, b in zip(CAL.c["K"], CAL.c["n"])])
    if ROC is not None:
        ROC = ROC.where([int(a) == K and int(b) == N for a, b in zip(ROC.c["K"], ROC.c["n"])])

    reps = sorted(set(int(v) for v in M.c["rep"]))
    nfit = len(set(zip(M.c["rep"], M.c["method"])))

    # Only methods with the full number of replications are reported; methods
    # with fewer (e.g. runs still in progress) are excluded, not ranked unevenly.
    nrep_by_method = defaultdict(set)
    for r, mm in zip(M.c["rep"], M.c["method"]):
        nrep_by_method[mm].add(r)
    nrep_full = max(len(v) for v in nrep_by_method.values())
    nmeth_all = len(nrep_by_method)
    meths = sorted(m for m, v in nrep_by_method.items() if len(v) == nrep_full)
    partial = sorted(m for m, v in nrep_by_method.items() if len(v) < nrep_full)

    # Describe any exclusion in the document (cover and captions), not only on
    # stdout.
    link_of = {}
    for mm, lk in zip(M.c["method"], M.c["link"]):
        link_of[mm] = lk
    excl_links = sorted(set(link_of.get(m, "?") for m in partial))
    excl_reps = sorted(set(len(nrep_by_method[m]) for m in partial))
    # Replication count(s) of the excluded methods as text ("0" if none).
    if not excl_reps:
        excl_rng = "0"
    elif len(excl_reps) == 1:
        excl_rng = "%d" % excl_reps[0]
    else:
        excl_rng = "%d-%d" % (min(excl_reps), max(excl_reps))
    excl_what = ("all %s arms" % excl_links[0] if len(excl_links) == 1 and partial
                 else "%d arms" % len(partial))
    EXCL_SHORT = ""
    EXCL_LONG = ""
    if partial:
        EXCL_SHORT = ("%d arms (%s) -- %s of %d replications, cancelled not failed"
                      % (len(partial), excl_what, excl_rng, nrep_full))
        EXCL_LONG = (
            "EXCLUDED: %d of the %d fitted arms do not appear anywhere in this report -- %s. "
            "Those runs were CANCELLED before completing, not failed: they finished only %s of "
            "the %d replications, and a method fitted on %s replications cannot be ranked beside "
            "one fitted on %d without making the ranking a function of who finished."
            % (len(partial), nmeth_all, excl_what, excl_rng, nrep_full, excl_rng, nrep_full))
        print("  EXCLUDED from rankings (incomplete replication): %d methods -- %s"
              % (len(partial), ", ".join("%s[%d/%d]" % (m, len(nrep_by_method[m]), nrep_full)
                                         for m in partial[:6])
                 + (" ..." if len(partial) > 6 else "")))
        M = M.where([mm in meths for mm in M.c["method"]])
    print("  K=%d  n=%d  reps=%d  methods=%d  fits=%d" % (K, N, len(reps), len(meths), nfit))

    # ---- Arms present in the data --------------------------------------
    # The panel set is the models found in the data (BART arms, plus RF and
    # BKMR when the competitors were run).  The reference arm per model is the
    # probit / unweighted / cluster-effect-on method, whose spatial level is
    # `on` (DAGAR) for BART arms and `iid` for the competitors.
    global MODELS, FOCUS_ON, FOCUS_OFF
    present = set(M.s("model"))
    MODELS = [m for m in MODEL_ORDER if m in present]
    unknown = sorted(present - set(MODEL_ORDER))
    if unknown:
        print("  WARNING: tree holds unknown model(s) %s -- not plotted" % ", ".join(unknown))
    fon, foff = {}, {}
    for meth, lk, wt, sp in zip(M.s("method"), M.s("link"), M.s("weight"), M.s("spatial")):
        mm = meth.split("_")[0]
        if lk != "probit" or wt != "none":
            continue
        if sp in ("on", "iid"):
            fon[mm] = meth
        elif sp == "off":
            foff[mm] = meth
    for m in MODELS:
        if m in fon:
            FOCUS_ON[m] = fon[m]
        if m in foff:
            FOCUS_OFF[m] = foff[m]
    missing = [m for m in MODELS if m not in fon]
    if missing:
        print("  NOTE: no probit/unweighted/cluster-ON arm for %s" % ", ".join(missing))

    # ---- derived per-row quantities -------------------------------------
    scope = M.s("scope")
    prev = M.num("prev")
    M.c["f1_y"] = list(f1_from(M.num("sens_y"), M.num("spec_y"), prev))
    M.c["f1_05"] = list(f1_from(M.num("sens_05"), M.num("spec_05"), prev))
    M.c["mse"] = list(M.num("rmse") ** 2)

    OUT_ROWS = M.where(scope == "outcome")            # per outcome (over all counties)
    OC_ROWS = M.where(scope == "outcome_county")      # per outcome x county

    # ---- Cluster set, from the data -------------------------------------
    # Ten Panhandle counties for most DGMs; a 48-area 6x8 lattice for `sparse`.
    global COUNTIES, CLON, CLAT, EDGES
    CIDS = sorted(set(int(c) for c in OC_ROWS.num("county"))) if len(OC_ROWS) else []
    NCTY = len(CIDS) or 10
    COUNTIES, CLON, CLAT, EDGES = cluster_geometry(NCTY)
    CLAB = list(COUNTIES)
    CTICK = max(3.2, min(8.0, 64.0 / NCTY))       # tick size that fits NCTY columns
    CROT = 30 if NCTY <= 12 else 90

    # ---- Realised imbalance ---------------------------------------------
    # Label each imbalance category with its realised mean prevalence, and
    # find the widest within-category spread (the sign flip s_k = -1 for odd k
    # makes outcomes in one category differ in prevalence).
    _op = agg([OUT_ROWS.num("outcome").astype(int).astype(str)], OUT_ROWS.num("prev"))
    prev_by_outcome = {int(k[0]): v for k, v in _op.items()}
    cat_by_outcome = {}
    for o, c in zip(OUT_ROWS.num("outcome").astype(int), OUT_ROWS.s("category")):
        cat_by_outcome[int(o)] = c
    cat_members = defaultdict(list)
    for o, c in cat_by_outcome.items():
        cat_members[c].append(o)
    for c, ks in cat_members.items():
        ps = [prev_by_outcome[o] for o in ks]
        CATLAB[c] = "%s (%.1f%%)" % (c, 100.0 * float(np.mean(ps)))
    # widest within-category relative spread, and which category / outcomes it is
    spread_pct, spread_cat, spread_lo, spread_hi = 0.0, "", (0, 0.0), (0, 0.0)
    for c, ks in cat_members.items():
        ps = {o: prev_by_outcome[o] for o in ks}
        klo = min(ps, key=ps.get); khi = max(ps, key=ps.get)
        if ps[klo] > 0:
            s = 100.0 * (ps[khi] - ps[klo]) / ps[klo]
            if s > spread_pct:
                spread_pct, spread_cat = s, c
                spread_lo, spread_hi = (klo, ps[klo]), (khi, ps[khi])

    # ---- test-set allocation across counties (random, not equal) ---------
    _npts = OC_ROWS.num("npts")
    npts_lo, npts_hi = int(np.nanmin(_npts)), int(np.nanmax(_npts))
    npts_mean = float(np.nanmean(_npts))
    ntest = int(np.nanmax(OUT_ROWS.num("npts")))

    # ---- DGM and design -------------------------------------------------
    # The design depends on the DGM: `highdim` has 12 exposure classes (74
    # design columns) and `sparse` a 48-area lattice instead of 10 counties.
    DGM = "?"
    if "dgm" in M.c:
        dgs = sorted(set(M.s("dgm")))
        DGM = "+".join(dgs)
        if len(dgs) > 1:
            print("  WARNING: this tree mixes %d DGMs (%s) -- aggregate ONE dgm at a time"
                  % (len(dgs), DGM))
    EXPO_BY_DGM = {"highdim": "72 in 12 classes of 6, + 2 confounders (74 design columns)"}
    CLUS_BY_DGM = {"sparse": "48 areas, 6x8 rook lattice (DAGAR)"}
    ncounty = NCTY if len(OC_ROWS) else 0
    clus = CLUS_BY_DGM.get(DGM, "10 Florida Panhandle counties (DAGAR)")
    if ncounty:
        clus += "  [%d present in the data]" % ncounty

    # ---- MCMC settings, from the .done sentinels ------------------------
    # Each sentinel records the niter/burnin/thin/ntest of its fit.  The cover
    # reports them, and flags a cell that mixes different settings.
    stamps = defaultdict(int)
    npoint = 0
    for sf in glob.glob(os.path.join(out, "fits", "K%d_n%d" % (K, N), "rep*", "*.done")):
        # the engine writes `key value` lines; tolerate `key=value` too
        rec = {}
        try:
            with open(sf) as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line.split(" ")[0]:
                        kk, vv = line.split("=", 1)
                    else:
                        parts = line.split(None, 1)
                        if len(parts) != 2:
                            continue
                        kk, vv = parts
                    rec[kk] = vv.strip()
        except OSError:
            continue
        # Point estimators (the random forest) run no chain: their sentinel has
        # `estimator point` and thin = 0.  Count them separately, outside the
        # draw-count arithmetic and the mixed-settings check.
        if rec.get("estimator") == "point" or rec.get("thin") in ("0", 0):
            npoint += 1
        elif all(kk in rec for kk in ("niter", "burnin", "thin", "ntest")):
            stamps["%s sweeps / burn-in %s / thin %s -> %d draws, ntest %s"
                   % (rec["niter"], rec["burnin"], rec["thin"],
                      (int(rec["niter"]) - int(rec["burnin"]) - 1) // int(rec["thin"]) + 1,
                      rec["ntest"])] += 1
        else:
            stamps["UNSTAMPED sentinel (legacy)"] += 1
    if len(stamps) == 1:
        chain_txt = list(stamps)[0]
    elif len(stamps) > 1:
        chain_txt = ("*** MIXED: %d different chain settings in this cell -- %s ***"
                     % (len(stamps), "; ".join("%s (x%d)" % (k, v) for k, v in
                                               sorted(stamps.items(), key=lambda kv: -kv[1]))))
        print("  WARNING: " + chain_txt)
    else:
        chain_txt = "not recorded (no .done sentinels found next to the fits)"
    if npoint:
        chain_txt += ("   [+ %d point-estimator fit(s) with no chain: the one-shot "
                      "random forest runs no MCMC]" % npoint)

    meta = [
        ("data-generating mechanism", DGM),
        ("scenario", "K = %d outcomes, n = %d training observations" % (K, N)),
        ("replications", "%d" % len(reps)),
        # The fitted factorial is described from the data: the DGM is probit
        # (pi = Phi(eta)), so a run may omit the logit arms.
        ("methods shown", "%d of %d fitted arms (%d models x %d link%s x %d weighting%s "
                          "x spatial %s)"
                          % (len(meths), nmeth_all,
                             len(set(mm.split("_")[0] for mm in nrep_by_method)),
                             len(set(M.s("link"))),
                             "" if len(set(M.s("link"))) == 1 else "s",
                             len(set(M.s("weight"))),
                             "" if len(set(M.s("weight"))) == 1 else "s",
                             "/".join(sorted(set(M.s("spatial")))))),
        ("link", "%s -- the DGM is PROBIT (pi = Phi(eta)) whatever link is fitted"
                 % "+".join(sorted(set(M.s("link"))))),
        ("methods excluded", (EXCL_SHORT if EXCL_SHORT else "none")),
        ("fits in this report", "%d" % nfit),
        ("exposures", EXPO_BY_DGM.get(DGM,
                      "48 in 8 classes of 6, + 2 confounders (50 design columns)")),
        ("clusters", clus),
        ("test set", "%d held-out points, allocated to counties at random "
                     "(mean %.0f per county, observed %d-%d)"
                     % (ntest, npts_mean, npts_lo, npts_hi)),
        ("chain", chain_txt),
    ]
    if R is not None and len(R):
        ni = sorted(set(R.c["method"]))
        meta.append(("runtime", "%.1f core-hours over %d fits"
                     % (np.nansum(R.num("runtime_seconds")) / 3600.0, len(R))))

    # Design constants for the scenario_math cover (as in the engine's
    # set_dgm()): `highdim` changes the exposure block, `sparse` the graph.
    # L is the designed cluster count, not the number present in the data.
    math_meta = dict(dgm=DGM, K=K, n=N,
                     G=12 if DGM == "highdim" else 8,
                     L=48 if DGM == "sparse" else 10,
                     p=72 if DGM == "highdim" else 48, q=2,
                     nrep=len(reps), ntest=int(ntest),
                     lattice=(DGM == "sparse"))

    pdf = PdfPages(pdf_path)
    title_page(pdf, meta, math=math_meta)

    # ==================================================================
    # SECTION A: predictive accuracy (pooled over clusters)
    # ==================================================================
    section_page(pdf, "A", "Predictive accuracy",
                 "Every metric here is computed on the held-out test set (%d points drawn at random\n"
                 "from the same design) POOLED over clusters -- one number per outcome component\n"
                 "over all test points at once, NOT a macro-average of the 10 per-county values --\n"
                 "and is then macro-averaged over the %d outcome components, so each replication\n"
                 "contributes one number per method.\n\n"
                 "A1/A2 plot the mean over the %d replications with +/- 1 standard-error bars.\n"
                 "A3/A4 plot the replication-level DISTRIBUTION as boxplots (median, inter-quartile\n"
                 "box, 1.5 x IQR whiskers, outlying replications as points) -- not means and SEs.\n\n"
                 "RMSE / MSE are against the TRUE probability pi of the data-generating mechanism,\n"
                 "not against the binary outcome, so they measure probability recovery directly.\n"
                 "F1, sensitivity and specificity use the Youden-optimal threshold.\n\n"
                 "READ THE TWO SG-BART CURVES SEPARATELY. 'SG-BART (ours)' is the proposed method --\n"
                 "one prior scale shared by all exposure classes, which is what the package fits.\n"
                 "'SG-BART (oracle scales)' sets class g's prior scale from the DGM's true amplitude\n"
                 "a_g; it is an unattainable ceiling, reported so the gap between the two shows what\n"
                 "perfect prior tuning would be worth. Headline numbers below are the OURS numbers.\n\n"
                 "%s"
                 % (ntest, K, len(reps),
                    EXCL_LONG if EXCL_LONG else "All fitted arms are shown."))

    rep_a = OUT_ROWS.s("rep"); meth_a = OUT_ROWS.s("method"); mod_a = OUT_ROWS.s("model")
    METRICS = [("rmse", "RMSE(pi)", False), ("mse", "MSE(pi)", False),
               ("auc", "AUC", True), ("f1_y", "F1 (Youden)", True),
               ("sens_y", "Sensitivity", True), ("spec_y", "Specificity", True),
               ("brier", "Brier", False), ("logloss", "Log loss", False)]

    # macro[key][(rep, method)] = metric averaged over the K outcomes
    macro = {}
    for key, _, _ in METRICS:
        macro[key] = agg([rep_a, meth_a], OUT_ROWS.num(key))

    def meth_model(m):
        """Model stem of a method name, e.g. 'ubart_probit_none_on' -> 'ubart'."""
        return m.split("_")[0]

    # --- A1/A2: every fully replicated method ranked by RMSE and by AUC
    #     (bar = mean over replications, whisker = +/- 1 SE)
    for key, lab, hi_good in (("rmse", "RMSE(pi)", False), ("auc", "AUC", True)):
        stats = []
        for m in meths:
            vals = [v for (r, mm), v in macro[key].items() if mm == m]
            mu, se = mean_se(vals)
            stats.append((mu, se, m))
        stats.sort(key=lambda t: -t[0] if hi_good else t[0])
        fig = plt.figure(figsize=(11, 9))
        ax = fig.add_subplot(111)
        ypos = np.arange(len(stats))[::-1]
        for y, (mu, se, m) in zip(ypos, stats):
            c = MCOL[meth_model(m)]
            ax.barh(y, mu, color=c, alpha=.85, height=.72)
            if np.isfinite(se):
                ax.errorbar(mu, y, xerr=se, color="#222222", lw=1, capsize=2)
        ax.set_yticks(ypos)
        ax.set_yticklabels([s[2].replace("_", " / ") for s in stats], size=6.6)
        ax.set_xlabel(lab)
        ax.set_title("A%d. The %d fully-replicated methods ranked by %s  "
                     "(K=%d, n=%d, %d reps)"
                     % (1 if key == "rmse" else 2, len(meths), lab, K, N, len(reps)),
                     size=12, weight="bold")
        if hi_good:
            ax.set_xlim(.5, min(1.0, max(s[0] for s in stats) * 1.04))
        ax.grid(axis="x", color="#EEEEEE")
        ax.set_axisbelow(True)
        # Legend where the bars are shortest: RMSE is sorted ascending (short
        # bars on top), AUC descending (short bars at the bottom).
        model_legend(ax, loc="lower right" if hi_good else "upper right",
                     fontsize=8, framealpha=.95)
        cap = []
        if hi_good:
            cap.append("AXIS BREAK: the AUC axis starts at 0.5 (chance), not 0, so bar LENGTHS are "
                       "NOT proportional to AUC and the visual gaps are exaggerated -- read the "
                       "bar ENDS against the axis, not the coloured areas. (A1 starts at 0.)")
        else:
            cap.append("The RMSE axis starts at 0, so bar lengths here ARE proportional. "
                       "(A2's AUC axis starts at 0.5 and is not.)")
        if EXCL_LONG:
            cap.append(EXCL_LONG)
        _note(fig, .5, .022, "\n".join(cap), ha="center", va="bottom", size=7.6,
                 color="#555555", wrap=True)
        finish(fig, pdf, figdir, "A%d_rank_%s" % (1 if key == "rmse" else 2, key),
               rect=[0, .075, 1, 1])

    # --- A3 (cluster effect on) / A4 (off): reference arm, every metric,
    #     boxplots over replications, one box per model
    for arm, armlab, tag in ((FOCUS_ON, "spatial ON", "A3"), (FOCUS_OFF, "spatial OFF", "A4")):
        fig, axes = plt.subplots(2, 4, figsize=(13.5, 7))
        for ax, (key, lab, hi_good) in zip(axes.ravel(), METRICS):
            data, cols = [], []
            for m in MODELS:
                vals = [v for (r, mm), v in macro[key].items() if mm == arm[m]]
                data.append([v for v in vals if np.isfinite(v)] or [np.nan])
                cols.append(MCOL[m])
            bp = ax.boxplot(data, patch_artist=True, widths=.62,
                            medianprops=dict(color="#222222"))
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c); patch.set_alpha(.75)
            ax.set_xticks(range(1, len(MODELS) + 1))
            ax.set_xticklabels([MTICK[m] for m in MODELS], rotation=0,
                               ha="center", size=6.5)
            ax.set_title(lab, size=10, weight="bold")
            ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
        fig.suptitle("%s. Reference arm (probit / unweighted / %s): replication-level "
                     "distributions (boxplots),\npooled over clusters and macro-averaged "
                     "over the %d outcome components" % (tag, armlab, K),
                     size=12, weight="bold")
        finish(fig, pdf, figdir, "%s_box_%s" % (tag, "on" if "ON" in armlab else "off"))

    # --- A5: reference-arm mean of every metric, one row per model
    rows = []
    for m in MODELS:
        r = [MLAB[m]]
        for key, lab, _ in METRICS:
            mu, se = mean_se([v for (rr, mm), v in macro[key].items() if mm == FOCUS_ON[m]])
            r.append("%.4f" % mu if np.isfinite(mu) else "-")
        rows.append(r)
    table_page(pdf, figdir, "A5_tab_headline",
               "A5. Reference arm (probit / unweighted / spatial ON), mean over %d replications"
               % len(reps),
               ["model"] + [l for _, l, _ in METRICS], rows,
               note="POOLED over the 10 clusters (each metric is computed on all %d test points "
                    "at once, not averaged over per-county values) and then macro-averaged over "
                    "the %d outcome components. RMSE/MSE are against the true probability pi.\n"
                    "The PROPOSED method is the 'SG-BART (ours)' row -- equal leaf-prior scale for "
                    "every exposure class, which is what the package fits. The 'SG-BART (oracle "
                    "scales)' row sets class g's prior scale from the DGM's true amplitude a_g and "
                    "is an unattainable upper bound; quote it as a ceiling, never as the method."
                    % (ntest, K))

    # --- A6: paired within-replication contrasts, SG-BART minus uBART / iBART
    # (* marks |mean / SE| > 3).  SG-BART (ours) rows come first.
    crows = []
    CONTRAST_M = [m for m in ("sgbarteq", "sgbart") if m in MODELS]
    CONTRAST_REF = [m for m in ("ubart", "ibart") if m in MODELS]
    for m in CONTRAST_M:
        for ref in CONTRAST_REF:
            row = ["%s - %s" % (MLAB[m], MLAB[ref])]
            for key, lab, _ in METRICS:
                d = []
                for r in reps:
                    a = macro[key].get((str(r), FOCUS_ON[m]))
                    b = macro[key].get((str(r), FOCUS_ON[ref]))
                    if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                        d.append(a - b)
                mu, se = mean_se(d)
                if not np.isfinite(mu):
                    row.append("-")
                else:
                    star = ""
                    if np.isfinite(se) and se > 0 and abs(mu / se) > 3:
                        star = "*"
                    row.append("%+.4f%s" % (mu, star))
            crows.append(row)
    # Monte-Carlo noise floor: uBART vs iBART with spatial off (the same model)
    nrow = ["noise floor: uBART - iBART (sp. off)"]
    for key, lab, _ in METRICS:
        d = []
        for r in reps:
            a = macro[key].get((str(r), FOCUS_OFF["ubart"]))
            b = macro[key].get((str(r), FOCUS_OFF["ibart"]))
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                d.append(a - b)
        mu, se = mean_se(d)
        nrow.append("%+.4f" % mu if np.isfinite(mu) else "-")
    crows.append(nrow)
    table_page(pdf, figdir, "A6_tab_contrasts",
               "A6. Paired contrasts within replication (probit / unweighted / spatial ON)",
               ["contrast"] + [l for _, l, _ in METRICS], crows,
               note="Each entry is the mean over replications of the WITHIN-replication "
                    "difference. * marks |mean/SE| > 3. Every metric is pooled over the 10 "
                    "clusters and macro-averaged over the %d outcome components. The last row "
                    "is the declared Monte-Carlo noise floor: with spatial=off uBART and iBART "
                    "are the same model, so any contrast of comparable size is indistinguishable "
                    "from noise.\n"
                    "THE HEADLINE CONTRASTS ARE THE 'SG-BART (ours)' ROWS -- the equal-scale "
                    "model the package actually fits, against the two unblocked BARTs."
                    "%s" % (K, ""
                    if "sgbart" not in MODELS else
                    " The 'SG-BART (oracle scales)' rows use class prior scales taken from the "
                    "DGM's true amplitudes a_g, which no analyst can set; they bound how much "
                    "further perfect prior tuning could go and must not be quoted as the "
                    "method's performance."),
               fontsize=8)

    # ==================================================================
    # SECTION B: per outcome component
    # ==================================================================
    section_page(pdf, "B", "Per outcome component",
                 "The K = %d outcome components differ in rarity: they fall into %d imbalance\n"
                 "categories, whose REALISED mean prevalences in this scenario are %s.\n"
                 "Each panel is computed on all test points POOLED over the 10 clusters (it is not\n"
                 "an average of the 10 per-county values) and then averaged over the %d\n"
                 "replications, so it isolates how performance depends on the outcome itself.\n\n"
                 "Note that the sign flip s_k = -1 for odd k applies to a skewed signal, so two\n"
                 "outcomes in the SAME category differ in realised prevalence by as much as %.0f%%\n"
                 "relative (%s: k=%d at %.4f vs k=%d at %.4f). A category mean is therefore not an\n"
                 "average over exchangeable outcomes."
                 % (K, len(cat_members),
                    ", ".join("%s %.1f%%" % (c, 100.0 * float(np.mean(
                        [prev_by_outcome[o] for o in cat_members[c]])))
                        for c in CATS if c in cat_members),
                    len(reps), spread_pct, spread_cat,
                    spread_lo[0], spread_lo[1], spread_hi[0], spread_hi[1]))

    o_out = OUT_ROWS.num("outcome").astype(int)
    cat_out = OUT_ROWS.s("category")
    outcomes = sorted(set(o_out))
    o2cat = {}
    for o, c in zip(o_out, cat_out):
        o2cat[int(o)] = c

    # B: one figure per metric; reference arm, one line per model across outcomes
    for key, lab, _ in METRICS[:6]:
        vals = OUT_ROWS.num(key)
        fig = plt.figure(figsize=(12, 5.4))
        ax = fig.add_subplot(111)
        A = agg([OUT_ROWS.s("method"), o_out.astype(str)], vals)
        for m in MODELS:
            y = [A.get((FOCUS_ON[m], str(o)), np.nan) for o in outcomes]
            ax.plot(outcomes, y, "-o", color=MCOL[m], label=MLAB[m], ms=5, lw=1.8)
        # Shade each imbalance category, labelled inside the axes; the model
        # legend sits below the axes.
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + .13 * (hi_y - lo_y))
        seen = set()
        for o in outcomes:
            c = o2cat.get(o, "")
            if c not in seen:
                seen.add(c)
                grp = [x for x in outcomes if o2cat.get(x) == c]
                ax.axvspan(min(grp) - .5, max(grp) + .5,
                           color={"extreme": "#F5E6E6", "high": "#EDF1F7",
                                  "moderate": "#EAF3EA"}.get(c, "#F2F2F2"),
                           zorder=0)
                ax.text((min(grp) + max(grp)) / 2, .975, CATLAB.get(c, c),
                        transform=ax.get_xaxis_transform(),
                        ha="center", va="top", size=8, color="#555555", zorder=4)
        ax.set_xticks(outcomes)
        ax.set_xlabel("outcome component k")
        ax.set_ylabel(lab)
        ax.set_title("B. %s by outcome component (probit / unweighted / spatial ON, "
                     "pooled over clusters, averaged over %d reps)" % (lab, len(reps)),
                     size=11, weight="bold")
        ax.grid(color="#EEEEEE"); ax.set_axisbelow(True)
        fig_model_legend(fig)
        finish(fig, pdf, figdir, "B_outcome_%s" % key, rect=[0, .075, 1, 1])

    # B table: metrics averaged over the outcomes of each imbalance category
    brows = []
    for c in CATS:
        if c not in set(cat_out):
            continue
        for m in MODELS:
            sel = [(mm == FOCUS_ON[m]) and (cc == c)
                   for mm, cc in zip(OUT_ROWS.c["method"], cat_out)]
            sub = OUT_ROWS.where(sel)
            if len(sub) == 0:
                continue
            brows.append([CATLAB.get(c, c), MLAB[m]] +
                         ["%.4f" % np.nanmean(sub.num(k)) for k, _, _ in METRICS[:6]])
    table_page(pdf, figdir, "B_tab_category",
               "B. Metrics by imbalance category (probit / unweighted / spatial ON)",
               ["category", "model"] + [l for _, l, _ in METRICS[:6]], brows,
               note="Each outcome's metric is computed on all %d test points POOLED over the 10 "
                    "clusters; the table then averages over the outcomes in each category and "
                    "over %d replications. Category labels carry the REALISED mean prevalence."
                    % (ntest, len(reps)), fontsize=8)

    # ==================================================================
    # SECTION C: per cluster (county)
    # ==================================================================
    section_page(pdf, "C", "Per cluster (county)",
                 "The spatial clusters are: %s. The DAGAR field is\n"
                 "defined on their adjacency graph. This is the ONE section built from the engine's\n"
                 "per-county rows: each panel averages the %d per-county values over the %d outcome\n"
                 "components and the %d replications, isolating how performance varies in space.\n\n"
                 "Test points are allocated to counties by a random multinomial draw with equal\n"
                 "probabilities -- NOT in equal fixed shares. Per-county counts therefore average\n"
                 "%.0f but range %d to %d across counties and replications, so a county's curve\n"
                 "rests on a slightly different amount of support from one replication to the next."
                 % (CLUS_BY_DGM.get(DGM, "10 Florida Panhandle counties"),
                    NCTY, K, len(reps), npts_mean, npts_lo, npts_hi))

    cty = OC_ROWS.num("county").astype(int)
    # C: one figure per metric; reference arm, one line per model across clusters
    for key, lab, _ in METRICS[:6]:
        A = agg([OC_ROWS.s("method"), cty.astype(str)], OC_ROWS.num(key))
        fig = plt.figure(figsize=(12, 5.2))
        ax = fig.add_subplot(111)
        xs = list(CIDS)
        for m in MODELS:
            y = [A.get((FOCUS_ON[m], str(c)), np.nan) for c in xs]
            ax.plot(xs, y, "-o", color=MCOL[m], label=MLAB[m], ms=5, lw=1.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(CLAB, rotation=CROT, ha="right", size=min(8.0, CTICK))
        ax.set_ylabel(lab)
        ax.set_title("C. %s by cluster (probit / unweighted / spatial ON, averaged over "
                     "outcome components and %d reps)" % (lab, len(reps)),
                     size=11, weight="bold")
        ax.grid(color="#EEEEEE"); ax.set_axisbelow(True)
        fig_model_legend(fig)
        finish(fig, pdf, figdir, "C_county_%s" % key, rect=[0, .075, 1, 1])

    # C maps: per-cluster RMSE and AUC, one panel per model, common colour scale
    for key, lab, cmap, rev in (("rmse", "RMSE(pi)", "viridis_r", True),
                                ("auc", "AUC", "viridis", False)):
        A = agg([OC_ROWS.s("method"), cty.astype(str)], OC_ROWS.num(key))
        allv = [A.get((FOCUS_ON[m], str(c)), np.nan) for m in MODELS for c in CIDS]
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        fig, axes = plt.subplots(1, len(MODELS), figsize=(2.7 * len(MODELS), 3.6))
        for ax, m in zip(axes, MODELS):
            county_map(ax, [A.get((FOCUS_ON[m], str(c)), np.nan) for c in CIDS],
                       MLAB[m], cmap=cmap, lo=lo, hi=hi)
        map_colorbar(fig, axes, lo, hi, cmap, lab)
        fig.suptitle("C. %s per cluster, common colour scale (probit / unweighted / spatial ON)"
                     % lab, size=12, weight="bold")
        pdf.savefig(fig)
        fig.savefig(os.path.join(figdir, "C_map_%s.png" % key), dpi=130, bbox_inches="tight")
        plt.close(fig)

    # C heatmaps: RMSE by outcome x cluster for SG-BART (ours) and uBART (else
    # the first two models present), one page each on a shared colour scale.
    HEAT = tuple(m for m in ("sgbarteq", "ubart") if m in MODELS)[:2] \
        or tuple(MODELS[:2])
    Zs_heat, hlo, hhi = {}, np.inf, -np.inf
    for m in HEAT:
        A = agg([OC_ROWS.s("method"), OC_ROWS.num("outcome").astype(int).astype(str),
                 cty.astype(str)], OC_ROWS.num("rmse"))
        Z = np.full((len(outcomes), NCTY), np.nan)
        for i, o in enumerate(outcomes):
            for j, c in enumerate(CIDS):
                Z[i, j] = A.get((FOCUS_ON[m], str(o), str(c)), np.nan)
        Zs_heat[m] = Z
        hlo = min(hlo, float(np.nanmin(Z))); hhi = max(hhi, float(np.nanmax(Z)))
    for m in HEAT:
        Z = Zs_heat[m]
        fig = plt.figure(figsize=(9.5, 1.9 + .34 * len(outcomes)))
        ax = fig.add_subplot(111)
        im = ax.imshow(Z, aspect="auto", cmap="viridis_r", vmin=hlo, vmax=hhi)
        ax.set_xticks(range(NCTY))
        ax.set_xticklabels(CLAB, rotation=35 if NCTY <= 12 else 90, ha="right",
                           size=min(7.5, CTICK))
        ax.set_yticks(range(len(outcomes)))
        ax.set_yticklabels(["k=%d (%s)" % (o, o2cat.get(o, "")) for o in outcomes], size=7.5)
        fig.colorbar(im, ax=ax, label="RMSE(pi)")
        ax.set_title("C. %s: RMSE by outcome component x cluster" % MLAB[m],
                     size=11, weight="bold")
        _note(fig, .012, .012, "Colour scale is SHARED with the other C heatmap (%s), range "
                             "%.3f-%.3f, so the two pages are directly comparable. This pair "
                             "contrasts the ORACLE-scale ceiling with uBART, not the proposed "
                             "model: for SG-BART (ours) read the per-cluster panels above."
                 % (" / ".join(MLAB[x] for x in HEAT), hlo, hhi),
                 size=7.5, color="#555555", va="bottom")
        finish(fig, pdf, figdir, "C_heat_%s" % m, rect=[0, .045, 1, 1])

    # ==================================================================
    # SECTION H: outcome component x cluster metrics
    #   H-a (H1)     one value per (component k, cluster l) cell, averaged
    #                over replications; heatmaps
    #   H-b (H2, H3) those cell values macro-averaged over clusters, per k
    #   H-c (H4, H5) H-b against the pooled per-component value of section B
    #                (scope='outcome'), a different estimator
    # ==================================================================
    section_page(pdf, "H", "Component x cluster specific metrics",
                 "Sections A and B report metrics POOLED over clusters; section C macro-averages\n"
                 "the per-county rows over the outcome components. This section keeps BOTH indices.\n\n"
                 "H-a  For every (outcome component k, cluster l) cell the engine writes one row per\n"
                 "     fit (scope='outcome_county', %d rows per fit). Each heatmap cell is that\n"
                 "     cell's metric averaged over the %d replications: rows are the %d components\n"
                 "     (labelled with their imbalance category), columns the %d clusters. Within one\n"
                 "     figure the %d model panels share a single colour scale, so the panels are\n"
                 "     directly comparable; the scale is NOT shared across figures.\n\n"
                 "H-b  Component-specific = the H-a values MACRO-AVERAGED over the %d clusters:\n"
                 "     the unweighted mean of the %d per-cluster values, so every cluster counts once\n"
                 "     regardless of how many test points it drew.\n\n"
                 "H-c  That macro-average is NOT the pooled per-component number of section B. The\n"
                 "     pooled value is computed on all %d test points at once and so weights every\n"
                 "     test POINT equally; the macro-average weights every CLUSTER equally. Both are\n"
                 "     legitimate and they differ. With the random multinomial allocation of test\n"
                 "     points (per-county npts %d-%d, mean %.0f) the unequal counts alone move them\n"
                 "     little; what moves them is that prevalence, and hence every threshold-based\n"
                 "     metric, varies strongly across counties -- the spatial field is exactly what\n"
                 "     makes a county's prevalence differ from the outcome's overall prevalence.\n\n"
                 "AMSE is the mean SQUARED error against the TRUE probability pi (never against Y):\n"
                 "the engine writes rmse, so MSE = rmse^2 and every average that is labelled AMSE\n"
                 "averages the MSE, never the RMSE. F1 is derived from the Youden-threshold\n"
                 "sensitivity, specificity and the prevalence OF THAT CELL. Reference arm throughout:\n"
                 "probit / unweighted / spatial ON."
                 % (NCTY * K, len(reps), K, NCTY, len(MODELS), NCTY, NCTY,
                    ntest, npts_lo, npts_hi, npts_mean))

    hm_meth = OC_ROWS.s("method")
    hm_rep = OC_ROWS.s("rep")
    hm_out = OC_ROWS.num("outcome").astype(int).astype(str)
    hm_cty = cty.astype(str)

    #                key     label              cmap        higher-is-better
    HMET = [("mse", "AMSE(pi)", "viridis_r", False),
            ("f1_y", "F1 (Youden)", "viridis", True),
            ("sens_y", "Sensitivity", "viridis", True),
            ("spec_y", "Specificity", "viridis", True),
            ("auc", "AUC", "viridis", True)]
    HKEYS = [k for k, _, _, _ in HMET] + ["rmse"]
    HLS = {m: ("--" if m == "ibart" else "-") for m in MODELS}   # iBART dashed

    def h_legend(fig, y):
        """Like fig_model_legend, but the key carries H's dashed iBART line."""
        fig.legend(handles=[Line2D([], [], color=MCOL[m], lw=3, ls=HLS[m], label=MLAB[m])
                            for m in MODELS],
                   loc="lower center", ncol=len(MODELS), frameon=False,
                   fontsize=8.5, bbox_to_anchor=(.5, y))

    # ---- H1 (H-a): (method, k, l) cell values, averaged over replications
    cellv = {key: agg([hm_meth, hm_out, hm_cty], OC_ROWS.num(key)) for key in HKEYS}

    def cell_grid(key, m):
        """Outcome x cluster matrix of H-a cell values for model m."""
        return np.array([[cellv[key].get((FOCUS_ON[m], str(o), str(c)), np.nan)
                          for c in CIDS] for o in outcomes], dtype=float)

    for key, lab, cmap, _ in HMET:
        Z = {m: cell_grid(key, m) for m in MODELS}
        lo = float(min(np.nanmin(Z[m]) for m in MODELS))
        hi = float(max(np.nanmax(Z[m]) for m in MODELS))
        fig, axes = plt.subplots(1, len(MODELS), figsize=(2.9 * len(MODELS), 4.9),
                                 constrained_layout=True)
        for ax, m in zip(axes, MODELS):
            im = ax.imshow(Z[m], aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
            ax.set_xticks(range(NCTY))
            ax.set_xticklabels(CLAB, rotation=60 if NCTY <= 12 else 90, ha="right",
                               size=min(6.2, CTICK))
            if m == MODELS[0]:
                ax.set_yticks(range(len(outcomes)))
                ax.set_yticklabels(["k=%d (%s)" % (o, o2cat.get(o, "")) for o in outcomes],
                                   size=7.2)
                ax.set_ylabel("outcome component", size=8)
            else:
                ax.set_yticks([])
            ax.set_title(MLAB[m], size=10, weight="bold")
        cb = fig.colorbar(im, ax=list(axes), fraction=.02, pad=.012)
        cb.set_label(lab + ("  (lower better)" if key in ("mse", "rmse")
                            else "  (higher better)"), size=8)
        cb.ax.tick_params(labelsize=7)
        fig.suptitle("H1. %s per outcome component x cluster (probit / unweighted / spatial ON, "
                     "mean over %d replications)" % (lab, len(reps)), size=12, weight="bold")
        # Reserve a bottom strip for the footnote (constrained_layout ignores
        # figure text).  rect is (left, bottom, width, height).
        fig.get_layout_engine().set(rect=(0, .02, 1, .92) if CLEAN
                                   else (0, .085, 1, .91))
        _note(fig, .008, .012,
                 "All %d model panels share ONE colour scale (%.4f-%.4f), so they are directly "
                 "comparable; the scale is NOT shared with the other H1 figures.\n%s"
                 % (len(MODELS), lo, hi,
                    {"mse": "AMSE = the mean SQUARED error of the predicted probability against "
                            "the TRUE pi (= rmse^2), averaged over the replications -- the MSE is "
                            "averaged, never the RMSE.",
                     "f1_y": "F1 is derived from the Youden-threshold sensitivity, specificity and "
                             "the prevalence OF THAT (component, cluster) CELL.",
                     "sens_y": "Sensitivity at the Youden-optimal threshold of that cell.",
                     "spec_y": "Specificity at the Youden-optimal threshold of that cell.",
                     "auc": "AUC is threshold-free; it is computed within the cluster, so it "
                            "ranks only the test points of that county."}[key]),
                 size=7.6, color="#555555", va="bottom")
        pdf.savefig(fig)
        fig.savefig(os.path.join(figdir, "H1_heat_%s.png" % key), dpi=130,
                    bbox_inches="tight")
        plt.close(fig)

    # ---- H-b: macro-average over clusters within each replication, then
    #      mean and SE over replications
    comp_macro = {}          # key -> {(method, k): (mean, se over reps)}
    for key in HKEYS:
        per = agg([hm_rep, hm_meth, hm_out], OC_ROWS.num(key))   # mean over clusters
        d = defaultdict(list)
        for (rr, mm, oo), v in per.items():
            d[(mm, oo)].append(v)
        comp_macro[key] = {kk: mean_se(v) for kk, v in d.items()}

    # The pooled per-component value (scope='outcome'), for H-c
    o_key = OUT_ROWS.num("outcome").astype(int).astype(str)
    comp_pool = {}
    for key in HKEYS:
        per = agg([OUT_ROWS.s("rep"), OUT_ROWS.s("method"), o_key], OUT_ROWS.num(key))
        d = defaultdict(list)
        for (rr, mm, oo), v in per.items():
            d[(mm, oo)].append(v)
        comp_pool[key] = {kk: mean_se(v) for kk, v in d.items()}

    # H2: per-component macro-averages (+/- 1 SE), one figure per metric
    for key, lab, _, _ in HMET:
        fig = plt.figure(figsize=(12, 5.4))
        ax = fig.add_subplot(111)
        for m in MODELS:
            y = [comp_macro[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[0]
                 for o in outcomes]
            e = [comp_macro[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[1]
                 for o in outcomes]
            # iBART nearly coincides with uBART; it is dashed and drawn on top
            # so the uBART line stays visible.
            ax.errorbar(outcomes, y, yerr=e, fmt="o", ls=HLS[m], color=MCOL[m],
                        label=MLAB[m], ms=5, lw=1.8, elinewidth=1, capsize=2,
                        zorder=3 if m == "ibart" else 2)
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + .13 * (hi_y - lo_y))
        seen = set()
        for o in outcomes:
            c = o2cat.get(o, "")
            if c not in seen:
                seen.add(c)
                grp = [x for x in outcomes if o2cat.get(x) == c]
                ax.axvspan(min(grp) - .5, max(grp) + .5,
                           color={"extreme": "#F5E6E6", "high": "#EDF1F7",
                                  "moderate": "#EAF3EA"}.get(c, "#F2F2F2"), zorder=0)
                ax.text((min(grp) + max(grp)) / 2, .975, CATLAB.get(c, c),
                        transform=ax.get_xaxis_transform(), ha="center", va="top",
                        size=8, color="#555555", zorder=4)
        ax.set_xticks(outcomes)
        ax.set_xlabel("outcome component k")
        ax.set_ylabel(lab)
        ax.set_title("H2. %s by outcome component, MACRO-AVERAGED over the %d clusters "
                     "(probit / unweighted / spatial ON, %d reps)" % (lab, NCTY, len(reps)),
                     size=11, weight="bold")
        ax.grid(color="#EEEEEE"); ax.set_axisbelow(True)
        h_legend(fig, .075)
        _note(fig, .012, .012,
                 "Each point is the unweighted mean of the %d per-cluster values (H-a) within a "
                 "replication, then averaged over the %d replications; bars are +/- 1 SE over "
                 "replications.\nThis is NOT the pooled per-component value of section B -- the two "
                 "estimators are compared in H4/H5. iBART is drawn DASHED because with spatial ON it "
                 "still very nearly coincides with uBART,\nwhich a solid line would hide completely."
                 % (NCTY, len(reps)), size=7.4, color="#555555", va="bottom")
        finish(fig, pdf, figdir, "H2_comp_%s" % key, rect=[0, .155, 1, 1])

    # ---- H3: component-specific table (rows = metric x component), printed
    #      as two halves (H3a, H3b) so each fits on a page
    HALVES = ((("mse", "AMSE"), ("f1_y", "F1")),
              (("sens_y", "Sens"), ("spec_y", "Spec")))
    for half, pair in enumerate(HALVES):
        hrows = []
        for key, lab in pair:
            for i, o in enumerate(outcomes):
                r = [lab if i == 0 else "", "k=%d (%s)" % (o, o2cat.get(o, ""))]
                for m in MODELS:
                    mu = comp_macro[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[0]
                    r.append("%.4f" % mu if np.isfinite(mu) else "-")
                hrows.append(r)
        table_page(pdf, figdir, "H3%s_tab_component" % "ab"[half],
                   "H3%s. Component-specific metrics (%s), MACRO-AVERAGED over the %d clusters "
                   "(probit / unweighted / spatial ON)"
                   % ("ab"[half], " and ".join(l for _, l in pair), NCTY),
                   ["metric", "component"] + [MLAB[m] for m in MODELS], hrows,
                   note="H3a (AMSE, F1) and H3b (sensitivity, specificity) are the two halves of "
                        "one table. Every entry is the unweighted mean over the %d clusters of that "
                        "(component, county) cell value, averaged over %d replications. AMSE "
                        "averages the MSE (= rmse^2) of the predicted probability against the TRUE "
                        "pi -- the MSE is averaged, never the RMSE, and never against Y. F1 is "
                        "derived from the Youden sens/spec and the prevalence of each cell, so it "
                        "is a macro-average of %d per-cluster F1 values, NOT an F1 recomputed from "
                        "macro-averaged sens/spec. Sensitivity and specificity are at each cell's "
                        "Youden-optimal threshold. These are NOT the pooled per-component values "
                        "of section B; H4/H5 compare the two estimators." % (NCTY, len(reps), NCTY),
                   fontsize=8, notesize=7.5)

    # ---- H-c: pooled vs macro-averaged ------------------------------------
    # Check numerically that pooled MSE = npts-weighted mean of the per-cluster
    # MSEs; the largest discrepancy (ident_max) is quoted in the H5 note.
    wnum, wden = defaultdict(float), defaultdict(float)
    _mse_oc, _npt_oc = OC_ROWS.num("mse"), OC_ROWS.num("npts")
    for i in range(len(OC_ROWS)):
        kk = (hm_rep[i], hm_meth[i], hm_out[i])
        wnum[kk] += _npt_oc[i] * _mse_oc[i]
        wden[kk] += _npt_oc[i]
    _rep_o, _met_o, _rmse_o = OUT_ROWS.s("rep"), OUT_ROWS.s("method"), OUT_ROWS.num("rmse")
    ident = []
    for i in range(len(OUT_ROWS)):
        kk = (_rep_o[i], _met_o[i], o_key[i])
        if kk in wden and wden[kk] > 0:
            ident.append(abs(math.sqrt(wnum[kk] / wden[kk]) - _rmse_o[i]))
    ident_max = max(ident) if ident else float("nan")

    # H4: per-component difference (macro - pooled), reference arm
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    for ax, (key, lab, _, _) in zip(axes.ravel(), HMET):
        for m in MODELS:
            d = [comp_macro[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[0] -
                 comp_pool[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[0]
                 for o in outcomes]
            ax.plot(outcomes, d, "o", ls=HLS[m], color=MCOL[m], ms=4, lw=1.5,
                    zorder=3 if m == "ibart" else 2)
        ax.axhline(0, color="#666666", lw=1, ls="--")
        ax.set_title("%s: macro - pooled" % lab, size=10, weight="bold")
        ax.set_xticks(outcomes); ax.tick_params(labelsize=7.5)
        ax.set_xlabel("outcome component k", size=8)
        ax.grid(color="#EEEEEE"); ax.set_axisbelow(True)
    # Sixth panel: spread of prevalence across clusters, which drives the gap
    ax = axes.ravel()[5]
    pv = agg([hm_out, hm_cty], OC_ROWS.num("prev"))
    prng = [(max(pv.get((str(o), str(c)), np.nan) for c in CIDS) -
             min(pv.get((str(o), str(c)), np.nan) for c in CIDS)) for o in outcomes]
    pmean = [float(np.nanmean([pv.get((str(o), str(c)), np.nan) for c in CIDS]))
             for o in outcomes]
    ax.bar(outcomes, prng, color="#9E9E9E", width=.7, label="max-min over clusters")
    ax.plot(outcomes, pmean, "-o", color="#222222", ms=4, lw=1.5, label="mean prevalence")
    ax.set_title("driver: per-cluster prevalence", size=10, weight="bold")
    ax.set_xticks(outcomes); ax.tick_params(labelsize=7.5)
    ax.set_xlabel("outcome component k", size=8)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
    fig.suptitle("H4. Macro-average over clusters MINUS pooled over clusters, per outcome "
                 "component\n(probit / unweighted / spatial ON, mean over %d replications)"
                 % len(reps), size=12, weight="bold")
    h_legend(fig, .055)
    _note(fig, .012, .012,
             "A non-zero curve means the two estimators disagree. Pooling weights every test POINT "
             "equally; the macro-average weights every CLUSTER equally.\nNOTE THE AXIS SCALES: the "
             "AMSE panel is at 1e-5 because pooled MSE is exactly the npts-weighted mean of the "
             "per-cluster MSEs, so with counts of only %d-%d (mean %.0f) the two nearly coincide.\n"
             "The other four are 100-1000x larger: F1, sensitivity, specificity and AUC are "
             "prevalence sensitive and nonlinear, so a component's rarest counties\npull the "
             "unweighted mean away from the pooled value -- the bottom-right panel shows how wide "
             "that per-cluster prevalence spread is. iBART is dashed (it nearly coincides with "
             "uBART)."
             % (npts_lo, npts_hi, npts_mean),
             size=7.4, color="#555555", va="bottom")
    finish(fig, pdf, figdir, "H4_pooled_vs_macro", rect=[0, .125, 1, .93])

    # H5: the same comparison as numbers, averaged over the K components
    crows2, gap = [], defaultdict(list)
    for key, lab, _, _ in HMET + [("rmse", "RMSE(pi)", "viridis_r", False)]:
        for m in MODELS:
            a = [comp_pool[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[0] for o in outcomes]
            b = [comp_macro[key].get((FOCUS_ON[m], str(o)), (np.nan, np.nan))[0] for o in outcomes]
            mu_a, mu_b = float(np.nanmean(a)), float(np.nanmean(b))
            worst = max(range(len(outcomes)), key=lambda i: abs(b[i] - a[i]))

            def _d(x):
                """Signed difference; scientific notation for tiny (AMSE) gaps."""
                return ("%+.4f" % x) if abs(x) >= 5e-4 else ("%+.2e" % x)
            gap[key].append(mu_b - mu_a)
            crows2.append([lab, MLAB[m], "%.4f" % mu_a, "%.4f" % mu_b,
                           _d(mu_b - mu_a),
                           "k=%d (%s)" % (outcomes[worst], _d(b[worst] - a[worst]))])
    table_page(pdf, figdir, "H5_tab_pooled_vs_macro",
               "H5. Two estimators of the same target: POOLED over clusters vs MACRO-AVERAGED "
               "over clusters",
               ["metric", "model", "POOLED over clusters", "MACRO-AVG over clusters",
                "difference", "largest gap (component)"], crows2,
               note="Both columns are then macro-averaged over the %d outcome components and over "
                    "%d replications, so 'pooled' reproduces the section A/B estimator and "
                    "'macro-avg' the section H one. POOLED = one metric computed on all %d test "
                    "points at once (every test POINT weighted equally). MACRO-AVG = unweighted "
                    "mean of the %d per-cluster values (every CLUSTER weighted equally). They are "
                    "different estimators, not different renderings of one number.\n"
                    "For the SQUARED error the two are linked exactly: the pooled MSE is the "
                    "npts-WEIGHTED mean of the per-cluster MSEs, i.e. pooled rmse = "
                    "sqrt(sum_l npts_l * rmse_l^2 / sum_l npts_l) -- verified here over all %d "
                    "(rep, method, component) triples, largest absolute discrepancy %.2e. AMSE "
                    "therefore differs between the two columns ONLY through those weights (npts "
                    "%d-%d per cluster, mean %.0f), which is why its gaps are at most %.1e. RMSE is "
                    "NOT the same story: even with equal counts the macro-average of the "
                    "per-cluster RMSEs is at most the pooled RMSE, because the square root is "
                    "concave (Jensen) -- hence every RMSE gap above is negative and ~%dx the AMSE "
                    "one. AUC does not decompose at all: a pooled AUC is not any average of "
                    "per-cluster AUCs, because it ranks test points ACROSS clusters; its gap is "
                    "the largest in the table."
                    % (K, len(reps), ntest, NCTY, len(ident), ident_max,
                       npts_lo, npts_hi, npts_mean,
                       max(abs(x) for x in gap["mse"]),
                       int(round(np.mean([abs(x) for x in gap["rmse"]]) /
                                 max(np.mean([abs(x) for x in gap["mse"]]), 1e-12)))),
               fontsize=8, notesize=7.5)

    # ==================================================================
    # SECTION D: parameter recovery
    # ==================================================================
    if P is not None and len(P):
        section_page(pdf, "D", "Latent parameter recovery",
                     "Posterior summaries of the latent parameters against their known true values.\n"
                     "alpha is the per-outcome intercept; under rare outcomes it is confounded with\n"
                     "the forest and spatial means, so alpha_adj (alpha + the spatial row mean) is the\n"
                     "identified quantity. rho is the DAGAR dependence parameter, A the cross-outcome\n"
                     "coregionalization matrix, and phic the row-centred spatial field -- the\n"
                     "identified spatial target.\n\n"
                     "A's TRUE value is DGM-SPECIFIC and is NOT the same in every scenario: graded,\n"
                     "flat, prior and highdim use Lambda = 0.80 I + 0.35 L; spatialheavy uses\n"
                     "1.60 I + 1.30 L; sparse uses a SHARED-FACTOR Lambda (first column 2.20, own\n"
                     "0.64, cross 0.21). D1 plots the posterior mean against whatever truth the\n"
                     "engine recorded for THIS run, so read D1 rather than a remembered constant.\n"
                     "Under spatialheavy the true entries sit well out in the sigma_A = 1 prior and\n"
                     "A recovery must be read as shrunk.\n\n"
                     "Coverage is the empirical fraction of 95% equal-tailed credible intervals that\n"
                     "contain the truth; nominal is 0.95.\n\n"
                     "READ THIS SECTION WITH CARE. Three things make the coverage numbers below NOT a\n"
                     "clean verdict on the method's calibration:\n"
                     "  (1) alpha is only weakly identified. It is confounded with the mean level of the\n"
                     "      forest and of the spatial field, so its posterior wanders even when the\n"
                     "      fitted probabilities are excellent. alpha_adj removes the spatial part but\n"
                     "      not the forest part, so it does not repair identification either.\n"
                     "  (2) this run uses a REDUCED chain (see the title page), not the 30,000 sweeps of\n"
                     "      the SPEC. Slowly-mixing blocks -- alpha above all -- are the first to suffer,\n"
                     "      and under-coverage is exactly the symptom that a too-short chain produces.\n"
                     "  (3) iBART's A block is STRUCTURALLY different, not miscalibrated. iBART\n"
                     "      restricts A to be diagonal, so the strict-lower truth of 0.35 is\n"
                     "      unreachable by construction and those intervals are degenerate (width 0).\n"
                     "      Its whole-block A coverage is therefore a mixture of a well-calibrated\n"
                     "      diagonal and 0 on the off-diagonal; it is not a calibration failure.\n"
                     "Treat the ordering across models as informative and the absolute coverage as\n"
                     "provisional until the full-length chains are run.")

        par = P.s("param"); pmeth = P.s("method")
        truth = P.num("truth"); pmean = P.num("mean")
        q025, q975 = P.num("q025"), P.num("q975")
        covered = P.num("covered")

        # D1: truth vs posterior mean, per parameter block
        blocks = [b for b in ("alpha", "alpha_adj", "rho", "A", "phic") if b in set(par)]
        fig, axes = plt.subplots(1, len(blocks), figsize=(3.0 * len(blocks), 3.4))
        if len(blocks) == 1:
            axes = [axes]
        for ax, b in zip(axes, blocks):
            for m in MODELS:
                sel = (par == b) & (pmeth == FOCUS_ON[m])
                if not sel.any():
                    continue
                ax.scatter(truth[sel], pmean[sel], s=9, alpha=.45,
                           color=MCOL[m], label=MLAB[m], edgecolors="none")
            lo = np.nanmin(truth[par == b]); hi = np.nanmax(truth[par == b])
            pad = .1 * (hi - lo or 1)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#888888", lw=1)
            ax.set_title(b, size=10, weight="bold")
            ax.set_xlabel("truth"); ax.set_ylabel("posterior mean")
            ax.grid(color="#F0F0F0"); ax.set_axisbelow(True)
        axes[0].legend(fontsize=6.5, loc="upper left")
        fig.suptitle("D1. Parameter recovery: truth vs posterior mean "
                     "(probit / unweighted / spatial ON, all reps)", size=11, weight="bold")
        finish(fig, pdf, figdir, "D1_recovery")

        # Zero-width intervals mark coordinates a model cannot represent (iBART
        # fixes the off-diagonal of A at 0), where coverage is 0 by
        # construction.  DEGEN[(block, model)] = (n degenerate, n total,
        # coverage on the rest); such blocks are flagged in D2 and D3.
        DEGEN = {}
        for b in blocks:
            for m in MODELS:
                sel = (par == b) & (pmeth == FOCUS_ON[m])
                if not sel.any():
                    continue
                wid = q975[sel] - q025[sel]
                dg = ~(wid > 1e-12)
                if dg.any():
                    free = ~dg
                    DEGEN[(b, m)] = (int(dg.sum()), int(sel.sum()),
                                     float(np.nanmean(covered[sel][free])) if free.any()
                                     else np.nan)
        DAG = "+"          # ASCII stand-in for a dagger marking flagged rows

        # D2: 95% coverage, bias, RMSE and CI width of the posterior mean, by
        # block and model
        rows = []
        for b in blocks:
            for m in MODELS:
                sel = (par == b) & (pmeth == FOCUS_ON[m])
                if not sel.any():
                    continue
                err = pmean[sel] - truth[sel]
                rows.append([b, MLAB[m] + (" " + DAG if (b, m) in DEGEN else ""),
                             "%d" % sel.sum(),
                             "%.3f" % np.nanmean(covered[sel]),
                             "%+.4f" % np.nanmean(err),
                             "%.4f" % math.sqrt(np.nanmean(err ** 2)),
                             "%.4f" % np.nanmean(q975[sel] - q025[sel])])
        dnote = ("Nominal coverage is 0.95. Pooled over outcomes, counties and replications "
                 "within each block.\n"
                 "PROVISIONAL: reduced 6000-sweep chain (SPEC is 30000); alpha is weakly "
                 "identified. Read the ordering, not the level.")
        for (b, m), (nd, nt, cf) in sorted(DEGEN.items()):
            dnote += ("\n%s %s's %s block is STRUCTURALLY restricted, not miscalibrated: %d of its "
                      "%d coordinates have a degenerate (zero-width) interval because the model "
                      "cannot represent them -- iBART holds A diagonal, so the strict-lower truth "
                      "of 0.35 is unreachable and coverage there is 0 by construction. On the %d "
                      "coordinates it CAN represent, coverage is %.3f. The whole-block number in "
                      "this table mixes the two and is not comparable with the other models."
                      % (DAG, MLAB[m], b, nd, nt, nt - nd, cf))
        table_page(pdf, figdir, "D2_tab_coverage",
                   "D2. Interval coverage and error of the posterior mean",
                   ["parameter", "model", "n", "95% coverage", "bias", "RMSE", "mean CI width"],
                   rows, note=dnote, fontsize=8, notesize=7)

        # D3: coverage by block and model; flagged blocks are hatched
        fig = plt.figure(figsize=(11, 5.4))
        ax = fig.add_subplot(111)
        w = .8 / len(MODELS)
        for i, m in enumerate(MODELS):
            for j, b in enumerate(blocks):
                sel = (par == b) & (pmeth == FOCUS_ON[m])
                v = np.nanmean(covered[sel]) if sel.any() else np.nan
                deg = (b, m) in DEGEN
                ax.bar(j + i * w, v, width=w, color=MCOL[m],
                       label=MLAB[m] if j == 0 else None,
                       hatch="//" if deg else None,
                       edgecolor="#333333" if deg else "none",
                       linewidth=.8 if deg else 0)
                if deg:
                    ax.text(j + i * w, v + .02, DAG, ha="center", va="bottom",
                            size=11, weight="bold", color="#333333")
        ax.axhline(.95, color="#B22222", ls="--", lw=1.2, label="nominal 0.95")
        ax.set_xticks(np.arange(len(blocks)) + .4 - w / 2)
        ax.set_xticklabels(blocks)
        ax.set_ylabel("empirical 95% coverage"); ax.set_ylim(0, 1.12)
        ax.set_title("D3. Credible-interval coverage by parameter block", size=11, weight="bold")
        ax.legend(fontsize=8, ncol=6, loc="lower left")
        ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
        d3note = ("PROVISIONAL: reduced 6000-sweep chain (SPEC is 30000); alpha is weakly "
                  "identified. Read the ordering, not the level.")
        for (b, m), (nd, nt, cf) in sorted(DEGEN.items()):
            d3note += ("\n%s hatched: %s's %s bar is NOT comparable -- %d of %d coordinates are "
                       "structurally unrepresentable (iBART holds A diagonal), so their coverage "
                       "is 0 by construction. On the %d it can represent, coverage is %.3f."
                       % (DAG, MLAB[m], b, nd, nt, nt - nd, cf))
        _note(fig, .012, .012, d3note, size=7.6, color="#555555", va="bottom", wrap=True)
        finish(fig, pdf, figdir, "D3_coverage", rect=[0, .12, 1, 1])

        # D4: maps of the true and estimated row-centred spatial field (phic)
        # for the first outcome, SG-BART (ours) if present
        if "phic" in set(par):
            D4M = "sgbarteq" if "sgbarteq" in MODELS else MODELS[0]
            sel_t = (par == "phic") & (pmeth == FOCUS_ON[D4M])
            if sel_t.any():
                idx = P.num("index").astype(int)[sel_t]
                po = P.num("outcome").astype(int)[sel_t]
                tv, mv = truth[sel_t], pmean[sel_t]
                k0 = int(np.nanmin(po))
                mask = po == k0
                Tm = agg([idx[mask].astype(str)], tv[mask])
                Em = agg([idx[mask].astype(str)], mv[mask])
                tvals = [Tm.get((str(c),), np.nan) for c in CIDS]
                evals = [Em.get((str(c),), np.nan) for c in CIDS]
                # One symmetric colour scale for both panels, so shrinkage of
                # the estimate is visible.
                vmx = float(np.nanmax(np.abs(np.array(tvals + evals, dtype=float))))
                lo4, hi4 = -vmx, vmx
                fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
                county_map(axes[0], tvals, "true phic (outcome %d)" % k0,
                           cmap="RdBu_r", lo=lo4, hi=hi4)
                county_map(axes[1], evals, "%s posterior mean" % MLAB[D4M],
                           cmap="RdBu_r", lo=lo4, hi=hi4)
                map_colorbar(fig, axes, lo4, hi4, "RdBu_r", "phic")
                fig.suptitle("D4. Row-centred spatial field: truth vs recovery "
                             "(shared symmetric colour scale)", size=11, weight="bold")
                pdf.savefig(fig)
                fig.savefig(os.path.join(figdir, "D4_phic_maps.png"), dpi=130,
                            bbox_inches="tight")
                plt.close(fig)

    # ==================================================================
    # SECTION E / F: partial dependence
    # ==================================================================
    # The pdp directory can hold several DGMs and scenarios, and the pdp truth
    # depends on the DGM, so keep only rows of this DGM, K and n.
    def _pdp_keep(T):
        """Rows of a pdp table that belong to this scenario (DGM, K, n)."""
        if T is None or not len(T):
            return T
        keep = [int(a) == K and int(b) == N for a, b in zip(T.c["K"], T.c["n"])]
        if "dgm" in T.c and DGM != "?":
            keep = [kp and (g in DGM.split("+")) for kp, g in zip(keep, T.s("dgm"))]
        return T.where(keep)
    P1 = _pdp_keep(P1)
    P2 = _pdp_keep(P2)

    # Partial dependence comes from a separate pass (the engine's `pdp` command,
    # run by local/task.sh) over a subset of replications, with a subsampled
    # background set and thinned draws.  Sections E and F say so on each page.
    def pdp_reps(T):
        """Sorted replication ids present in a pdp table."""
        return sorted(set(int(v) for v in T.c["rep"])) if T is not None and len(T) else []

    def pdp_prov(T, what):
        """Provenance paragraph for a section E/F page ('' without pdp data)."""
        rr = pdp_reps(T)
        if not rr:
            return ""
        span = ("replication %d" % rr[0] if len(rr) == 1
                else "replications %d-%d" % (min(rr), max(rr))
                if rr == list(range(min(rr), max(rr) + 1))
                else "replications " + ",".join(str(x) for x in rr))
        return ("PROVENANCE -- READ BEFORE COMPARING WITH SECTIONS A-D: this %s comes from a\n"
                "SEPARATE partial-dependence pass over %d of the %d replications (%s), not all\n"
                "%d, and within each fit the PDP is evaluated on a subsampled background set\n"
                "(nbg = 100 rows) using every 10th retained draw (stride = 10). Sections A-D use\n"
                "all %d replications and every retained draw. Curves here are averaged over those\n"
                "%d replications only, so their Monte-Carlo error is correspondingly larger."
                % (what, len(rr), len(reps), span, len(reps), len(reps), len(rr)))

    # Short replication label for E/F titles, e.g. "reps 1-5 of 30"
    PDP_LAB1 = ""
    rr1 = pdp_reps(P1)
    if rr1:
        PDP_LAB1 = ("reps %d-%d of %d" % (min(rr1), max(rr1), len(reps))
                    if rr1 == list(range(min(rr1), max(rr1) + 1))
                    else "%d of %d reps" % (len(rr1), len(reps)))

    if P1 is not None and len(P1):
        cov = P1.s("cov"); grid = P1.num("grid"); est = P1.num("est")
        tru = P1.num("truth"); pm = P1.s("method"); po1 = P1.num("outcome").astype(int)
        kref = int(np.nanmin(po1))

        # ---- Exposure design and true marginals, from the pdp data --------
        # The number of classes (8, or 12 for `highdim`) comes from the x
        # columns present.  Each class has its own functional form and the
        # pure-interaction classes have a zero 1-D marginal, so panels are
        # chosen by the amplitude of the TRUE marginal (TAMP per column,
        # CLS_TAMP per class), computed for outcome kref.
        xcols = sorted({int(c[1:]) for c in set(cov)
                        if isinstance(c, str) and c.startswith("x") and c[1:].isdigit()})
        NX = max(xcols) if xcols else 0
        NCLASS = max(1, NX // 6)

        def cls_cols(g):
            """Column names of exposure class g (slots z1..z6)."""
            return ["x%d" % (6 * (g - 1) + j) for j in range(1, 7)]

        def slot_of(cv):
            """Within-class slot 1..6 of column cv (0 for a confounder)."""
            return ((int(cv[1:]) - 1) % 6) + 1 if cv.startswith("x") else 0

        TAMP = {}                       # column -> amplitude of the TRUE marginal
        for cv in sorted(set(cov)):
            sel = (cov == cv) & (po1 == kref)
            if not sel.any():
                continue
            T = agg([grid[sel].astype(str)], tru[sel])
            v = np.array(list(T.values()), dtype=float)
            TAMP[cv] = float(np.nanmax(v) - np.nanmin(v))
        CLS_TAMP = {g: float(np.nanmean([TAMP.get(c, np.nan) for c in cls_cols(g)]))
                    for g in range(1, NCLASS + 1)}
        LIVE = [g for g in range(1, NCLASS + 1) if CLS_TAMP.get(g, 0.0) > 1e-9]
        FLAT_CLASSES = [g for g in range(1, NCLASS + 1) if g not in LIVE]
        g_hi = max(LIVE, key=lambda g: CLS_TAMP[g]) if LIVE else 1
        g_lo = min(LIVE, key=lambda g: CLS_TAMP[g]) if LIVE else NCLASS

        def top_slots(g, k=2):
            """The k columns among z1..z5 of class g with the largest true marginal."""
            cs = [c for c in cls_cols(g)[:5] if TAMP.get(c, 0.0) > 1e-9]
            cs.sort(key=lambda c: -TAMP.get(c, 0.0))
            return cs[:k] or cls_cols(g)[:k]

        # E1 panels: the two strongest slots of the strongest and the weakest
        # class with a marginal, each class's inert z6, then the confounders.
        show = []
        for g in ([g_hi, g_lo] if g_hi != g_lo else [g_hi]):
            for c in top_slots(g, 2):
                show.append((c, "class %d, z%d  (true amp %.2f)"
                             % (g, slot_of(c), TAMP.get(c, float("nan")))))
            show.append(("x%d" % (6 * (g - 1) + 6), "class %d, z6 (INERT)" % g))
        show += [("c1", "confounder c1"), ("c2", "confounder c2")]
        show = show[:8]

        section_page(pdf, "E", "Marginal effect recovery",
                     "Centred 1-D partial-dependence curves against the TRUE marginal of the\n"
                     "data-generating mechanism (dashed black).\n\n"
                     "THE EIGHT CLASS FORMS (SPEC 3). Each exposure class carries its own KIND of\n"
                     "function of its six columns z1..z6, not a common form scaled by a_g:\n"
                     "   1 two-way interactions   2 tanh    3 quadratic   4 sin/cos\n"
                     "   5 threshold/step         6 three-way + two-way   7 saturating + fold\n"
                     "   8 piecewise-linear       (highdim recycles them as (g-1) mod 8)\n"
                     "z6 is INERT in every class -- it enters the DGM nowhere -- so its true marginal\n"
                     "is exactly zero and it is the variable-selection evidence. Classes 1 and 6 are\n"
                     "PURE INTERACTIONS: their columns move the response but have NO 1-D marginal, so\n"
                     "their truth is flat too. In this run %d of the %d classes have a zero 1-D\n"
                     "marginal (%s), which is a property of the DGM and not a failure of any model.\n\n"
                     "PANELS ARE CHOSEN FROM THE DATA, not fixed: the two slots with the largest TRUE\n"
                     "marginal amplitude are shown for the STRONGEST class with a marginal (class %d,\n"
                     "mean true amplitude %.3f) and for the WEAKEST (class %d, %.3f), each followed by\n"
                     "that class's inert z6. Recovering z6 as flat while tracking the active slots is\n"
                     "what a class-blocked prior should buy, and the strong/weak contrast is where the\n"
                     "two SG-BART arms are expected to differ: the ORACLE's per-class prior is\n"
                     "proportional to the DGM's true a_g and so shrinks weak classes hardest, while\n"
                     "SG-BART (ours) gives every class the same scale. E3 measures that directly for\n"
                     "THIS run -- read the numbers there, not a remembered ordering.\n\n"
                     % (len(FLAT_CLASSES), NCLASS,
                        ("classes " + ", ".join(str(g) for g in FLAT_CLASSES))
                        if FLAT_CLASSES else "none",
                        g_hi, CLS_TAMP.get(g_hi, float("nan")),
                        g_lo, CLS_TAMP.get(g_lo, float("nan")))
                     + pdp_prov(P1, "section"))
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
        for ax in axes.ravel()[len(show):]:
            ax.set_visible(False)
        for ax, (cv, lab) in zip(axes.ravel(), show):
            # Zero line first, so it never hides the dashed truth (zero on z6).
            ax.axhline(0, color="#DDDDDD", lw=.8, zorder=0)
            drew = False
            inscale = []          # y-values that must remain readable
            glm_off = False
            for m in MODELS:
                sel = (cov == cv) & (pm == FOCUS_ON[m]) & (po1 == kref)
                if not sel.any():
                    continue
                A = agg([grid[sel].astype(str)], est[sel])
                xs = sorted(set(grid[sel]))
                ys = [A[(str(x),)] for x in xs]
                ax.plot(xs, ys, color=MCOL[m], lw=1.7, label=MLAB[m])
                if m != "glm":
                    inscale += [y for y in ys if np.isfinite(y)]
                drew = True
            sel = (cov == cv) & (po1 == kref)
            if sel.any():
                T = agg([grid[sel].astype(str)], tru[sel])
                xs = sorted(set(grid[sel]))
                ty = [T[(str(x),)] for x in xs]
                ax.plot(xs, ty, "--", color="#111111", lw=1.6, zorder=5)
                inscale += [y for y in ty if np.isfinite(y)]
            # The y-axis is set by the truth and the non-GLM arms.  GLM's single
            # linear coefficient per column can far exceed the truth on
            # non-linear or inert columns; it may leave the panel, which is
            # then marked "GLM off-scale".
            if inscale:
                lo_y, hi_y = min(inscale), max(inscale)
                pad = .18 * ((hi_y - lo_y) or 1.0)
                ax.set_ylim(lo_y - pad, hi_y + pad)
                gsel = (cov == cv) & (pm == FOCUS_ON["glm"]) & (po1 == kref)
                if gsel.any():
                    G = agg([grid[gsel].astype(str)], est[gsel])
                    gv = np.array(list(G.values()), dtype=float)
                    glm_off = bool(np.nanmax(gv) > hi_y + pad or np.nanmin(gv) < lo_y - pad)
            if glm_off:
                ax.text(.02, .965, "GLM off-scale", transform=ax.transAxes,
                        size=5.8, color=MCOL["glm"], va="top", ha="left")
            ax.set_title(lab, size=9, weight="bold")
            ax.grid(color="#F4F4F4"); ax.set_axisbelow(True)
            ax.tick_params(labelsize=7)
        axes[0, 0].legend(fontsize=6.5, loc="best")
        fig.suptitle("E1. Marginal effect recovery, outcome k=%d\n"
                     "(dashed black = true marginal; averaged over %s)"
                     % (kref, PDP_LAB1 or "replications"), size=12, weight="bold")
        _note(fig, .5, .012,
                 "Panels are chosen from the data: the two slots with the largest TRUE marginal in "
                 "the strongest class with a marginal (class %d) and in the weakest (class %d), each "
                 "with that class's INERT z6, then the two confounders.\n"
                 "The y-axis is set by the TRUTH and the BART arms; GLM fits one linear coefficient "
                 "per column and routinely leaves the panel, which is marked where it happens. A "
                 "curve flat at zero on a z6 panel is CORRECT."
                 % (g_hi, g_lo), ha="center", va="bottom", size=7.4, color="#555555")
        finish(fig, pdf, figdir, "E1_pdp1d", rect=[0, .075, 1, 1])

        # E2: class-level importance = mean PDP amplitude (max - min) over the
        # class's six columns, per model, against the true class amplitude
        fig = plt.figure(figsize=(12, 4.8))
        ax = fig.add_subplot(111)
        classes = list(range(1, NCLASS + 1))
        w = .8 / len(MODELS)
        for i, m in enumerate(MODELS):
            amps = []
            for g in classes:
                cols = ["x%d" % (6 * (g - 1) + j) for j in range(1, 7)]
                vals = []
                for cv in cols:
                    sel = (cov == cv) & (pm == FOCUS_ON[m])
                    if sel.any():
                        A = agg([grid[sel].astype(str)], est[sel])
                        v = np.array(list(A.values()), dtype=float)
                        vals.append(np.nanmax(v) - np.nanmin(v))
                amps.append(np.nanmean(vals) if vals else np.nan)
            ax.bar(np.arange(len(classes)) + i * w, amps, width=w, color=MCOL[m],
                   label=MLAB[m])
        # Secondary axis, dashed: each class's TRUE mean 1-D marginal amplitude,
        # from this run's pdp truth column (CLS_TAMP).
        ax2 = ax.twinx()
        ax2.plot(np.arange(len(classes)) + .4 - w / 2,
                 [CLS_TAMP.get(g, np.nan) for g in classes], "k--o", ms=4, lw=1.3,
                 label="TRUE mean 1-D marginal amplitude")
        ax2.set_ylabel("true 1-D amplitude")
        ax2.legend(fontsize=8, loc="upper right")
        ax.set_xticks(np.arange(len(classes)) + .4 - w / 2)
        ax.set_xticklabels(["class %d" % g for g in classes])
        ax.set_ylabel("mean PDP amplitude (max - min) over the class's 6 columns")
        ax.set_title(_cap("E2. Class-level variable importance from partial dependence\n"
                     "(bars should track the dashed true amplitudes)") + "%s"
                     % (" -- %s" % PDP_LAB1 if PDP_LAB1 else ""), size=11, weight="bold")
        ax.legend(fontsize=8, ncol=5, loc="upper left")
        ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
        _note(fig, .012, .012,
                 "Bars are the mean PDP amplitude over each class's six columns, so a class whose "
                 "true 1-D marginal is ZERO (a pure interaction: %s) should have a SMALL bar and "
                 "sits at zero on the dashed line -- for those classes the bar is leakage, not "
                 "recovery. Read the two SG-BART arms against the dashed line: SG-BART (ours) gives "
                 "every class the same prior scale, SG-BART (oracle scales) a scale proportional to "
                 "the DGM's true a_g, which shrinks the weak classes hardest. E3 quantifies the "
                 "recovered fraction per class FOR THIS RUN."
                 % (("classes " + ", ".join(str(g) for g in FLAT_CLASSES))
                    if FLAT_CLASSES else "none in this DGM"),
                 size=7.6, color="#555555", va="bottom", wrap=True)
        finish(fig, pdf, figdir, "E2_class_importance", rect=[0, .10, 1, 1])

        # ---- E3: how much of the TRUE marginal amplitude is recovered, by class
        def amp_ratio(m, cols):
            """Mean estimated/true amplitude ratio over the columns with a non-flat truth."""
            out = []
            for cv in cols:
                sel = (cov == cv) & (pm == FOCUS_ON[m]) & (po1 == kref)
                if not sel.any():
                    continue
                A = agg([grid[sel].astype(str)], est[sel])
                T = agg([grid[sel].astype(str)], tru[sel])
                xs = sorted(set(grid[sel]))
                e = np.array([A[(str(x),)] for x in xs])
                t = np.array([T[(str(x),)] for x in xs])
                if np.nanmax(t) - np.nanmin(t) > 1e-9:
                    out.append((np.nanmax(e) - np.nanmin(e)) / (np.nanmax(t) - np.nanmin(t)))
            return float(np.nanmean(out)) if out else np.nan

        bart = [m for m in MODELS if m != "glm"]     # E3/E4: every arm but GLM
        rows = []
        for g in range(1, NCLASS + 1):
            # All six slots; amp_ratio skips flat-truth columns, so a pure-
            # interaction class has no ratio and is reported as such.
            cols = cls_cols(g)
            rr = [amp_ratio(m, cols) for m in bart]
            if not any(np.isfinite(x) for x in rr):
                rows.append(["class %d" % g, "0 (no 1-D marginal)"] + ["--"] * len(bart))
                continue
            rows.append(["class %d" % g, "%.3f" % CLS_TAMP.get(g, float("nan"))] +
                        ["%.0f%%" % (100 * x) if np.isfinite(x) else "-" for x in rr])
        table_page(pdf, figdir, "E3_tab_amplitude",
                   "E3. Fraction of the TRUE marginal amplitude recovered, by exposure class",
                   ["class", "true 1-D amplitude"] + [MLAB[m] for m in bart], rows,
                   note="Amplitude = (max - min) of the centred curve over the grid, averaged over "
                        "every one of the class's six columns whose TRUE marginal is not flat, "
                        "outcome k=%d. Values below 100%% are posterior shrinkage: all BART models "
                        "attenuate the latent-scale marginal. What differs is HOW that shrinkage is "
                        "distributed across classes -- SG-BART (oracle scales) sets class g's prior "
                        "scale proportional to the DGM's true a_g and therefore shrinks weak classes "
                        "hardest, while SG-BART (ours) gives every class the same scale. Compare the "
                        "two SG-BART columns down the rows to see the price of that tuning IN THIS "
                        "RUN.\n"
                        "A class marked '0 (no 1-D marginal)' is a PURE INTERACTION (%s): its columns "
                        "are active in the DGM but their partial-dependence truth is identically "
                        "zero, so there is no amplitude to recover and no ratio is defined. Leakage "
                        "onto those classes is read from E2 and E4 instead.\n"
                        "Partial dependence comes from %s, not all %d (see the section E divider)."
                        % (kref,
                           ("classes " + ", ".join(str(g) for g in FLAT_CLASSES))
                           if FLAT_CLASSES else "none in this DGM",
                           PDP_LAB1 or "a subset of replications", len(reps)), fontsize=9)

        # ---- E4: inert-column (z6) leakage vs the strongest active slot
        rows = []
        # Active reference per class: the z1..z5 slot with the largest true
        # marginal (pure-interaction classes have none and add only their z6).
        act_of = {}
        for g in range(1, NCLASS + 1):
            cand = [c for c in cls_cols(g)[:5] if TAMP.get(c, 0.0) > 1e-9]
            if cand:
                act_of[g] = max(cand, key=lambda c: TAMP[c])
        for m in bart:
            inert, active = [], []
            for g in range(1, NCLASS + 1):
                pairs = [("x%d" % (6 * (g - 1) + 6), inert)]
                if g in act_of:
                    pairs.append((act_of[g], active))
                for cv, dst in pairs:
                    sel = (cov == cv) & (pm == FOCUS_ON[m]) & (po1 == kref)
                    if sel.any():
                        A = agg([grid[sel].astype(str)], est[sel])
                        v = np.array(list(A.values()), dtype=float)
                        dst.append(np.nanmax(v) - np.nanmin(v))
            mi = np.nanmean(inert) if inert else np.nan
            ma = np.nanmean(active) if active else np.nan
            rows.append([MLAB[m], "%.4f" % mi, "%.4f" % ma,
                         "%.2f" % (mi / ma) if np.isfinite(mi / ma) else "-"])
        table_page(pdf, figdir, "E4_tab_inert",
                   "E4. Inert-column leakage: PDP amplitude on z6 (true marginal is exactly zero)",
                   ["model", "mean amplitude on INERT z6",
                    "mean amplitude on the STRONGEST active slot", "leakage ratio"], rows,
                   note="Each of the %d classes has exactly one inert column (z6) that enters the DGM "
                        "nowhere, so its true marginal is exactly zero. A model that selects variables "
                        "well puts near-zero partial dependence on it. Lower leakage ratio is better; "
                        "it is the cleanest variable-selection evidence in this design.\n"
                        "The ACTIVE reference is, per class, the slot with the LARGEST TRUE 1-D "
                        "marginal -- not a fixed z1, which under the eight class forms has no marginal "
                        "at all in the pure-interaction classes. Classes with no 1-D marginal "
                        "contribute their z6 to the leakage column and nothing to the active one.\n"
                        "Leakage must be read beside E3's amplitudes, or a prior that shrinks "
                        "EVERYTHING wins this table for the wrong reason: a model can only be credited "
                        "with low leakage if E3 shows it still recovered the real signal.\n"
                        "Partial dependence comes from %s, not all %d (see the section E divider)."
                        % (NCLASS, PDP_LAB1 or "a subset of replications", len(reps)),
                   fontsize=9)

    if P2 is not None and len(P2):
        # Design width p for the C(p, 2) pair count: from the 1-D pdp columns
        # if section E ran, else from the DGM name.
        try:
            NDESIGN = NX + 2
        except NameError:
            NDESIGN = 74 if DGM == "highdim" else 50
        section_page(pdf, "F", "Interaction effect recovery",
                     "The double-centred 2-D partial-dependence surface for x1 x x2 -- the WITHIN-class\n"
                     "interaction pair of class 1, which enters the truth as "
                     "(1.5/sqrt(4.50)) a_1 s_k x1 x2 = 0.7071 a_1 s_k x1 x2, a saddle.\n\n"
                     "This is the term a class-blocked prior is meant to find easily and an unblocked\n"
                     "ensemble must discover among C(%d,2) = %d candidate pairs, against C(6,2) = 15\n"
                     "inside a single class. Both SG-BART arms\n"
                     "share that blocking and differ ONLY in the per-class prior scale, so read\n"
                     "SG-BART (ours) -- the equal-scale model the package fits -- as the proposal here,\n"
                     "and SG-BART (oracle scales), whose scales come from the DGM's true a_g, as the\n"
                     "ceiling. Class 1 is the strongest class, the one the oracle prior favours most,\n"
                     "so this panel flatters the oracle more than any other page in the report.\n\n"
                     "The left-most panel is the truth. F1's TOP row shares one colour scale set by\n"
                     "the truth, which is the honest picture of how little amplitude survives; its\n"
                     "BOTTOM row rescales each panel to its own max, which is the only way to see\n"
                     "whether the SHAPE is right.\n\n"
                     % (NDESIGN, NDESIGN * (NDESIGN - 1) // 2)
                     + pdp_prov(P2, "section"))
        x1 = P2.num("x1"); x2 = P2.num("x2"); e2 = P2.num("est"); t2 = P2.num("truth")
        m2 = P2.s("method"); o2 = P2.num("outcome").astype(int)
        kref = int(np.nanmin(o2))
        gx = sorted(set(x1)); gy = sorted(set(x2))

        def surf(vals, sel):
            """Mean of vals[sel] on the grid: rows are x2 values (gy), columns x1 (gx)."""
            A = agg([x1[sel].astype(str), x2[sel].astype(str)], vals[sel])
            Z = np.full((len(gy), len(gx)), np.nan)
            for i, yy in enumerate(gy):
                for j, xx in enumerate(gx):
                    Z[i, j] = A.get((str(xx), str(yy)), np.nan)
            return Z

        sel_t = (o2 == kref)
        Zt = surf(t2, sel_t)
        Zs = [("truth", Zt)]
        for m in MODELS:
            sel = (m2 == FOCUS_ON[m]) & (o2 == kref)
            if sel.any():
                Zs.append((MLAB[m], surf(e2, sel)))
        vmax = np.nanmax([np.nanmax(np.abs(z)) for _, z in Zs])
        ext = [min(gx), max(gx), min(gy), max(gy)]
        # F1: truth and each model's surface.  Top row: one colour scale set by
        # the largest |value| (how much amplitude survives).  Bottom row: each
        # panel scaled to its own max (whether the saddle shape is recovered).
        fig, axes = plt.subplots(2, len(Zs), figsize=(2.5 * len(Zs), 6.0),
                                 constrained_layout=True)
        for ax, (lab, Z) in zip(axes[0], Zs):
            im = ax.imshow(Z, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           extent=ext, aspect="auto")
            ax.set_title(lab, size=9.5, weight="bold")
            ax.tick_params(labelsize=7, labelbottom=False)
        axes[0, 0].set_ylabel("SHARED scale\n$x_2$", size=8)
        fig.colorbar(im, ax=list(axes[0]), fraction=.03, pad=.012,
                     label="shared, +/- %.2f" % vmax)
        for ax, (lab, Z) in zip(axes[1], Zs):
            zmx = float(np.nanmax(np.abs(Z)))
            ax.imshow(Z, origin="lower", cmap="RdBu_r",
                      vmin=-(zmx or 1.0), vmax=(zmx or 1.0),
                      extent=ext, aspect="auto")
            ax.set_title("max|est| = %s"
                         % (("%.3f" % zmx) if zmx >= 1e-3 else ("%.1e" % zmx)), size=8.5)
            ax.set_xlabel("$x_1$", size=8)
            ax.tick_params(labelsize=7)
        axes[1, 0].set_ylabel("OWN scale (per panel)\n$x_2$", size=8)
        # One relative colorbar for the bottom row (each panel is symmetric
        # about 0); absolute levels are given by max|est| in the panel titles.
        smr = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-1, 1),
                                    cmap=plt.get_cmap("RdBu_r"))
        smr.set_array([])
        fig.colorbar(smr, ax=list(axes[1]), fraction=.03, pad=.012,
                     label="fraction of that panel's max|est|")
        fig.suptitle("F1. Interaction surface $x_1 \\times x_2$, outcome k=%d "
                     "(truth = $0.7071\\,a_1 s_k x_1 x_2$)%s\ntop row: ONE shared colour scale, set "
                     "by the truth (how much amplitude survives)\nbottom row: EACH panel rescaled "
                     "to its own max|est| (whether the saddle SHAPE is right)"
                     % (kref, "  --  %s" % PDP_LAB1 if PDP_LAB1 else ""),
                     size=11, weight="bold")
        pdf.savefig(fig)
        fig.savefig(os.path.join(figdir, "F1_pdp2d.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # F2: correlation with truth, amplitude ratio, RMSE and bias per model
        rows, flat = [], []
        for m in MODELS:
            sel = (m2 == FOCUS_ON[m]) & (o2 == kref)
            if not sel.any():
                continue
            Z = surf(e2, sel)
            err = Z - Zt
            ok = np.isfinite(Z) & np.isfinite(Zt)
            amp = (np.nanmax(Z) - np.nanmin(Z)) / (np.nanmax(Zt) - np.nanmin(Zt))
            # An additive model's surface is zero up to rounding; its correlation
            # with the truth is reported as n/a rather than computed from noise.
            zmx = float(np.nanmax(np.abs(Z)))
            if zmx < 1e-10:
                corr = "n/a (additive model: surface is 0 to machine precision)"
                flat.append((MLAB[m], zmx))
            else:
                corr = "%.3f" % np.corrcoef(Z[ok], Zt[ok])[0, 1]
            rows.append([MLAB[m], corr, "%.0f%%" % (100 * amp),
                         "%.3f" % math.sqrt(np.nanmean(err ** 2)),
                         "%+.4f" % np.nanmean(err)])
        fnote = ("Both surfaces are double-centred, so only the interaction SHAPE and its "
                 "amplitude are compared. Correlation says whether the saddle was found at all; "
                 "amplitude says how much of it survived shrinkage. The proposed model is the "
                 "'SG-BART (ours)' row; 'SG-BART (oracle scales)' is the unattainable ceiling, and "
                 "this surface lives in class 1, the class its amplitude-proportional prior "
                 "favours most.")
        for lab, zmx in flat:
            fnote += ("\n%s is additive and cannot represent an interaction at all: its estimated "
                      "surface is zero to machine precision (max|est| = %.1e), so a correlation "
                      "with the truth would be a correlation of rounding noise with a saddle and "
                      "is reported as n/a rather than as a small positive number." % (lab, zmx))
        fnote += ("\nPartial dependence comes from %s, not all %d (see the section F divider)."
                  % (PDP_LAB1 or "a subset of replications", len(reps)))
        table_page(pdf, figdir, "F2_tab_interaction",
                   "F2. Recovery of the $x_1 \\times x_2$ interaction surface (outcome k=%d)" % kref,
                   ["model", "correlation with truth", "amplitude recovered",
                    "RMSE vs truth", "bias"], rows,
                   note=fnote, fontsize=8)

    # ==================================================================
    # SECTION G: calibration and discrimination curves
    # Reliability (G1) and ROC (G2) curves behind the Brier / log-loss and AUC
    # scores of section A; reference arm, all outcomes and per category.
    # ==================================================================
    have_cal = CAL is not None and len(CAL)
    have_roc = ROC is not None and len(ROC)
    if have_cal or have_roc:
        cat_line = ", ".join("%s %s" % (c, CATLAB.get(c, c).split("(")[-1].rstrip(")"))
                             for c in CATS if c in cat_members)
        section_page(pdf, "G", "Calibration and discrimination",
                     "The two curves behind the scalar scores in section A, for the reference arm\n"
                     "(probit / unweighted / spatial ON).\n\n"
                     "G1 RELIABILITY: predicted probability against observed frequency, in the ten\n"
                     "   fixed-width probability bins the engine writes per outcome. Bin points are\n"
                     "   pooled across outcomes and the %d replications WEIGHTED BY BIN COUNT, so a\n"
                     "   bin holding 2000 test points is not traded against one holding 3. On the\n"
                     "   diagonal = calibrated; below it = over-confident (predicts more risk than\n"
                     "   occurs); above it = under-confident. This is what the Brier and log-loss\n"
                     "   columns of A5 decompose, and it is the part a threshold-free AUC cannot see.\n\n"
                     "G2 ROC: true-positive against false-positive rate on the common false-positive\n"
                     "   grid the engine writes, averaged over outcomes and the %d replications. The\n"
                     "   area under these curves is the AUC column of A5.\n\n"
                     "Both are shown once over all outcomes and once per imbalance category (%s),\n"
                     "because rarity is what separates the models here: a model can be well ranked\n"
                     "and badly calibrated, and it is at the rarest category's prevalence that the\n"
                     "two come apart fastest."
                     % (len(reps), len(reps), cat_line))

    def _cat_panels():
        """(label, category) panels: all outcomes (None), then each category."""
        return [("all %d outcomes" % K, None)] + \
               [(CATLAB.get(c, c), c) for c in CATS if c in cat_members]

    # G1: reliability curves; each bin point is a count-weighted mean over
    # outcomes and replications
    if have_cal:
        cmeth = CAL.s("method"); ccat = CAL.s("category")
        cbin = CAL.num("bin").astype(int)
        cph = CAL.num("mean_pihat"); cof = CAL.num("obs_freq"); ccnt = CAL.num("count")
        panels = _cat_panels()
        fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 4.4))
        for ax, (plab, c) in zip(np.atleast_1d(axes), panels):
            ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1, zorder=1)
            for m in MODELS:
                sel = (cmeth == FOCUS_ON[m]) if c is None else \
                      ((cmeth == FOCUS_ON[m]) & (ccat == c))
                if not sel.any():
                    continue
                xs, ys = [], []
                for b in sorted(set(cbin[sel])):
                    bb = sel & (cbin == b)
                    w = ccnt[bb]
                    tot = np.nansum(w)
                    if tot <= 0:
                        continue
                    xs.append(float(np.nansum(w * cph[bb]) / tot))
                    ys.append(float(np.nansum(w * cof[bb]) / tot))
                ax.plot(xs, ys, "-o", color=MCOL[m], ms=3.4, lw=1.6, zorder=3)
            ax.set_title(plab, size=9.5, weight="bold")
            ax.set_xlabel("mean predicted probability", size=8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.tick_params(labelsize=7)
            ax.grid(color="#F0F0F0"); ax.set_axisbelow(True)
        np.atleast_1d(axes)[0].set_ylabel("observed frequency", size=8)
        fig.suptitle("G1. Reliability curves, reference arm (probit / unweighted / spatial ON), "
                     "count-weighted over outcomes and %d reps" % len(reps),
                     size=11.5, weight="bold")
        fig_model_legend(fig, bbox_to_anchor=(.5, .055))
        _note(fig, .012, .012, "Dashed diagonal = perfect calibration. Points below it are "
                             "over-confident, above it under-confident. Bins are the engine's "
                             "ten fixed-width probability bins; each point is weighted by the "
                             "number of test observations falling in that bin.",
                 size=7.6, color="#555555", va="bottom", wrap=True)
        finish(fig, pdf, figdir, "G1_reliability", rect=[0, .16, 1, 1])

    # G2: ROC curves, TPR averaged at each point of the engine's common FPR grid
    if have_roc:
        rmeth = ROC.s("method"); rcat = ROC.s("category")
        rfpr = ROC.s("fpr"); rtpr = ROC.num("tpr")
        rfprv = ROC.num("fpr")
        auc_of = {}
        for m in MODELS:
            mu, _ = mean_se([v for (rr, mm), v in macro["auc"].items() if mm == FOCUS_ON[m]])
            auc_of[m] = mu
        panels = _cat_panels()
        fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 4.4))
        for ax, (plab, c) in zip(np.atleast_1d(axes), panels):
            ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1, zorder=1)
            for m in MODELS:
                sel = (rmeth == FOCUS_ON[m]) if c is None else \
                      ((rmeth == FOCUS_ON[m]) & (rcat == c))
                if not sel.any():
                    continue
                A = agg([rfpr[sel]], rtpr[sel])
                xs = sorted(set(rfprv[sel]))
                # numeric FPR -> its string form, the key used by agg() above
                key = {}
                for k, v in zip(rfpr[sel], rfprv[sel]):
                    key[float(v)] = k
                ax.plot(xs, [A[(key[x],)] for x in xs], color=MCOL[m], lw=1.7, zorder=3)
            ax.set_title(plab, size=9.5, weight="bold")
            ax.set_xlabel("false-positive rate", size=8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.tick_params(labelsize=7)
            ax.grid(color="#F0F0F0"); ax.set_axisbelow(True)
        np.atleast_1d(axes)[0].set_ylabel("true-positive rate", size=8)
        fig.suptitle("G2. ROC curves, reference arm (probit / unweighted / spatial ON), "
                     "averaged over outcomes and %d reps" % len(reps),
                     size=11.5, weight="bold")
        fig_model_legend(fig, bbox_to_anchor=(.5, .055))
        _note(fig, .012, .012,
                 "Vertically averaged on the engine's common false-positive grid. Mean pooled AUC "
                 "over all %d outcomes (A5): %s. Dashed diagonal = chance."
                 % (K, ", ".join("%s %.4f" % (MLAB[m], auc_of[m]) for m in MODELS
                                 if np.isfinite(auc_of[m]))),
                 size=7.6, color="#555555", va="bottom", wrap=True)
        finish(fig, pdf, figdir, "G2_roc", rect=[0, .16, 1, 1])

    pdf.close()
    print("wrote    : %s" % pdf_path)
    print("         : %s/*.png (%d figures)"
          % (figdir, len(glob.glob(os.path.join(figdir, "*.png")))))


if __name__ == "__main__":
    main()
