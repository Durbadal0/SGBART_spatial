#!/usr/bin/env python3
"""build_combined_report.py -- merge the per-scenario atlases into one PDF.

    python3 local/build_combined_report.py [OUT.pdf]

Run after local/build_reports.py.  Writes a cover, a contents page and two
cross-scenario tables (reference-arm AUC and RMSE of pi), then appends each
scenario atlas unchanged and adds PDF bookmarks.  Only scenarios with all 30
replications are included; the rest are listed as outstanding.  Default
output: report/study32_ALL_SCENARIOS.pdf.  Requires PyMuPDF (fitz) and
matplotlib.  Environment: S32_DROP (models to omit), S32_CLEAN=1 (no prose).
"""
import collections, csv, glob, os, sys
import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
S32 = os.path.dirname(HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S32, "report", "study32_ALL_SCENARIOS.pdf")
DGM_ORDER = {"graded": 0, "flat": 1, "prior": 2, "spatialheavy": 3, "highdim": 4, "sparse": 5}
# S32_DROP (also read by scenario_report.py) lists models to omit.  The default
# drops the SG-BART oracle (sgbart), which is given the true graded class
# scales; `S32_DROP=` keeps every model.
_ALL = ["glm", "pbart", "ubart", "ibart", "sgbart", "sgbarteq", "rf", "bkmr"]
_DROP = set(m.strip() for m in
            os.environ.get("S32_DROP", "sgbart").split(",") if m.strip())
MODELS = [m for m in _ALL if m not in _DROP]
MLAB = {"glm": "GLM", "pbart": "pBART", "ubart": "uBART", "ibart": "iBART",
        "sgbart": "SG-BART\noracle", "sgbarteq": "SG-BART\nours", "rf": "RF", "bkmr": "BKMR"}
W, H = 11.0, 8.5

# S32_CLEAN=1: tables and figures only, no explanatory prose (as in the atlases).
CLEAN = os.environ.get("S32_CLEAN", "0") == "1"


def ref_stem(m):
    return "%s_probit_none_%s" % (m, "iid" if m in ("rf", "bkmr") else "on")


def scan():
    """(dgm, K, n, nreps, pdf_path, {model: (auc, rmse)}) for every scenario."""
    out = []
    for d in sorted(glob.glob(os.path.join(S32, "report", "scenarios", "*"))):
        tag = os.path.basename(d)
        if not os.path.isdir(d) or "_K" not in tag:
            continue
        pdfs = glob.glob(os.path.join(d, "study32_*.pdf"))
        if not pdfs:
            continue
        dgm, rest = tag.split("_K", 1)
        K, n = rest.split("_n")
        sdir = os.path.join(S32, "out", "cpp", dgm, "summary", "K%s_n%s" % (K, n))
        acc = collections.defaultdict(lambda: [0.0, 0.0, 0])
        reps = set()
        for m in MODELS:
            for f in glob.glob(os.path.join(sdir, "rep*", ref_stem(m) + ".metrics.csv")):
                with open(f) as fh:
                    for r in csv.DictReader(fh):
                        if r["scope"] != "outcome":
                            continue
                        a = acc[m]; a[0] += float(r["auc"]); a[1] += float(r["rmse"]); a[2] += 1
                        reps.add(r["rep"])
        stats = {m: (acc[m][0] / acc[m][2], acc[m][1] / acc[m][2]) for m in MODELS if acc[m][2]}
        out.append((dgm, int(K), int(n), len(reps), pdfs[0], stats))
    out.sort(key=lambda r: (DGM_ORDER.get(r[0], 9), r[1], r[2]))
    return out


def page(pdf, title, sub=None):
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    fig.text(.06, .93, title, size=20, weight="bold", color="#1a2a44")
    if sub:
        fig.text(.06, .893, sub, size=10.5, color="#5a6a80")
    fig.add_artist(plt.Line2D([.06, .94], [.878, .878], color="#c8d2e0", lw=1.2))
    return fig


def table(fig, cols, rows, y=.83, fs=8.6, colw=None, hi=None, x=.06, w=.88, bottom=.11):
    ncol = len(cols)
    colw = colw or [1.0] * ncol
    tot = sum(colw); colw = [c / tot * w for c in colw]
    xs = [x]
    for c in colw[:-1]:
        xs.append(xs[-1] + c)
    hdr = 1 + max(str(c).count("\n") for c in cols)
    line = .0235 * (fs / 8.6)
    # shrink row spacing (and font) so every row fits above the footnote
    need = len(rows) * (line + .004)
    avail = y - hdr * line - .006 - bottom
    if need > avail > 0:
        sc = avail / need
        line *= sc
        fs = max(6.0, fs * sc ** .5)
    for j, c in enumerate(cols):
        fig.text(xs[j], y, c, size=fs + .4, weight="bold", color="#1a2a44", va="top")
    ry = y - hdr * line - .006
    fig.add_artist(plt.Line2D([x, x + w], [ry, ry], color="#8fa0b8", lw=1))
    yy = ry - .011
    for i, r in enumerate(rows):
        for j, cell in enumerate(r):
            b = hi is not None and hi.get(i) == j
            fig.text(xs[j], yy, str(cell), size=fs, va="top",
                     weight="bold" if b else "normal",
                     color="#b8860b" if b else "#222222")
        yy -= line + .004
    return yy


def summary_pdf(rows, path):
    pdf = PdfPages(path)
    # ---- cover ----
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    fig.text(.5, .68, "study32", size=52, weight="bold", ha="center", color="#1a2a44")
    full = [r for r in rows if r[3] >= 30]
    nm = len(set(m for r in full for m in r[5]))
    if CLEAN:
        fig.text(.5, .52,
                 r"$%d\;\mathrm{scenarios} \;\times\; %d\;\mathrm{models}"
                 r" \;\times\; R = 30$" % (len(full), nm),
                 size=17, ha="center", color="#222222")
        fig.text(.5, .44,
                 r"$\mathrm{dgm} \in \{\mathrm{graded},\,\mathrm{flat},\,"
                 r"\mathrm{prior},\,\mathrm{spatialheavy},\,\mathrm{highdim},\,"
                 r"\mathrm{sparse}\}$", size=14, ha="center", color="#5a6a80")
        fig.text(.5, .385,
                 r"$K \in \{2,\,10\}, \qquad n \in \{500,\,1500,\,4000\}"
                 r"\;\; (\mathrm{highdim}: \{250,\,500,\,1000\})$",
                 size=14, ha="center", color="#5a6a80")
    else:
        fig.text(.5, .60, "Complete Simulation Results", size=24, ha="center", color="#1a2a44")
        fig.text(.5, .545, "every scenario, every method, every figure and table",
                 size=13, ha="center", color="#5a6a80")
        fig.text(.5, .43, "%d scenarios  |  %d models  |  30 replications each" % (len(full), nm),
                 size=13, ha="center", color="#222222")
        fig.text(.5, .385, "6 data-generating mechanisms  x  K in {2,10}  x  3 sample sizes",
                 size=11, ha="center", color="#5a6a80")
    import datetime
    fig.text(.5, .10, "generated %s" % datetime.datetime.now().strftime("%d %B %Y, %H:%M"),
             size=9.5, ha="center", color="#98a4b6")
    pdf.savefig(fig); plt.close(fig)

    # ---- contents ----
    fig = page(pdf, "Contents",
               None if CLEAN else "each scenario below is a complete self-contained atlas")
    body, pg = [], 4 + max(1, (len(rows) + 24) // 25)
    for dgm, K, n, nr, p, st in rows:
        if nr < 30:
            continue
        npg = fitz.open(p).page_count
        body.append([dgm, str(K), str(n), "%d" % nr, "%d" % npg, "%d" % pg])
        pg += npg
    table(fig, ["DGM", "K", "n", "reps", "pages", "starts at"], body, y=.83, fs=9,
          colw=[2.2, .6, .8, .8, .9, 1.1], w=.55)
    miss = [(d, K, n, nr) for d, K, n, nr, _, _ in rows if nr < 30]
    if miss:
        fig.text(.06, .16,
                 ("R < 30:" if CLEAN else "Outstanding (still running, not included):"),
                 size=10, weight="bold", color="#8a5a00")
        fig.text(.06, .13, ", ".join("%s K%d n%d (%d/30)" % m for m in miss),
                 size=9.5, color="#8a5a00")
    if not CLEAN:
        fig.text(.06, .06,
                 "Every scenario contains: A predictive accuracy - B per outcome component - "
                 "C per cluster - D parameter recovery\nE marginal effects - F interaction effects - "
                 "G calibration and ROC - H component x cluster.",
                 size=9, color="#5a6a80")
    pdf.savefig(fig); plt.close(fig)

    # ---- cross-scenario summary tables ----
    for idx, lab, hib in ((0, "AUC   (higher is better)", True),
                          (1, "RMSE(pi)   (lower is better)", False)):
        fig = page(pdf, "All scenarios at a glance -- %s" % lab,
                   None if CLEAN else
                   ("reference arm: probit / unweighted / cluster effect ON; "
                    "mean over K outcomes, 4000 held-out subjects and 30 replications"))
        body, hi, prev = [], {}, None
        for i, (dgm, K, n, nr, p, st) in enumerate([r for r in rows if r[3] >= 30]):
            vals = [st.get(m, (float("nan"),) * 2)[idx] for m in MODELS]
            fin = [v for v in vals if v == v]
            if fin:
                best = (max if hib else min)(fin)
                hi[i] = 3 + vals.index(best)
            body.append([dgm if dgm != prev else "", str(K), str(n)] +
                        ["%.3f" % v if v == v else "-" for v in vals])
            prev = dgm
        table(fig, ["DGM", "K", "n"] + [MLAB[m] for m in MODELS], body,
              y=.845, fs=8.4, colw=[2.0, .55, .75] + [1.0] * len(MODELS), hi=hi,
              bottom=.115)
        if not CLEAN:
            fig.text(.06, .05, "Gold = best in row.  SG-BART (ours) is the method the package "
                     "fits.  pBART pools the K outcomes and is the straw-man floor.",
                     size=8.6, color="#5a6a80")
        pdf.savefig(fig); plt.close(fig)
    pdf.close()


def main():
    rows = scan()
    full = [r for r in rows if r[3] >= 30]
    if not full:
        sys.exit("no scenario has 30 complete replications yet")
    tmp = os.path.join(S32, "report", ".front.pdf")
    summary_pdf(rows, tmp)

    doc = fitz.open(tmp)
    toc = [[1, "Summary", 1]]
    for dgm, K, n, nr, p, st in full:
        start = doc.page_count + 1
        src = fitz.open(p)
        doc.insert_pdf(src)
        toc.append([1, "%s   K=%d  n=%d" % (dgm, K, n), start])
        src.close()
    doc.set_toc(toc)
    doc.save(OUT, garbage=4, deflate=True)
    doc.close()
    os.remove(tmp)
    print("wrote %s" % OUT)
    print("  %d scenarios, %d pages, %.1f MB"
          % (len(full), fitz.open(OUT).page_count, os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    main()
