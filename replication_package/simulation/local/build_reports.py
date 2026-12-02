#!/usr/bin/env python3
"""build_reports.py -- build one scenario_report atlas per (dgm, K, n) scenario.

    python3 local/build_reports.py [--out OUTROOT] [--only TAG] [--min-reps N]
                                   [--force] [--min-age SEC] [--full R]

report/scenario_report.py describes a single scenario and reads its partial-
dependence CSVs from report/data/pdp, which all scenarios share.  This script
therefore stages each scenario in a folder of symlinks and runs it there:

    report/scenarios/<dgm>_K<K>_n<n>/
        report/scenario_report.py, scenario_math.py  -> the real scripts
        report/data/pdp/*.csv              -> this scenario's pdp files only
        root/summary/K<K>_n<n>/rep<NN>     -> complete reps only
        root/fits/K<K>_n<n>/rep<NN>        -> complete reps only
        study32_<dgm>_K<K>_n<n>.pdf        the atlas
        scenario_figs/                     every figure as a PNG

scenario_report.py finds its data via os.path.abspath(__file__), which does not
resolve symlinks, so the staged copy reads the staged folders.  A rep is
complete when every expected probit arm wrote a .metrics.csv, so interim
reports always show a balanced panel.  Also writes report/scenarios/INDEX.md.
"""
import argparse, glob, os, re, subprocess, sys, shutil, csv, time

HERE = os.path.dirname(os.path.abspath(__file__))          # .../simulation/local
S32 = os.path.dirname(HERE)                                # .../simulation
REAL_REPORT = os.path.join(S32, "report", "scenario_report.py")
# The staged scenario_report.py imports scenario_math from its staged folder.
REAL_MATH = os.path.join(S32, "report", "scenario_math.py")
REAL_PDP = os.path.join(S32, "report", "data", "pdp")
DEST = os.path.join(S32, "report", "scenarios")

MODELS = ["glm", "ubart", "sgbart", "ibart", "sgbarteq", "pbart"]
WEIGHTS = ["none", "balanced"]
SPATIAL = ["on", "off"]
LINKS = ["probit"]                       # the DGM is probit; logit arms are not run
EXPECTED = ["%s_%s_%s_%s" % (m, l, w, s)
            for m in MODELS for l in LINKS for w in WEIGHTS for s in SPATIAL]


def io_read(p):
    with open(p) as fh:
        return fh.read().strip()


def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        try:
            if os.path.realpath(dst) == os.path.realpath(src):
                return
        except OSError:
            pass
        if os.path.islink(dst) or os.path.isfile(dst):
            os.remove(dst)
        else:
            shutil.rmtree(dst)
    os.symlink(src, dst)


def scenarios(outroot):
    """Every (dgm, K, n) cell with any summary output, as (dgm, K, n, dir)."""
    out = []
    for sdir in sorted(glob.glob(os.path.join(outroot, "cpp", "*", "summary", "K*_n*"))):
        m = re.match(r"K(\d+)_n(\d+)$", os.path.basename(sdir))
        if not m:
            continue
        dgm = sdir.split(os.sep)[-3]
        out.append((dgm, int(m.group(1)), int(m.group(2)), sdir))
    return out


def complete_reps(sdir):
    """Reps for which EVERY expected method wrote a .metrics.csv."""
    good = []
    for rd in sorted(glob.glob(os.path.join(sdir, "rep*"))):
        have = {os.path.basename(f).split(".metrics.csv")[0]
                for f in glob.glob(os.path.join(rd, "*.metrics.csv"))}
        if all(e in have for e in EXPECTED):
            good.append(os.path.basename(rd))
    return good


def build(dgm, K, n, sdir, outroot, min_reps, force=False, min_age=0, full=30):
    tag = "%s_K%d_n%d" % (dgm, K, n)
    reps = complete_reps(sdir)
    if len(reps) < min_reps:
        return tag, len(reps), None, "only %d complete rep(s)" % len(reps)

    stage = os.path.join(DEST, tag)
    # Rebuild only if the scenario changed since the last build.  The stamp
    # (stored in <stage>/.stamp) counts complete reps, pdp files and all
    # .metrics.csv files, so competitor fits added to already-complete reps
    # also trigger a rebuild.
    kn0 = "K%d_n%d" % (K, n)
    npdp = len(glob.glob(os.path.join(REAL_PDP, "%s_%s_rep*" % (dgm, kn0))))
    nfile = len(glob.glob(os.path.join(sdir, "rep*", "*.metrics.csv")))
    stamp = "reps=%d pdp=%d files=%d clean=%s" % (
        len(reps), npdp, nfile, os.environ.get("S32_CLEAN", "0"))
    sfile = os.path.join(stage, ".stamp")
    pdf0 = os.path.join(stage, "study32_%s.pdf" % tag)
    if not force and os.path.isfile(sfile) and os.path.isfile(pdf0):
        try:
            if io_read(sfile).split(" ts=")[0] == stamp:
                return tag, len(reps), pdf0, "unchanged"
        except OSError:
            pass
        # Changed.  A finished scenario (`full` reps) is rebuilt at once; an
        # unfinished one at most once every `min_age` seconds.
        if len(reps) < full and min_age > 0:
            try:
                ts = float(io_read(sfile).split(" ts=")[1])
                if time.time() - ts < min_age:
                    return tag, len(reps), pdf0, "held (last built %.0f min ago, %d/%d reps)" % (
                        (time.time() - ts) / 60.0, len(reps), full)
            except (OSError, IndexError, ValueError):
                pass
    kn = "K%d_n%d" % (K, n)
    for sub in ("report/data/pdp", "root/summary/" + kn, "root/fits/" + kn):
        os.makedirs(os.path.join(stage, sub), exist_ok=True)
    link(REAL_REPORT, os.path.join(stage, "report", "scenario_report.py"))
    link(REAL_MATH, os.path.join(stage, "report", "scenario_math.py"))

    # link this scenario's pdp files only
    pdst = os.path.join(stage, "report", "data", "pdp")
    want = set()
    for f in sorted(glob.glob(os.path.join(REAL_PDP, "%s_%s_rep*" % (dgm, kn)))):
        b = os.path.basename(f)
        want.add(b)
        link(f, os.path.join(pdst, b))
    for b in os.listdir(pdst):                     # drop anything stale
        if b not in want:
            os.remove(os.path.join(pdst, b))

    fitcell = os.path.join(outroot, "cpp", dgm, "fits", kn)
    for r in reps:
        link(os.path.join(sdir, r), os.path.join(stage, "root", "summary", kn, r))
        src_fit = os.path.join(fitcell, r)
        if os.path.isdir(src_fit):
            link(src_fit, os.path.join(stage, "root", "fits", kn, r))
    # drop staged reps that are not in the complete set
    for base in ("summary", "fits"):
        d = os.path.join(stage, "root", base, kn)
        for b in os.listdir(d):
            if b not in reps:
                os.remove(os.path.join(d, b))

    pdf = os.path.join(stage, "study32_%s.pdf" % tag)
    log = os.path.join(stage, "build.log")
    with open(log, "w") as lg:
        rc = subprocess.call([sys.executable,
                              os.path.join(stage, "report", "scenario_report.py"),
                              os.path.join(stage, "root"), pdf],
                             stdout=lg, stderr=subprocess.STDOUT)
    if rc != 0:
        return tag, len(reps), None, "scenario_report.py exit %d (see %s)" % (rc, log)
    with open(sfile, "w") as fh:
        fh.write("%s ts=%.0f" % (stamp, time.time()))
    return tag, len(reps), pdf, "rebuilt"


# Models in the INDEX.md summary table.  S32_DROP (default "sgbart", the
# SG-BART variant given graded class-importance prior scales) removes models,
# as in the atlases; EXPECTED above still requires every arm.  Each model's reference arm is probit, unweighted, with
# the cluster effect on: `on` (DAGAR field) for BART, `iid` for rf/bkmr.
_DROP = set(m.strip() for m in
            os.environ.get("S32_DROP", "sgbart").split(",") if m.strip())
HEADLINE_MODELS = [m for m in MODELS + ["rf", "bkmr"] if m not in _DROP]
def _ref_stem(m):
    return "%s_probit_none_%s" % (m, "iid" if m in ("rf", "bkmr") else "on")


def headline(sdir, reps):
    """Reference-arm macro AUC + RMSE per model."""
    acc = {}
    for r in reps:
        for m in HEADLINE_MODELS:
            f = os.path.join(sdir, r, "%s.metrics.csv" % _ref_stem(m))
            if not os.path.isfile(f):
                continue
            with open(f) as fh:
                for row in csv.DictReader(fh):
                    if row.get("scope") != "outcome":
                        continue
                    a = acc.setdefault(m, [0.0, 0.0, 0])
                    try:
                        a[0] += float(row["auc"]); a[1] += float(row["rmse"]); a[2] += 1
                    except (ValueError, KeyError):
                        pass
    return {m: (v[0] / v[2], v[1] / v[2]) for m, v in acc.items() if v[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(S32, "out"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--min-reps", type=int, default=2)
    ap.add_argument("--force", action="store_true",
                    help="rebuild even when the scenario gained nothing")
    ap.add_argument("--min-age", type=float, default=0,
                    help="seconds an IN-FLIGHT scenario must wait between rebuilds; "
                         "a scenario that reached --full reps always rebuilds at once")
    ap.add_argument("--full", type=int, default=30, help="replications in a complete scenario")
    a = ap.parse_args()
    os.makedirs(DEST, exist_ok=True)

    rows = []
    for dgm, K, n, sdir in scenarios(a.out):
        tag = "%s_K%d_n%d" % (dgm, K, n)
        if a.only and a.only != tag:
            continue
        t, nrep, pdf, msg = build(dgm, K, n, sdir, a.out, a.min_reps, a.force,
                                  a.min_age, a.full)
        if msg in ("unchanged",) or msg.startswith("held"):
            print("%-26s reps=%-3d %s" % (t, nrep, msg))
        else:
            print("%-26s reps=%-3d %-9s %s" % (t, nrep, msg, os.path.relpath(pdf, S32)
                                               if pdf else ""))
        hl = headline(sdir, complete_reps(sdir)) if nrep else {}
        rows.append((tag, dgm, K, n, nrep, pdf, msg, hl))

    # ---- INDEX.md ---------------------------------------------------------
    # Not rewritten by an --only run, which covers a single scenario.
    if a.only:
        print("index: not rewritten (--only run covers a subset)")
        return
    import datetime
    idx = os.path.join(DEST, "INDEX.md")
    with open(idx, "w") as f:
        f.write("# study32 scenario reports\n\n")
        f.write("Rebuilt %s. One atlas per (dgm, K, n) scenario; only COMPLETE\n"
                "replications (all %d probit arms present) are included, so every\n"
                "report shows a balanced panel.\n\n"
                % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), len(EXPECTED)))
        f.write("| scenario | dgm | K | n | complete reps | report |\n")
        f.write("|---|---|---|---|---|---|\n")
        for tag, dgm, K, n, nrep, pdf, msg, hl in rows:
            cell = ("[%s](%s)" % (os.path.basename(pdf), os.path.relpath(pdf, DEST))
                    if pdf else msg)
            f.write("| %s | %s | %d | %d | %d/30 | %s |\n" % (tag, dgm, K, n, nrep, cell))
        f.write("\n## Reference arm (probit / unweighted / spatial ON): "
                "macro-mean over outcomes and complete reps\n\n")
        f.write("| scenario | reps | " + " | ".join(HEADLINE_MODELS) + " |\n")
        f.write("|---" * (len(HEADLINE_MODELS) + 2) + "|\n")
        for metric, i, lab in ((0, 0, "AUC"), (1, 1, "RMSE(pi)")):
            f.write("| **%s** |||" % lab + "|" * (len(HEADLINE_MODELS) - 1) + "\n")
            for tag, dgm, K, n, nrep, pdf, msg, hl in rows:
                if not hl:
                    continue
                f.write("| %s | %d | " % (tag, nrep) +
                        " | ".join("%.4f" % hl[m][i] if m in hl else "-"
                                   for m in HEADLINE_MODELS) + " |\n")
    print("index: %s" % idx)


if __name__ == "__main__":
    main()
