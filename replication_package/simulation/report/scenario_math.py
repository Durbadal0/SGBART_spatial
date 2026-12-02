#!/usr/bin/env python3
"""scenario_math.py -- one scenario's data-generating model as a page of equations.

Imported by scenario_report.py.  With S32_CLEAN=1 this page replaces the prose
cover of a scenario atlas: the generative model with the scenario's own
constants substituted.

The constants are copied from set_dgm(), imbalance_design() and
simulate_study() in cpp/study32.cpp; the engine is authoritative and this file
must be kept in sync with it.  Rendering uses matplotlib mathtext (no LaTeX),
which has no \\operatorname or align, so each display is a single-line string.
"""
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# constants, transcribed from cpp/study32.cpp
# ---------------------------------------------------------------------------
CLASS_AMP_SCALE = 2.2850
GAMP_REL8 = (0.820, 0.656, 0.492, 0.369, 0.287, 0.205, 0.164, 0.123)
GAMP_GRADED8 = tuple(g * CLASS_AMP_SCALE for g in GAMP_REL8)   # 1.8737 .. 0.28106
GAMP_FLAT8 = 0.45379 * CLASS_AMP_SCALE                          # 1.03690982
GAMP_FLAT12 = 0.370524 * CLASS_AMP_SCALE                        # 0.84664734
BASE_AMP = 0.41

# imbalance_design(): index 0 is the EXTREME component when K = 2.
ALPHA2 = {
    "graded":       (-4.6, -2.6),
    "flat":         (-4.6, -2.6),
    "prior":        (-4.6, -2.6),
    "highdim":      (-4.6, -2.6),
    "spatialheavy": (-5.019740, -2.869320),
    "sparse":       (-5.553945, -3.224116),
}
ALPHA10 = {
    "graded":       (-2.6, -2.6, -2.6, -3.6, -3.6, -3.6, -4.8, -4.8, -4.8, -4.8),
    "flat":         (-2.6, -2.6, -2.6, -3.6, -3.6, -3.6, -4.8, -4.8, -4.8, -4.8),
    "prior":        (-2.6, -2.6, -2.6, -3.6, -3.6, -3.6, -4.8, -4.8, -4.8, -4.8),
    "highdim":      (-2.6, -2.6, -2.6, -3.6, -3.6, -3.6, -4.8, -4.8, -4.8, -4.8),
    "spatialheavy": (-2.899795, -2.899795, -2.899795, -4.474596, -4.474596,
                     -4.474596, -6.319881, -6.319881, -6.319881, -6.319881),
    "sparse":       (-3.090177, -3.146434, -3.149502, -4.307110, -4.334826,
                     -4.309634, -5.711669, -5.641176, -5.721038, -5.661590),
}

# class_f(): exact population mean and sd of each raw form.
FORM_MEAN = (0.0, 0.0, 0.0, 0.551773327463, 0.542561261618,
             0.0, 0.558519192562, 1.117038385124)
FORM_SD = (2.1213203436, 1.5636428465, 2.0346989949, 1.1962564490,
           1.2201616857, 1.5811388301, 1.2739922730, 1.1592736760)

# The eight raw forms as mathtext, pre-split into display lines (mathtext does
# not wrap).  z_1..z_5 are the class's first five columns; z_6 enters no form.
FORMS = (
    (r"$\hat{f}_1 = 1.5\,z_1z_2 + 1.2\,z_3z_4 + 0.9\,z_5z_1$",),
    (r"$\hat{f}_2 = 1.4\tanh(1.5z_1) + 1.0\tanh(1.2z_2) + 0.9\tanh(1.3z_3)$",
     r"$\qquad\;\; + \, 0.8\tanh(1.1z_4) + 0.7\tanh(1.4z_5)$"),
    (r"$\hat{f}_3 = 0.9(z_1^2\!-\!1) + 0.7(z_2^2\!-\!1) + 0.6(z_3^2\!-\!1)$",
     r"$\qquad\;\; + \, 0.5(z_4^2\!-\!1) + 0.4(z_5^2\!-\!1)$"),
    (r"$\hat{f}_4 = 1.2\sin(2z_1) + 0.8\cos(1.5z_2) + 0.7\sin(1.5z_3)$",
     r"$\qquad\;\; + \, 0.6\cos(1.2z_4) + 0.5\sin(z_5)$"),
    (r"$\hat{f}_5 = 1.4\,\mathbf{1}\{z_1\!>\!0.5\}"
     r" - 1.1\,\mathbf{1}\{z_2\!<\!-0.5\} + 0.9\,\mathbf{1}\{z_3\!>\!0\}$",
     r"$\qquad\;\; + \, 0.6z_4 + 0.5z_5$"),
    (r"$\hat{f}_6 = 1.3\,z_1z_2z_3 + 0.9\,z_4z_5$",),
    (r"$\hat{f}_7 = 1.5\,z_1/(1\!+\!z_2^2) + 0.7|z_3| + 0.8\,z_4/(1\!+\!z_5^2)$",),
    (r"$\hat{f}_8 = 1.2\max(z_1,0) - 0.9\min(z_2,0) + 0.7\max(z_3,0)$",
     r"$\qquad\;\; + \, 0.5z_4 + 0.4z_5$"),
)

INK = "#111111"
DIM = "#555555"


def _vec(vals, fmt="%.4f", per_line=8, lead="", cont=""):
    """A numeric vector as one or more mathtext lines."""
    out, i = [], 0
    while i < len(vals):
        chunk = ",\\; ".join(fmt % v for v in vals[i:i + per_line])
        out.append((lead if i == 0 else cont) + chunk)
        i += per_line
    return out


def amplitudes(dgm, G):
    """The TRUE per-class amplitude vector a_g this DGM generates with."""
    if dgm == "flat" or dgm == "sparse":
        return (GAMP_FLAT8,) * 8
    if dgm == "highdim":
        return (GAMP_FLAT12,) * G
    if dgm == "prior":
        return None                      # truth is drawn, not parameterised by a_g
    return GAMP_GRADED8                  # graded, spatialheavy


def lambda_lines(dgm, K):
    """The coregionalization matrix, as mathtext lines."""
    if dgm == "spatialheavy":
        return [r"$\Lambda = 1.60\,I_K + 1.30\,\mathrm{tril}(J_K)$"]
    if dgm == "sparse":
        return [r"$\Lambda_{k1} = 2.20\;\;(\mathrm{all}\;k),\qquad"
                r"\Lambda_{kk} = 0.64\;\;(k>1),\qquad"
                r"\Lambda_{kj} = 0.21\;\;(1<j<k)$"]
    return [r"$\Lambda = 0.80\,I_K + 0.35\,\mathrm{tril}(J_K)$"]


def page(pdf, dgm, K, n, G, L, p, q, nrep, ntest, lattice=False):
    """Render the scenario's DGM as one landscape page and append it to `pdf`."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("white")

    # ---- header: the scenario, as symbols ---------------------------------
    fig.text(.5, .945,
             r"$\mathrm{%s}$" % dgm.replace("_", r"\_"),
             ha="center", size=21, weight="bold", color=INK)
    fig.text(.5, .898,
             r"$K = %d \qquad n = %d \qquad n_{\mathrm{test}} = %d"
             r" \qquad R = %d \qquad G = %d \qquad p = %d \qquad q = %d"
             r" \qquad P = %d \qquad L = %d$"
             % (K, n, ntest, nrep, G, p, q, p + q, L),
             ha="center", size=13, color=INK)
    fig.add_artist(plt.Line2D([.05, .95], [.874, .874], color="#AAAAAA", lw=1.0))

    # ---- left column: the generative model --------------------------------
    # Displays must end before LEFT_W, where the right column (class forms)
    # begins; mathtext does not wrap.
    LEFT_W = .545
    x, y = .050, .830

    def eq(s, size=12.0, gap=.048, col=INK):
        nonlocal y
        fig.text(x, y, s, size=size, va="top", color=col)
        y -= gap

    eq(r"$\mathbf{X}_i \sim \mathcal{N}(\mathbf{0},\, I_{%d}),"
       r"\qquad \mathbf{c}_i \sim \mathcal{N}(\mathbf{0},\, I_{%d}),"
       r"\qquad \ell_i \sim \mathrm{Unif}\{1,\dots,%d\}$" % (p, q, L),
       size=11.5, gap=.050)

    if dgm == "prior":
        y -= .006
        eq(r"$\eta_{ik} \;=\; \alpha_k \;+\; f_k(\mathbf{x}_i)"
           r" \;+\; \phi_{k,\ell_i}$", size=13.0, gap=.048)
        eq(r"$f_k \;\sim\; \Pi_{\mathrm{sgbarteq}}\;\;"
           r"(\mathrm{one\ draw\ per\ replication}),\qquad s_k \equiv +1$",
           size=11.0, gap=.050)
    else:
        # the tall \sum needs its own clearance above and below
        y -= .006
        eq(r"$\eta_{ik} \;=\; \alpha_k \;+\; s_k\left[\;"
           r"\sum_{g=1}^{%d} f_g\left(\mathbf{X}_i^{(g)}\right)"
           r" \;+\; f_0(\mathbf{c}_i)\;\right] \;+\; \phi_{k,\ell_i}$" % G,
           size=13.0, gap=.062)
        eq(r"$s_k = (-1)^k, \qquad"
           r" c(g) = ((g-1)\;\mathrm{mod}\;8) + 1$", size=11.5, gap=.042)
        eq(r"$f_g(\mathbf{z}) \;=\; a_g\,\left[\hat{f}_{c(g)}(\mathbf{z})"
           r" - \mu_{c(g)}\right]/\sigma_{c(g)}$", size=11.5, gap=.042)
        eq(r"$f_0(\mathbf{c}) \;=\; %.2f\,\left[\,0.8\,c_1"
           r" - 0.5\,(c_2^2 - 1)\,\right]$" % BASE_AMP, size=11.5, gap=.050)

    eq(r"$\pi_{ik} \;=\; \Phi(\eta_{ik}),\qquad"
       r" Y_{ik} \;\sim\; \mathrm{Bernoulli}(\pi_{ik})$", size=13.0, gap=.042)
    eq(r"$i = 1,\dots,n \;(=%d),\qquad k = 1,\dots,K \;(=%d)$" % (n, K),
       size=11.5, gap=.052)

    eq(r"$\tilde{\phi}_k \;\sim\; \mathrm{DAGAR}(\rho_k;\,\mathcal{G}),"
       r"\qquad \phi_k \;=\; \sum_{j\leq k}\Lambda_{kj}\,\tilde{\phi}_j$",
       size=12.0, gap=.048)
    eq(r"$\phi_{k\ell} \;\leftarrow\; \phi_{k\ell}"
       r" - L^{-1}\sum_{\ell'=1}^{L}\phi_{k\ell'}"
       r"\qquad\Rightarrow\qquad \sum_{\ell}\phi_{k\ell} = 0$",
       size=12.0, gap=.044)

    # ---- constants ---------------------------------------------------------
    # This block starts at a fixed height (RULE_Y, just below the longest model
    # block above) so that a K = 10 alpha vector still fits on the page.
    RULE_Y = .372
    fig.add_artist(plt.Line2D([x, LEFT_W], [RULE_Y, RULE_Y], color="#CCCCCC", lw=.8))
    y = RULE_Y - .034

    rho = [0.3 + (0.8 - 0.3) * k / (K - 1) for k in range(K)] if K > 1 else [0.3]
    eq(r"$\rho_k \;=\; 0.3 + 0.5\,(k-1)/(K-1)$", size=10.5, gap=.036)
    parts = _vec(rho, "%.3f", 6, lead=r"$\rho \;=\; (",
                 cont=r"$\qquad\quad\;\; ")
    for j, s in enumerate(parts):
        eq(s + (r")$" if j == len(parts) - 1 else r"$"), size=10.0, gap=.036)

    for s in lambda_lines(dgm, K):
        eq(s, size=10.5, gap=.040)

    a = amplitudes(dgm, G)
    if a is None:
        eq(r"$a_g\;\;\mathrm{undefined}:\;f_k\;\mathrm{is\ a\ prior\ draw}$",
           size=10.0, gap=.040)
    elif len(set("%.4f" % v for v in a[:G])) == 1:
        eq(r"$a_g \;\equiv\; %.4f \qquad (g = 1,\dots,%d)$" % (a[0], G),
           size=10.5, gap=.040)
    else:
        eq(r"$a \;=\; (%s)$" % ",\\; ".join("%.4f" % v for v in a[:G]),
           size=10.0, gap=.040)

    alpha = (ALPHA2 if K == 2 else ALPHA10)[dgm]
    alpha = [alpha[k % len(alpha)] for k in range(K)]
    parts = _vec(alpha, "%.4f", 5, lead=r"$\alpha \;=\; (",
                 cont=r"$\qquad\quad\;\; ")
    for j, s in enumerate(parts):
        eq(s + (r")$" if j == len(parts) - 1 else r"$"), size=10.0, gap=.036)

    eq(r"$\mathcal{G}:\;\; %s$"
       % (r"6\times 8\ \mathrm{rook\ lattice},\;\; L = 48" if lattice
          else r"\mathrm{fixed\ contiguity\ graph},\;\; L = %d" % L),
       size=10.5, gap=.035)

    # ---- right column: the class forms ------------------------------------
    if dgm != "prior":
        xr, yr = .565, .830
        fig.text(xr, yr,
                 r"$\hat{f}_1,\dots,\hat{f}_8"
                 r"\qquad \mathbf{z} = \mathbf{X}^{(g)} \in \mathbb{R}^{6},"
                 r"\qquad z_6 \notin \hat{f}_c\;\;\forall c$",
                 size=11.5, va="top", weight="bold", color=INK)
        yr -= .052
        for j, lines in enumerate(FORMS):
            for ln in lines:
                fig.text(xr, yr, ln, size=8.4, va="top", color=INK)
                yr -= .0285
            fig.text(xr + .014, yr,
                     r"$\mu_{%d} = %.6f, \quad \sigma_{%d} = %.6f$"
                     % (j + 1, FORM_MEAN[j], j + 1, FORM_SD[j]),
                     size=7.8, va="top", color=DIM)
            yr -= .0345
        fig.text(xr, yr - .002,
                 r"$\mathbb{E}\,\hat{f}_c = \mu_c, \quad"
                 r"\mathrm{Var}\,\hat{f}_c = \sigma_c^2"
                 r"\quad\Rightarrow\quad \mathbb{E}f_g = 0,\;\;"
                 r"\mathrm{sd}\,f_g = a_g$",
                 size=9.6, va="top", color=INK)
        if G > 8:
            fig.text(xr, yr - .042,
                     r"$g = 9,\dots,%d:\;\; \hat{f}_{c(g)}"
                     r" = \hat{f}_1,\dots,\hat{f}_{%d}$" % (G, G - 8),
                     size=9.6, va="top", color=INK)

    pdf.savefig(fig)
    plt.close(fig)
