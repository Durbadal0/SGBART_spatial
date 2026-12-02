"""style.py: shared plotting style for every figure of the UCMR 5 report (matplotlib).

Colours: categorical slots in a fixed order (at most slots 1-3 appear together;
slot 1 blue is always SG-BART), a one-hue blue sequential ramp, and a blue-red
diverging map with a neutral grey midpoint.  The nine outcomes are shown as small
multiples rather than nine colours.  Thin marks, light solid grid, no dual axes.
Also holds the outcome and covariate-group labels used by the report scripts.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np

SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
OURS = SLOT[0]            # SG-BART is always slot-1 blue
OTHER = "#9a9994"         # competitors: neutral grey (identity carried by position/labels)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
SURFACE = "#ffffff"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
RED_ARM = ["#f7d4d3", "#f0a9a8", "#e97a79", "#e34948", "#c23433", "#9b2423"]
MID = "#f0efec"

SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb", MID,
                     "#f7d4d3", "#f0a9a8", "#e97a79", "#e34948", "#9b2423"])

OUTCOMES = ["lithium", "PFPeA", "PFBA", "PFHxA", "PFBS", "PFOS", "PFOA", "PFHxS", "PFHpA"]
GROUP_LABELS = {1: "G1 source water", 2: "G2 PFAS sources", 3: "G3 system/treatment",
                4: "G4 county context", 5: "confounders"}
COMP_LABELS = {"group1": "G1 source water", "group2": "G2 PFAS sources", "group3": "G3 system/treatment",
               "group4": "G4 county context", "int": "interaction ensemble (all columns)", "base": "confounders",
               "phi": "areal effect"}


def setup():
    """Set the matplotlib rcParams used by every figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.labelsize": 8.5, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbcb7", "axes.linewidth": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.4, "lines.markersize": 4, "legend.fontsize": 7.5, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK,
        "pdf.fonttype": 42,
    })


def save(fig, path):
    """Write path.pdf and path.png, then close the figure."""
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


def contiguous_mask(state):
    """True for counties outside Alaska and Hawaii."""
    s = np.asarray(state)
    return ~np.isin(s, ["AK", "HI"])


def dotmap(ax, lon, lat, val, cmap, vmin, vmax, size=4.0, title=None):
    """County-centroid dot map, contiguous US; returns the scatter handle."""
    o = np.argsort(np.abs(val - (vmin + vmax) / 2))   # extremes drawn last
    sc = ax.scatter(lon[o], lat[o], c=val[o], cmap=cmap, vmin=vmin, vmax=vmax, s=size, linewidths=0,
                    rasterized=True)
    ax.set_xlim(-125, -66.5); ax.set_ylim(24, 50)
    ax.set_aspect(1.25)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5)
    return sc
