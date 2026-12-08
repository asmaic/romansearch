"""Figures for the paper, from the CSVs in results/ (run after accuracy.py and runtime.py)."""
import csv
import math
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RES, ROOT  # noqa: E402

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Colour encodes the method family; marker + direct label encode the method.
EXACT, NORM, DP, PREP = "#257de0", "#f47230", "#00b894", "#8a8a8a"
STYLE = {  # name in runtime CSVs -> (colour, marker, linestyle, label)
    "Naive": (EXACT, "o", "-", "Naive"),
    "KMP": (EXACT, "s", "-", "KMP"),
    "Rabin-Karp": (EXACT, "^", "--", "Rabin-Karp"),
    "Soundex+KMP": (NORM, "v", ":", "Soundex+KMP"),
    "Phonetic+KMP": (NORM, "D", "-", "Phonetic+KMP"),
    "Phonetic+Rabin-Karp": (NORM, "d", "--", "Phonetic+RK"),
    "Skeleton+KMP": (NORM, "X", "-.", "Skeleton+KMP"),
    "Word DP": (DP, "o", "-", "Word DP"),
    "Word DP+LF": (DP, "s", "--", "Word DP + len. filter"),
    "Norm+Word DP": (DP, "D", "-.", "Phonetic+Word DP"),
    "Sellers": (DP, "^", ":", "Sellers"),
    "Normalise text": (PREP, "x", "--", "normalise text (once)"),
}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.4, "lines.markersize": 4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
    "pdf.fonttype": 42, "font.family": "serif",
})


def read(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def line(ax, xs, ys, name):
    c, mk, ls, lab = STYLE[name]
    ax.plot(xs, ys, color=c, marker=mk, linestyle=ls, label=lab,
            markeredgecolor="white", markeredgewidth=0.5)


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = statistics.mean(lx), statistics.mean(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def fig_runtime_n():
    rows = read("e2_runtime_vs_n.csv")
    series = defaultdict(list)
    for r in rows:
        series[r["method"]].append((int(r["n_chars"]), float(r["seconds"])))
    panels = (("(a) linear-time methods", ["Naive", "KMP", "Rabin-Karp", "Soundex+KMP", "Phonetic+KMP",
                                           "Skeleton+KMP", "Normalise text"]),
              ("(b) dynamic-programming methods", ["Word DP", "Word DP+LF", "Norm+Word DP", "Sellers"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    slopes = []
    for ax, (title, names) in zip(axes, panels):
        for nm in names:
            pts = sorted(series[nm])
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            line(ax, xs, ys, nm)
            slopes.append((nm, slope(xs, ys)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("text length n (characters)")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("time per query (s, median of 5)")
    fig.tight_layout()
    fig.savefig(FIG / "runtime_vs_n.pdf")
    with open(RES / "e2_loglog_slopes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "loglog_slope"])
        w.writerows(slopes)


def fig_runtime_m():
    rows = read("e3_runtime_vs_m.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    nat = defaultdict(list)
    for r in rows:
        if r["input"] == "natural":
            nat[r["method"]].append((int(r["m"]), float(r["seconds"])))
    ax = axes[0]
    for nm in ["Naive", "KMP", "Rabin-Karp", "Phonetic+KMP", "Word DP", "Sellers"]:
        pts = sorted(nat[nm])
        line(ax, [p[0] for p in pts], [p[1] for p in pts], nm)
    ax.set_yscale("log")
    ax.set_xlabel("pattern length m")
    ax.set_ylabel("time per query (s)")
    ax.set_title("(a) natural text, n = %s chars" % f"{int(rows[0]['n_chars']):,}", loc="left")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax = axes[1]
    adv = defaultdict(list)
    for r in rows:
        if r["input"] != "natural":
            adv[(r["method"], r["input"])].append((int(r["m"]), float(r["seconds"])))
    for (nm, case), pts in sorted(adv.items()):
        c, mk, _, lab = STYLE[nm]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=mk,
                linestyle="-" if case == "a^(m-1)b" else ":", markeredgecolor="white",
                markeredgewidth=0.5, label=f"{lab}, P = {case.replace('^(m-1)', '$^{m-1}$').replace('^m', '$^m$')}")
    ax.set_xlabel("pattern length m")
    ax.set_title("(b) adversarial text T = a$^n$, n = 200,000", loc="left")
    ax.legend(frameon=False, ncol=1, loc="upper left")
    ax.set_ylabel("time per query (s)")
    fig.tight_layout()
    fig.savefig(FIG / "runtime_vs_m.pdf")


PARETO = {  # accuracy id -> runtime name
    "M1-M3": ["Naive", "KMP", "Rabin-Karp"], "M4": ["Soundex+KMP"], "M5": ["Phonetic+KMP"],
    "M6": ["Skeleton+KMP"], "M7": ["Word DP", "Word DP+LF"], "M8": ["Sellers"], "M9": ["Norm+Word DP"],
}


def fig_pareto():
    acc = {r["method"]: r for r in read("e1_accuracy.csv") if r["protocol"] == "std"}
    t = defaultdict(list)
    for r in read("e6_query_time.csv"):
        t[r["method"]].append(float(r["seconds"]))
    pts = []
    for mid, names in PARETO.items():
        for nm in names:
            pts.append((statistics.mean(t[nm]), float(acc[mid]["F1"]), nm, mid))
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    front, best = [], -1
    for x, y, nm, mid in sorted(pts):
        if y > best:
            front.append((x, y))
            best = y
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color="#bbbbbb",
            linewidth=1, zorder=1, label="Pareto front")
    for x, y, nm, mid in pts:
        c, mk, _, lab = STYLE[nm]
        ax.scatter(x, y, color=c, marker=mk, s=28, edgecolors="white", linewidths=0.6, zorder=3)
        ax.annotate(f"{lab} ({mid})", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=5.8)
    ax.set_xscale("log")
    ax.set_xlabel("mean time per query on test lexicon (s, log)")
    ax.set_ylabel("macro F1 (test, standard-form queries)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "pareto.pdf")
    with open(RES / "e6_pareto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "id", "mean_query_seconds", "F1_std"])
        w.writerows((nm, mid, x, y) for x, y, nm, mid in sorted(pts))


if __name__ == "__main__":
    fig_runtime_n()
    fig_runtime_m()
    fig_pareto()
    print("figures in", FIG)
