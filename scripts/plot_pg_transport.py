"""Figure for the transport results: mobility, string breaking and its controls.

(a) uud and pi+ bandwidths with wrapping elements removed, relative to the full
    theory (results/pg_mobility, periodic L = 4).
(b) mean charge right of cut 7 for three attributions c (g_E = 2, U_dq = 0).
(c) flux-closed component at cut 5: share of baryon number and of the far-quark
    flavour found on the right (c-independent).
(d) weight of flux-closed states with B = 1 right of cut 5, averaged over
    t = 2..3, with and without wrapping elements.

    MPLBACKEND=Agg .venv/bin/python scripts/plot_pg_transport.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from pg_string_analysis import get
from pg_string_table import summary
from plot_pg_static import AQUA, BLUE, GRID, INK, INK2, ORANGE, style

LABEL = {"gE1_U0": "$g_E$=1, U=0", "gE2_U0": "$g_E$=2, U=0", "gE2_U20": "$g_E$=2, U=20"}


def mobility(ax):
    rows = json.loads(Path("results/pg_mobility/bands_L4.json").read_text())
    sets = {(1, 0): "o", (2, 0): "s", (2, 20): "D"}
    names = {(0, 1): "hop wrap off", (1, 0): "plaquette wrap off", (0, 0): "both off"}
    for j, (gE, U) in enumerate(sets):
        w = {(r["case"]["wrap_hop"], r["case"]["wrap_plaq"]): r for r in rows
             if (r["case"]["gE"], r["case"]["U_dq"], r["case"]["gB"], r["case"]["m"]) == (gE, U, .5, 1)}
        for i, k in enumerate(names):
            for sp, col, off in (("uud", BLUE, .16), ("pi+", ORANGE, -.16)):
                ax.plot(abs(w[k][sp]["width"]/w[1, 1][sp]["width"]), i + off + .08*(j-1), sets[gE, U], color=col,
                        ms=7, mec="white", mew=1, zorder=3, clip_on=False)
    ax.set_yticks(range(3), names.values())
    ax.set_ylim(2.5, -.5)
    ax.set_xlim(-.03, 1.3)
    ax.axvline(1, color=INK2, lw=1, ls=":")
    ax.set_xlabel("bandwidth / full theory")
    h = [Line2D([], [], color=c, marker="o", ls="none", label=n) for c, n in ((BLUE, "baryon uud"), (ORANGE, r"meson $\pi^+$"))]
    h += [Line2D([], [], color=INK2, marker=m, ls="none", label=LABEL[f"gE{g}_U{u}"]) for (g, u), m in sets.items()]
    ax.legend(handles=h, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(.45, .02), ncol=1)


def attributions(ax):
    run = get("gE2_U0")
    t = [r["t"] for r in run["rows"]]
    S = [summary(r, 7, "d") for r in run["rows"]]
    q3, bt = (np.array([s[k] for s in S]) for k in ("q3", "Bt"))
    for c, col in ((0, "#9cc4f3"), (-1/6, BLUE), (-1/3, "#0f3f77")):
        y = q3 + 3*c*(q3 - bt)
        ax.plot(t, y, color=col, lw=2)
        ax.annotate({0: "c = 0", -1/6: "c = −1/6", -1/3: "c = −1/3"}[c], (t[-1], y[-1]), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 4.75)
    ax.set_ylim(0, .4)
    ax.set_xlabel("time")
    ax.set_ylabel(r"$\langle B_{x\geq 7}(c)\rangle$")


def separation(ax):
    for g, ls in (("gE1_U0", "--"), ("gE2_U0", "-"), ("gE2_U20", ":")):
        d, u = get(g), get(g, "u")
        t, b, f = [], [], []
        for rd, ru in zip(d["rows"], u["rows"]):
            if not .4 - 1e-9 <= rd["t"] <= 3 + 1e-9:
                continue
            sd, su = summary(rd, 5, "d"), summary(ru, 5, "u")
            t.append(rd["t"])
            b.append(sd["B1"]/sd["closed"])
            f.append((su["I3_closed0"] + su["I3_closed1"])/su["closed"] - (sd["I3_closed0"] + sd["I3_closed1"])/sd["closed"])
        ax.plot(t, b, color=BLUE, lw=2, ls=ls)
        ax.plot(t, f, color=ORANGE, lw=2, ls=ls)
    h = [Line2D([], [], color=c, lw=2, label=n) for c, n in ((ORANGE, "far-quark flavour"), (BLUE, "baryon number"))]
    h += [Line2D([], [], color=INK2, lw=2, ls=ls, label=LABEL[g]) for g, ls in (("gE1_U0", "--"), ("gE2_U0", "-"), ("gE2_U20", ":"))]
    ax.legend(handles=h, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(.0, .58))
    ax.set_xlim(.4, 3)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("time")
    ax.set_ylabel("share right of cut 5 (flux closed)")


def controls(ax):
    A = json.loads(Path("results/pg_string/analysis.json").read_text())
    kinds = (("full", "full theory", BLUE, "o"), ("noplaq", "plaquette wrap off", AQUA, "s"),
             ("nohop", "hop wrap off", AQUA, "D"), ("nowrap", "both off", ORANGE, "o"))
    for i, g in enumerate(LABEL):
        for k, name, col, m in kinds:
            ax.plot(A[g]["average"][k]["5"]["B1"], i, m, color=col, ms=8, mec="white", mew=1, zorder=3,
                    label=name if i == 0 else None)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1e-1)
    ax.set_yticks(range(3), LABEL.values())
    ax.set_ylim(2.5, -1.1)
    ax.set_xlabel("P(flux closed, B = 1 right of cut 5)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")


def main():
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    titles = ("(a) Baryons need flux wrapping to move, mesons do not",
              "(b) While flux crosses the cut, the charge depends on c",
              "(c) No flux at cut 5: flavour stays right, baryon number left",
              "(d) Baryon number crosses only through wrapping")
    for a, draw, title in zip(ax.flat, (mobility, attributions, separation, controls), titles):
        style(a)
        draw(a)
        a.set_title(title, fontsize=10, color=INK, loc="left")
        a.xaxis.label.set_color(INK)
        a.yaxis.label.set_color(INK)
    fig.savefig("results/pg_string/transport.png", dpi=160)


if __name__ == "__main__":
    main()
