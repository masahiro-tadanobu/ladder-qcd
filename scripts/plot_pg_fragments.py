"""Shares of baryon number and flavour among strings broken into baryon + charged meson.

Baryon number: crossed/(kept + crossed). Flavour: share of the kept events whose
meson has the isospin sign of the far quark (see pg_fragments.py).

    MPLBACKEND=Agg .venv/bin/python scripts/plot_pg_fragments.py
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pg_fragments import load, series
from plot_pg_static import BLUE, INK, ORANGE, style

PANELS = {"gE2_m1_U20": "$g_E$=2, m=1, U=20", "gE2_m1_U0": "$g_E$=2, m=1", "gE2_m0_U0": "$g_E$=2, m=0",
          "gE1_m1_U0": "$g_E$=1, m=1", "gE1_m0_U0": "$g_E$=1, m=0"}


def main():
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.5), sharey=True, layout="constrained")
    for ax, (case, title) in zip(axes, PANELS.items()):
        style(ax)
        full, off = series(load(case)), series(load(case, wrap=0))
        ax.plot(full["t"], full["flavour"], color=ORANGE, lw=2)
        ax.plot(full["t"], full["share"], color=BLUE, lw=2)
        ax.plot(off["t"], off["share"], color=BLUE, lw=2, ls=(0, (2, 1.5)))
        close = full["share"][-1] - off["share"][-1] < .06
        for y, dy in ((full["flavour"][-1], 0), (full["share"][-1], 4*close), (off["share"][-1], -2*close)):
            ax.annotate(f"{y:.2f}", (4, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 4.9)
        ax.set_xticks(range(5))
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("time", color=INK)
    axes[0].set_ylabel("share on the far side", color=INK)
    h = [Line2D([], [], color=ORANGE, lw=2, label="far-quark flavour (breaks with the baryon on the junction side)"),
         Line2D([], [], color=BLUE, lw=2, label="baryon number"),
         Line2D([], [], color=BLUE, lw=2, ls=(0, (2, 1.5)), label="baryon number, flux wrapping off")]
    fig.legend(handles=h, frameon=False, fontsize=9, loc="outside upper left", ncol=3)
    fig.savefig("results/pg_string/fragments.png", dpi=160)


if __name__ == "__main__":
    main()
