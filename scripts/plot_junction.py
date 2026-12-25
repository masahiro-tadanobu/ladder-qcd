"""Figure for results/junction: charge at the vertex and the plaquette comparison.

    MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python scripts/plot_junction.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_pg_static import AQUA, BLUE, INK, INK2, ORANGE, style
from z3ladder.junction import su3_plaquette_flux, z3_plaquette_flux

DIR = Path("results/junction")


def main():
    runs = json.loads((DIR / "source.json").read_text())["runs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    static = [r for r in runs if r["kind"] == "static" and r["L"] == 11 and r["xm"] == 4]
    dyn = [r for r in runs if r["kind"] == "dynamical"]
    for rows, value, col, ls, text in (
            (static, lambda r: r["source_X"], BLUE, "-", "Wilson source, static quarks"),
            (dyn, lambda r: r["full"]["X"], AQUA, "-", "Wilson source, dynamical quarks (L = 4)"),
            (static, lambda r: r["ground_X"], ORANGE, "-", "static three-quark ground state")):
        a.plot([r["gE"] for r in rows], [value(r) for r in rows], color=col, ls=ls, lw=2,
               marker="o", ms=6, mec="white", mew=1.2, label=text)
    a.axhline(1, color=INK2, lw=1, ls=(0, (4, 3)))
    a.text(0, 1.01, "number algebra, Eq. (45)", fontsize=8, color=INK2, va="bottom")
    a.set_xlabel("g_E (g_B = 0.5)", color=INK)
    a.set_ylabel("vacuum-subtracted <b_J> at X", color=INK)
    a.set_title("Baryon number at the junction site", fontsize=10, color=INK, loc="left")
    a.set_ylim(0, 1.12)
    a.legend(frameon=False, fontsize=8, loc="lower right")
    style(a)

    beta = np.linspace(.01, 10, 80)
    b.plot(beta, [su3_plaquette_flux(x, 1, 0) for x in beta], color=BLUE, lw=2, label="SU(3), exact")
    b.plot(beta, [z3_plaquette_flux(x) for x in beta], color=ORANGE, lw=2, label="Z3 links, exact")
    b.plot(beta[beta < 4], 1 - beta[beta < 4] / 4, color=BLUE, lw=1.5, ls=":", label="1 - beta/4, Eq. (53)")
    b.set_xlabel("beta of the temporal plaquette", color=INK)
    b.set_ylabel("F_plaq(1,0)  (electric flux = 1)", color=INK)
    b.set_title("Plaquette insertion on one fundamental string", fontsize=10, color=INK, loc="left")
    b.set_ylim(0, 1.05)
    b.legend(frameon=False, fontsize=8)
    style(b)
    fig.savefig(DIR / "source.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
