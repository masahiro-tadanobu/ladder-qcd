"""Figure for results/pg_static: vacuum c*(g_E) and the uud attribution slope.

Left: variance-minimizing c* on the central cut of the open-ladder vacuum,
largest available L and chi per coupling (U_dq = 0, g_B = 0.5), with the
U_dq = 20 point at g_E = 2. g_E = 0 is the exact value of docs/pseudogauge.md 7.1.
Right: vacuum-subtracted <Phi_x> = dB_x/dc for the uud ground state in a weak
trap, on every cut x (left window of x rungs), largest chi per condition.

    MPLBACKEND=Agg .venv/bin/python scripts/plot_pg_static.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

DIR = Path("results/pg_static")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load():
    return [json.loads(f.read_text()) for f in sorted(DIR.glob("*.json"))]


def best(runs, pred):
    """Largest (L, chi) among runs satisfying pred, keyed by coupling."""
    out = {}
    for d in runs:
        if not pred(d):
            continue
        k = (d["params"]["gE"], d["params"]["U_dq"])
        if k not in out or (d["L"], d["chi"]) > (out[k]["L"], out[k]["chi"]):
            out[k] = d
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    runs = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    vac = best(runs, lambda d: d["sector"] == "vac" and d["kappa"] == 0)
    pts = sorted((g, d["cuts"][d["L"] // 2 - 1]["cstar"]) for (g, U), d in vac.items() if U == 0)
    g, c = zip(*([(0.0, 0.0)] + pts))
    a.plot(g, c, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3,
           label="U_dq = 0 (g_E = 0: exact)")
    u20 = [(gg, d["cuts"][d["L"] // 2 - 1]["cstar"]) for (gg, U), d in vac.items() if U == 20]
    if u20:
        a.plot(*zip(*u20), ls="none", marker="s", ms=7, color=ORANGE, mec="white", mew=1.5,
               zorder=4, label="U_dq = 20")
    for y, text in ((-1 / 3, "c = -1/3 (integer, junction)"), (-1 / 6, "c = -1/6 (equal variance)"),
                    (0, "c = 0 (Noether, quarks)")):
        a.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        a.text(max(g), y + 0.008, text, ha="right", va="bottom", fontsize=8, color=INK2)
    a.set_xlabel("g_E", color=INK)
    a.set_ylabel("c* = argmin Var B_W(c), vacuum", color=INK)
    a.set_title("Vacuum: locality-preferred attribution", fontsize=10, color=INK, loc="left")
    a.set_ylim(-0.36, 0.03)
    a.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.62))
    style(a)

    uud = best(runs, lambda d: d["sector"] == "uud")
    vacs = {(d["params"]["gE"], d["params"]["U_dq"], d["kappa"], d["L"], d["chi"]): d
            for d in runs if d["sector"] == "vac"}
    colors = {(0.5, 0.0): BLUE, (2.0, 0.0): ORANGE, (2.0, 20.0): AQUA}
    for (gg, U), d in sorted(uud.items()):
        v = vacs.get((gg, U, d["kappa"], d["L"], d["chi"]))
        if v is None:
            continue
        x = [cu["x"] for cu in d["cuts"]]
        dphi = [cu["Phi"] - cv["Phi"] for cu, cv in zip(d["cuts"], v["cuts"])]
        col = colors.get((gg, U), INK2)
        b.plot(x, dphi, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2,
               label=f"g_E = {gg:g}, U_dq = {U:g} (chi = {d['chi']})")
    b.axhline(0, color=INK2, lw=1)
    b.set_xlabel("cut x (window = rungs 0 .. x-1), L = 13, trap centre at rung 6", color=INK)
    b.set_ylabel("dB_x/dc = <Phi_x>_uud - <Phi_x>_vac", color=INK)
    b.set_title("One baryon: how much the split depends on c", fontsize=10, color=INK, loc="left")
    b.legend(frameon=False, fontsize=8, loc="lower left")
    style(b)

    out = DIR / "attribution.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
