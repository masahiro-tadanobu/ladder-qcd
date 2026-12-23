"""Preliminary ED checks for the pseudo-gauge family b_c = q/3 + c div E.

1. Which off-diagonal transitions of H change the improved density btilde
   (c = -1/3)?  Expected: only those in which some link label wraps
   (+1 <-> -1 in the symmetric lift).
2. Window charge B_W(c) = Q_W/3 + c Phi_W, with Phi_W the outward flux through
   the boundary of the first `cut` rungs.  Var(B_W(c)) is quadratic in c; its
   minimiser c* = -Cov(Q_W, Phi_W) / (3 Var Phi_W) is a locality criterion.

Open ladder, L <= 4.  Results are small-volume indications only; the uud
ground state at even L is degenerate and delocalised, so its c* is not
meaningful (printed for completeness).

    VECLIB_MAXIMUM_THREADS=4 .venv/bin/python scripts/pseudogauge_prelim.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder.ed import Params, baryon_sector  # noqa: E402
from z3ladder.lattice import Ladder  # noqa: E402
from z3ladder.pseudogauge import window_charges, window_stats as moments  # noqa: E402


def wrap_census(L: int, flavors: str, p: Params) -> dict:
    sec = baryon_sector(Ladder(L), flavors)
    H = sec.hamiltonian(p).tocoo()
    E = sec.E.astype(int)
    bt = sec.btilde.astype(int)
    q = sec.q
    out: dict = {}
    for i, j in zip(H.row, H.col):
        if i == j:
            continue
        kind = "hop" if np.any(q[i] != q[j]) else "plaq"
        wrapped = bool(np.any(np.abs(E[i] - E[j]) == 2))
        moved = bool(np.any(bt[i] != bt[j]))
        key = f"{kind} wrap={wrapped} dbtilde={moved}"
        out[key] = out.get(key, 0) + 1
    return out


def window_stats(L: int, flavors: str, p: Params, cut: int) -> dict:
    lat = Ladder(L)
    sec = baryon_sector(lat, flavors)
    _, v = sec.lowest(p, k=1)
    charges = window_charges(sec, range(2 * cut))
    return moments(charges.distribution(np.abs(v[:, 0]) ** 2))


def vacuum_scan() -> None:
    """Central cut, varying only gE. The gap is within the vacuum sector."""
    print("L gE gap_at_zero cstar var_Q3 var_Bt var_Phi")
    for L in (3, 4):
        sec = baryon_sector(Ladder(L), "")
        charges = window_charges(sec, range(2*(L//2)))
        for gE in (0., .1, .5, 2., 10., 100., 1000.):
            energies, v = sec.lowest(Params(gE=gE), k=2 if gE == 0 else 1)
            gap = energies[1] - energies[0] if gE == 0 else "-"
            r = moments(charges.distribution(abs(v[:, 0])**2))
            print(L, gE, gap, r["cstar"], r["var_Q3"], r["var_Bt"], r["var_Phi"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vacuum-scan", action="store_true", help="vary gE alone at fixed gB=0.5 and U=0")
    if ap.parse_args().vacuum_scan:
        vacuum_scan()
        return
    p0 = Params(gE=1.0, gB=0.5)
    for L, fl in [(3, "uud"), (3, ""), (4, "uud")]:
        print(f"L={L} {fl or 'vac'}:", wrap_census(L, fl, p0))
    print()
    for fl in ["", "uud"]:
        for gE, gB, U in [(0.5, 0.5, 0), (1, 0.5, 0), (2, 0.5, 20), (2, 0.0, 20)]:
            for cut in (1, 2):
                r = window_stats(4, fl, Params(gE=gE, gB=gB, U_dq=U), cut)
                print(f"{fl or 'vac':4s} gE={gE} gB={gB} U={U} cut={cut}: "
                      f"<Q/3>={r['Q3']:.4f} <Phi>={r['Phi']:.4f} <B~>={r['Bt']:.4f} "
                      f"Var(Q/3)={r['var_Q3']:.3e} Var(B~)={r['var_Bt']:.3e} c*={r['cstar']:.4f}")


if __name__ == "__main__":
    main()
