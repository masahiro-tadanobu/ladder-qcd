"""Where does the Wilson source put the baryon number on an interacting vacuum?

N(45) places one unit of b_J at X for the string built from link-end creators.
The full Wilson source N(46) also takes a label from +1 to -1, which moves b_J.
We apply it to the exact vacuum and compare with the three-quark ground state.

static:    pure gauge, quarks at x = 0, 8 (bottom leg) and x_m (top leg), X below x_m.
adjacent:  same with one link per arm, N(43).
dynamical: u, d quarks (t = m = 1), L = 4, one link per arm; vacuum-subtracted.
plaquette: F_plaq(1,0) of N(51) in SU(3) and for Z3 links.

    PYTHONPATH=. .venv/bin/python scripts/junction_source.py   # results/junction/source.json
"""
from __future__ import annotations

import os

for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from z3ladder import Ladder, Params, baryon_sector
from z3ladder.junction import (StaticSector, arm, quark_source, static_source, su3_plaquette_flux,
                               z3_plaquette_flux)

GB = .5
OUT = Path("results/junction/source.json")
GRID = (.1, .25, .5, .75, 1., 1.5, 2., 3., 4.)


def static(job):
    L, gE, cases = job
    lat = Ladder(L)
    vac = StaticSector(lat, np.zeros(lat.n_sites, dtype=int))
    psi = vac.ground_state(gE, GB)[1]
    runs = []
    for left, xm, right in cases:
        x0 = (L - 9) // 2  # rung of x = 0
        X = lat.site(x0 + xm, 0)
        quarks = [lat.site(x0 + left, 0), lat.site(x0 + right, 0), lat.site(x0 + xm, 1)]
        n = np.zeros(lat.n_sites, dtype=int)
        n[quarks] = 1
        out = StaticSector(lat, n)
        target, clean = static_source(vac, out, sum(arm(lat, y, X) for y in quarks))
        state = np.zeros(out.dim)
        state[target] = psi
        ground = out.ground_state(gE, GB)[1]
        b_source, b_ground = state**2 @ out.b_J, ground**2 @ out.b_J
        near = [lat.site(i, 0) for i in range(max(x0 + left, x0 + xm - 2), min(x0 + right, x0 + xm + 2) + 1)]
        near = [s for s in near if s not in quarks]
        runs.append(dict(
            kind="static" if right - left == 8 else "adjacent", L=L, gE=gE, gB=GB, xm=xm,
            clean_weight=float(psi[clean]**2 @ np.ones(clean.sum())),
            overlap=float((state @ ground)**2), source_X=float(b_source[X]), ground_X=float(b_ground[X]),
            source_quarks=b_source[quarks].tolist(), ground_quarks=b_ground[quarks].tolist(),
            source_near=float(b_source[near].sum()), ground_near=float(b_ground[near].sum()),
            x=(np.arange(L) - x0).tolist(), source_bottom=b_source[0::2].tolist(),
            ground_bottom=b_ground[0::2].tolist()))
    return runs


def dynamical(gE):
    lat = Ladder(4)
    p = Params(gE=gE, gB=GB)
    vac, out = baryon_sector(lat, ""), baryon_sector(lat, "uud")
    X, quarks = lat.site(1, 0), [lat.site(0, 0), lat.site(2, 0), lat.site(1, 1)]
    flux = sum(arm(lat, y, X) for y in quarks)
    psi = vac.lowest(p)[1][:, 0]
    b0 = psi**2 @ vac.btilde
    q0 = psi**2 @ vac.q / 3
    result = dict(kind="dynamical", L=4, gE=gE, gB=GB, t=p.t, m=p.m)
    norms = {}
    for name in ("raising", "full"):
        phi = quark_source(vac, out, quarks, "uud", flux, raising_only=name == "raising") @ psi
        norms[name] = phi @ phi
        w = phi**2 / norms[name]
        db, dq = w @ out.btilde - b0, w @ out.q / 3 - q0
        result[name] = dict(X=float(db[X]), quarks=db[quarks].tolist(), bJ=db.tolist(), bq=dq.tolist())
    result["clean_weight"] = float(norms["raising"] / norms["full"])
    return [result]


def main():
    long, all_cases = [(0, 4, 8)], [(0, 2, 8), (0, 4, 8), (0, 6, 8), (3, 4, 5)]
    with ProcessPoolExecutor(4) as pool:
        futures = [pool.submit(static, (13, g, long)) for g in (.25, .5, 1., 2.)]
        futures += [pool.submit(dynamical, g) for g in GRID]
        futures += [pool.submit(static, (11, g, all_cases)) for g in GRID]
        runs = [r for f in futures for r in f.result()]
    plaquette = [dict(beta=b, su3=su3_plaquette_flux(b, 1, 0), z3=z3_plaquette_flux(b))
                 for b in (.1, .5, 1., 2., 3., 4., 6., 8., 12., 20.)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(runs=runs, plaquette=plaquette), indent=1) + "\n")
    for r in runs:
        head = f"{r['kind']:9} L={r['L']:2} gE={r['gE']:4} clean={r['clean_weight']:.3f}"
        if r["kind"] == "dynamical":
            print(head, " ".join(f"{k}: X={r[k]['X']:.3f} q={np.round(r[k]['quarks'], 3)}"
                                 for k in ("raising", "full")))
        else:
            print(head, f"xm={r['xm']} X: {r['source_X']:.3f} / {r['ground_X']:.3f} "
                  f"near: {r['source_near']:.3f} / {r['ground_near']:.3f} overlap={r['overlap']:.4f} "
                  f"q={np.round(r['source_quarks'], 3)} / {np.round(r['ground_quarks'], 3)}")
    for r in plaquette:
        print(f"beta={r['beta']:5} F_SU3={r['su3']:.4f} F_Z3={r['z3']:.4f}")


if __name__ == "__main__":
    main()
