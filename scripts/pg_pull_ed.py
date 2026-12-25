"""Exact L=5 version of the isovector pull on a ground-state uud baryon.

Windows are symmetric about the central rung. Reflection maps the field on the
vacuum to its negative, so the vacuum contributes no net I3 (and by G parity no
B) to such a window: no subtraction is needed. Retained fractions are
B_W(c) for baryon number and 2 I3_W for flavour (total I3 = 1/2).

    .venv/bin/python scripts/pg_pull_ed.py --gE 1 --F 2
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import jv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params, baryon_sector, pinning_potential


def chebyshev(H, v, t, lo, hi, tol=1e-13):
    """exp(-i t H) v for a spectrum inside [lo, hi]."""
    a, b = (hi-lo)/2, (hi+lo)/2
    n = int(a*t + 12*(a*t)**(1/3) + 20)
    c = jv(np.arange(n), a*t)
    n = int(np.flatnonzero(abs(c) > tol)[-1]) + 1
    f = lambda x: (H @ x - b*x)/a
    p, q = v, f(v)
    out = c[0]*p + 2*(-1j)*c[1]*q
    for k in range(2, n):
        p, q = q, 2*f(q) - p
        out += 2*(-1j)**k*c[k]*q
    return np.exp(-1j*b*t)*out


def bounds(H):
    d = H.diagonal()
    r = np.asarray(abs(H).sum(axis=1)).ravel() - abs(d)
    return float((d-r).min()), float((d+r).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=5)
    ap.add_argument("--gE", type=float, required=True)
    ap.add_argument("--gB", type=float, default=.5)
    ap.add_argument("--m", type=float, default=1.)
    ap.add_argument("--U", type=float, default=0.)
    ap.add_argument("--F", type=float, required=True)
    ap.add_argument("--T", type=float, default=2.)
    ap.add_argument("--wh", type=float, default=1.)
    ap.add_argument("--wp", type=float, default=1.)
    ap.add_argument("--gB-post", type=float)
    ap.add_argument("--kappa", type=float, default=.25)
    ap.add_argument("--dt", type=float, default=.25)
    ap.add_argument("--tmax", type=float, default=6.)
    ap.add_argument("--out", type=Path, default=Path("results/pg_pull"))
    a = ap.parse_args()
    gB = a.gB if a.gB_post is None else a.gB_post
    path = a.out / (f"ed_L{a.L}_gE{a.gE:g}_gB{a.gB:g}_m{a.m:g}_U{a.U:g}_F{a.F:g}_T{a.T:g}"
                    f"_wh{a.wh:g}_wp{a.wp:g}_post{gB:g}.json")
    if path.exists():
        return
    start, lat, c = time.monotonic(), Ladder(a.L), a.L//2
    sec = baryon_sector(lat, "uud")
    p0 = Params(gE=a.gE, gB=a.gB, m=a.m, U_dq=a.U)
    E, v = sec.lowest(replace(p0, v=pinning_potential(lat, a.kappa)), k=2)
    psi = v[:, 0].astype(complex)
    free = replace(p0, gB=gB, wrap_hop=a.wh, wrap_plaq=a.wp)
    x = np.arange(lat.n_sites)//2 - c
    H = sec.hamiltonian(free)
    pull = sec.hamiltonian(replace(free, v3=tuple(-a.F*x.astype(float))))
    lim, plim = bounds(H), bounds(pull)
    windows = {}
    for w in range(c):
        s = [k for k in range(lat.n_sites) if abs(k//2 - c) <= w]
        # Closed: every leg link through either cut carries zero flux.
        links = [lat.leg(i, leg) for i in (c-w-1, c+w) for leg in (0, 1)]
        closed = (sec.E[:, links] == 0).all(axis=1)
        q, phi = sec.q[:, s].sum(axis=1), sec.divE[:, s].sum(axis=1)
        windows[w] = (q, phi, (sec.qu - sec.qd)[:, s].sum(axis=1)/2, closed)
    rows, n = [], round(a.tmax/a.dt)
    for k in range(n+1):
        if k:
            on = k <= round(a.T/a.dt)
            psi = chebyshev(pull if on else H, psi, a.dt, *(plim if on else lim))
        prob = abs(psi)**2
        row = dict(t=k*a.dt, norm=float(prob.sum()), energy=float(np.vdot(psi, H @ psi).real))
        for w, (q, phi, i3, closed) in windows.items():
            pc = prob*closed
            row[f"w{w}"] = dict(q3=float(prob @ q/3), Bt=float(prob @ (q-phi)/3), I3=float(prob @ i3),
                                closed=float(pc.sum()),
                                channels={f"{B},{i/2:g}": float(pc[(q == 3*B) & (np.rint(2*i3) == i)].sum())
                                          for B in (-1, 0, 1, 2) for i in range(-5, 6)
                                          if pc[(q == 3*B) & (np.rint(2*i3) == i)].sum() > 1e-6})
        rows.append(row)
    a.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(inputs={k: v for k, v in vars(a).items() if k != "out"},
                                    E0=E.tolist(), rows=rows, seconds=time.monotonic()-start)) + "\n")
    r = rows[-1]
    print(path.stem, "gap", round(E[1]-E[0], 4), "dE", round(r["energy"]-rows[0]["energy"], 3),
          "norm", round(r["norm"], 9), round(time.monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
