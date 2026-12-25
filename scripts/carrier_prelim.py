"""Conflict test: junction on one side, two of the three valence quarks on the other.

Z3 ladder, one light sea flavour (u), static valence quarks (d, not hopping):
V1 = (o,0), V2 = (o+1,1), V3 = (r,0). The Wilson source acts on the dressed
vacuum. Arms 1 and 2 run on different legs, so the junction X is an independent
variable (on a shared link two parallel strings equal one antiparallel string).

    conflict  X = (r-1,0), next to V3        aligned  X = (o+1,0), next to V1, V2

On each cut between the two positions the far side holds one valence quark. If
the cut carries no flux, the quark number right of it gives an integer B.
    R    every closed cut has B = 1 on the right (the V3 side)
    L    every closed cut has B = 0 on the right (the V1 V2 side)
    M    both occur: a baryon of sea quarks only, in between
Nothing here refers to a lift of the Z3 labels, except --fusion, which rescales
the matrix elements +1 -> -1 in the vacuum and in the evolution.

    .venv/bin/python scripts/carrier_prelim.py --r 10 --gE 1 --gB .5 --m 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params
from z3ladder.rungtebd import Evolver, cool

SEA = (0,)
OUT = Path("results/carrier")


def arms(lat, o, r, X):
    """Flux of the three strings, quark -> junction, for V = (o,0), (o+1,1), (r,0)."""
    k = {}
    for a, start in ((0, o), (1, o+1)):
        k.update({lat.leg(i, a): 1 for i in range(start, X)})
    k.update({lat.leg(i, 0): -1 for i in range(X, r)})
    k[lat.rung(X)] = -1
    return k


def outcomes(psi, cuts):
    """(none, R, L, M + rest) of the module docstring."""
    (u, d), = [m[:2] for m in psi.S[psi.L]]

    def closed(m, allowed):
        return m[2] == 0 and m[3] == 0 and (u + d - m[0] - m[1])//3 not in allowed

    none = 1 - psi.exists(cuts, lambda b, m: closed(m, ()))
    R = 1 - psi.exists(cuts, lambda b, m: closed(m, (1,))) - none
    L = 1 - psi.exists(cuts, lambda b, m: closed(m, (0,))) - none
    return none, R, L, 1 - none - R - L


def run(L, o, r, p, chi, dt, tmax, every=5, chi_vac=80):
    lat = Ladder(L)
    E0, vac, _ = cool(lat, p, chi_vac, ((.2, 15), (.05, 15), (.0125, 12)), 1e-11, mobile=SEA)
    ev = Evolver(lat, p, dt, 2, mobile=SEA)
    out = {}
    for name, X in (("conflict", r-1), ("aligned", o+1)):
        psi = vac.copy()
        psi.create([(lat.site(o, 0), "d"), (lat.site(o+1, 1), "d"), (lat.site(r, 0), "d")], arms(lat, o, r, X))
        psi.discarded = 0.
        rows = [[0., *outcomes(psi, range(o+2, r)), 0.]]
        energy = float(ev.energy(psi) - E0)
        for k in range(1, round(tmax/dt/every)+1):
            ev.run(psi, every, chi, 1e-9)
            rows.append([k*every*dt, *outcomes(psi, range(o+2, r)), psi.discarded])
        out[name] = dict(energy=energy, rows=np.round(rows, 6).tolist())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--o", type=int, default=2)
    ap.add_argument("--r", type=int, default=10, help="even; the two X are r - o - 2 rungs apart")
    ap.add_argument("--gE", type=float, default=1.)
    ap.add_argument("--gB", type=float, default=.5)
    ap.add_argument("--m", type=float, default=0.)
    ap.add_argument("--fusion", type=float, default=1.)
    ap.add_argument("--chi", type=int, default=160)
    ap.add_argument("--dt", type=float, default=.1)
    ap.add_argument("--tmax", type=float, default=4.)
    a = ap.parse_args()
    if a.o % 2 or a.r % 2:
        ap.error("static quarks need empty sites: o and r must be even")
    p = Params(gE=a.gE, gB=a.gB, m=a.m, wrap_hop=a.fusion, wrap_plaq=a.fusion)
    res = run(a.r+3, a.o, a.r, p, a.chi, a.dt, a.tmax, every=round(.5/a.dt))
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"r{a.r}_gE{a.gE:g}_gB{a.gB:g}_m{a.m:g}_f{a.fusion:g}_chi{a.chi}_dt{a.dt:g}"
    (OUT/f"{name}.json").write_text(json.dumps(dict(inputs=vars(a), columns=["t", "none", "R", "L", "M", "discarded"],
                                                    **res)) + "\n")
    for k, v in res.items():
        t, none, R, L, M, disc = v["rows"][-1]
        print(f"{name} {k:8s} t={t:g} closed {1-none:.3f} R {R:.3f} L {L:.3f} M {M:.3f} "
              f"D [{R-L-none:+.2f}, {R-L+none:+.2f}] discarded {disc:.0e}", flush=True)


if __name__ == "__main__":
    main()
