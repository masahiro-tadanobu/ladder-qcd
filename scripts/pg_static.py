"""One open-ladder DMRG point. Store all left-cut distributions, no MPS files.

    .venv/bin/python scripts/pg_static.py --L 8 --chi 128 --gE 2 --central
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.dmrg_baryon import initial_quarks
from z3ladder import Ladder, Params, pinning_potential
from z3ladder.dmrg import Z3LadderModel
from z3ladder.pseudogauge import cut_distribution, interval_distribution, window_stats


def run(lat, params, sector, chi, central=False):
    model = Z3LadderModel(lat, params)
    quarks = initial_quarks(lat, "uud" if sector == "uud" else "")
    energy, psi = model.ground_state(quarks, chi_max=chi)
    psi.canonical_form()
    pr = model.profiles(psi)
    profiles = dict(q3=pr["b_naive"], divE=lat.divergence_matrix() @ pr["E"],
                    btilde=pr["b_tilde"], i3=pr["i3"], P_junction=pr["P_junction"])

    def measure(left, right):
        dist = interval_distribution(psi, left, right) if left else cut_distribution(psi, right)
        stats = window_stats(dist)
        for key, name in (("Q3", "q3"), ("Phi", "divE"), ("Bt", "btilde")):
            expected = profiles[name][2*left:2*right].sum()
            np.testing.assert_allclose(stats[key], expected, atol=2.e-8, rtol=0)
        return dict(**stats, Q_Phi_prob=[[q, f, w] for (q, f), w in dist.items()])

    cuts = [dict(x=x, **measure(0, x)) for x in range(1, lat.L)]
    result = dict(E0=float(energy), diagnostics=model.diagnostics,
                  profiles={key: a.tolist() for key, a in profiles.items()}, cuts=cuts)
    if central:
        result["intervals"] = [dict(left=x, right=lat.L-x, **measure(x, lat.L-x))
                               for x in range(1, (lat.L+1)//2)]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--chi", type=int, required=True)
    ap.add_argument("--sector", choices=("vac", "uud"), default="vac")
    ap.add_argument("--gE", type=float, required=True)
    ap.add_argument("--gB", type=float, default=0.5)
    ap.add_argument("--m", type=float, default=1.)
    ap.add_argument("--U", type=float, default=0.)
    ap.add_argument("--kappa", type=float, default=0.)
    ap.add_argument("--central", action="store_true", help="measure all centered interior windows")
    ap.add_argument("--out", type=Path, default=Path("results/pg_static"))
    a = ap.parse_args()
    lat = Ladder(a.L)
    params = Params(gE=a.gE, gB=a.gB, m=a.m, U_dq=a.U,
                    v=pinning_potential(lat, a.kappa) if a.kappa else ())
    inputs = dict(L=a.L, sector=a.sector, chi=a.chi, kappa=a.kappa, params=vars(params))
    suffix = ""
    if a.central:
        inputs["central"] = True
        suffix = "_central"
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    path = a.out / (f"{a.sector}_L{a.L}_chi{a.chi}_gE{a.gE}_gB{a.gB}_m{a.m}"
                    f"_U{a.U}_k{a.kappa}{suffix}.json")
    if path.exists():
        ap.error(f"{path} already exists, choose another --out to repeat")
    result = run(lat, params, a.sector, a.chi, a.central)
    a.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(**inputs, input_sha256=digest, **result), indent=1, allow_nan=False)
    with path.open("x") as f:
        f.write(payload + "\n")
    print(path, result["diagnostics"], "central c* =", result["cuts"][a.L//2-1]["cstar"])


if __name__ == "__main__":
    main()
