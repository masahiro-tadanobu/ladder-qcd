"""B = 1 ground state on a longer ladder with DMRG (exact Gauss law via Z3 charges).

usage:
  .venv/bin/python scripts/dmrg_baryon.py --L 7 --gE 1 --gB 0.5 --U 0 20 --chi 300 [--vac]
  .venv/bin/python scripts/dmrg_baryon.py --L 11 --gE 2 --U 20 --kappa 0.25 0.5 1 --vac

--kappa adds the pinning potential v_s = kappa ((i-c)/c)^2 q_s (`pinning_potential`),
which keeps the baryon away from the open ends; extrapolating the baryon mass
(E_B - E_vac at the same kappa) to kappa -> 0 gives the bulk mass.
Each JSON stores, per sector, E0, the convergence diagnostics and the profiles.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from z3ladder import Ladder, Params, pinning_potential  # noqa: E402
from z3ladder.dmrg import Z3LadderModel  # noqa: E402


def initial_quarks(lat: Ladder, flavors: str) -> dict:
    """Place quarks near the centre, using separate sites when possible."""
    ic = lat.L // 2
    cand = sorted(
        [(abs(i - ic) + 0.1 * a, lat.site(i, a)) for i in range(lat.L) for a in range(2) if lat.eps[lat.site(i, a)] == 1]
    )
    quarks = {s: f for (_, s), f in zip(cand, flavors)}
    for flavor in flavors[len(cand):]:
        s = next((s for _, s in cand if flavor not in quarks[s]), None)
        if s is None:
            raise ValueError(f"cannot fit quark content {flavors!r} on the ladder")
        quarks[s] += flavor
    return quarks


def run_sector(lat, p, quarks, chi):
    M = Z3LadderModel(lat, p)
    t0 = time.time()
    E0, psi = M.ground_state(quarks, chi_max=chi)
    prof = M.profiles(psi)
    return {
        "E0": float(E0),
        "time_s": time.time() - t0,
        "diagnostics": M.diagnostics,
        "initial_quarks": {int(k): v for k, v in quarks.items()},
        **{k: np.asarray(v).tolist() for k, v in prof.items() if k != "P_jun_on_q"},
        "N_jun_on_q": {int(k): float(np.sum(v)) for k, v in prof["P_jun_on_q"].items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=7)
    ap.add_argument("--periodic", action="store_true", help="close both legs along the rungs (even L)")
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--gE", type=float, default=1.0)
    ap.add_argument("--gB", type=float, default=0.5)
    ap.add_argument("--U", type=float, nargs="+", default=[0.0])
    ap.add_argument("--kappa", type=float, nargs="+", default=[0.0])
    ap.add_argument("--chi", type=int, nargs="+", default=[300])
    ap.add_argument("--flavors", default="uud")
    ap.add_argument("--vac", action="store_true", help="also compute the vacuum (same parameters)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    try:
        lat = Ladder(a.L, periodic=a.periodic)
    except ValueError as exc:
        ap.error(str(exc))
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)

    for U in a.U:
        for kappa in a.kappa:
            for chi in a.chi:
                v = pinning_potential(lat, kappa) if kappa else ()
                p = Params(t=a.t, m=a.m, gE=a.gE, gB=a.gB, U_dq=U, v=v)
                tag = f"L{a.L}_m{a.m}_gE{a.gE}_gB{a.gB}_U{U}" + (f"_k{kappa}" if kappa else "") + f"_chi{chi}"
                if a.periodic:
                    tag += "_periodic"
                rec = {"params": {**vars(p), "v": list(v)}, "kappa": kappa, "L": a.L,
                       "chi_max": chi, "periodic": a.periodic}
                sectors = ([("vac", {})] if a.vac else []) + [(a.flavors, initial_quarks(lat, a.flavors))]
                for label, quarks in sectors:
                    r = rec[label] = run_sector(lat, p, quarks, chi)
                    d = r["diagnostics"]
                    print(f"[{tag}] {label}: E0={r['E0']:.8f} chi={d['max_chi']} trunc={d['max_trunc_err_last']:.1e} "
                          f"norm_err={d['norm_err']:.1e} S_max={d['S_max']:.3f} sweeps={d['n_sweeps']} ({r['time_s']:.0f}s)",
                          flush=True)
                if a.vac:
                    rec["mass_B"] = rec[a.flavors]["E0"] - rec["vac"]["E0"]
                    print(f"[{tag}] M_B = {rec['mass_B']:.8f}", flush=True)
                (out / f"dmrg_{tag}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
