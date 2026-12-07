"""B = 1 ground state on a longer ladder with DMRG (exact Gauss law via Z3 charges).

usage: .venv/bin/python scripts/dmrg_baryon.py --L 7 --gE 1 --gB 0.5 --U 0 20 --chi 300 [--vac]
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
from z3ladder import Ladder, Params  # noqa: E402
from z3ladder.dmrg import Z3LadderModel  # noqa: E402


def initial_quarks(lat: Ladder, flavors: str) -> dict:
    """Three quarks on quark sites around the centre of the ladder (no diquark)."""
    ic = lat.L // 2
    cand = sorted(
        [(abs(i - ic) + 0.1 * a, lat.site(i, a)) for i in range(lat.L) for a in range(2) if lat.eps[lat.site(i, a)] == 1]
    )
    return {s: f for (_, s), f in zip(cand[:3], flavors)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=7)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--gE", type=float, default=1.0)
    ap.add_argument("--gB", type=float, default=0.5)
    ap.add_argument("--U", type=float, nargs="+", default=[0.0])
    ap.add_argument("--chi", type=int, default=300)
    ap.add_argument("--flavors", default="uud")
    ap.add_argument("--vac", action="store_true", help="also compute the vacuum")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    lat = Ladder(a.L)

    for U in a.U:
        p = Params(t=a.t, m=a.m, gE=a.gE, gB=a.gB, U_dq=U)
        tag = f"L{a.L}_m{a.m}_gE{a.gE}_gB{a.gB}_U{U}_chi{a.chi}"
        rec = {"params": vars(p), "L": a.L, "chi_max": a.chi}
        for label, quarks in ([("vac", {})] if a.vac else []) + [(a.flavors, initial_quarks(lat, a.flavors))]:
            M = Z3LadderModel(lat, p)
            t0 = time.time()
            E0, psi = M.ground_state(quarks, chi_max=a.chi)
            prof = M.profiles(psi)
            S = psi.entanglement_entropy()
            rec[label] = {
                "E0": float(E0),
                "max_chi": int(max(psi.chi)),
                "S_max": float(max(S)),
                "time_s": time.time() - t0,
                "initial_quarks": {int(k): v for k, v in quarks.items()},
                **{k: np.asarray(v).tolist() for k, v in prof.items() if k != "P_jun_on_q"},
                "N_jun_on_q": {int(k): float(np.sum(v)) for k, v in prof["P_jun_on_q"].items()},
            }
            r = rec[label]
            print(f"[{tag}] {label}: E0={E0:.8f} chi={r['max_chi']} S_max={r['S_max']:.3f} "
                  f"({r['time_s']:.0f}s)  <#junctions on q=2/1/0> = {r['N_jun_on_q']}", flush=True)
            for k in ("b_naive", "b_tilde", "P_junction", "i3"):
                arr = np.asarray(r[k]).reshape(a.L, 2).T
                print(f"   {k:>10} top {np.round(arr[1], 3)}\n   {'':>10} bot {np.round(arr[0], 3)}", flush=True)
        if a.vac:
            rec["mass_B"] = rec[a.flavors]["E0"] - rec["vac"]["E0"]
        (out / f"dmrg_{tag}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
