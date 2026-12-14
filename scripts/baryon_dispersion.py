"""Energy response of a trapped baryon released after a phase imprint.

1. Ground states of B=1 and of the vacuum with the pinning potential kappa.
2. Apply the same boost to both states and measure <H_0> (kappa = 0).
3. dE_B(k) = [<H_0>_B(k) - <H_0>_B(0)] - [<H_0>_vac(k) - <H_0>_vac(0)]
   is the vacuum-subtracted energy response relative to zero phase
   gradient (default boost: exp(i k sum x btilde)). The procedure does not
   resolve momentum eigenstates or extract the one-particle dispersion.
The MPS are pickled to results/mps/ for the time evolution.

usage: .venv/bin/python scripts/baryon_dispersion.py --L 11 --gE 2 --U 20 --kappa 0.25
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from z3ladder import Ladder, Params, pinning_potential  # noqa: E402
from z3ladder.dmrg import Z3LadderModel  # noqa: E402
from z3ladder.dynamics import boost, energy  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dmrg_baryon import initial_quarks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Phase imprint response only. For momentum-resolved ED run baryon_band.py.")
    ap.add_argument("--L", type=int, default=11)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--gE", type=float, default=2.0)
    ap.add_argument("--gB", type=float, default=0.5)
    ap.add_argument("--U", type=float, default=20.0)
    ap.add_argument("--kappa", type=float, default=0.25)
    ap.add_argument("--chi", type=int, default=300)
    ap.add_argument("--nk", type=int, default=13)
    ap.add_argument("--boost", default="btilde", choices=["btilde", "q"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    (out / "mps").mkdir(parents=True, exist_ok=True)
    lat = Ladder(a.L)
    p0 = Params(m=a.m, gE=a.gE, gB=a.gB, U_dq=a.U)
    pk = Params(m=a.m, gE=a.gE, gB=a.gB, U_dq=a.U, v=pinning_potential(lat, a.kappa))
    tag = f"L{a.L}_m{a.m}_gE{a.gE}_gB{a.gB}_U{a.U}_k{a.kappa}_chi{a.chi}"
    M0 = Z3LadderModel(lat, p0)
    states = {}
    for label, quarks in (("vac", {}), ("uud", initial_quarks(lat, "uud"))):
        fn = out / "mps" / f"trapped_{label}_{tag}.pkl"
        if fn.exists():
            with open(fn, "rb") as f:
                states[label] = pickle.load(f)
            print(f"[{tag}] {label}: loaded {fn}", flush=True)
            continue
        Mk = Z3LadderModel(lat, pk)
        t0 = time.time()
        _, psi = Mk.ground_state(quarks, chi_max=a.chi, max_sweeps=30, max_E_err=1e-9)
        states[label] = psi
        with open(fn, "wb") as f:
            pickle.dump(psi, f)
        print(f"[{tag}] {label}: trapped ground state done ({time.time() - t0:.0f}s), diag={Mk.diagnostics}", flush=True)

    ks = np.linspace(0, np.pi, a.nk)
    e = {lab: np.array([energy(boost(states[lab], M0, k, kind=a.boost), M0) for k in ks]) for lab in states}
    dE = (e["uud"] - e["uud"][0]) - (e["vac"] - e["vac"][0])
    rec = {"observable": "phase_imprint_response", "boost": a.boost, "L": a.L, "params": vars(p0), "kappa": a.kappa, "chi": a.chi, "k": ks.tolist(),
           "E_uud": e["uud"].tolist(), "E_vac": e["vac"].tolist(), "dE_B": dE.tolist()}
    (out / f"dispersion_{tag}_{a.boost}.json").write_text(json.dumps(rec, indent=1))
    for k, d, ev in zip(ks, dE, e["vac"] - e["vac"][0]):
        print(f"  k={k:.3f}  dE_B={d:+.6f}   (vacuum response {ev:+.6f})", flush=True)


if __name__ == "__main__":
    main()
