"""Pull u and d quarks of a ground-state uud baryon apart, then let go.

The field adds v3_s = -F clip(x_s - c, -w, w) for 0 < t < T (a slab of
isovector field around the baryon) and vanishes afterwards. `--sector vac`
gives the same pulse on the vacuum. Cut distributions as in pg_string.py.

    .venv/bin/python scripts/pg_pull.py --gE 1 --F 1.5
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pg_string import MPS, record, string_state, vacuum
from z3ladder import Ladder, Params, pinning_potential
from z3ladder.rungtebd import Evolver, cool


def baryon(lat, p, c, chi, kappa):
    """Cool a compact uud string state in a weak trap."""
    trapped = replace(p, v=pinning_potential(lat, kappa))
    tag = hashlib.sha256(json.dumps(["uud", lat.L, c, vars(trapped), chi], sort_keys=True).encode()).hexdigest()[:16]
    path = MPS / f"rungbar_{tag}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    psi = string_state(lat, vacuum(lat, p, chi)["psi"].copy(), c, 1, "d")
    E, psi, hist = cool(lat, trapped, chi, ((.2, 60), (.05, 30), (.0125, 12)), 1e-11, psi)
    out = dict(E=E, history=hist, psi=psi)
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_bytes(pickle.dumps(out, protocol=5))
    tmp.replace(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=13)
    ap.add_argument("--gE", type=float, required=True)
    ap.add_argument("--gB", type=float, default=.5)
    ap.add_argument("--m", type=float, default=1.)
    ap.add_argument("--U", type=float, default=0.)
    ap.add_argument("--sector", choices=("uud", "vac"), default="uud")
    ap.add_argument("--kappa", type=float, default=.25)
    ap.add_argument("--F", type=float, required=True)
    ap.add_argument("--w", type=float, default=3.)
    ap.add_argument("--T", type=float, default=2.)
    ap.add_argument("--wh", type=float, default=1.)
    ap.add_argument("--wp", type=float, default=1.)
    ap.add_argument("--gB-post", type=float)
    ap.add_argument("--chi", type=int, default=200)
    ap.add_argument("--chi-init", type=int, default=96)
    ap.add_argument("--dt", type=float, default=.1)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--tmax", type=float, default=6.)
    ap.add_argument("--out", type=Path, default=Path("results/pg_pull"))
    a = ap.parse_args()
    gB = a.gB if a.gB_post is None else a.gB_post
    name = (f"{a.sector}_L{a.L}_gE{a.gE:g}_gB{a.gB:g}_m{a.m:g}_U{a.U:g}_F{a.F:g}_w{a.w:g}_T{a.T:g}"
            f"_wh{a.wh:g}_wp{a.wp:g}_post{gB:g}_chi{a.chi}_dt{a.dt:g}")
    path = a.out / f"{name}.json"
    if path.exists():
        print("exists", path)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    lat, start, c = Ladder(a.L), time.monotonic(), a.L//2
    p0 = Params(gE=a.gE, gB=a.gB, m=a.m, U_dq=a.U)
    init = vacuum(lat, p0, a.chi_init) if a.sector == "vac" else baryon(lat, p0, c, a.chi_init, a.kappa)
    psi = init["psi"].copy()
    psi.discarded = 0.
    free = replace(p0, gB=gB, wrap_hop=a.wh, wrap_plaq=a.wp)
    x = np.arange(lat.n_sites)//2 - c
    pulled = replace(free, v3=tuple(float(v) for v in -a.F*np.clip(x, -a.w, a.w)))
    engines = {True: Evolver(lat, pulled, a.dt, 2), False: Evolver(lat, free, a.dt, 2)}
    cuts = (c-2, c+3)  # symmetric about the central rung
    rows, n, pulse = [record(psi, engines[False], 0., cuts, 0.)], round(a.tmax/a.dt), round(a.T/a.dt)
    if pulse % a.every:
        ap.error("T must be a multiple of the measurement interval")
    data = dict(inputs={k: v for k, v in vars(a).items() if k != "out"}, E_init=init["E"],
                init_history=init["history"], rows=rows)
    for k in range(a.every, n+1, a.every):
        engines[k <= pulse].run(psi, a.every, a.chi, 1e-9)
        rows.append(record(psi, engines[False], k*a.dt, cuts, 0.))
        data.update(seconds=time.monotonic()-start, complete=k + a.every > n)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data) + "\n")
        print(name, k, rows[-1]["chi"], f"{psi.discarded:.1e}", round(rows[-1]["energy"]-rows[0]["energy"], 4),
              round(data["seconds"]), flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
