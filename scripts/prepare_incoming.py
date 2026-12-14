"""Prepare individually restartable, spatially pinned uud states by open DMRG."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel
from z3ladder.dynamics import energy


def seed(lat, centers):
    quarks = {}
    e = np.zeros(lat.n_links, int)
    for x in centers:
        a = 1-x%2
        if not 1 <= x < lat.L-1:
            raise ValueError("center too close to end")
        for i, leg, f in [(x-1, a, "u"), (x, 1-a, "d"), (x+1, a, "u")]:
            s = lat.site(i, leg)
            if s in quarks:
                raise ValueError("overlapping sources")
            quarks[s] = f
        e[[lat.leg(x-1, a), lat.rung(x), lat.leg(x, a)]] = [1, 2*a-1, -1]
    return quarks, e


def prepare(lat, p, centers, chi, curvature, sweeps):
    tag = f"in_L{lat.L}_U{p.U_dq:g}_c{chi}_v{curvature:g}_" + ("-".join(map(str, centers)) or "vac")
    out = Path("results/incoming")
    out.mkdir(exist_ok=True)
    state = Path("results/mps") / (tag+".pkl")
    state.parent.mkdir(exist_ok=True)
    record = out / (tag+".json")
    if centers:
        r = np.arange(lat.L)[:, None] - np.asarray(centers)
        v = np.minimum(curvature*(r**2).min(axis=1), .14)
        trap = replace(p, v=tuple(np.repeat(v, 2)))
    else:
        trap = p
    config = dict(L=lat.L, params=asdict(trap), chi=chi, centers=centers, max_sweeps=sweeps)
    inputs = [Path(__file__), Path('z3ladder/dmrg.py'), Path('z3ladder/lattice.py'), Path('z3ladder/ed.py')]
    digest = hashlib.sha256(json.dumps(config).encode()+b''.join(f.read_bytes() for f in inputs)).hexdigest()
    if record.exists():
        old = json.loads(record.read_text())
        if old["sha256"] != digest:
            raise ValueError(f"input mismatch {record}")
        if state.exists() and hashlib.sha256(state.read_bytes()).hexdigest() == old.get("state_sha256"):
            print(tag, "verified", flush=True)
            return
    start = time.monotonic()
    print(tag, "starting", flush=True)
    config.update(sha256=digest, state=str(state), status="optimizing")
    record.write_text(json.dumps(config, indent=2))
    model = Z3LadderModel(lat, trap)
    quarks, e = seed(lat, centers)
    initial = model.product_state(quarks, electric=e)
    _, psi = model.ground_state(quarks, chi_max=chi, max_sweeps=sweeps, psi0=initial, max_E_err=1e-8)
    psi.norm = 1.
    free = Z3LadderModel(lat, p) if centers else model
    densities = {k: a.reshape(-1, 2).sum(axis=1).tolist() for k, a in free.densities(psi).items() if k != "E"}
    np.testing.assert_allclose(np.sum(densities["b_tilde"]), len(centers), atol=1e-8)
    tmp = state.with_suffix(".tmp")
    with tmp.open('wb') as f:
        pickle.dump(psi, f, protocol=5)
    tmp.replace(state)
    config.update(status="verified", state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                  energy=energy(psi, free), densities=densities, diagnostics=model.diagnostics,
                  seconds=time.monotonic()-start)
    record.write_text(json.dumps(config, indent=2)+"\n")
    print(tag, config["energy"], config["seconds"], np.round(densities["b_tilde"], 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("centers", nargs="+", help="one or more specifications, e.g. vac 5 5-18")
    ap.add_argument("--L", type=int, default=24)
    ap.add_argument("--chi", type=int, default=128)
    ap.add_argument("--U", type=float, default=20)
    ap.add_argument("--curvature", type=float, default=.006)
    ap.add_argument("--sweeps", type=int, default=17)
    a = ap.parse_args()
    for spec in a.centers:
        xs = [] if spec == "vac" else list(map(int, spec.split("-")))
        prepare(Ladder(a.L), Params(gE=2, U_dq=float(a.U)), xs, a.chi, a.curvature, a.sweeps)
