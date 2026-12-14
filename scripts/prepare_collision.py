"""Prepare variable-coupling references for build_incoming.py."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import pickle
import time
import numpy as np

from scan_velocity import pinned, empty
from build_incoming import save_json, read_state
from z3ladder import Params, Ladder
from z3ladder.dmrg import Z3LadderModel


def prepare(args, spec):
    p = Params(1., *map(float, args.params.split(",")))
    tag = f"{args.prefix}_{spec}"
    path = Path(f"results/incoming/{tag}.json")
    state = Path(f"results/mps/{tag}.pkl")
    xs = [] if spec == 'vac' else list(map(int,spec.split("-")))
    config = dict(L=args.L, centers=xs, chi=args.chi, params=asdict(p),
                  curvature=args.curvature, cap=args.cap, sweeps=args.sweeps)
    src = [Path(__file__), Path("scripts/scan_velocity.py"), Path("scripts/prepare_incoming.py"),
           Path("z3ladder/dmrg.py"), Path("z3ladder/lattice.py")]
    digest = hashlib.sha256(json.dumps(config).encode()+b''.join(f.read_bytes() for f in src)).hexdigest()
    if path.exists():
        old = json.loads(path.read_text())
        if old["sha256"] != digest:
            raise ValueError("change prefix for a new experiment")
        if old["status"]=="verified" and state.exists():
            read_state(old)
            return
    config.update(sha256=digest, status="optimizing", state=str(state))
    save_json(path,config)
    start = time.monotonic()
    lat = Ladder(args.L)
    free = Z3LadderModel(lat,p)
    if xs:
        psi, diag = pinned(lat,p,xs,args.chi,args.sweeps,args.curvature,args.cap)
    else:
        _, psi = free.ground_state({}, chi_max=args.chi, max_sweeps=args.sweeps, max_E_err=1.e-8)
        psi.norm=1.
        diag = free.diagnostics
    prof = {k:v.reshape(-1,2).sum(axis=1).tolist() for k,v in free.densities(psi).items() if k!="E"}
    y = empty(free,psi)
    config.update(status="verified", energy=float(free.H_MPO.expectation_value(psi).real),
                  diagnostics=diag, densities=prof, Y=y.tolist(), seconds=time.monotonic()-start)
    tmp = state.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(psi,f,protocol=5)
    tmp.replace(state)
    config.update(state_sha256=hashlib.sha256(state.read_bytes()).hexdigest())
    save_json(path,config)
    print(tag,config["energy"],np.round(prof["b_tilde"],3),y.sum(),config["seconds"],flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prefix")
    ap.add_argument("params",help="m,gE,gB,U")
    ap.add_argument("specs",nargs="+")
    ap.add_argument("--L",type=int,default=16)
    ap.add_argument("--chi",type=int,default=80)
    ap.add_argument("--sweeps",type=int,default=15)
    ap.add_argument("--curvature",type=float,default=.025)
    ap.add_argument("--cap",type=float,default=.24)
    args=ap.parse_args()
    for spec in args.specs:
        prepare(args,spec)
