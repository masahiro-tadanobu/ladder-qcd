"""Evolution of free incoming states; resolve net charge in a central window."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
from tenpy.algorithms.tdvp import SingleSiteTDVPEngine, TwoSiteTDVPEngine
from tenpy.networks.mps import MPSEnvironment
from tenpy.linalg import np_conserved as npc

from scan_velocity import empty
from build_incoming import save_json, read_state
from z3ladder import Params, Ladder
from z3ladder.dmrg import Z3LadderModel
from z3ladder.incoming import measure, cut_charges


def inside(psi, left, right, number):
    """Joint probability B[0:left]=0, B[0:right]=number, including cut fields."""
    env = MPSEnvironment(psi,psi)
    a,b = 5*left,5*right
    start = cut_charges(psi,left)[0]
    end = cut_charges(psi,right)[0]
    lp = env.get_LP(a).scale_axis((start==0).astype(float),"vR")
    for i in range(a,b):
        lp = env._contract_LP(i,lp)
    lp = lp.scale_axis(abs(psi.get_SL(b))**2*(end==number),"vR")
    return float(npc.trace(lp,"vR*","vR").real)


def near_y(model, psi):
    """Correlated inward flux stars at negative-epsilon sites in the central six rungs.

    Call empty() first to install local projectors. Distinct negative sites
    share no links. Count pairs at separations 1, 2 and 3, not products of means.
    """
    lat, lm = model.ladder, model.lm
    D = lat.divergence_matrix()
    mid = lat.L//2
    stars = []
    for x in range(mid-3,mid+3):
        s = lat.site(x, 1-x%2)
        ops = {lm.f_idx[s]: "Pqp0"}
        for link in np.where(D[s])[0]:
            ops[lm.l_idx[link]] = "Pm" if D[s,link]==1 else "Pp"
        stars.append(ops)
    counts = np.zeros(3)
    for i, first in enumerate(stars):
        for k, second in enumerate(stars[i+1:i+4]):
            both = first | second
            term = [both.get(j,"Id") for j in range(min(both),max(both)+1)]
            counts[k] += psi.expectation_value_multi_sites(term, min(both)).real
    return counts.tolist()


def record(psi, model, count, step, dt, trunc):
    s=psi.copy()
    s.canonical_form()
    r=measure(s,model,count)
    mid=model.ladder.L//2
    b=np.array(r["profiles"]["b_tilde"])
    x=np.arange(len(b))
    r.update(step=step,t=step*dt,truncation=trunc,
             energy=float(model.H_MPO.expectation_value(s).real),Y=empty(model,s).tolist(),
             central4=inside(s,mid-2,mid+2,count), central6=inside(s,mid-3,mid+3,count),
             position=float(b@x) if count==1 else float(b@abs(x-mid+.5)))
    r["near_y"] = near_y(model,s)
    return s,r


def run(args):
    rec=json.loads(args.source.read_text())
    model=Z3LadderModel(Ladder(rec["L"]),Params(**rec["params"]))
    key=f"{args.source.stem}_dt{args.dt:g}_two{args.two}"
    path=Path("results/scattering")/(key+".json")
    state=Path("results/mps")/(key+".pkl")
    inputs=[args.source,Path(__file__),Path("scripts/scan_velocity.py"),Path("z3ladder/incoming.py")]
    sha=hashlib.sha256(b"".join(p.read_bytes() for p in inputs)).hexdigest()
    start=time.monotonic()
    if path.exists():
        data=json.loads(path.read_text())
        if data["sha256"]!=sha or data["every"]!=args.every:
            raise ValueError("input changed")
        psi=read_state(data)
        step=data["rows"][-1]["step"]
        trunc=data["rows"][-1]["truncation"]
        elapsed=data["seconds"]
    else:
        data=dict(sha256=sha, source=str(args.source), dt=args.dt, every=args.every,
                  two_site_chi=args.two, state=str(state), rows=[])
        psi=read_state(rec)
        step=0
        trunc=elapsed=0.
    opts=dict(dt=args.dt,N_steps=args.every,max_N_sites_per_ring=10**6,
              lanczos_params={"N_max":35, "E_tol":1.e-11})
    if args.two:
        opts.update(trunc_params={"chi_max":args.two,"svd_min":1.e-11})
    engine=(TwoSiteTDVPEngine if args.two else SingleSiteTDVPEngine)(psi,model,opts)
    while step<=args.steps:
        if not data["rows"] or data["rows"][-1]["step"]<step:
            s,r=record(psi,model,rec["count"],step,args.dt,trunc+float(engine.trunc_err.eps))
            tmp=state.with_suffix(".tmp")
            with tmp.open("wb") as f:
                pickle.dump(s,f,protocol=5)
            tmp.replace(state)
            data["rows"].append(r)
            data.update(state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                        seconds=elapsed+time.monotonic()-start, target=args.steps,
                        status="complete" if step==args.steps else "running")
            save_json(path,data)
            print(key,step,round(data["seconds"],1),r["position"],sum(r["Y"]),
                  r["central4"],r["energy"],flush=True)
            del s
        if step==args.steps:
            break
        engine.run()
        step+=args.every


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("--dt",type=float,default=.6)
    ap.add_argument("--steps",type=int,required=True)
    ap.add_argument("--every",type=int,default=4)
    ap.add_argument("--two",type=int,default=0)
    a=ap.parse_args()
    if min(a.steps,a.every,a.dt)<=0 or a.steps%a.every:
        ap.error("use a positive integer number of measurement intervals")
    run(a)
