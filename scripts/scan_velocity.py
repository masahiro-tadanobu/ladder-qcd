"""Open-ladder transport scan using the untrapped Hamiltonian and empty-site junctions."""
from pathlib import Path
import time
import hashlib
import argparse
import json
from dataclasses import replace, asdict
import numpy as np
from prepare_incoming import seed
from build_incoming import save_json
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel
from z3ladder.incoming import matrices, incoming_coefficients


def empty(model, psi):
    """P(q=0, b_tilde=1). All three incident fields must point inward."""
    lat, lm = model.ladder, model.lm
    D = lat.divergence_matrix()
    w = np.zeros(lat.n_sites)
    for s in range(2, lat.n_sites-2):
        links = np.where(D[s])[0]
        ops = {lm.f_idx[s]: "Pqp0"}
        for l in links:
            k = lm.l_idx[l]
            site = psi.sites[k]
            name = "Pm" if D[s,l] == 1 else "Pp"
            # Install the complete set expected by Z3LadderModel.profiles,
            # including when reading states with only one projector cached.
            for j, label in enumerate(("Pm","P0","Pp")):
                if label not in site.opnames:
                    site.add_op(label, np.diag(np.eye(3)[j]))
            ops[k] = name
        w[s] = psi.expectation_value_multi_sites([ops.get(k,"Id") for k in range(min(ops),max(ops)+1)], min(ops)).real
    return w.reshape(-1,2).sum(axis=1)


def pinned(lat, p, centers, chi, sweeps, curvature, cap):
    v = np.minimum(np.min((np.arange(lat.L)[:,None]-centers)**2, axis=1)*curvature, cap)
    model = Z3LadderModel(lat, replace(p, v=tuple(np.repeat(v, 2))))
    q, e = seed(lat, centers)
    _, psi = model.ground_state(q, psi0=model.product_state(q, electric=e), chi_max=chi,
                                max_sweeps=sweeps, max_E_err=1.e-8)
    psi.norm = 1.
    return psi, model.diagnostics


def scan(p, L=9, chi=56, curvature=.025, cap=.24, sweeps=10):
    tag = f"scan_L{L}_m{p.m:g}_E{p.gE:g}_B{p.gB:g}_U{p.U_dq:g}_c{chi}_v{curvature:g}"
    path = Path("results/scattering")/(tag+".json")
    digest = hashlib.sha256(Path(__file__).read_bytes()+tag.encode()).hexdigest()
    if path.exists() and json.loads(path.read_text())["sha256"] == digest:
        return
    start = time.monotonic()
    lat = Ladder(L)
    free = Z3LadderModel(lat,p)
    states, rows = [], []
    for x in (L//2-1, L//2+1):
        psi, diag = pinned(lat,p,[x],chi,sweeps,curvature,cap)
        states.append(psi)
        b = free.densities(psi)["b_tilde"].reshape(-1,2).sum(axis=1)
        y = empty(free,psi)
        row = dict(x=x, b=b.tolist(), Y=y.tolist(), Y_sum=y.sum(), edge=np.abs(b[[0,-1]]).sum(),
                   rms=np.sqrt(max(0.,b @ (np.arange(L)-x)**2)), diagnostics=diag)
        print(tag, x, np.round(b,3), y.sum(), flush=True)
        rows.append(row)
    g,h,j = matrices(states,free)
    c, flow = incoming_coefficients(g,j)
    out = dict(sha256=digest, params=asdict(p), L=L, chi=chi, curvature=curvature,cap=cap,sweeps=sweeps,
               refs=rows, overlap=g[0,1], connected=h[0,1]-h.trace()/2*g[0,1],
               velocity=flow.sum(axis=1).tolist(), seconds=time.monotonic()-start)
    save_json(path,out)
    print(tag, out["velocity"], out["connected"], out["seconds"], flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases",nargs="+",help="m,gE,gB,U")
    ap.add_argument("--chi",type=int,default=56)
    ap.add_argument("--curvature",type=float,default=.025)
    args=ap.parse_args()
    for case in args.cases:
        from tenpy.tools.misc import TenpyInconsistencyError
        try:
            scan(Params(1.,*map(float,case.split(","))),chi=args.chi,curvature=args.curvature)
        except TenpyInconsistencyError as exc:
            print("rejected",case,args.chi,str(exc),flush=True)
