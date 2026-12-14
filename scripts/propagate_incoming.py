"""Release the stored coherent packets. Checkpoint only the most recent TDVP state."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

from build_incoming import read_state, save_json
import numpy as np
from tenpy.algorithms.tdvp import SingleSiteTDVPEngine, TwoSiteTDVPEngine
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel
from z3ladder.incoming import measure


def propagate(path, dt, steps, every, two_site):
    rec = json.loads(path.read_text())
    tag = f"{path.stem}_dt{dt:g}_" + (f"two{two_site}" if two_site else "one")
    log = path.with_name(tag+".json")
    checkpoint = Path("results/mps") / (tag+".pkl")
    digest = hashlib.sha256(Path(__file__).read_bytes()+path.read_bytes()+
                            Path("z3ladder/incoming.py").read_bytes()).hexdigest()
    model = Z3LadderModel(Ladder(rec["L"]), Params(**dict(rec["params"], v=())))
    original = read_state(rec)
    start = time.monotonic()
    if log.exists():
        data = json.loads(log.read_text())
        if data["sha256"] != digest or data["every"] != every:
            raise ValueError(f"previous run used different inputs: {log}")
        step = data["rows"][-1]["step"]
        if step >= steps:
            return
        psi = read_state(data)
    else:
        psi = original.copy()
        step = 0
        data = dict(sha256=digest, source=str(path), state=str(checkpoint), dt=dt,
                    every=every, two_site=two_site, rows=[])
    opts = dict(dt=dt, N_steps=every, max_N_sites_per_ring=10**6,
                lanczos_params={"N_max":35, "E_tol":1.e-11})
    if two_site:
        opts.update(trunc_params={"chi_max":two_site, "svd_min":1.e-11})
    engine = (TwoSiteTDVPEngine if two_site else SingleSiteTDVPEngine)(psi, model, opts)
    trunc0 = data["rows"][-1]["truncation"] if step else 0.
    while step <= steps:
        if not data["rows"] or data["rows"][-1]["step"] < step:
            snapshot = psi.copy()
            snapshot.canonical_form()
            row = measure(snapshot, model, rec["count"])
            row.update(t=step*dt, step=step, energy=float(model.H_MPO.expectation_value(snapshot).real),
                       norm=float(abs(psi.norm)), survival=float(abs(original.overlap(snapshot))**2),
                       truncation=trunc0+float(engine.trunc_err.eps))
            data["rows"].append(row)
            data.update(status="complete" if step == steps else "running")
            tmp = checkpoint.with_suffix(".tmp")
            with tmp.open("wb") as f:
                pickle.dump(snapshot, f, protocol=5)
            tmp.replace(checkpoint)
            data.update(state_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            save_json(log, data)
            b = np.array(row["profiles"]["b_tilde"])
            x = np.arange(len(b))
            print(tag, step, row["energy"], row["survival"], x @ b, np.abs(x-(len(b)-1)/2) @ b,
                  round(time.monotonic()-start, 1), flush=True)
        if step >= steps:
            break
        engine.run()
        step += every


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--dt", type=float, default=.2)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--two-site", type=int, default=0, help="chi for two-site TDVP instead of one-site")
    a = ap.parse_args()
    if min(a.steps, a.every, a.dt) <= 0 or a.steps % a.every:
        ap.error("positive dt and exact measurement intervals required")
    propagate(a.path, a.dt, a.steps, a.every, a.two_site)
