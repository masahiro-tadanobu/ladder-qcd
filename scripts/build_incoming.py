"""Coherent one/two particle superpositions with currents from the physical MPO."""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel
from z3ladder.incoming import (OBS, matrices, measure, incoming_coefficients, superpose, transition)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)


def read_state(rec):
    raw = Path(rec["state"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != rec["state_sha256"]:
        raise ValueError("state checksum mismatch")
    return pickle.loads(raw)


def build(prefix, specs, chi, out):
    start = time.monotonic()
    paths = [Path(f"results/incoming/{prefix}_{spec}.json") for spec in specs]
    records = [json.loads(path.read_text()) for path in paths]
    r = records[0]
    count = len(r["centers"])
    if count not in (1, 2) or len(records) != 2**count:
        raise ValueError("expected 2 single or 4 pair states")
    a = r["centers"]
    b = records[-1]["centers"]
    expected = [[b[i] if k & (1<<i) else a[i] for i in range(count)] for k in range(2**count)]
    if [row["centers"] for row in records] != expected:
        raise ValueError("reference ordering mismatch")
    tag = f"{prefix}_{out}_chi{chi}"
    path = Path("results/incoming") / (tag+".json")
    state = Path("results/mps") / (tag+".pkl")
    sources = [Path(__file__), Path("z3ladder/incoming.py"), *paths]
    checksum = hashlib.sha256(b''.join(f.read_bytes() for f in sources)).hexdigest()
    model = Z3LadderModel(Ladder(r["L"]), Params(**dict(r["params"], v=())))
    if path.exists() and json.loads(path.read_text()).get("sha256") == checksum:
        data = json.loads(path.read_text())
        if data["status"] == "verified" and state.exists():
            read_state(data)
            print("verified", path)
            return
        gram, h, current = (np.array(data[k]) for k in ("gram", "h", "commutator"))
        states = [read_state(x) for x in records]
    else:
        states = [read_state(x) for x in records]
        gram, h, current = matrices(states, model)
        data = dict(sha256=checksum, status="matrices", sources=list(map(str, paths)),
                    L=r["L"], count=count, params=vars(model.params), state=str(state),
                    gram=gram.tolist(), h=h.tolist(), commutator=current.tolist())
        save_json(path, data)
    weights, j = incoming_coefficients(gram, current)
    print("overlap", gram, "connected H", h-gram*h[0,0], "weights", weights,
          "currents", j.round(7), flush=True)
    psi = superpose(states, weights)
    target_e = float(np.vdot(weights, h @ weights).real)
    if chi and chi < max(psi.chi):
        psi.compress_svd({"chi_max":chi, "svd_min":1.e-12})
        psi.canonical_form()
        psi.norm = 1.
    fidelity = float(abs(np.vdot(weights, [s.overlap(psi) for s in states]))**2)
    del states
    result = measure(psi, model, count)
    e, comm = transition(psi, psi, model)
    flow = (1j*comm).real
    print("fidelity", fidelity, "E", e.real, "delta", e.real-target_e,
          "currents after compression", flow.round(7), flush=True)
    if np.max(abs(comm.real)) > 1.e-7 or fidelity < .99:
        raise ValueError("invalid contraction or excessive compression")
    tmp = state.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(psi, f, protocol=5)
    tmp.replace(state)
    data.update(status="verified", state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                energy=e.real, target_energy=target_e, fidelity=fidelity,
                coeff_real=weights.real.tolist(), coeff_imag=weights.imag.tolist(),
                current=dict(zip(OBS, flow.tolist())), target_current=dict(zip(OBS, j.tolist())),
                seconds=time.monotonic()-start, **result)
    save_json(path, data)
    print(path, data["seconds"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--prefix", default="in_L24_U20_c128_v0.006")
    ap.add_argument("--chi", type=int, default=160)
    a = ap.parse_args()
    build(a.prefix, a.specs, a.chi, a.out)
