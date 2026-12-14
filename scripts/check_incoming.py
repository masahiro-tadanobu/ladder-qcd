"""Independent end-point check of currents and projection onto the pinned MPS span."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from build_incoming import read_state, save_json
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel
from z3ladder.incoming import OBS, transition


def check(log):
    data = json.loads(log.read_text())
    if data["status"] != "complete":
        raise ValueError("wait for end of evolution")
    rec = json.loads(Path(data["source"]).read_text())
    psi = read_state(data)
    model = Z3LadderModel(Ladder(rec["L"]), Params(**rec["params"]))
    e, comm = transition(psi, psi, model)
    np.testing.assert_allclose(e, data["rows"][-1]["energy"], atol=1.e-8, rtol=0)
    overlaps = np.array([read_state(json.loads(Path(f).read_text())).overlap(psi)
                         for f in rec["sources"]])
    p = np.vdot(overlaps, np.linalg.solve(rec["gram"], overlaps)).real
    if not 0 <= p <= 1+1.e-7:
        raise ValueError("projection norm")
    j = (1j*comm).real
    middle = j.shape[1]//2
    for k, flow in zip(OBS, j):
        print(log.name, k, flow[:middle].sum(), flow[middle+1:].sum(), p, flush=True)
    save_json(log.with_name("check_"+log.name), dict(t=data["rows"][-1]["t"], source=str(log),
              sha256=hashlib.sha256(log.read_bytes()).hexdigest(), projection=p,
              current=dict(zip(OBS, j.tolist()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for log in parser.parse_args().logs:
        check(log)
