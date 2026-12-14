"""Full untrapped H variance of normalized MPS, including modes outside the TDVP manifold."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from build_incoming import read_state, save_json
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel


def variance(path):
    rec = json.loads(path.read_text())
    dest = path.with_name(path.stem+"_variance.json")
    digest = hashlib.sha256(path.read_bytes()+Path(__file__).read_bytes()).hexdigest()
    if dest.exists() and json.loads(dest.read_text())["sha256"] == digest:
        return
    psi = read_state(rec)
    model = Z3LadderModel(Ladder(rec["L"]), Params(**dict(rec["params"], v=())))
    e = model.H_MPO.expectation_value(psi)
    np.testing.assert_allclose(e, rec["energy"], atol=1.e-7, rtol=0)
    var = float(model.H_MPO.variance(psi, exp_val=e).real)
    data = dict(sha256=digest, source=str(path), variance=var, sigma=float(np.sqrt(var)))
    save_json(dest, data)
    print(data, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    for path in ap.parse_args().paths:
        variance(path)
