"""Measure entanglement at the central cut of a saved snapshot."""
import argparse
import json
from pathlib import Path
import numpy as np
from build_incoming import read_state, save_json
from z3ladder.incoming import cut_charges


def entropy(prob):
    p=prob[prob>0]
    return float(-p@np.log(p))


def measure_cut(path):
    d=json.loads(path.read_text())
    psi=read_state(d)
    mid=8
    p=abs(psi.get_SL(5*mid))**2
    q=cut_charges(psi,mid)[0]
    w=p[q==1]
    t=d["rows"][-1]["t"] if "rows" in d else 0.
    result=dict(t=t, source=str(path), state_sha256=d["state_sha256"], entropy=entropy(p),
                prob_one=float(w.sum()), entropy_one=entropy(w/w.sum()) if len(w) else None)
    dest=Path("results/scattering/cut.json")
    log=json.loads(dest.read_text()) if dest.exists() else {}
    key=f"{path.stem}_{t:g}"
    log[key]=result
    save_json(dest,log)
    print(key, result["entropy"], result["entropy_one"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files",type=Path,nargs="+")
    for path in ap.parse_args().files:
        measure_cut(path)
