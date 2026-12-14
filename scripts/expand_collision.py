"""Allow motion into close-pair configurations without injecting those particles."""
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

from build_incoming import read_state, save_json


def expand():
    inputs = [Path("results/incoming")/f"hit16_{s}.json"
              for s in ("pair_chi112","6-9","7-10","5-8")]
    records = [json.loads(p.read_text()) for p in inputs]
    original, *basis = map(read_state, records)
    psi = original.copy()
    psi.subspace_expansion(expand_into=basis, trunc_par={"chi_max":160, "svd_min":1.e-9})
    # The extra virtual channels start at zero Schmidt weight.
    fidelity = float(abs(psi.overlap(original, ignore_form=True))**2)
    np.testing.assert_allclose(fidelity,1.,atol=1.e-9,rtol=0)
    state = Path("results/mps/hit16_expanded.pkl")
    with state.open("wb") as f:
        pickle.dump(psi,f,protocol=5)
    rec = dict(params=records[0]["params"],L=16,count=2,sources=list(map(str,inputs)),
               sha256=hashlib.sha256(Path(__file__).read_bytes()+b''.join(p.read_bytes() for p in inputs)).hexdigest(),
               fidelity=fidelity,state=str(state),state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
               chi=int(max(psi.chi)))
    print(rec)
    save_json(Path("results/incoming/hit16_expanded.json"),rec)


if __name__=="__main__":
    expand()
