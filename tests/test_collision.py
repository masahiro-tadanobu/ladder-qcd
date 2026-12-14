"""Check the two-junction and window diagnostics on exactly known states."""
from pathlib import Path
import sys
import numpy as np
import pytest
pytest.importorskip("tenpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from collide import inside, near_y
from scan_velocity import empty
from prepare_incoming import seed
from z3ladder import Params, Ladder
from z3ladder.dmrg import Z3LadderModel


def test_window_and_correlated_stars():
    lat=Ladder(12)
    model=Z3LadderModel(lat,Params())
    def state(centers):
        q,e=seed(lat,centers)
        return model.product_state(q,electric=e)
    mid=state([4,7])
    far=state([2,9])
    psi=mid.add(far,.6,.8j)
    psi.norm=1.
    assert inside(psi,4,8,2)==pytest.approx(.36)
    assert inside(psi,1,11,2)==pytest.approx(1.)
    assert inside(psi,5,8,2)==pytest.approx(0.)
    y=empty(model,psi)
    np.testing.assert_allclose(y[[2,4,7,9]], [.64,.36,.36,.64])
    np.testing.assert_allclose(near_y(model,psi),[0,0,.36],atol=1.e-12)
    _,py=model._junction_probs(psi)
    np.testing.assert_allclose(py[0].reshape(12,2).sum(axis=1),y)
