import numpy as np
import pytest
pytest.importorskip("tenpy")

from scripts.prepare_incoming import seed
from z3ladder import Ladder, Params
from z3ladder.dmrg import Z3LadderModel
from z3ladder.dynamics import boost, energy
from z3ladder.incoming import measure, transition, superpose


def test_two_y_sources():
    lat = Ladder(16)
    model = Z3LadderModel(lat, Params())
    states = []
    for centers in [[3, 12], [5, 10]]:
        quarks, e = seed(lat, centers)
        psi = model.product_state(quarks, electric=e)
        states.append(psi)
        result = measure(psi, model, 2)
        np.testing.assert_array_equal(np.where(np.array(result["profiles"]["b_tilde"]) == 1)[0], centers)
        assert result["prob_one"][7] == pytest.approx(1.)
        with pytest.raises(ValueError, match="Gauss"):
            model.product_state(quarks, electric=np.zeros_like(e))
    assert measure(superpose(states, [1, 1j]), model, 2)["prob_one"][7] == pytest.approx(1.)


def test_cut_commutator():
    lat = Ladder(3)
    model = Z3LadderModel(lat, Params(gE=2, U_dq=5))
    psi = model.ground_state({0:"u", 3:"d", 4:"u"}, chi_max=128)[1]
    phi = boost(psi, model, .7)
    measure(phi, model, 1)
    e, j = transition(phi, phi, model)
    assert e == pytest.approx(energy(phi, model))
    for idx, kind in enumerate(["btilde", "q"]):
        step = 1.e-4
        v = (energy(boost(phi, model, step, kind=kind), model)
             - energy(boost(phi, model, -step, kind=kind), model))/(2*step)
        assert 1j*j[idx].sum() == pytest.approx(v, abs=1.e-7)
        assert abs(v) > 1.e-4
