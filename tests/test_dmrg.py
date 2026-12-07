"""DMRG (exact Gauss law via Z3 charges) against ED on L = 3."""
import warnings

import numpy as np
import pytest
import scipy.sparse.linalg as spla

tenpy = pytest.importorskip("tenpy")
warnings.filterwarnings("ignore")

from z3ladder import Ladder, Params, baryon_sector  # noqa: E402
from z3ladder.dmrg import Z3LadderModel  # noqa: E402


@pytest.mark.parametrize("U", [0.0, 5.0])
def test_dmrg_matches_ed_L3(U):
    lat = Ladder(3)
    p = Params(t=1.0, m=1.0, gE=1.0, gB=0.5, U_dq=U)
    S = baryon_sector(lat, "uud")
    w, v = spla.eigsh(S.hamiltonian(p), k=1, which="SA", tol=1e-12)
    pe = S.profiles(v[:, 0])
    M = Z3LadderModel(lat, p)
    E0, psi = M.ground_state({0: "u", 3: "u", 4: "d"}, chi_max=128)
    assert abs(E0 - w[0]) < 1e-9
    pr = M.profiles(psi)
    for key in ("b_naive", "b_tilde", "i3", "Q"):
        np.testing.assert_allclose(pr[key], pe[key], atol=1e-5)
    np.testing.assert_allclose(pr["P_junction"], pe["P_btilde"][1], atol=1e-5)


def test_dmrg_matches_ed_with_pinning_L3():
    from z3ladder import pinning_potential

    lat = Ladder(3)
    p = Params(t=1.0, m=1.0, gE=2.0, gB=0.5, U_dq=5.0, v=pinning_potential(lat, 0.7))
    for fl, quarks in (("uud", {0: "u", 3: "u", 4: "d"}), ("", {})):
        S = baryon_sector(lat, fl)
        w = spla.eigsh(S.hamiltonian(p), k=1, which="SA", tol=1e-12)[0]
        M = Z3LadderModel(lat, p)
        E0, _ = M.ground_state(quarks, chi_max=128)
        assert abs(E0 - w[0]) < 1e-7  # DMRG stopping criterion, not an implementation error
        assert M.diagnostics["norm_err"] < 1e-6
