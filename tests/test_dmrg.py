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


def test_periodic_dmrg_matches_ed_L2():
    lat = Ladder(2, periodic=True)
    p = Params(m=0.7, gE=1.3, gB=0.6, U_dq=0.9, v=(0.2, 0.1, 0.0, -0.3))
    S = baryon_sector(lat, "uud")
    w, v = S.lowest(p)
    M = Z3LadderModel(lat, p)
    e0, psi = M.ground_state({0: "ud", 3: "u"}, chi_max=128)
    assert abs(e0 - w[0]) < 1e-8
    actual, expected = M.profiles(psi), S.profiles(v[:, 0])
    for key in ("b_naive", "b_tilde", "i3", "E"):
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-5)
    np.testing.assert_allclose(actual["P_junction"], expected["P_btilde"][1], atol=1e-5)


def test_boost_and_tdvp_match_ed_L3():
    from z3ladder.dynamics import boost, energy, evolve

    lat = Ladder(3)
    p = Params(t=1.0, m=1.0, gE=2.0, gB=0.5, U_dq=5.0)
    M = Z3LadderModel(lat, p)
    _, psi = M.ground_state({0: "u", 3: "u", 4: "d"}, chi_max=128)
    S = baryon_sector(lat, "uud")
    H = S.hamiltonian(p)
    v = spla.eigsh(H, k=1, which="SA", tol=1e-12)[1][:, 0]
    k = 0.9
    x = np.arange(lat.n_sites) // 2 - 1.0
    vq = v * np.exp(1j * k * ((S.q / 3) @ x))
    assert abs(energy(boost(psi, M, k, kind="q"), M) - np.real(vq.conj() @ H @ vq)) < 1e-7
    vb = v * np.exp(1j * k * (S.btilde @ x))
    psib = boost(psi, M, k)
    assert abs(energy(psib, M) - np.real(vb.conj() @ H @ vb)) < 1e-7
    out = {}
    evolve(psib, M, 1.0, 0.05, 128, 1.0, callback=lambda t, ps, e: out.__setitem__(round(t, 3), M.densities(ps)))
    vt = spla.expm_multiply(-1j * 1.0 * H, vb)
    np.testing.assert_allclose(out[1.0]["b_tilde"], np.abs(vt) ** 2 @ S.btilde, atol=1e-4)
    np.testing.assert_allclose(out[1.0]["i3"], np.abs(vt) ** 2 @ (S.qu - S.qd) / 2, atol=1e-4)
