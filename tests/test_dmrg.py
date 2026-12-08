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
    w, v = S.lowest(p, k=2)
    M = Z3LadderModel(lat, p)
    energies, states, _ = M.lowest_states({0: "ud", 3: "u"}, 2, chi_max=128)
    np.testing.assert_allclose(energies, w, atol=1e-8, rtol=0)
    assert abs(states[0].overlap(states[1])) < 1e-10
    actual, expected = M.profiles(states[0]), S.profiles(v[:, 0])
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


def test_translation_of_periodic_vacuum_product_state():
    from z3ladder.momentum import translation_matrix

    lat = Ladder(4, periodic=True)
    M = Z3LadderModel(lat, Params())
    np.testing.assert_allclose(translation_matrix([M.product_state({})], M), [[1.0]], atol=1e-12)


def test_periodic_fermion_translation_and_leaky_span():
    from tenpy.networks.mps import MPS

    from z3ladder.momentum import band_from_states, translation_matrix

    M = Z3LadderModel(Ladder(4, periodic=True), Params())
    psi = M.product_state({0: "ud", 3: "u", 4: "d", 7: "ud"})
    config = [int(np.argmax(np.abs(psi.get_B(i, "B").to_ndarray()))) for i in range(psi.L)]
    phi = MPS.from_product_state(M.lat.mps_sites(), config[-10:] + config[:-10], bc="finite")
    # Three of fourteen fermions cross the cut.
    np.testing.assert_allclose(translation_matrix([psi, phi], M, rungs=-2), [[0, -1], [-1, 0]], atol=1e-12)
    alpha = 1 / np.sqrt(2)
    mixed = psi.add(phi, alpha, 1j * alpha)
    np.testing.assert_allclose(translation_matrix([psi, mixed], M),
                               [[0, -1j * alpha], [1j * alpha, 0]], atol=1e-12)
    out, diag = band_from_states([0], [psi], M)
    assert diag["unitarity_err"] == pytest.approx(1)
    assert out[0]["k"] is None and out[0]["E"] is None


def test_recovers_distinct_energies_at_same_momentum():
    from z3ladder.momentum import band_from_states

    M = Z3LadderModel(Ladder(2, periodic=True), Params())
    states = [M.product_state({0: "ud", 3: "u"}), M.product_state({0: "u", 3: "ud"})]
    H = np.array([[2, 1], [1, 2]])
    out, diag = band_from_states(None, states, M, H_offdiag=H)
    np.testing.assert_allclose([s["E"] for s in out], [1, 3], atol=1e-12)
    np.testing.assert_allclose([s["k"] for s in out], 0, atol=1e-12)
    assert diag["unitarity_err"] < 1e-12
