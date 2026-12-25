"""Sec. III of the note (2026-12-25) on the Z3 ladder. N(n) is its equation n."""
from itertools import product

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import ive

from z3ladder import Ladder, Params, baryon_sector
from z3ladder.ed import wrap
from z3ladder.junction import (StaticSector, arm, cubic_casimir, quark_source, static_source,
                               su3_plaquette_flux, z3_plaquette_flux)
from z3ladder.pseudogauge import window_charges

ATOL = 1.e-12


def static_charges(lat, *sites):
    n = np.zeros(lat.n_sites, dtype=int)
    np.add.at(n, list(sites), 1)
    return n


@pytest.fixture(scope="module")
def dynamical():
    """One link per arm, N(43): X = bottom site of rung 1, quarks on its three neighbours."""
    lat = Ladder(3)
    X, quarks = lat.site(1, 0), [lat.site(0, 0), lat.site(2, 0), lat.site(1, 1)]
    flux = sum(arm(lat, y, X) for y in quarks)
    return lat, X, quarks, flux, baryon_sector(lat, ""), baryon_sector(lat, "uud")


@pytest.mark.parametrize("sites", [(), (0, 4, 3), (0, 0, 5)])
def test_static_hamiltonian_against_link_basis(sites):
    """Independent construction: enumerate link labels and impose Gauss' law N(38)."""
    lat = Ladder(3)
    n, gE, gB = static_charges(lat, *sites), .7, .5
    D = lat.divergence_matrix()
    states = [E for E in product((-1, 0, 1), repeat=lat.n_links) if not np.any((D @ E - n) % 3)]
    index = {E: i for i, E in enumerate(states)}
    H = np.diag([gE * np.abs(E).sum() for E in states]).astype(float)
    for E, i in index.items():
        for plaq, sign in product(lat.plaquettes, (1, -1)):
            new = list(E)
            for l, d in plaq:
                new[l] = int(wrap(new[l] + sign * d))
            H[index[tuple(new)], i] -= gB
    sec = StaticSector(lat, n)
    assert sec.dim == len(states)
    order = [index[tuple(int(e) for e in E)] for E in sec.E]
    np.testing.assert_allclose(sec.hamiltonian(gE, gB).toarray(), H[np.ix_(order, order)], atol=ATOL)


def test_site_charge_and_region_charge(dynamical):
    """N(34), N(39), N(40): integer b_J, trivalent junction number, boundary flux."""
    lat, X, _, _, _, sec = dynamical
    D_mat = lat.divergence_matrix()
    assert np.count_nonzero(D_mat[X]) == 3
    end_flux = -D_mat[None] * sec.E[:, None, :]  # D(x, l), junction -> quark orientation
    b_J = (sec.q + end_flux.sum(axis=2)) / 3
    np.testing.assert_array_equal(b_J, sec.btilde)
    empty = sec.q[:, X] == 0
    t = end_flux[empty, X].sum(axis=1) / 3
    np.testing.assert_array_equal(t, b_J[empty, X])
    assert set(np.unique(t)) == {-1, 0, 1}
    for region in ([X], [0, 1], [1, 2, 3], range(lat.n_sites)):
        w = window_charges(sec, region)
        np.testing.assert_allclose(b_J[:, list(region)].sum(axis=1) - w.Q / 3, -w.Phi / 3, atol=ATOL)
    np.testing.assert_array_equal(b_J.sum(axis=1), 1)


def test_junction_current(dynamical):
    """N(41): I_J = I_q - (i/3)[H, F] is conserved with b_J, in every matrix element."""
    lat, _, _, _, _, sec = dynamical
    H = sec.hamiltonian(Params())
    hop = sec.hamiltonian(Params(m=0, gE=0, gB=0)).tocoo()

    def ddt(values):
        A = sp.diags(values.astype(float))
        return 1j * (H @ A - A @ H)

    dE = sec.E[hop.row] - sec.E[hop.col]
    currents = []
    for l in range(lat.n_links):
        k = dE[:, l] != 0
        # c^dag_src U c_dst moves a quark from dst to src and raises E_l by one mod 3.
        step = wrap(dE[k, l])
        I_q = sp.csr_matrix((1j * hop.data[k] * step / 3, (hop.row[k], hop.col[k])), shape=H.shape)
        currents.append(I_q - ddt(-sec.E[:, l]) / 3)
    for s in range(lat.n_sites):
        div = sum(int(d) * currents[l] for l, d in enumerate(lat.divergence_matrix()[s]) if d)
        assert abs(ddt(sec.btilde[:, s]) + div).max() < ATOL


def test_source_commutators(dynamical):
    """N(45): one unit at X for the raising part on every background.

    The full Wilson source obeys it on the electric vacuum N(48) but not in general.
    """
    lat, X, quarks, flux, vac, out = dynamical
    unit = static_charges(lat, X)
    endpoint = static_charges(lat, *quarks)
    raising = quark_source(vac, out, quarks, "uud", flux, raising_only=True).tocoo()
    full = quark_source(vac, out, quarks, "uud", flux).tocoo()
    for op in (raising, full):
        np.testing.assert_array_equal(out.q[op.row] - vac.q[op.col],
                                      np.broadcast_to(endpoint, (op.nnz, lat.n_sites)))
    np.testing.assert_array_equal(out.btilde[raising.row] - vac.btilde[raising.col],
                                  np.broadcast_to(unit, (raising.nnz, lat.n_sites)))
    step = out.btilde[full.row] - vac.btilde[full.col]
    wraps = (vac.E[full.col] + flux - out.E[full.row]) // 3
    np.testing.assert_array_equal(step, unit + wraps @ lat.divergence_matrix().T)
    np.testing.assert_array_equal(step.sum(axis=1), 1)
    on_vacuum = ~vac.E[full.col].any(axis=1)
    assert on_vacuum.any() and np.all(step[on_vacuum] == unit)
    assert np.any(step[:, X] != 1)
    # Fermion signs: exchanging the two u quarks changes the sign of the source.
    swapped = quark_source(vac, out, [quarks[1], quarks[0], quarks[2]], "uud", flux)
    assert abs(swapped + full.tocsr()).max() == 0


def test_no_function_of_the_z3_label_satisfies_the_number_algebra():
    """N(42) needs D unbounded: on a three-cycle the unit steps would have to sum to zero."""
    steps = [int(wrap(E + 1)) - E for E in (-1, 0, 1)]
    assert steps == [1, 1, -2]


def test_static_source_against_strings():
    lat = Ladder(6)
    X, quarks = lat.site(2, 0), [lat.site(0, 0), lat.site(5, 0), lat.site(2, 1)]
    flux = sum(arm(lat, y, X) for y in quarks)
    vac, out = StaticSector(lat, static_charges(lat)), StaticSector(lat, static_charges(lat, *quarks))
    target, clean = static_source(vac, out, flux)
    np.testing.assert_array_equal(out.E[target], wrap(vac.E + flux))
    np.testing.assert_array_equal(out.b_J[target][clean] - vac.b_J[clean],
                                  np.broadcast_to(static_charges(lat, X), (clean.sum(), lat.n_sites)))
    # Without electric energy the labels are uniform and each quark keeps 1/3.
    psi = vac.ground_state(0., .5)[1]
    np.testing.assert_allclose(psi**2 @ out.b_J[target], static_charges(lat, *quarks) / 3, atol=1e-10)


@pytest.mark.parametrize("beta", [.1, 1., 3., 8.])
def test_z3_plaquette_flux_from_occupation_sum(beta):
    """N(51), N(52): weighted average of n - nbar at fixed label mod 3."""
    p = np.arange(-300, 301)
    weight = ive(abs(p), beta)
    for label in (-1, 0, 1):
        k = (p - label) % 3 == 0
        assert (p * weight)[k].sum() / weight[k].sum() == pytest.approx(
            label * z3_plaquette_flux(beta), abs=1e-12)


def test_su3_plaquette_flux_limits():
    """N(56) at strong coupling; F -> 3 C_3 / beta^2 at weak coupling."""
    for p, q in ((1, 0), (0, 1), (1, 1), (2, 0), (2, 1)):
        slope = (1 - su3_plaquette_flux(.01, p, q, grid=48) / (p - q)) / .01 if p != q else 0
        if p == q:
            assert su3_plaquette_flux(1., p, q, grid=48) == pytest.approx(0, abs=1e-11)
        else:
            assert slope == pytest.approx((p + q + 2) / (2 * (p + 2) * (q + 2)), rel=.02)
    for p, q in ((1, 0), (2, 0)):
        assert su3_plaquette_flux(200., p, q) * 200**2 == pytest.approx(3 * cubic_casimir(p, q), rel=.1)
    # The first correction is 1 - 3u/2 in both groups (u: coefficient of the fundamental).
    assert (1 - z3_plaquette_flux(1e-4)) / 1e-4 == pytest.approx(3 / 4, rel=1e-3)


def test_cubic_casimir_on_a_single_string():
    """N(57), N(58) from Gell-Mann matrices: C_3(1,0) = 10/9 and F/3 = (3/10) C_3."""
    lam = np.zeros((8, 3, 3), dtype=complex)
    for k, (i, j) in zip((0, 3, 5), ((0, 1), (0, 2), (1, 2))):
        lam[k][i, j] = lam[k][j, i] = 1
        lam[k + 1][i, j], lam[k + 1][j, i] = -1j, 1j
    lam[2] = np.diag([1, -1, 0])
    lam[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    T = lam / 2
    d = 2 * np.einsum("aij,bjk,cki->abc", T, T, T)
    d = (d + d.transpose(1, 0, 2)).real
    C3 = np.einsum("abc,aij,bjk,ckl->il", d, T, T, T)
    np.testing.assert_allclose(C3, cubic_casimir(1, 0) * np.eye(3), atol=1e-12)
    assert .3 * cubic_casimir(1, 0) == pytest.approx(1 / 3)
    assert cubic_casimir(0, 1) == -cubic_casimir(1, 0)
