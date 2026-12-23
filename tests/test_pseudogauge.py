"""T1--T5 of HANDOFF.md. Matrix elements use col -> row throughout."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from z3ladder import Ladder, Params, Sector, baryon_sector
from z3ladder.pseudogauge import (cut_distribution, electric_steps, window_charges,
                                 interval_distribution, window_stats, wrap_currents)

ATOL = 1.e-12
C_GRID = np.arange(-8, 9) / 6


@pytest.mark.parametrize("L,flavors,count,cancelled", [
    (3, "uud", 8154, 16), (4, "uud", 662256, 1912),
    (3, "", 44640, 144), (4, "", 2305800, 8548), (2, "uud", 756, 0),
])
def test_all_transitions(L, flavors, count, cancelled):
    lat = Ladder(L, periodic=L == 2)
    sec = baryon_sector(lat, flavors)
    H = sec.hamiltonian(Params(), baryon_phase=.4 if lat.periodic else 0.)
    D = lat.divergence_matrix()

    # T2: singleton windows generate every site subset by addition.
    assert np.any(sec.divE == 1)
    whole = window_charges(sec, range(lat.n_sites))
    assert not whole.Phi.any()
    for c in C_GRID:
        b = sec.q / 3 + c * sec.divE
        integral = np.max(abs(b - np.rint(b))) < ATOL
        assert integral == (abs(c + 1/3 - round(c + 1/3)) < ATOL)
        assert np.max(abs(b.sum(axis=1) - len(flavors)/3)) < ATOL
        assert np.max(abs(whole.baryon(c) - len(flavors)/3)) < ATOL

    # T4: a pi rotation exchanges u,d up to a constant sign in this sector.
    other = baryon_sector(lat, flavors.translate(str.maketrans("ud", "du"))) if flavors else sec
    perm = other._lookup(other._encode(sec.occ_d, sec.occ_u, sec.E))
    np.testing.assert_array_equal(other.qu[perm] - other.qd[perm], sec.qd - sec.qu)
    np.testing.assert_array_equal(other.divE[perm], sec.divE)
    Hswap = other.hamiltonian(Params(), baryon_phase=.4 if lat.periodic else 0.) if flavors else H
    assert abs(Hswap[perm][:, perm] - H).max() < ATOL
    # The residual in i3' + i3 after adding c' div E is 2 c' div E.
    for c in C_GRID:
        i3 = (sec.qu - sec.qd)/2 + c * sec.divE
        swapped = (other.qu[perm] - other.qd[perm])/2 + c * other.divE[perm]
        assert (np.max(abs(i3 + swapped)) < ATOL) == (c == 0)

    # T1 and T3: test all sites and hence every window, in bounded batches.
    h = H.tocoo()
    indices = np.flatnonzero(h.row != h.col)
    assert len(indices) == count
    n_cancel = 0
    for start in range(0, count, 32768):
        k = indices[start:start+32768]
        i, j = h.row[k], h.col[k]
        delta, n, hop = electric_steps(sec, i, j)
        dE = sec.E[i] - sec.E[j]
        dq = sec.q[i] - sec.q[j]
        db = sec.btilde[i] - sec.btilde[j]
        np.testing.assert_array_equal(hop, dq.any(axis=1))
        np.testing.assert_array_equal(delta @ D.T, dq)
        np.testing.assert_array_equal(n != 0, abs(dE) == 2)
        np.testing.assert_array_equal(-n @ D.T, db)
        cancel = n.any(axis=1) & ~db.any(axis=1)
        np.testing.assert_array_equal(cancel, np.count_nonzero(n, axis=1) == 4)
        n_cancel += cancel.sum()

        # Divide both sides by i H_ij. Only hops carry quark current.
        div_jq = (delta * hop[:, None]) @ D.T
        div_Edot = -dE @ D.T
        dphi = sec.divE[i] - sec.divE[j]
        for c in C_GRID:
            bdot = -dq / 3 - c * dphi
            div_j = div_jq / 3 - c * div_Edot
            assert np.max(abs(h.data[k, None] * (bdot + div_j))) < ATOL
    assert n_cancel == cancelled


@pytest.mark.parametrize("gB", [0., .5])
def test_wrap_current_operators(gB):
    sec = baryon_sector(Ladder(3))
    H = sec.hamiltonian(Params(gB=gB))
    for sites in ([0, 1], [1, 3, 4], range(6)):
        hop, plaq = wrap_currents(sec, H, sites)
        B = sp.diags(sec.btilde[:, sites].sum(axis=1), dtype=float)
        assert abs(hop + plaq - 1j * (H @ B - B @ H)).max() < ATOL
        for op in (hop, plaq):
            assert abs(op - op.getH()).max() < ATOL
        assert bool(hop.nnz) == (len(sites) < 6)
        assert bool(plaq.nnz) == (len(sites) < 6 and gB != 0)


def test_integrated_flow():
    """T5: integrate currents independently. Mix two runs to cancel only Delta Phi."""
    sec = baryon_sector(Ladder(3))
    H = sec.hamiltonian(Params())
    W = [0, 1]
    q = window_charges(sec, W)
    hop, plaq = wrap_currents(sec, H, W)
    Q = sp.diags(q.Q, dtype=float)
    naive = 1j * (H @ Q - Q @ H) / 3
    rng = np.random.default_rng(482)
    psi = rng.normal(size=(sec.dim, 6)) + 1j * rng.normal(size=(sec.dim, 6))
    psi /= np.linalg.norm(psi, axis=0)
    T = .37
    change = abs(expm_multiply(-1j*T*H, psi))**2 - abs(psi)**2
    dphi = q.Phi @ change
    a, b = np.argmin(dphi), np.argmax(dphi)
    assert dphi[a] < -1.e-4 and dphi[b] > 1.e-4
    mix = np.array([dphi[b], -dphi[a]]) / (dphi[b] - dphi[a])
    assert abs(dphi[[a, b]] @ mix) < ATOL
    assert abs(q.Q @ change[:, [a, b]] @ mix) > 1.e-5

    integral = np.zeros((2, psi.shape[1]))
    nodes, weights = np.polynomial.legendre.leggauss(14)
    for node, w in zip(nodes, weights):
        v = expm_multiply(-1j * T * (node + 1)/2 * H, psi)
        for k, op in enumerate((naive, hop + plaq)):
            integral[k] += w * T/2 * (v.conj() * (op @ v)).sum(axis=0).real
    for c in C_GRID:
        flow = integral[0] + 3*c * (integral[0] - integral[1])
        np.testing.assert_allclose(flow, q.baryon(c) @ change, atol=ATOL, rtol=0)
        assert abs((flow - integral[0])[[a, b]] @ mix) < ATOL


def test_fixed_external_flux():
    sec = Sector(Ladder(3), 4, 3, external_flux=[1, 0, 0, 0, 0, 0])
    q = window_charges(sec, range(6))
    np.testing.assert_array_equal(q.Phi, 1)
    np.testing.assert_array_equal(q.baryon(-1/3), 0)
    assert window_stats(q.distribution(np.ones(sec.dim)/sec.dim))["cstar"] is None


def test_correlated_cuts():
    """Transporting one u between the outer rungs must not broaden the middle Q."""
    pytest.importorskip("tenpy")
    from z3ladder.dmrg import Z3LadderModel

    model = Z3LadderModel(Ladder(3), Params())
    a = model.product_state({0: "ud", 3: "u"})
    b = model.product_state({0: "d", 3: "u", 4: "u"})
    psi = a.add(b, .6, .8j)
    assert cut_distribution(psi, 1) == pytest.approx({(2, -1): .36, (1, 1): .64}, abs=ATOL)
    assert interval_distribution(psi, 1, 2) == pytest.approx({(1, 1): 1.}, abs=ATOL)


def test_schmidt_distribution_against_ed():
    pytest.importorskip("tenpy")
    from z3ladder.dmrg import Z3LadderModel

    lat = Ladder(3)
    p = Params()
    sec = baryon_sector(lat, "")
    _, v = sec.lowest(p)
    model = Z3LadderModel(lat, p)
    _, psi = model.ground_state({}, chi_max=128)
    psi.canonical_form()
    for left, right in ((0, 1), (0, 2), (1, 2)):
        exact = window_charges(sec, range(2*left, 2*right)).distribution(abs(v[:, 0])**2)
        dist = interval_distribution(psi, left, right) if left else cut_distribution(psi, right)
        # Finite chi truncates the vacuum. This compares two different states.
        assert sum(abs(dist.get(k, 0.) - exact.get(k, 0.)) for k in dist.keys() | exact.keys()) < 1.e-5
        assert abs(window_stats(exact)["cstar"] - window_stats(dist)["cstar"]) < 1.e-5
        stats = window_stats(dist)
        assert abs(stats["cstar"] + 1/3 + stats["cov_Bt_Phi"]/stats["var_Phi"]) < ATOL
    with pytest.raises(ValueError):
        cut_distribution(psi, 3)


@pytest.mark.parametrize("L", [3, 4])
def test_zero_electric_coupling(L):
    """Plaquette symmetry at gE=0 fixes the conditional flux distribution."""
    sec = baryon_sector(Ladder(L), "")
    energies, v = sec.lowest(Params(gE=0.), k=2)
    assert energies[1] - energies[0] > 1.e-6
    for x in range(1, L):
        dist = window_charges(sec, range(2*x)).distribution(abs(v[:, 0])**2)
        for q, phi in dist:
            assert (q - phi) % 3 == 0
            if q % 3 == 0:
                assert phi == 0
            else:
                sign = 1 if q % 3 == 1 else -1
                assert abs(dist[q, sign] - 2 * dist[q, -2*sign]) < ATOL
        stats = window_stats(dist)
        assert stats["var_Phi"] > 0
        assert abs(stats["cstar"]) < ATOL


@pytest.mark.parametrize("L", [3, 4])
@pytest.mark.parametrize("t,gB", [(1., 0.), (1., .5), (.7, 1.3)])
def test_strong_coupling_coefficients(L, t, gB):
    """Sum all one- and two-step paths out of the bare vacuum."""
    sec = baryon_sector(Ladder(L), "")
    field_energy = abs(sec.E).sum(axis=1)
    bare = (field_energy == 0).astype(float)
    assert bare.sum() == 1
    resolvent = np.zeros(sec.dim)
    np.divide(-1., field_energy, out=resolvent, where=field_energy > 0)
    V = sec.hamiltonian(Params(t=t, gE=0., gB=gB, U_dq=5.))
    first = resolvent * (V @ bare)
    second = resolvent * (V @ first - (bare @ (V @ bare)) * first)
    for x in range(1, L):
        q = window_charges(sec, range(2*x))
        bt = (q.Q - q.Phi)//3
        assert not np.any(bt * first)
        leading_var = first**2 @ (q.Phi**2)
        leading_cov = second**2 @ (bt * q.Phi)
        assert abs(leading_var - 4*t**2) < ATOL
        assert abs(-leading_cov/leading_var - (2*t**2 + 25*gB**2/128)) < ATOL
