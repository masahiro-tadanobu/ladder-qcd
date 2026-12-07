"""Checks of the gauge-invariant ED against a brute-force construction."""
import numpy as np
import pytest
import scipy.sparse as sp

from z3ladder import Ladder, Params, Sector, baryon_sector, wrap

P = Params(t=1.0, m=0.7, gE=1.3, gB=0.6, U_dq=0.9)


def brute_force_spectrum(lat: Ladder, N_u: int, N_d: int, p: Params):
    """Full tensor-product Hilbert space, Jordan-Wigner fermions, explicit
    projection onto the Gauss-law sector."""
    ns, nl = lat.n_sites, lat.n_links
    nm = 2 * ns  # u modes then d modes
    I2 = sp.identity(2, format="csr")
    Z = sp.diags([1.0, -1.0])
    a = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))  # |1> -> |0>
    n = sp.diags([0.0, 1.0])
    # link basis ordered as E = -1, 0, +1 ; U: E -> wrap(E+1)
    Ulink = sp.csr_matrix(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float))
    I3 = sp.identity(3, format="csr")
    Eop = sp.diags([-1.0, 0.0, 1.0])

    def kron_all(ops):
        out = ops[0]
        for o in ops[1:]:
            out = sp.kron(out, o, format="csr")
        return out

    def ferm(k, op, string=True):
        return kron_all([Z if string else I2] * k + [op] + [I2] * (nm - k - 1) + [I3] * nl)

    def link(l, op):
        return kron_all([I2] * nm + [I3] * l + [op] + [I3] * (nl - l - 1))

    c = [ferm(k, a) for k in range(nm)]
    nop = [ferm(k, n, string=False) for k in range(nm)]
    U = [link(l, Ulink) for l in range(nl)]
    E = [link(l, Eop) for l in range(nl)]
    dim = 2**nm * 3**nl
    H = sp.csr_matrix((dim, dim))
    for l in range(nl):
        s, s2 = lat.link_src[l], lat.link_dst[l]
        for f in (0, 1):
            k, k2 = f * ns + s, f * ns + s2
            term = c[k].T @ U[l] @ c[k2]
            H = H - p.t * lat.link_eta[l] * (term + term.T)
    for s in range(ns):
        for f in (0, 1):
            H = H + p.m * lat.eps[s] * nop[f * ns + s]
    for l in range(nl):
        H = H + p.gE * abs(E[l])
    bg0 = (1 - lat.eps) // 2
    for s in range(ns):
        qu = nop[s] - bg0[s] * sp.identity(dim)
        qd = nop[ns + s] - bg0[s] * sp.identity(dim)
        H = H + p.U_dq * (qu @ qd)
    for plaq in lat.plaquettes:
        Up = sp.identity(dim, format="csr")
        for l, d in plaq:
            Up = Up @ (U[l] if d == 1 else U[l].T)
        H = H - p.gB * (Up + Up.T)

    # diagonal labels
    Nu = sum(nop[k] for k in range(ns)).diagonal()
    Nd = sum(nop[ns + k] for k in range(ns)).diagonal()
    D = lat.divergence_matrix()
    bg = (1 - lat.eps) // 2
    keep = (np.rint(Nu) == N_u) & (np.rint(Nd) == N_d)
    Ed = np.array([e.diagonal() for e in E])  # (nl, dim)
    for s in range(ns):
        q = nop[s].diagonal() + nop[ns + s].diagonal() - 2 * bg[s]
        div = D[s] @ Ed
        keep &= (np.rint(div - q).astype(int) % 3 == 0)
    idx = np.nonzero(keep)[0]
    Hs = H[idx][:, idx].toarray()
    return np.linalg.eigvalsh(Hs)


def test_brute_force_L2():
    lat = Ladder(2)
    for fl in ("", "uud", "udd", "u", "ud"):
        nv = int(np.sum(lat.eps == -1))
        Nu, Nd = nv + fl.count("u"), nv + fl.count("d")
        try:
            S = Sector(lat, Nu, Nd)
        except ValueError:
            continue
        w_ed = np.linalg.eigvalsh(S.hamiltonian(P).toarray())
        w_bf = brute_force_spectrum(lat, Nu, Nd, P)
        assert len(w_ed) == len(w_bf)
        np.testing.assert_allclose(w_ed, w_bf, atol=1e-10)


def test_periodic_ladder_against_brute_force_L2():
    lat = Ladder(2, periodic=True)
    with pytest.raises(ValueError, match="even"):
        Ladder(3, periodic=True)
    D = lat.divergence_matrix()
    for a in (0, 1):
        link = lat.leg(1, a)
        assert lat.link_src[link] == lat.site(1, a)
        assert lat.link_dst[link] == lat.site(0, a)
    for plaquette in lat.plaquettes:
        np.testing.assert_array_equal(sum(d * D[:, l] for l, d in plaquette), 0)
    S = baryon_sector(lat, "uud")
    assert S.dim == 4 * 3**3
    np.testing.assert_array_equal(S.btilde.sum(axis=1), 1)
    np.testing.assert_allclose(np.linalg.eigvalsh(S.hamiltonian(P).toarray()),
                               brute_force_spectrum(lat, S.N_u, S.N_d, P), atol=1e-10)


def test_periodic_momentum_sectors():
    lat = Ladder(4, periodic=True)
    S = Sector(lat, 2, 0)
    H = S.hamiltonian(P)
    perm, signs = S._translation_two_rungs()
    translation = sp.csr_matrix((signs, (perm, np.arange(S.dim))), shape=H.shape)
    assert np.any(signs < 0)
    assert (H @ translation - translation @ H).nnz == 0
    bases = [S.momentum_basis(j) for j in (0, 1)]
    assert sum(b.shape[1] for b in bases) == S.dim
    for j, basis in enumerate(bases):
        np.testing.assert_allclose((basis.T @ basis).diagonal(), 1)
        assert abs(translation @ basis - (-1)**j * basis).max() < 1e-14
        w, v = S.lowest(P, k=2, momentum_index=j)
        np.testing.assert_allclose(H @ v, v * w, atol=1e-8)
    with pytest.raises(ValueError, match="breaks translation"):
        S.lowest(Params(v=(1, 0, 0, 0, 0, 0, 0, 0)), momentum_index=0)


def test_hermitian_and_isospin_L3():
    lat = Ladder(3)
    Hs = [baryon_sector(lat, fl).hamiltonian(P) for fl in ("uud", "udd")]
    for H in Hs:
        assert abs(H - H.T).max() < 1e-12
    w = [np.linalg.eigvalsh(H.toarray()) for H in Hs]
    np.testing.assert_allclose(w[0], w[1], atol=1e-10)


def test_btilde_integer_and_total():
    lat = Ladder(3)
    S = baryon_sector(lat, "uud")
    assert np.all(S.btilde.sum(axis=1) == 1)  # open BC: sum div E = 0
    assert np.all(S.q.sum(axis=1) == 3)


def test_wrap():
    assert list(wrap(np.arange(-3, 4))) == [0, 1, -1, 0, 1, -1, 0]


def test_pinning_potential_shifts_diagonal():
    from z3ladder import pinning_potential

    lat = Ladder(3)
    S = baryon_sector(lat, "uud")
    v = pinning_potential(lat, 1.0)
    assert v[0] == v[1] == 1.0 and v[2] == v[3] == 0.0
    H0 = S.hamiltonian(Params())
    H1 = S.hamiltonian(Params(v=v))
    np.testing.assert_allclose((H1 - H0).diagonal(), S.q @ np.array(v))
