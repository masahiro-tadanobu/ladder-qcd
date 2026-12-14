from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from z3ladder import Ladder, Params, Sector, baryon_sector
from z3ladder.particle import bare_sources
from z3ladder.spectroscopy import junction, solve


def test_large_gauge_transformation():
    lat = Ladder(4, True)
    s = Sector(lat, 5, 0)  # B = -1, odd charge swaps the two momenta
    p = Params(gE=2, U_dq=20)
    phase = .23
    h = s.hamiltonian(p, baryon_phase=phase)
    assert abs(h-h.getH()).max() < 1e-14
    perm, signs = s._translation_two_rungs()
    translation = sp.csr_matrix((signs, (perm, np.arange(s.dim))), shape=h.shape)
    assert abs(h @ translation - translation @ h).max() < 1e-14
    dipole = s.q @ (np.arange(lat.n_sites)//2)
    seam = s.E[:, [lat.leg(3, a) for a in range(2)]].sum(axis=1)
    gauge = sp.diags(np.exp(2j*np.pi/3*(dipole/lat.L-seam)))
    shifted = s.hamiltonian(p, baryon_phase=phase+2*np.pi/lat.L)
    assert abs(gauge.getH() @ h @ gauge - shifted).max() < 1e-12
    assert abs(translation @ gauge + gauge @ translation).max() < 1e-12
    with pytest.raises(ValueError, match="periodic"):
        baryon_sector(Ladder(2)).hamiltonian(p, baryon_phase=.1)


def test_sources_and_fermionic_signs():
    lat = Ladder(4, True)
    s = baryon_sector(lat)
    sea = np.array([sum(1 << int(i) for i in np.where(lat.eps < 0)[0])])
    vac = SimpleNamespace(lat=lat, occ_u=sea, occ_d=sea, E=np.zeros((1, lat.n_links), int))
    src = bare_sources(s)
    np.testing.assert_allclose(src.T @ src, np.eye(3), atol=1e-14)
    y = junction(vac, s, np.ones(1))
    assert abs(y @ src[:, 1]) == pytest.approx(1.)
    perm, signs = s._translation_two_rungs()
    for center in (0, 1):
        translated = junction(vac, s, np.ones(1), center+2)
        original = junction(vac, s, np.ones(1), center)
        np.testing.assert_allclose(translated[perm], signs*original)


def test_complex_doublet():
    h = sp.diags([1., 1., 2., 2., 3., 4., 5., 6.], dtype=complex).tolil()
    h[0, 2], h[1, 3] = 1j, 1j
    h[2, 0], h[3, 1] = -1j, -1j
    w, v, err = solve(h.tocsr(), 2)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(h.toarray())[:2])
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-12)
    assert err < 1e-12
