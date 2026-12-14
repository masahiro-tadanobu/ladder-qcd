"""Construct normalized finite-volume states without arbitrary doublet phases."""
import numpy as np

from .spectroscopy import solve


def bare_sources(sector):
    """Three independent Y spin wavefunctions about rung 1 on the bare sea.

    Sites 0,3,4 are in ascending Fock order. Moving the d creation operator
    past the remaining u's gives relative signs (+,-,+). Each filled sea
    site contributes twice to site ordering; the flavor reordering of the
    sea contributes the same overall phase in all three configurations.
    """
    lat = sector.lat
    if not lat.periodic or lat.L < 4 or (sector.N_u, sector.N_d) != (lat.L+2, lat.L+1):
        raise ValueError("expected a periodic uud sector with L >= 4")
    sea = sum(1 << int(i) for i in np.where(lat.eps < 0)[0])
    bits = np.array([1, 8, 16])
    e = np.zeros((3, lat.n_links), int)
    e[:, [lat.leg(0, 0), lat.rung(1), lat.leg(1, 0)]] = [1, -1, -1]
    positions = sector._lookup(sector._encode(sea + bits.sum() - bits, sea + bits, e))
    coefficients = np.array([[1, 0, -1], [-1, 2, -1], [1, 1, 1]], float)
    coefficients /= np.linalg.norm(coefficients, axis=1)[:, None]
    src = np.zeros((sector.dim, 3))
    src[positions] = coefficients.T * np.array([1, -1, 1])[:, None]
    return src


def particle(sector, h, j, source_index=0):
    """Project onto the lowest doublet. Return a full-space ket and diagnostics."""
    b = sector.momentum_basis(j)
    small = (b.getH() @ h @ b).tocsr()
    w, v, err = solve(small, 4, seed=157)
    if w[1]-w[0] > 1e-8 or w[2]-w[1] < 1e-8:
        raise ValueError("no isolated lowest doublet")
    src = b.getH() @ bare_sources(sector)
    src /= np.linalg.norm(src, axis=0)
    coeff = v[:, :2].conj().T @ src
    weights = np.sum(abs(coeff)**2, axis=0)
    if weights[source_index] < 1e-8:
        raise ValueError("source orthogonal to lowest doublet")
    psi = b @ (v[:, :2] @ coeff[:, source_index]) / np.sqrt(weights[source_index])
    residual = np.linalg.norm(h @ psi - w[0]*psi)
    if residual > 1e-7:
        raise RuntimeError("full-space eigenstate check failed")
    return psi, dict(j=j, energy=w[0], weights=weights.tolist(), projected_residual=err,
                     residual=residual, norm=np.linalg.norm(psi))
