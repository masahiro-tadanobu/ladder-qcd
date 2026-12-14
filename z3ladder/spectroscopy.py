"""Finite-volume spectroscopy with a common quark twist and physical sources."""
import numpy as np
from scipy.sparse.linalg import eigsh

from .ed import wrap


def junction(vac, baryon, psi, center=1):
    """Create an I=1/2 uud Y on three neighbours of a negative-epsilon site.

    Slot order is left, transverse, right. In that order the symmetric
    outer pair couples to the middle quark with coefficients (-1,2,-1).
    The longitudinal displacements sum to zero even across the seam.
    """
    lat = vac.lat
    if not lat.periodic or lat.L < 4 or not 0 <= center < lat.L:
        raise ValueError("Y requires three distinct rungs on a periodic ladder")
    a = 1 - center % 2
    left = (center - 1) % lat.L
    sites = [lat.site(left, a), lat.site(center, 1-a), lat.site((center+1) % lat.L, a)]
    paths = [(lat.leg(left, a), 1), (lat.rung(center), 2*a-1), (lat.leg(center, a), -1)]
    out = np.zeros(baryon.dim, dtype=psi.dtype)
    for down, coeff in enumerate((-1, 2, -1)):
        modes = [s + lat.n_sites * (i == down) for i, s in enumerate(sites)]
        mask = sum(1 << s for s in modes)
        occ = vac.occ_u | (vac.occ_d << lat.n_sites)
        idx = np.flatnonzero((occ & mask) == 0)
        state = occ[idx]
        parity = np.zeros(len(idx), dtype=int)
        for mode in reversed(modes):
            parity += np.bitwise_count(state & ((1 << mode)-1))
            state |= 1 << mode
        electric = vac.E[idx].copy()
        for link, step in paths:
            electric[:, link] = wrap(electric[:, link] + step)
        keys = baryon._encode(state & ((1 << lat.n_sites)-1), state >> lat.n_sites, electric)
        out[baryon._lookup(keys)] += coeff * (1-2*(parity % 2)) * psi[idx]
    return out / np.sqrt(6)


def solve(h, n, seed=31):
    """Orthonormalize ARPACK's possibly nonorthogonal degenerate modes."""
    rng = np.random.default_rng(seed)
    start = rng.standard_normal(h.shape[0])
    q = np.linalg.qr(eigsh(h, k=n, which="SA", tol=1e-10, v0=start)[1])[0]
    hq = h @ q
    small = q.conj().T @ hq
    w, u = np.linalg.eigh((small+small.conj().T)/2)
    v = q @ u
    err = np.linalg.norm(hq @ u - v*w, axis=0)
    if max(err) > 1e-7:
        raise RuntimeError(f"unresolved eigenpairs: {err}")
    return w, v, float(max(err))
