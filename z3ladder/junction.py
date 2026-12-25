"""Junction charge in the electric-flux basis on the open Z3 ladder.

Implements Sec. III of the note (version of 2026-12-25); N(n) is its equation n.
See docs/junction_flux.md.

The note orients flux from the junction to the quarks, F_l = -E_l, so
    b_J(x) = n_q(x)/3 + (1/3) sum_{l at x} D(x,l) = (q - div E)/3 = btilde,
the integer density of ed.py. Interior sites of the ladder are trivalent.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .ed import Sector, _popcount, wrap
from .lattice import Ladder


def arm(lat: Ladder, quark: int, junction: int, *, rung: int | None = None) -> np.ndarray:
    """E of one string from a quark site to X, changing legs (if needed) at `rung`."""
    E = np.zeros(lat.n_links, dtype=np.int64)
    (i, a), (j, b) = divmod(quark, 2), divmod(junction, 2)
    turn = j if a == b or rung is None else rung
    if a != b:
        E[lat.rung(turn)] = 1 if a == 0 else -1
    for start, stop, leg in ((i, turn, a), (turn, j, b)):
        for k in range(min(start, stop), max(start, stop)):
            E[lat.leg(k, leg)] += 1 if stop > start else -1
    return E


class StaticSector:
    """Pure gauge theory, H = g_E sum |E| - g_B sum (U_p + h.c.), with static charges n_s.

    Gauss' law leaves one Z3 variable per plaquette: E = E0 + sum_p k_p d_p.
    The basis index has base-3 digits k_p, so U_p shifts one digit.
    """

    def __init__(self, lat: Ladder, charges):
        n = np.asarray(charges)
        if lat.periodic:
            raise ValueError("static sector is implemented for the open ladder")
        if n.shape != (lat.n_sites,) or not np.issubdtype(n.dtype, np.integer):
            raise ValueError("expected one integer static charge per site")
        if n.sum() % 3:
            raise ValueError("total static charge must vanish mod 3")
        self.lat, self.n = lat, n.astype(np.int64)
        self.n_plaq = len(lat.plaquettes)
        self.dim = 3**self.n_plaq
        self.digits = np.arange(self.dim)[:, None] // 3**np.arange(self.n_plaq) % 3
        E0 = np.zeros(lat.n_links, dtype=np.int64)
        for a in range(2):
            E0[[lat.leg(i, a) for i in range(lat.L - 1)]] = np.cumsum(self.n[a::2])[:-1]
        E0[lat.rung(lat.L - 1)] = self.n[0::2].sum()
        loops = np.zeros((self.n_plaq, lat.n_links), dtype=np.int64)
        for p, plaq in enumerate(lat.plaquettes):
            for l, d in plaq:
                loops[p, l] = d
        self.E = wrap(E0 + self.digits @ loops)
        self.divE = self.E @ lat.divergence_matrix().T
        assert not np.any((self.n - self.divE) % 3), "Gauss law violated"

    @property
    def b_J(self) -> np.ndarray:
        """N(39): integer site charge of each electric state."""
        return (self.n - self.divE) // 3

    def hamiltonian(self, gE: float, gB: float) -> sp.csr_matrix:
        states = np.arange(self.dim)
        rows = [states + np.where(self.digits[:, p] == 2, -2, 1) * 3**p for p in range(self.n_plaq)]
        up = sp.csr_matrix((np.full(self.dim * self.n_plaq, -gB),
                            (np.concatenate(rows), np.tile(states, self.n_plaq))), shape=(self.dim,) * 2)
        return (sp.diags(gE * np.abs(self.E).sum(axis=1).astype(float)) + up + up.T).tocsr()

    def ground_state(self, gE: float, gB: float):
        H = self.hamiltonian(gE, gB)
        if self.dim <= 400:
            w, v = np.linalg.eigh(H.toarray())
        else:
            w, v = spla.eigsh(H, k=1, which="SA", tol=1e-11, v0=np.ones(self.dim))
        return float(w[0]), v[:, 0] * np.sign(v[:, 0].sum())


def static_source(vac: StaticSector, out: StaticSector, flux: np.ndarray):
    """Wilson source N(46) with static quarks: E -> E + flux (mod 3).

    Returns (target index, flag: no label wrapped) for each vacuum basis state.
    """
    if np.any((vac.lat.divergence_matrix() @ flux - (out.n - vac.n)) % 3):
        raise ValueError("flux does not match the static charges")
    start = np.flatnonzero(np.all(vac.E == 0, axis=1))
    if len(start) != 1:
        raise ValueError("the initial sector must contain the electric vacuum")
    (origin,) = np.flatnonzero(np.all(out.E == wrap(flux), axis=1))
    digits = (vac.digits - vac.digits[start[0]] + out.digits[origin]) % 3
    return digits @ 3**np.arange(out.n_plaq), np.all(np.abs(vac.E + flux) <= 1, axis=1)


def quark_source(vac: Sector, out: Sector, quarks, flavors: str, flux: np.ndarray,
                 *, raising_only: bool = False) -> sp.csr_matrix:
    """psi^dag(y_1) psi^dag(y_2) psi^dag(y_3) times the strings `flux`, N(43)/N(46).

    With raising_only, matrix elements that wrap a label (3 -> 3bar in SU(3),
    D changing by -2) are dropped; the rest obey the number algebra [D, .] = +1.
    """
    occ = [vac.occ_u.copy(), vac.occ_d.copy()]
    sign, ok = np.ones(vac.dim), np.ones(vac.dim, dtype=bool)
    for y, f in reversed(list(zip(quarks, flavors))):  # rightmost acts first
        k = "ud".index(f)
        ok &= (occ[k] >> y) & 1 == 0
        before = _popcount(occ[k] & ((1 << y) - 1)) + (_popcount(occ[0]) if k else 0)
        sign *= 1 - 2 * (before % 2)
        occ[k] = occ[k] | (1 << y)
    E = vac.E + flux
    if raising_only:
        ok &= np.all(np.abs(E) <= 1, axis=1)
    col = np.flatnonzero(ok)
    row = out._lookup(out._encode(occ[0][col], occ[1][col], wrap(E[col])))
    return sp.csr_matrix((sign[col], (row, col)), shape=(out.dim, vac.dim))


def z3_plaquette_flux(beta: float) -> float:
    """F_plaq of N(51) for label +1 when the links are restricted to the centre of SU(3).

    w_k(h) = exp[(beta/2)(e^h z^k + e^-h z^-k)] gives x/(exp(x) - 1), x = 3 beta/2.
    """
    x = 1.5 * beta
    return 1.0 if x == 0 else float(x / np.expm1(x))


def su3_plaquette_flux(beta: float, p: int, q: int, *, grid: int = 240) -> float:
    """F_plaq(p, q) of N(51) in SU(3), from the Weyl integral for c_pq(h)."""
    phi = 2 * np.pi * np.arange(grid) / grid
    a, b = np.meshgrid(phi, phi, indexing="ij")
    z = np.exp(1j * np.array([a, b, -a - b]))

    def alternant(l1, l2):
        x, y = z**l1, z**l2
        return (x[0] * (y[1] - y[2]) - x[1] * (y[0] - y[2]) + x[2] * (y[0] - y[1]))

    trace, u = z.sum(axis=0), beta / 6
    weight = np.exp(2 * u * (trace.real - 3)) * alternant(p + q + 2, q + 1).conj() * alternant(2, 1)
    return float((np.sum(weight * u * (trace - trace.conj())) / np.sum(weight)).real)


def cubic_casimir(p: int, q: int) -> float:
    """N(57)."""
    return (p - q) * (2 * p + q + 3) * (p + 2 * q + 3) / 18
