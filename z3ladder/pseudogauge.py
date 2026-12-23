"""Window charges and currents for b_c = q/3 + c div E.

Q denotes net quark number, not electromagnetic charge. Phi is outward
electric flux in the symmetric lift. Window currents are positive *inward*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ed import Sector


@dataclass(frozen=True)
class WindowCharges:
    """Joint eigenvalues, indexed by ED basis state or Schmidt index."""

    Q: np.ndarray
    Phi: np.ndarray

    def baryon(self, c: float) -> np.ndarray:
        return self.Q / 3 + c * self.Phi

    def distribution(self, weights: np.ndarray) -> dict[tuple[int, int], float]:
        """P(Q, Phi), combining all states with identical eigenvalues."""
        weights = np.asarray(weights, dtype=float)
        if (weights.shape != self.Q.shape or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1., atol=1e-9, rtol=0)):
            raise ValueError("expected normalized probabilities for this window")
        pairs, index = np.unique(np.column_stack((self.Q, self.Phi)), axis=0, return_inverse=True)
        probs = np.bincount(index.ravel(), weights=weights)
        return {(int(q), int(phi)): float(p) for (q, phi), p in zip(pairs, probs) if p > 0}


def _window_sites(sec, sites):
    sites = list(sites)
    if (any(not isinstance(s, (int, np.integer)) or not 0 <= s < sec.lat.n_sites for s in sites)
            or len(set(sites)) != len(sites)):
        raise ValueError("expected distinct site indices in the ladder")
    return sites


def window_charges(sec: Sector, sites) -> WindowCharges:
    """Diagonal ED operators on a set of site indices, including fixed external flux."""
    sites = _window_sites(sec, sites)
    return WindowCharges(sec.q[:, sites].sum(axis=1), sec.divE[:, sites].sum(axis=1))


def cut_distribution(psi, x: int) -> dict[tuple[int, int], float]:
    """Joint distribution for the first x rungs of a canonical open-ladder MPS."""
    from .incoming import cut_quantum_numbers

    u, d, phi = cut_quantum_numbers(psi, x)
    return WindowCharges(u + d, phi).distribution(abs(psi.get_SL(5*x))**2)


def interval_distribution(psi, left: int, right: int) -> dict[tuple[int, int], float]:
    """P(Q, Phi) on [left, right) between two interior cuts of a canonical open MPS.

    Project onto each distinct left-cut pair and propagate that projector
    to the right cut. Multiplying two independent marginals loses correlations.
    """
    from tenpy.networks.mps import MPSEnvironment
    from .incoming import cut_quantum_numbers

    if left >= right:
        raise ValueError("expected left < right")
    u, d, phi = cut_quantum_numbers(psi, left)
    ur, dr, phir = cut_quantum_numbers(psi, right)
    pairs, index = np.unique(np.column_stack((u + d, phi)), axis=0, return_inverse=True)
    env = MPSEnvironment(psi, psi)
    a, b = 5 * left, 5 * right
    weights = abs(psi.get_SL(b))**2
    joint = []
    for k in range(len(pairs)):
        lp = env.get_LP(a).scale_axis((index.ravel() == k).astype(float), "vR")
        for i in range(a, b):
            lp = env._contract_LP(i, lp)
        joint.append(weights * lp.to_ndarray().diagonal().real)
    joint = np.asarray(joint)
    np.testing.assert_allclose(joint.sum(axis=0), weights, rtol=0, atol=1.e-9)
    if joint.min() < -1.e-12:
        raise ValueError("negative probability at pair of cuts")
    q_window = ur + dr - pairs[:, 0, None]
    phi_window = phir - pairs[:, 1, None]
    return WindowCharges(q_window.ravel(), phi_window.ravel()).distribution(joint.clip(min=0).ravel())


def window_stats(distribution: dict[tuple[int, int], float]) -> dict:
    """Moments and variance minimizer. A fixed Phi leaves c* undetermined."""
    Q, phi = np.asarray(list(distribution), dtype=float).T
    w = np.asarray(list(distribution.values()))
    bt = (Q - phi) / 3

    def cov(a, b):
        return float(w @ ((a - w @ a) * (b - w @ b)))

    vphi = cov(phi, phi)
    return dict(Q3=float(w @ Q / 3), Phi=float(w @ phi), Bt=float(w @ bt),
                var_Q3=cov(Q, Q) / 9, var_Bt=cov(bt, bt), var_Phi=vphi,
                cov_Bt_Phi=cov(bt, phi),
                cstar=-cov(Q, phi) / (3 * vphi) if vphi > 1.e-14 else None)


def electric_steps(sec: Sector, row, col):
    """For H[row,col] (col -> row), return delta, n and the hop mask.

    A hop changes one electric label. A plaquette changes four, even when
    the symmetric lift wraps. Diagonal entries give zero in both arrays.
    """
    dE = sec.E[row] - sec.E[col]
    delta = (dE + 1) % 3 - 1
    n = (dE - delta) // 3
    hop = np.count_nonzero(delta, axis=1) == 1
    return delta, n, hop


def wrap_currents(sec: Sector, H, sites):
    """Inward improved window current i[H, Btilde_W], split into hop and plaquette.

    The circulation of the bare plaquette step drops out on summing the
    boundary. Each surviving matrix element is i H[row,col] (D n)_W.
    """
    import scipy.sparse as sp

    sites = _window_sites(sec, sites)
    boundary = sec.lat.divergence_matrix()[sites].sum(axis=0)
    h = H.tocoo()
    _, n, hop = electric_steps(sec, h.row, h.col)
    flow = n @ boundary

    def current(mask):
        k = mask & (flow != 0)
        return sp.csr_matrix((1j * h.data[k] * flow[k], (h.row[k], h.col[k])), shape=h.shape)

    return current(hop), current(~hop)
