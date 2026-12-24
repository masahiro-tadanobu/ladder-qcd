"""Exact diagonalization of Z3 lattice gauge theory with two flavours of
staggered fermions on a two-leg ladder, in the gauge-invariant subspace.

Hamiltonian (all couplings dimensionless, lattice units)

    H = - t   sum_{l, f} eta_l ( c^dag_{src(l), f} U_l c_{dst(l), f} + h.c. )
        + m   sum_{s, f} eps_s n_{s, f}
        + g_E sum_l |E_l|
        - g_B sum_p ( U_p + U_p^dag )
        + U_dq sum_s q_{s,u} q_{s,d}
        + sum_s v_s q_s + sum_s v3_s (q_{s,u} - q_{s,d}) / 2

U_dq penalises on-site ud diquarks (q_s = 2) and
anti-diquarks (q_s = -2); it is isospin and charge-conjugation symmetric.
v_s is an optional external potential coupled to the quark number (e.g. a weak
harmonic trap that keeps a baryon away from the open ends, see
`pinning_potential`). v3_s is an optional isovector potential.

wrap_hop and wrap_plaq (both 1 in the Z3 theory) multiply each matrix
element of U that wraps the symmetric label (+1 <-> -1) in the hopping and in
the plaquette term. They are controls: with both zero, btilde_s is conserved
on every site while the Z3 Gauss law still holds.

E_l in {-1, 0, +1} is the Z3 electric label lifted to its symmetric
representative; U_l raises it by one unit mod 3 (+1 -> -1).

Charges (in units of one quark):
    q_{s,f} = n_{s,f} - (1 - eps_s)/2 ,    q_s = q_{s,u} + q_{s,d}
Gauss law:  (div E)_s = q_s  (mod 3).
Naive (quark) baryon density:   b_s       = q_s / 3
Improved (junction) density:    btilde_s  = (q_s - (div E)_s) / 3   in Z
Isospin density:                i3_s      = (q_{s,u} - q_{s,d}) / 2
Electric charge density:        Q_s       = (2 q_{s,u} - q_{s,d}) / 3

Fermionic ordering for Jordan-Wigner: all u modes (site order) then all d modes.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .lattice import Ladder


def wrap(x):
    """Map an integer to its Z3 representative in {-1, 0, 1}."""
    return ((np.asarray(x) + 1) % 3) - 1


def _popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.int64)
    c = np.zeros_like(x)
    while np.any(x):
        c += x & 1
        x = x >> 1
    return c


@dataclass
class Params:
    t: float = 1.0
    m: float = 1.0
    gE: float = 1.0
    gB: float = 0.5
    U_dq: float = 0.0
    v: tuple = ()  # optional site potential on q_s (length n_sites)
    v3: tuple = ()  # optional site potential on i3_s
    wrap_hop: float = 1.0
    wrap_plaq: float = 1.0


def pinning_potential(lat: Ladder, kappa: float) -> tuple:
    """v_s = kappa * ((i - c)/c)^2 with c = (L-1)/2: pushes net quark number to the centre."""
    c = (lat.L - 1) / 2
    return tuple(float(kappa * ((s // 2 - c) / c) ** 2) for s in range(lat.n_sites))


class Sector:
    """Gauge-invariant basis with fixed (N_u, N_d)."""

    def __init__(self, lat: Ladder, N_u: int, N_d: int, *, external_flux=None):
        self.lat = lat
        self.N_u, self.N_d = N_u, N_d
        ns, L = lat.n_sites, lat.L
        self.n_vac_per_flavor = int(np.sum(lat.eps == -1))
        if not (0 <= N_u <= ns and 0 <= N_d <= ns):
            raise ValueError("fermion occupations are outside the lattice capacity")
        if (3**lat.n_links - 1).bit_length() + 2 * ns > 64:
            raise ValueError("ladder is too large for the ED basis encoding")

        occ_u_list = np.array([sum(1 << s for s in c) for c in combinations(range(ns), N_u)], dtype=np.int64)
        occ_d_list = np.array([sum(1 << s for s in c) for c in combinations(range(ns), N_d)], dtype=np.int64)
        ou = np.repeat(occ_u_list, len(occ_d_list))
        od = np.tile(occ_d_list, len(occ_u_list))

        bits = (1 << np.arange(ns, dtype=np.int64))
        nu = ((ou[:, None] & bits) > 0).astype(np.int64)
        nd = ((od[:, None] & bits) > 0).astype(np.int64)
        bg = (1 - lat.eps) // 2
        q = nu + nd - 2 * bg  # total charge per site

        # Fixed outward flux through a cut when diagonalizing a subregion.
        self.external_flux = np.zeros(ns,dtype=int)
        if external_flux is not None:
            if np.shape(external_flux) != (ns,) or not np.isin(external_flux, (-1,0,1)).all():
                raise ValueError("invalid external flux")
            self.external_flux[:] = external_flux
        q = q - self.external_flux
        if (q.sum(axis=1)[0]) % 3 != 0:
            raise ValueError("total Z3 charge not zero mod 3: no gauge-invariant states")

        # The first L-1 rungs and both links across the periodic cut are free.
        # Gauss law then fixes the interior legs and the final rung.
        free_links = [lat.rung(i) for i in range(L - 1)]
        if lat.periodic:
            free_links.extend(lat.leg(L - 1, a) for a in range(2))
        n_cfg = 3 ** len(free_links)
        cfg = np.array(np.unravel_index(np.arange(n_cfg), (3,) * len(free_links))).T - 1
        E = np.zeros((len(ou), n_cfg, lat.n_links), dtype=np.int8)
        E[:, :, free_links] = cfg
        sigma = (+1, -1)  # rung leaves the bottom site, enters the top site
        for i in range(L - 1):
            for a in range(2):
                s = lat.site(i, a)
                rhs = q[:, s][:, None] - sigma[a] * E[:, :, lat.rung(i)].astype(np.int64)
                if i > 0 or lat.periodic:
                    rhs += E[:, :, lat.leg((i - 1) % L, a)]
                E[:, :, lat.leg(i, a)] = wrap(rhs)
        rhs = q[:, lat.site(L - 1, 0), None] + E[:, :, lat.leg(L - 2, 0)]
        if lat.periodic:
            rhs -= E[:, :, lat.leg(L - 1, 0)]
        E[:, :, lat.rung(L - 1)] = wrap(rhs)
        self.occ_u = np.repeat(ou, n_cfg)
        self.occ_d = np.repeat(od, n_cfg)
        self.E = E.reshape(-1, lat.n_links)

        self.keys = self._encode(self.occ_u, self.occ_d, self.E)
        order = np.argsort(self.keys)
        self.keys = self.keys[order]
        self.occ_u, self.occ_d, self.E = self.occ_u[order], self.occ_d[order], self.E[order]
        self.dim = len(self.keys)

        # diagonal densities
        self.nu = ((self.occ_u[:, None] & bits) > 0).astype(np.int8)
        self.nd = ((self.occ_d[:, None] & bits) > 0).astype(np.int8)
        self.qu = self.nu - bg[None, :]
        self.qd = self.nd - bg[None, :]
        self.q = self.qu + self.qd
        D = lat.divergence_matrix()
        self.divE = self.E.astype(np.int64) @ D.T + self.external_flux
        num = self.q - self.divE
        assert np.all(num % 3 == 0), "Gauss law violated in basis"
        self.btilde = (num // 3).astype(np.int8)

    # ------------------------------------------------------------------
    def _encode(self, ou, od, E):
        ns = self.lat.n_sites
        pw = (3 ** np.arange(self.lat.n_links, dtype=np.int64))
        code = (E.astype(np.int64) + 1) @ pw
        return ou | (od << ns) | (code << (2 * ns))

    def _lookup(self, keys):
        idx = np.searchsorted(self.keys, keys)
        idx_c = np.minimum(idx, self.dim - 1)
        found = self.keys[idx_c] == keys
        assert np.all(found), "operator left the gauge-invariant sector"
        return idx_c

    # ------------------------------------------------------------------
    def hamiltonian(self, p: Params, *, baryon_phase: float = 0.) -> sp.csr_matrix:
        """Uniform longitudinal twist per rung. A left hop gets exp(+i phase/3)."""
        if baryon_phase and not self.lat.periodic:
            raise ValueError("baryon twist requires periodic boundaries")
        lat = self.lat
        dim = self.dim
        rows, cols, vals = [], [], []

        # hopping: c^dag_src U_l c_dst  (h.c. added at the end)
        for l in range(lat.n_links):
            s, s2 = lat.link_src[l], lat.link_dst[l]
            lo, hi = min(s, s2), max(s, s2)
            between = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
            for flav in (0, 1):
                occ = self.occ_u if flav == 0 else self.occ_d
                mask = ((occ >> s2) & 1 == 1) & ((occ >> s) & 1 == 0)
                if not np.any(mask):
                    continue
                idx = np.nonzero(mask)[0]
                new = occ[idx] ^ (1 << s) ^ (1 << s2)
                sign = 1 - 2 * (_popcount(occ[idx] & between) % 2)
                Enew = self.E[idx].copy()
                Enew[:, l] = wrap(Enew[:, l].astype(np.int64) + 1)
                if flav == 0:
                    keys = self._encode(new, self.occ_d[idx], Enew)
                else:
                    keys = self._encode(self.occ_u[idx], new, Enew)
                rows.append(self._lookup(keys))
                cols.append(idx)
                value = -p.t * lat.link_eta[l] * sign.astype(float)
                value = value * np.where(self.E[idx, l] == 1, p.wrap_hop, 1.)
                if baryon_phase and l < 2 * lat.L:
                    value = value * np.exp(1j * baryon_phase / 3)
                vals.append(value)

        # plaquettes: U_p (h.c. added at the end)
        if p.gB != 0.0:
            for plaq in lat.plaquettes:
                Enew = self.E.astype(np.int64).copy()
                value = np.full(dim, -p.gB, dtype=float)
                for l, d in plaq:
                    value *= np.where(Enew[:, l] == d, p.wrap_plaq, 1.)
                    Enew[:, l] = wrap(Enew[:, l] + d)
                keys = self._encode(self.occ_u, self.occ_d, Enew.astype(np.int8))
                rows.append(self._lookup(keys))
                cols.append(np.arange(dim))
                vals.append(value)

        off = sp.csr_matrix((dim, dim))
        if vals:
            off = sp.csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim)
            )
        diag = (
            p.m * ((self.nu + self.nd).astype(float) @ lat.eps.astype(float))
            + p.gE * np.abs(self.E).sum(axis=1)
            + p.U_dq * (self.qu.astype(float) * self.qd).sum(axis=1)
        )
        if len(p.v):
            diag = diag + self.q.astype(float) @ np.asarray(p.v, dtype=float)
        if len(p.v3):
            diag = diag + (self.qu - self.qd) / 2 @ np.asarray(p.v3, dtype=float)
        return (off + off.T.conj() + sp.diags(diag)).tocsr()

    def _translation_two_rungs(self):
        """Basis permutation and fermionic signs for translation by +2 rungs."""
        ns = self.lat.n_sites
        shift = 4
        mask = (1 << ns) - 1
        wrap_u = self.occ_u >> (ns - shift)
        wrap_d = self.occ_d >> (ns - shift)
        n_u, n_d = _popcount(wrap_u), _popcount(wrap_d)
        swaps = n_u * (self.N_u - n_u) + n_d * (self.N_d - n_d)
        signs = 1 - 2 * (swaps % 2)
        ou = ((self.occ_u << shift) & mask) | wrap_u
        od = ((self.occ_d << shift) & mask) | wrap_d
        electric = np.roll(self.E.reshape(-1, 3, self.lat.L), 2, axis=2).reshape(self.E.shape)
        return self._lookup(self._encode(ou, od, electric)), signs

    def momentum_basis(self, momentum_index: int) -> sp.csc_matrix:
        """Orthonormal basis with translation eigenvalue exp(-2 i k).

        k = 2 pi * momentum_index / L per rung, defined modulo pi.
        Columns are expressed in the gauge-invariant occupation basis.
        """
        L = self.lat.L
        if not self.lat.periodic or not 0 <= momentum_index < L // 2:
            raise ValueError("momentum_index requires periodic boundaries and 0 <= index < L/2")
        perm, signs = self._translation_two_rungs()
        phase = np.exp(4j * np.pi * momentum_index / L)
        if 4 * momentum_index % L == 0:
            phase = float(phase.real)
        visited = np.zeros(self.dim, dtype=bool)
        rows, cols, values = [], [], []
        n_basis = 0
        for first in range(self.dim):
            if visited[first]:
                continue
            orbit, weights = [], []
            idx, weight = first, 1.0
            while not visited[idx]:
                visited[idx] = True
                orbit.append(idx)
                weights.append(weight)
                weight *= phase * signs[idx]
                idx = perm[idx]
            if abs(weight - 1) < 1e-10:
                rows.extend(orbit)
                cols.extend([n_basis] * len(orbit))
                values.extend(np.asarray(weights) / np.sqrt(len(orbit)))
                n_basis += 1
        return sp.csc_matrix((values, (rows, cols)), shape=(self.dim, n_basis))

    def lowest(self, p: Params, k: int = 1, *, momentum_index: int | None = None):
        """Lowest energies and full-basis eigenvectors, optionally at fixed momentum."""
        basis = None
        if momentum_index is not None:
            if any(len(v) and not np.array_equal(v, np.roll(v, 4)) for v in (p.v, p.v3)):
                raise ValueError("the potential breaks translation by two rungs")
            basis = self.momentum_basis(momentum_index)
            if basis.shape[1] == 0:
                raise ValueError("there are no states at the requested momentum")

        H = self.hamiltonian(p)
        if basis is not None:
            H = (basis.getH() @ H @ basis).tocsr()
        if H.shape[0] <= 400 or k >= H.shape[0] - 1:
            w, v = np.linalg.eigh(H.toarray())
            w, v = w[:k], v[:, :k]
        else:
            w, v = spla.eigsh(H, k=k, which="SA", tol=1e-10)
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        return w, basis @ v if basis is not None else v

    # ------------------------------------------------------------------
    def profiles(self, psi: np.ndarray) -> dict:
        """Site-resolved expectation values in state psi (shape (dim,))."""
        prob = np.abs(psi) ** 2
        out = {
            "b_naive": prob @ self.q / 3.0,
            "b_tilde": prob @ self.btilde.astype(float),
            "i3": prob @ (self.qu - self.qd) / 2.0,
            "Q": prob @ (2 * self.qu - self.qd) / 3.0,
            "E": prob @ self.E.astype(float),
            "absE": prob @ np.abs(self.E).astype(float),
        }
        # P(btilde_s = k) for k = -1, 0, 1
        out["P_btilde"] = {k: prob @ (self.btilde == k).astype(float) for k in (-1, 0, 1)}
        return out


def baryon_sector(lat: Ladder, flavors: str = "uud") -> Sector:
    """Sector with net quark content `flavors` on top of the staggered vacuum."""
    nv = int(np.sum(lat.eps == -1))
    return Sector(lat, nv + flavors.count("u"), nv + flavors.count("d"))
