"""Momentum resolution of periodic-ladder DMRG states.

On the periodic ladder (``Ladder(L, periodic=True)``) every rung occupies the
same five MPS positions F(i,0), F(i,1), R(i), Lg(i,0), Lg(i,1), so the
translation by two rungs (the smallest translation compatible with the
staggering and with eta_y = (-1)^i) is a cyclic shift of the MPS by ten
positions.  Electric fields are unchanged; fermions moved across the end of
the Jordan-Wigner order pick up the sign (-1)^{n_block (N - n_block)}.

``translation_matrix`` evaluates <a|T|b> exactly (no truncation) by
contracting the bra chain against the cyclically shifted ket chain while
carrying the cut bond of the ket as an open index.  The cost is O(chi^4 d)
per site.  The convention matches ``Sector._translation_two_rungs`` in
``ed.py``: eigenvalue exp(-2ik) for lattice momentum k per rung.

``band_from_states`` resolves momentum in a translation-invariant span.
Energy resolution still depends on the accuracy of the input states and
Hamiltonian matrix elements.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as la

PER_RUNG = 5


def _dense_B(psi) -> list[np.ndarray]:
    """Right-canonical tensors (vL, p, vR) with the norm absorbed in site 0."""
    out = [psi.get_B(i, "Th" if i == 0 else "B").transpose(["vL", "p", "vR"]).to_ndarray()
           for i in range(psi.L)]
    out[0] = out[0] * psi.norm
    return out


def _parities(model) -> list[np.ndarray | None]:
    lm = model.lm
    sites = model.lat.mps_sites()
    return [np.asarray((-1.0) ** sites[k].JW_exponent) if lm.kind[k] == "F" else None
            for k in range(lm.N)]


def _n_fermions(model, psi) -> int:
    lm = model.lm
    tot = 0.0
    for k in range(lm.N):
        if lm.kind[k] == "F":
            tot += psi.expectation_value("Ntot", sites=[k])[0].real
    return int(round(tot))


def translation_overlap(bra_B, ket_B, shift: int, ket_parity) -> complex:
    """<bra| T |ket>, ket shifted cyclically by `shift` MPS positions.

    ket_parity: list of per-position diagonal sign vectors (or None) applied to
    the ket at the positions that wrap around the end of the chain.
    """
    N = len(bra_B)
    j0 = (N - shift) % N
    chi_a = ket_B[j0].shape[0]
    # C[a, k, b]: a = open ket bond at the cut, k = running ket bond, b = running bra bond
    C = np.eye(chi_a, dtype=complex).reshape(chi_a, chi_a, 1)
    for i in range(N):
        j = (i - shift) % N
        K = ket_B[j]
        if ket_parity[j] is not None:
            K = K * ket_parity[j][None, :, None]
        Bc = bra_B[i].conj()
        C = np.tensordot(C, K, axes=([1], [0]))          # a, b, p, k'
        C = np.tensordot(C, Bc, axes=([1, 2], [0, 1]))   # a, k', b'
    return complex(np.trace(C[:, :, 0]))


def translation_matrix(states, model, rungs: int = 2) -> np.ndarray:
    """M[a, b] = <a| T_rungs |b> for MPS on the periodic ladder (exact contraction)."""
    if not model.ladder.periodic:
        raise ValueError("translation needs a periodic ladder")
    if rungs % 2:
        raise ValueError("only even translations commute with the staggered Hamiltonian")
    states = list(states)
    if not states or any(s.L != model.lm.N or not s.finite for s in states):
        raise ValueError("expected a nonempty list of finite MPS on the periodic ladder")
    shift = PER_RUNG * (rungs % model.ladder.L)
    Bs = [_dense_B(s) for s in states]
    N = model.lm.N
    par = _parities(model)
    # moving the last `shift` positions to the front: sign (-1)^{n_b (N_f - n_b)} = (-1)^{n_b (N_f - 1)}
    n = len(states)
    M = np.zeros((n, n), dtype=complex)
    for b, state in enumerate(states):
        even = _n_fermions(model, state) % 2 == 0
        ket_parity = [par[j] if even and j >= N - shift else None for j in range(N)]
        for a in range(n):
            M[a, b] = translation_overlap(Bs[a], Bs[b], shift, ket_parity)
    return M


def band_from_states(energies, states, model, H_offdiag=None, *, tol=1e-8):
    """Translation eigen-decomposition inside span{states}.

    Returns momentum |k| and Ritz energies for a closed span. For a leaky span
    returns only eigenvalue diagnostics and no momentum or energy assignment.
    H_offdiag, when supplied, is the full Hamiltonian matrix in the input basis.
    """
    states = list(states)
    M = translation_matrix(states, model)
    G = np.array([[s.overlap(t) for t in states] for s in states])
    Hm = np.diag(energies).astype(complex) if H_offdiag is None else np.asarray(H_offdiag, dtype=complex)
    if Hm.shape != G.shape or not np.allclose(Hm, Hm.conj().T, atol=tol, rtol=0):
        raise ValueError("expected a Hermitian Hamiltonian matrix for the input states")
    w, V = la.eigh(G)
    if w[0] <= tol * w[-1]:
        raise ValueError("the input MPS are linearly dependent")
    X = V / np.sqrt(w)
    Mo, Ho = X.conj().T @ M @ X, X.conj().T @ Hm @ X
    unitarity = float(np.max(np.abs(Mo.conj().T @ Mo - np.eye(len(states)))))
    diagnostics = {"gram_offdiag": float(np.max(np.abs(G - np.diag(np.diag(G))))),
                   "unitarity_err": unitarity}
    if unitarity > tol:
        return [{"lambda": complex(lam), "abs_lambda": float(abs(lam)), "k": None,
                 "E": None, "weights": None} for lam in la.eigvals(Mo)], diagnostics

    T, R = la.schur(Mo, output="complex")
    phases = np.exp(-4j * np.pi * np.arange(model.ladder.L // 2) / model.ladder.L)
    sectors = np.argmin(np.abs(T.diagonal()[:, None] - phases[None, :]), axis=1)
    band = []
    for j in np.unique(sectors):
        block = R[:, sectors == j]
        levels, modes = la.eigh(block.conj().T @ Ho @ block)
        kabs = 2 * np.pi * min(j, len(phases) - j) / model.ladder.L
        for E, v in zip(levels, (X @ block @ modes).T):
            band.append({"lambda": complex(phases[j]), "abs_lambda": 1.0, "k": float(kabs),
                         "E": float(E), "weights": (np.abs(v) ** 2).tolist()})
    return sorted(band, key=lambda r: (r["k"], r["E"])), diagnostics
