"""Moving baryon wave packets: momentum boost, energies and TDVP time evolution.

boost(psi, model, k): psi -> exp(i k sum_s (x_s - x0) btilde_s) psi, x_s = rung
index.  The operator is diagonal (gauge invariant) and gives a baryon localised
around X the phase exp(i k (X - x0)). The phase gradient k is an input
parameter. The actual momentum distribution depends on the state.
"""
from __future__ import annotations

import numpy as np
import tenpy.linalg.np_conserved as npc
from tenpy.algorithms.tdvp import TwoSiteTDVPEngine
from tenpy.networks.mps import MPS

from .dmrg import Z3LadderModel


def boost(psi: MPS, model: Z3LadderModel, k: float, x0: float | None = None, kind: str = "btilde") -> MPS:
    """kind = "btilde": exp(i k sum_s (x_s - x0) btilde_s)  (default; integer charge, period 2 pi in k)
       kind = "q":      exp(i k sum_s (x_s - x0) q_s / 3)

    btilde_s = (q_s - (div E)_s)/3, so the btilde boost is a product of the
    q-phase on fermion sites and exp(i k (x_dst - x_src) E_l / 3) on links.  A
    mesonic vacuum fluctuation (quark, string, antiquark) has btilde = 0 at
    every site and is left untouched, unlike with the q boost. Vacuum
    configurations with nonzero improved dipole moment can still respond.
    """
    lat, lm = model.ladder, model.lm
    if x0 is None:
        x0 = (lat.L - 1) / 2
    phi = psi.copy()
    for s in range(lat.n_sites):
        kk = int(lm.f_idx[s])
        site = phi.sites[kk]
        phase = np.exp(1j * k * (s // 2 - x0) * site.state_qdiag / 3.0)
        phi.apply_local_op(kk, npc.diag(phase, site.leg, dtype=np.complex128, labels=["p", "p*"]), unitary=True)
    if kind == "btilde":
        for l in range(lat.n_links):
            dx = lat.link_dst[l] // 2 - lat.link_src[l] // 2
            if dx == 0:
                continue
            kk = int(lm.l_idx[l])
            site = phi.sites[kk]
            phase = np.exp(1j * k * dx * np.array([-1.0, 0.0, 1.0]) / 3.0)
            phi.apply_local_op(kk, npc.diag(phase, site.leg, dtype=np.complex128, labels=["p", "p*"]), unitary=True)
    elif kind != "q":
        raise ValueError(kind)
    return phi


def energy(psi: MPS, model: Z3LadderModel) -> float:
    return float(np.real(model.H_MPO.expectation_value(psi)))


def rung(arr, L):
    return np.asarray(arr).reshape(L, 2).sum(axis=1)


def evolve(psi: MPS, model: Z3LadderModel, t_max: float, dt: float, chi: int, every: float,
           svd_min: float = 1e-10, callback=None):
    """Two-site TDVP.  Calls callback(t, psi) at t = 0, every, 2*every, ... <= t_max."""
    psi = psi.copy()
    n_per = max(1, int(round(every / dt)))
    opts = {
        "dt": dt,
        "N_steps": n_per,
        "trunc_params": {"chi_max": chi, "svd_min": svd_min},
        "max_N_sites_per_ring": 10**6,
        "lanczos_params": {"N_max": 30, "E_tol": 1e-12},
    }
    eng = TwoSiteTDVPEngine(psi, model, opts)
    t = 0.0
    if callback:
        callback(t, psi, eng)
    while t + 1e-9 < t_max:
        eng.run()
        t = float(np.real(eng.evolved_time))
        if callback:
            callback(t, psi, eng)
    return psi
