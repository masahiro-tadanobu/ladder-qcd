"""DMRG for the Z3 ladder (same Hamiltonian and conventions as `ed.py`).

MPS ordering per rung i:  F(i,0), F(i,1), R(i), Lg(i,0), Lg(i,1)
(the last rung has leg links only with periodic boundaries). F = fermion site with modes (u, d),
R = rung link, Lg = leg link to the right.

Gauge invariance is imposed *exactly* through conserved charges: besides
N_u and N_d (U(1)), every lattice site s carries its own Z3 charge
    G_s = (div E)_s - q_s   (mod 3),
contributed by the fermion site (-q_s) and by the incident links (+E on the
source, -E on the target).  Every term of H is neutral, so working in the
sector with all G_s = 0 is the Gauss-law sector.

Fermions: on-site mode order u then d, a_u = a x 1, a_d = Z x a, site parity
P = Z x Z.  For s < s' (MPS order),  c^dag_s c_s'  ->  (a^dag_s P_s) [P ...] a_s'.
"""
from __future__ import annotations

import itertools

import numpy as np
from tenpy.algorithms import dmrg
from tenpy.linalg.charges import ChargeInfo, LegCharge
from tenpy.models.lattice import TrivialLattice
from tenpy.models.model import CouplingModel, MPOModel
from tenpy.networks.mps import MPS
from tenpy.networks.site import Site

from .ed import Params, wrap
from .lattice import Ladder

_a = np.array([[0.0, 1.0], [0.0, 0.0]])
_Z = np.diag([1.0, -1.0])
_I = np.eye(2)


def _pqname(qv: int) -> str:
    return f"Pq{'m' if qv < 0 else 'p'}{abs(qv)}"


class LadderMPS:
    """Bookkeeping: MPS indices of fermion sites and links."""

    def __init__(self, lat: Ladder):
        self.lat = lat
        L = lat.L
        self.f_idx = np.zeros(lat.n_sites, dtype=int)
        self.l_idx = np.zeros(lat.n_links, dtype=int)
        self.kind = []  # 'F' or 'L'
        k = 0
        for i in range(L):
            for a in range(2):
                self.f_idx[lat.site(i, a)] = k
                self.kind.append("F")
                k += 1
            self.l_idx[lat.rung(i)] = k
            self.kind.append("L")
            k += 1
            if i < lat.n_leg_links:
                for a in range(2):
                    self.l_idx[lat.leg(i, a)] = k
                    self.kind.append("L")
                    k += 1
        self.N = k
        # link index at each MPS position (or -1), site index at each MPS position (or -1)
        self.mps_link = -np.ones(k, dtype=int)
        self.mps_site = -np.ones(k, dtype=int)
        self.mps_link[self.l_idx] = np.arange(lat.n_links)
        self.mps_site[self.f_idx] = np.arange(lat.n_sites)


def make_sites(lat: Ladder, lm: LadderMPS, p: Params = Params()):
    ns = lat.n_sites
    names = ["N_u", "N_d"] + [f"G{s}" for s in range(ns)]
    chinfo = ChargeInfo([1, 1] + [3] * ns, names)
    bg = (1 - lat.eps) // 2
    sites = []
    for k in range(lm.N):
        if lm.kind[k] == "F":
            s = lm.mps_site[k]
            qflat = []
            for nu in (0, 1):
                for nd in (0, 1):
                    ch = np.zeros(2 + ns, dtype=int)
                    ch[0], ch[1] = nu, nd
                    ch[2 + s] = (-(nu + nd - 2 * bg[s])) % 3
                    qflat.append(ch)
            leg = LegCharge.from_qflat(chinfo, qflat)
            au, ad, P = np.kron(_a, _I), np.kron(_Z, _a), np.kron(_Z, _Z)
            site = Site(leg, ["0", "u", "d", "ud"], sort_charge=False, JW=P)
            nu_op, nd_op = au.T @ au, ad.T @ ad
            for f, af in (("u", au), ("d", ad)):
                site.add_op(f"Cd{f}P", af.T @ P, need_JW=True)
                site.add_op(f"PC{f}", P @ af, need_JW=True)
                site.add_op(f"C{f}", af, need_JW=True)
                site.add_op(f"Cd{f}", af.T, need_JW=True)
            site.add_op("Nu", nu_op)
            site.add_op("Nd", nd_op)
            site.add_op("Ntot", nu_op + nd_op)
            site.add_op("q", nu_op + nd_op - 2 * bg[s] * np.eye(4))
            site.add_op("QuQd", (nu_op - bg[s] * np.eye(4)) @ (nd_op - bg[s] * np.eye(4)))
            site.add_op("Qem", (2 * (nu_op - bg[s] * np.eye(4)) - (nd_op - bg[s] * np.eye(4))) / 3)
            site.add_op("I3", (nu_op - nd_op) / 2)
            qdiag = np.diag(nu_op + nd_op) - 2 * bg[s]
            for qv in range(-2, 3):
                if np.any(qdiag == qv):
                    site.add_op(_pqname(qv), np.diag((qdiag == qv).astype(float)))
            site.state_qdiag = qdiag
            sites.append(site)
        else:
            l = lm.mps_link[k]
            src, dst = lat.link_src[l], lat.link_dst[l]
            qflat = []
            for e in (-1, 0, 1):
                ch = np.zeros(2 + ns, dtype=int)
                ch[2 + src] = e % 3
                ch[2 + dst] = (-e) % 3
                qflat.append(ch)
            leg = LegCharge.from_qflat(chinfo, qflat)
            site = Site(leg, ["-1", "0", "+1"], sort_charge=False)
            U = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)  # E -> wrap(E+1)
            site.add_op("U", U, hc="Ud")
            site.add_op("Ud", U.T, hc="U")
            wrapped = np.zeros((3, 3))
            wrapped[0, 2] = 1.  # +1 -> -1
            site.add_op("Uw", wrapped, hc="Uwd")
            site.add_op("Uwd", wrapped.T, hc="Uw")
            site.add_op("U0", U - wrapped, hc="U0d")
            site.add_op("U0d", (U - wrapped).T, hc="U0")
            for name, factor in (("Uh", p.wrap_hop), ("Up", p.wrap_plaq)):
                op = U + (factor - 1.) * wrapped
                site.add_op(name, op, hc=name + "d")
                site.add_op(name + "d", op.T, hc=name)
            site.add_op("E", np.diag([-1.0, 0.0, 1.0]))
            site.add_op("absE", np.diag([1.0, 0.0, 1.0]))
            sites.append(site)
    return sites


class Z3LadderModel(CouplingModel, MPOModel):
    def __init__(self, lat: Ladder, p: Params, *, _energy_shift=0.0):
        self.ladder, self.params = lat, p
        self.lm = lm = LadderMPS(lat)
        sites = make_sites(lat, lm, p)
        tl = TrivialLattice(sites, bc_MPS="finite", bc="open")
        CouplingModel.__init__(self, tl)
        # Without a control both terms use the plain "U", which keeps the MPO small.
        hop, flip = ("U" if x == 1. else name for x, name in ((p.wrap_hop, "Uh"), (p.wrap_plaq, "Up")))
        if _energy_shift:
            self.add_onsite_term(_energy_shift, 0, "Id")
        for l in range(lat.n_links):
            i_s, i_l, i_d = lm.f_idx[lat.link_src[l]], lm.l_idx[l], lm.f_idx[lat.link_dst[l]]
            amp = -p.t * lat.link_eta[l]
            for f in ("u", "d"):
                pos = [i_s, i_l, i_d]
                # The parity operator belongs to the earlier fermion endpoint,
                # including for a longitudinal link that wraps across the cut.
                if i_s < i_d:
                    term = {i_s: f"Cd{f}P", i_l: hop, i_d: f"C{f}"}
                    hc = {i_s: f"PC{f}", i_l: hop + "d", i_d: f"Cd{f}"}
                else:
                    term = {i_s: f"Cd{f}", i_l: hop, i_d: f"PC{f}"}
                    hc = {i_s: f"C{f}", i_l: hop + "d", i_d: f"Cd{f}P"}
                order = sorted(pos)
                # JW between the two fermion operators, Id elsewhere
                strings = []
                for a_, b_ in zip(order[:-1], order[1:]):
                    inside = (min(i_s, i_d) <= a_) and (b_ <= max(i_s, i_d))
                    strings.append("JW" if inside else "Id")
                self.add_multi_coupling_term(amp, order, [term[k] for k in order], strings)
                self.add_multi_coupling_term(amp, order, [hc[k] for k in order], strings)

        for s in range(lat.n_sites):
            k = lm.f_idx[s]
            self.add_onsite_term(p.m * lat.eps[s], k, "Ntot")
            if p.U_dq != 0.0:
                self.add_onsite_term(p.U_dq, k, "QuQd")
            if len(p.v) and p.v[s] != 0.0:
                self.add_onsite_term(p.v[s], k, "q")
            if len(p.v3) and p.v3[s] != 0.0:
                self.add_onsite_term(p.v3[s], k, "I3")
        for l in range(lat.n_links):
            self.add_onsite_term(p.gE, lm.l_idx[l], "absE")
        if p.gB != 0.0:
            for plaq in lat.plaquettes:
                ops = sorted((lm.l_idx[l], flip if d == 1 else flip + "d") for l, d in plaq)
                ops_hc = [(k, flip + "d" if o == flip else flip) for k, o in ops]
                self.add_multi_coupling_term(-p.gB, [k for k, _ in ops], [o for _, o in ops], ["Id"] * 3)
                self.add_multi_coupling_term(-p.gB, [k for k, _ in ops_hc], [o for _, o in ops_hc], ["Id"] * 3)
        MPOModel.__init__(self, tl, self.calc_H_MPO())

    # ------------------------------------------------------------------
    def product_state(self, quarks: dict[int, str], *, electric=None) -> MPS:
        """Staggered vacuum plus extra quarks {site: 'u' | 'd' | 'ud'} on quark sites,
        with electric fields fixed by the Gauss law. The initial field is
        zero on the wrap links and on all rungs except the last unless supplied."""
        lat, lm = self.ladder, self.lm
        bg = (1 - lat.eps) // 2
        nu = bg.copy()
        nd = bg.copy()
        for s, fl in quarks.items():
            assert lat.eps[s] == 1, "put extra quarks on quark sites"
            if "u" in fl:
                nu[s] = 1
            if "d" in fl:
                nd[s] = 1
        q = nu + nd - 2 * bg
        assert q.sum() % 3 == 0
        E = np.zeros(lat.n_links, dtype=int)
        L = lat.L
        sigma = (+1, -1)
        for i in range(L):
            if i == L - 1:
                s0 = lat.site(i, 0)
                inflow = E[lat.leg(i - 1, 0)] if i > 0 else 0
                E[lat.rung(i)] = wrap(q[s0] + inflow)  # Gauss at bottom; top follows
            for a in range(2):
                s = lat.site(i, a)
                if i < L - 1:
                    rhs = q[s] - sigma[a] * E[lat.rung(i)] + (E[lat.leg(i - 1, a)] if i > 0 else 0)
                    E[lat.leg(i, a)] = wrap(rhs)
        if electric is not None:
            E = np.asarray(electric)
            if E.shape != (lat.n_links,) or not np.isin(E, (-1, 0, 1)).all():
                raise ValueError("invalid electric field")
            E = E.astype(int)
        D = lat.divergence_matrix()
        if np.any((D @ E - q) % 3):
            raise ValueError("initial state violates Gauss law")
        p_state = []
        for k in range(lm.N):
            if lm.kind[k] == "F":
                s = lm.mps_site[k]
                p_state.append(2 * nu[s] + nd[s])
            else:
                p_state.append(E[lm.mps_link[k]] + 1)
        return MPS.from_product_state(self.lat.mps_sites(), p_state, bc="finite")

    def ground_state(self, quarks, chi_max=200, max_sweeps=40, verbose=False, psi0=None, max_E_err=1e-10,
                     orthogonal_to=None):
        psi = psi0 if psi0 is not None else self.product_state(quarks)
        chis = [c for c in (32, 64, 128, 256, 512) if c < chi_max] + [chi_max]
        params = {
            "mixer": True,
            "mixer_params": {"amplitude": 1e-4, "decay": 1.5, "disable_after": 12},
            "trunc_params": {"chi_max": chi_max, "svd_min": 1e-10},
            "chi_list": {2 * n: c for n, c in enumerate(chis)},
            "max_E_err": max_E_err,
            "max_N_sites_per_ring": 10**6,
            "max_sweeps": max_sweeps,
            "min_sweeps": 2 * len(chis) + 4,
        }
        model, shift = self, 0.0
        if orthogonal_to:
            # The projector in TeNPy assigns zero energy to excluded states.
            # Shift the whole physical spectrum below zero before projecting.
            lat, p = self.ladder, self.params
            shift = -(1 + (4 * abs(p.t) + abs(p.gE)) * lat.n_links
                      + (2 * abs(p.m) + abs(p.U_dq)) * lat.n_sites
                      + 2 * abs(p.gB) * len(lat.plaquettes) + 2 * sum(abs(v) for v in p.v)
                      + sum(abs(v) for v in p.v3))
            model = Z3LadderModel(lat, p, _energy_shift=shift)
        eng = dmrg.TwoSiteDMRGEngine(psi, model, params, orthogonal_to=orthogonal_to or None)
        E0, psi = eng.run()
        st = eng.sweep_stats
        self.diagnostics = {
            "n_sweeps": len(st["E"]),
            "E_last_sweeps": [float(x - shift) for x in st["E"][-3:]],
            "max_trunc_err_last": float(st["max_trunc_err"][-1]),
            "max_chi": int(max(psi.chi)),
            "chi_saturated": bool(max(psi.chi) >= chi_max),
            "norm_err": float(np.max(psi.norm_test())),
            "S_max": float(np.max(psi.entanglement_entropy())),
        }
        if orthogonal_to and any(abs(psi.overlap(state)) > 1e-6 for state in orthogonal_to):
            raise RuntimeError("excited-state DMRG did not converge to an orthogonal state")
        return E0 - shift, psi

    def lowest_states(self, quarks, n, chi_max=200, max_sweeps=40, max_E_err=1e-10, callback=None):
        """Variational low-energy states, targeting orthogonality to earlier states."""
        found, energies, diags = [], [], []
        for j in range(n):
            psi0 = self.product_state(quarks)
            if j:  # break the symmetry of the product state so the projected problem is not stuck
                psi0.perturb({"N_steps": 4, "trunc_params": {"chi_max": 16}}, close_1=True, canonicalize=True)
            E, psi = self.ground_state(quarks, chi_max=chi_max, max_sweeps=max_sweeps, psi0=psi0,
                                       max_E_err=max_E_err, orthogonal_to=list(found))
            found.append(psi)
            energies.append(float(E))
            diags.append(dict(self.diagnostics))
            if callback:
                callback(j, E, psi, self.diagnostics)
        return np.array(energies), found, diags

    # ------------------------------------------------------------------
    def densities(self, psi: MPS) -> dict:
        """Site-resolved densities that are linear in local operators (cheap)."""
        lat, lm = self.ladder, self.lm
        q = np.real(psi.expectation_value("q", [int(k) for k in lm.f_idx]))
        E = np.real(psi.expectation_value("E", [int(k) for k in lm.l_idx]))
        D = lat.divergence_matrix()
        return {
            "b_naive": q / 3.0,
            "b_tilde": (q - D @ E) / 3.0,
            "i3": np.real(psi.expectation_value("I3", [int(k) for k in lm.f_idx])),
            "Q": np.real(psi.expectation_value("Qem", [int(k) for k in lm.f_idx])),
            "E": E,
        }

    def profiles(self, psi: MPS) -> dict:
        """Linear densities plus P(btilde_s = +1) and P(btilde_s = +1 and q_s = k)."""
        out = self.densities(psi)
        out["P_junction"], out["P_jun_on_q"] = self._junction_probs(psi)
        return out

    def _junction_probs(self, psi: MPS):
        """P(btilde_s = 1 [and q_s = k]) by summing diagonal projectors over local configurations."""
        lat, lm = self.ladder, self.lm
        D = lat.divergence_matrix()
        Pj = np.zeros(lat.n_sites)
        Pjq = {k: np.zeros(lat.n_sites) for k in (2, 1, 0)}
        projE = {-1: "Pm", 0: "P0", 1: "Pp"}
        for site in psi.sites:
            if "E" in site.opnames and "Pm" not in site.opnames:
                site.add_op("Pm", np.diag([1.0, 0, 0]))
                site.add_op("P0", np.diag([0, 1.0, 0]))
                site.add_op("Pp", np.diag([0, 0, 1.0]))
        for s in range(lat.n_sites):
            links = np.nonzero(D[s])[0]
            signs = D[s, links]
            pos = [lm.f_idx[s]] + [lm.l_idx[l] for l in links]
            i0, i1 = min(pos), max(pos)
            for qv in range(-2, 3):
                if _pqname(qv) not in psi.sites[lm.f_idx[s]].opnames:
                    continue
                for es in itertools.product((-1, 0, 1), repeat=len(links)):
                    if qv - int(np.dot(signs, es)) != 3:
                        continue
                    ops = ["Id"] * (i1 - i0 + 1)
                    ops[lm.f_idx[s] - i0] = _pqname(qv)
                    for l, e in zip(links, es):
                        ops[lm.l_idx[l] - i0] = projE[e]
                    val = float(np.real(psi.expectation_value_multi_sites(ops, i0)))
                    Pj[s] += val
                    if qv in Pjq:
                        Pjq[qv][s] += val
        return Pj, Pjq
