"""TEBD for the open Z3 ladder with one tensor per rung and the Gauss law solved.

H couples nearest rungs only (leg hops, plaquettes), so a two-rung gate is an
exact exponential. There is no tangent-space projection: one- and two-site
TDVP on the link/site MPS of `dmrg.py` cannot move out of a product state,
because a gauge-invariant hop changes three tensors at once.

A bond index between rungs i-1 and i lies in a sector (u, d, e0, e1): net
flavour numbers of rungs 0..i-1 (Dirac sea subtracted) and the electric labels
of the two leg links through the cut. A rung state is
(nu0, nd0, nu1, nd1, R). The outgoing labels follow from the Gauss law, so a
rung tensor is a dict {(left sector, rung state): matrix}. The mode order is
site by site, u before d, as in `dmrg.py`.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import itertools
import os
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.linalg as la

from .ed import Params
from .lattice import Ladder

RUNG = [(a, b, c, d, r) for a, b, c, d in itertools.product((0, 1), repeat=4) for r in (-1, 0, 1)]
RINDEX = {s: k for k, s in enumerate(RUNG)}
VACUUM = (0, 0, 0, 0)


def _w(x):
    return (x + 1) % 3 - 1


def background(i, a):
    return (i + a) % 2


def advance(i, sec, s):
    """Right sector after rung i in state s."""
    return _advance(i % 2, sec, s)


def _kernel():
    """Compile _gate.c once per source hash into __pycache__."""
    src = Path(__file__).with_name("_gate.c")
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    lib = src.parent / "__pycache__" / f"_gate_{tag}.so"
    if not lib.exists():
        lib.parent.mkdir(exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True)
        tmp.replace(lib)
    fn = ctypes.CDLL(str(lib)).gate
    fn.restype = None
    return fn


@functools.lru_cache(maxsize=None)
def retreat(i2, r, s):
    """Left sector of a rung of parity i2 with right sector r and state s."""
    a, b, c, f, e = RUNG[s]
    g0, g1 = background(i2, 0), background(i2, 1)
    return (r[0]-a-c+1, r[1]-b-f+1, _w(r[2]-a-b+2*g0+e), _w(r[3]-c-f+2*g1-e))


@functools.lru_cache(maxsize=None)
def _advance(i, sec, s):
    u, d, e0, e1 = sec
    a, b, c, f, r = RUNG[s]
    g0, g1 = background(i, 0), background(i, 1)
    return (u + a + c - 1, d + b + f - 1, _w(a + b - 2*g0 + e0 - r), _w(c + f - 2*g1 + e1 + r))


def _site(v, s):
    return v[s] if len(v) else 0.


def local_energy(i, s, p: Params):
    """Diagonal terms of rung i."""
    a, b, c, f, r = RUNG[s]
    out = p.gE * abs(r)
    for leg, nu, nd in ((0, a, b), (1, c, f)):
        k = 2*i + leg
        g = background(i, leg)
        out += p.m * (1 - 2*g) * (nu + nd) + p.U_dq * (nu - g) * (nd - g)
        out += _site(p.v, k) * (nu + nd - 2*g) + _site(p.v3, k) * (nu - nd) / 2
    return out


def rung_hops(i, s, p: Params, mobile=(0, 1)):
    """(target, amplitude) for c+_(i,0) U c_(i,1) acting on s, for the flavours in `mobile`."""
    n, r = list(RUNG[s][:4]), RUNG[s][4]
    for f in mobile:
        if n[2+f] and not n[f]:
            m = n.copy()
            m[2+f], m[f] = 0, 1
            sign = (-1)**sum(n[f+1:2+f])
            yield (RINDEX[(*m, _w(r+1))],
                   -p.t * (-1)**i * sign * (p.wrap_hop if r == 1 else 1.))


class BondGates:
    """exp(-i dt h) for rungs (i, i+1), in blocks of fixed outer sectors.

    Flavours outside `mobile` do not hop: they act as static charges.
    """

    def __init__(self, i, L, p: Params, mobile=(0, 1)):
        self.i, self.mobile = i, mobile
        wl = 1. if i == 0 else .5
        wr = 1. if i == L-2 else .5
        self.blocks = {}  # (e0,e1) -> {(du,dd,f0,f1): (pairs, h)}
        for e in itertools.product((-1, 0, 1), repeat=2):
            groups = defaultdict(list)
            for s1 in range(48):
                mid = advance(i, (0, 0, *e), s1)
                for s2 in range(48):
                    out = advance(i+1, mid, s2)
                    if i == L-2 and out[2:] != (0, 0):
                        continue
                    groups[out].append((s1, s2))
            self.blocks[e] = {out: (pairs, self._h(i, e, pairs, p, wl, wr, mobile)) for out, pairs in groups.items()}

    @staticmethod
    def _h(i, e, pairs, p, wl, wr, mobile):
        where = {x: k for k, x in enumerate(pairs)}
        h = np.zeros((len(pairs),)*2)
        up = np.zeros_like(h)
        for (s1, s2), k in where.items():
            leg = advance(i, (0, 0, *e), s1)[2:]
            h[k, k] = (wl*local_energy(i, s1, p) + wr*local_energy(i+1, s2, p)
                       + p.gE*(abs(leg[0]) + abs(leg[1])))
            for t, amp in rung_hops(i, s1, p, mobile):
                up[where[t, s2], k] += wl*amp
            for t, amp in rung_hops(i+1, s2, p, mobile):
                up[where[s1, t], k] += wr*amp
            n = [*RUNG[s1][:4], *RUNG[s2][:4]]
            r1, r2 = RUNG[s1][4], RUNG[s2][4]
            for a in (0, 1):
                for f in mobile:
                    src, dst = 2*a + f, 4 + 2*a + f
                    if n[dst] and not n[src]:
                        m = n.copy()
                        m[dst], m[src] = 0, 1
                        sign = (-1)**sum(n[src+1:dst])
                        t = RINDEX[(*m[:4], r1)], RINDEX[(*m[4:], r2)]
                        up[where[t], k] += -p.t*sign*(p.wrap_hop if leg[a] == 1 else 1.)
            if p.gB:
                wraps = (leg[0] == 1) + (r2 == 1) + (leg[1] == -1) + (r1 == -1)
                t = RINDEX[(*n[:4], _w(r1-1))], RINDEX[(*n[4:], _w(r2+1))]
                up[where[t], k] += -p.gB * p.wrap_plaq**wraps
        return h + up + up.T

    @classmethod
    def currents(cls, i, p: Params, L, mobile=(0, 1)):
        """i[H, Btilde_left] on the cut between rungs i and i+1, split by term.

        Conventions of `pseudogauge.wrap_currents`: element i H[t,k] (D n) with
        n = (dE - delta)/3 on the two leg links, both of which leave the window.
        """
        off = replace(p, m=0., gE=0., U_dq=0., v=(), v3=())
        out = []
        for q in (replace(off, gB=0.), replace(off, t=0.)):
            blocks = {}
            for e, groups in cls(i, L, q, mobile).blocks.items():
                blocks[e] = {}
                for key, (pairs, h) in groups.items():
                    leg = np.array([advance(i, (0, 0, *e), s1)[2:] for s1, _ in pairs])
                    dE = leg[:, None] - leg[None]  # [target, source]
                    n = (dE - _w(dE))//3
                    blocks[e][key] = (pairs, 1j*h*n.sum(axis=2))
            out.append(blocks)
        return out

    def exp(self, z):
        """exp(z h). z = -i dt or -dtau."""
        out = {}
        for e, blocks in self.blocks.items():
            out[e] = {}
            for key, (pairs, h) in blocks.items():
                w, v = la.eigh(h)
                U = np.ascontiguousarray((v*np.exp(z*w)) @ v.T, dtype=complex)
                out[e][key] = (pairs, U, np.array(pairs, np.int64))
        return out


_C = None


def _apply_groups(groups, dl, dr, lin, flat, lout, new):
    global _C
    if _C is None:
        _C = _kernel()
    gl, gr = (np.array([g[k] for g in groups], np.int64) for k in (0, 1))
    n = np.array([len(g[2][0]) for g in groups], np.int64)
    pairs = np.array([g[2][2].ctypes.data for g in groups], np.uintp)
    U = np.array([g[2][1].ctypes.data for g in groups], np.uintp)
    args = [gl, gr, n, pairs, U, dl, dr, *lin[:5], flat, *lout[:5], new]
    _C(ctypes.c_int64(len(groups)), *(ctypes.c_void_p(a.ctypes.data) for a in args))


def _right_vectors(A, k, tol, rng):
    """Leading singular values and right vectors, with weight <= tol*|A|^2 left out.

    Randomized range finder with one power iteration. The rank doubles until
    the residual weight (computed from norms) passes, then a full SVD.
    """
    n = min(A.shape)
    norm = float(np.vdot(A, A).real)
    if norm == 0.:
        return np.zeros(1), np.eye(1, A.shape[1], dtype=complex)
    while 3*k < n:
        G = rng.standard_normal((A.shape[0], k))
        Q = la.qr(A.conj().T @ (A @ (A.conj().T @ G)), mode="economic", check_finite=False)[0]
        _, sv, W = la.svd(A @ Q, full_matrices=False, check_finite=False)
        if norm - float(sv @ sv) <= tol:
            return sv, W @ Q.conj().T
        k *= 2
    try:
        return la.svd(A, full_matrices=False, check_finite=False)[1:]
    except la.LinAlgError:
        return la.svd(A, full_matrices=False, lapack_driver="gesvd")[1:]


class RungMPS:
    """Right-canonical tensors B[i] and Schmidt values S[i] on the bond left of rung i."""

    def __init__(self, lat: Ladder, B, S):
        self.lat, self.L, self.B, self.S = lat, lat.L, B, S
        self.discarded = 0.
        self.log_norm = 0.
        self._last = {}

    def copy(self):
        out = RungMPS(self.lat, [dict(b) for b in self.B], [dict(s) for s in self.S])
        out.discarded, out.log_norm = self.discarded, self.log_norm
        return out

    @classmethod
    def product(cls, lat, states):
        """states: rung-state indices with E = 0 on both outer boundaries."""
        sec, B, S = VACUUM, [], [{VACUUM: np.ones(1)}]
        for i, s in enumerate(states):
            B.append({(sec, s): np.ones((1, 1), complex)})
            sec = advance(i, sec, s)
            S.append({sec: np.ones(1)})
        if sec[2:] != (0, 0):
            raise ValueError("Gauss law violated on the last rung")
        return cls(lat, B, S)

    @classmethod
    def from_tenpy(cls, psi, model):
        """Contract the five tensors of each rung of a Z3LadderModel MPS."""
        lat = model.ladder
        B, S = [], []
        x = lat.L

        def sectors(bond):
            if bond == 0:
                return [VACUUM]
            from .incoming import cut_quantum_numbers
            leg = psi.get_B(5*bond, form=None).get_leg("vL")
            q = leg.to_qflat() - psi.get_B(0, form=None).get_leg("vL").to_qflat()[0]
            for k in range(5*bond):
                q = q + psi.get_B(k, form=None).qtotal
            u, d, _ = cut_quantum_numbers(psi, bond)
            e = -_w(q[:, 2+2*bond:4+2*bond])
            return [(int(a), int(b), int(c), int(f)) for a, b, (c, f) in zip(u, d, e)]

        labels = [sectors(b) for b in range(x)]
        for i in range(x):
            sec = np.array(labels[i])
            ts = [psi.get_B(k, "B").to_ndarray() for k in range(5*i, min(5*i+5, psi.L))]
            order = [psi.get_B(k, "B").get_leg_labels() for k in range(5*i, min(5*i+5, psi.L))]
            ts = [np.transpose(t, [o.index(n) for n in ("vL", "p", "vR")]) for t, o in zip(ts, order)]
            tensor = {}
            uniq = sorted(set(map(tuple, sec)))
            rsec = np.array(labels[i+1]) if i+1 < x else None
            for l in uniq:
                rows = np.flatnonzero((sec == l).all(axis=1))
                for s, (a, b, c, f, r) in enumerate(RUNG):
                    out = advance(i, l, s)
                    m = ts[0][rows, 2*a+b] @ ts[1][:, 2*c+f] @ ts[2][:, r+1]
                    if i < x-1:
                        cols = np.flatnonzero((rsec == out).all(axis=1))
                        if not len(cols):
                            continue
                        m = m @ ts[3][:, out[2]+1] @ ts[4][:, out[3]+1][:, cols]
                    elif out[2:] != (0, 0):
                        continue
                    if abs(m).max() > 1e-14:
                        tensor[l, s] = m.astype(complex)
            B.append(tensor)
            sv = np.ones(1) if i == 0 else psi.get_SL(5*i)
            S.append({l: sv[(sec == l).all(axis=1)] for l in uniq})
        end = {advance(x-1, l, s) for l, s in B[-1]}
        S.append({e: np.ones(1) for e in end})
        if len(end) != 1:
            raise ValueError("not in one flavour sector")
        return cls(lat, B, S)

    @classmethod
    def vacuum_product(cls, lat):
        return cls.product(lat, [RINDEX[(*(background(i, 0),)*2, *(background(i, 1),)*2, 0)] for i in range(lat.L)])

    def canonical_form(self, cut=1e-26):
        """Restore right-canonical tensors and Schmidt values after a non-unitary map."""
        L = self.L
        A = []
        R = {VACUUM: np.eye(1, dtype=complex)}
        for i in range(L):  # left to right, QR
            rows = defaultdict(list)
            for (l, s), t in self.B[i].items():
                if l in R:
                    rows[advance(i, l, s)].append(((l, s), R[l] @ t))
            Ai, R = {}, {}
            for m, parts in rows.items():
                q, r = la.qr(np.concatenate([t for _, t in parts]), mode="economic")
                R[m], y = r, 0
                for key, t in parts:
                    Ai[key] = q[y:y+len(t)]
                    y += len(t)
            A.append(Ai)
        norm = np.sqrt(sum(np.vdot(r, r).real for r in R.values()))
        if len(R) != 1:
            raise ValueError("not in one flavour sector")
        US = {m: r/norm for m, r in R.items()}
        S = [None]*(L+1)
        S[L] = {m: np.ones(1) for m in R}
        # A one-dimensional right boundary keeps only a phase.
        US = {m: r/abs(r) if r.size == 1 else r for m, r in US.items()}
        for i in range(L-1, -1, -1):  # right to left, SVD
            cols = defaultdict(list)
            for (l, s), t in A[i].items():
                r = advance(i, l, s)
                if r in US:
                    cols[l].append((s, t @ US[r]))
            Bi, US, S[i] = {}, {}, {}
            for l, parts in cols.items():
                U, sv, V = la.svd(np.concatenate([t for _, t in parts], axis=1), full_matrices=False)
                k = int(np.count_nonzero(sv**2 > cut))
                if not k:
                    continue
                US[l], S[i][l], x = U[:, :k]*sv[:k], sv[:k], 0
                for s, t in parts:
                    Bi[l, s] = V[:k, x:x+t.shape[1]]
                    x += t.shape[1]
            self.B[i] = Bi
        for i, x in enumerate(S):
            w = np.sqrt(sum(float(v @ v) for v in x.values()))
            self.S[i] = {m: v/w for m, v in x.items()}
        self.S[0] = {VACUUM: np.ones(1)}
        self.log_norm += np.log(norm)
        return self

    def create(self, quarks, fluxes):
        """Apply quark creators [(site, 'u'|'d')] and U^k on links {link: k}, then normalize.

        The combination must be gauge invariant: k = div-compatible with the
        charges, or ValueError. Creators act in list order, the last one first.
        """
        lat = self.lat
        D = lat.divergence_matrix()
        k = np.zeros(lat.n_links, int)
        for l, n in fluxes.items():
            k[l] = n
        charge = np.zeros(lat.n_sites, int)
        for s, _ in quarks:
            charge[s] += 1
        if np.any((D @ k - charge) % 3):
            raise ValueError("string operator violates the Gauss law")
        for site, flavour in reversed(quarks):
            i, slot = site//2, 2*(site % 2) + (flavour == "d")
            for x in range(self.L):
                if x < i:
                    continue
                new = {}
                for (l, s), t in self.B[x].items():
                    n = list(RUNG[s])
                    if x == i:
                        if n[slot]:
                            continue
                        left = l[0] + l[1]  # the Dirac sea holds two modes per rung
                        t = t*(-1)**((left + sum(n[:slot])) % 2)
                        n[slot] = 1
                        new[l, RINDEX[tuple(n)]] = t
                    else:
                        shifted = (l[0] + (flavour == "u"), l[1] + (flavour == "d"), l[2], l[3])
                        new[shifted, s] = t
                self.B[x] = new
        for x in range(self.L):
            dl = (0, 0) if x == 0 else (int(k[lat.leg(x-1, 0)]), int(k[lat.leg(x-1, 1)]))
            dr = int(k[lat.rung(x)])
            self.B[x] = {((l[0], l[1], _w(l[2]+dl[0]), _w(l[3]+dl[1])), RINDEX[(*RUNG[s][:4], _w(RUNG[s][4]+dr))]): t
                         for (l, s), t in self.B[x].items()}
        return self.canonical_form()

    # -- update ---------------------------------------------------------
    def apply(self, i, gate, chi, cut):
        """Gate on rungs i, i+1 (Hastings form); return discarded weight."""
        B1, B2, Sl = self.B[i], self.B[i+1], self.S[i]
        rows, cols = defaultdict(list), defaultdict(list)
        for (l, s), t in B1.items():
            rows[advance(i, l, s)].append((l, s, t))
        for (m, s), t in B2.items():
            cols[m].append((advance(i+1, m, s), s, t))
        mids = sorted(rows.keys() & cols.keys())
        dim_l = {l: len(x) for l, x in Sl.items()}
        dim_r = {r: t.shape[1] for m in mids for r, _, t in cols[m]}
        ls, rs = sorted(dim_l), sorted(dim_r)
        li, ri = {l: k for k, l in enumerate(ls)}, {r: k for k, r in enumerate(rs)}
        dl, dr = (np.array([d[x] for x in xs], np.int64) for d, xs in ((dim_l, ls), (dim_r, rs)))

        def layout(blocks):
            """Flat offsets of (l, s1) rows and (r, s2) columns in the concatenated blocks."""
            ml, ro = (np.full(48*len(ls), -1, np.int64) for _ in range(2))
            mr, co = (np.full(48*len(rs), -1, np.int64) for _ in range(2))
            shape, base, at = [], [], 0
            for k, (R, Q) in enumerate(blocks):
                w = sum(dim_r[r] for r, _ in Q)
                y = 0
                for l, s in R:
                    ml[48*li[l]+s], ro[48*li[l]+s] = k, at + y*w
                    y += dim_l[l]
                x = 0
                for r, s in Q:
                    mr[48*ri[r]+s], co[48*ri[r]+s] = k, x
                    x += dim_r[r]
                shape.append((y, w))
                base.append(at)
                at += y*w
            return ml, ro, mr, co, np.array([w for _, w in shape], np.int64), shape, base, at

        lin = layout([([(l, s) for l, s, _ in rows[m]], [(r, s) for r, s, _ in cols[m]]) for m in mids])
        flat = np.empty(lin[7], complex)
        for m, (y, w), at in zip(mids, lin[5], lin[6]):
            np.matmul(np.concatenate([t for *_, t in rows[m]]), np.concatenate([t for *_, t in cols[m]], axis=1),
                      out=flat[at:at+y*w].reshape(y, w))
        nr, nc = defaultdict(list), defaultdict(list)
        for l in ls:
            for s in range(48):
                nr[advance(i, l, s)].append((l, s))
        for r in rs:
            for s in range(48):
                nc[retreat((i+1) % 2, r, s)].append((r, s))
        outs = sorted(nr.keys() & nc.keys())
        lout = layout([(nr[m], nc[m]) for m in outs])
        new = np.zeros(lout[7], complex)
        groups = [(li[l], ri[r], g) for l in ls for r in rs
                  if (g := gate[l[2:]].get((r[0]-l[0], r[1]-l[1], r[2], r[3]))) is not None]
        _apply_groups(groups, dl, dr, lin, flat, lout, new)
        found = []
        rng = np.random.default_rng(7)
        missed = 0.  # weight outside every computed Schmidt vector, counted as discarded
        tol = max(cut, .1*self._last.get(i, 0.)) / len(outs)
        for m, (y, w), at in zip(outs, lout[5], lout[6]):
            R, Q = nr[m], nc[m]
            C = new[at:at+y*w].reshape(y, w)
            yo = dict(zip(R, np.cumsum([0] + [dim_l[l] for l, _ in R])))
            xo = dict(zip(Q, np.cumsum([0] + [dim_r[r] for r, _ in Q])))
            weight = np.concatenate([Sl[l] for l, _ in R])
            A = weight[:, None]*C
            sv, V = _right_vectors(A, 2*len(self.S[i+1].get(m, ())) + 12, tol, rng)
            missed += float(np.vdot(A, A).real) - float(sv @ sv)
            found.append((m, R, Q, yo, xo, C, sv, V))
        allsv = np.sort(np.concatenate([f[6] for f in found]))[::-1]
        total = float(allsv @ allsv) + missed
        tail = total - np.cumsum(allsv**2)
        n = min(chi, len(allsv), int(np.searchsorted(-tail, -cut*total)) + 1)
        threshold = allsv[n-1]
        N1, N2, S = {}, {}, {}
        kept = 0.
        for m, R, Q, yo, xo, C, sv, V in found:
            k = int(np.count_nonzero(sv >= threshold))
            if not k:
                continue
            kept += float(sv[:k] @ sv[:k])
            V = V[:k]
            S[m] = sv[:k]
            Bl = C @ V.conj().T
            for a in R:
                N1[a] = Bl[yo[a]:yo[a]+dim_l[a[0]]]
            for r, s2 in Q:
                N2[m, s2] = V[:, xo[r, s2]:xo[r, s2]+dim_r[r]]
        norm = np.sqrt(kept)
        self.S[i+1] = {m: s/norm for m, s in S.items()}
        self.B[i] = {a: t/norm for a, t in N1.items()}
        self.B[i+1] = N2
        self.log_norm += np.log(norm)
        lost = 1. - kept/total
        self.discarded += lost
        self._last[i] = lost
        return lost

    def chi(self):
        return [sum(map(len, s.values())) for s in self.S[1:-1]]

    # -- measurement ----------------------------------------------------
    def cuts(self):
        """P(u, d, e0, e1) on each interior bond from the Schmidt weights."""
        out = []
        for s in self.S[1:-1]:
            w = {m: float(x @ x) for m, x in s.items()}
            total = sum(w.values())
            out.append({m: x/total for m, x in w.items()})
        return out

    def fragments(self, bonds):
        """Classify broken strings by the outermost flux-closed bonds of a contiguous range.

        Returns (none, core, far). none is the probability that every bond b in
        `bonds` (left of rung b) carries flux. far[b, u, d] is the probability that b is the rightmost
        closed bond, with net flavours u, d of rungs 0..b-1; core[b, u, d] is
        the same for the leftmost one. sum(far) = sum(core) = 1 - none.
        """
        bonds = sorted(bonds)
        if bonds != list(range(bonds[0], bonds[-1]+1)) or bonds[0] < 1 or bonds[-1] >= self.L:
            raise ValueError("bonds must be contiguous interior bonds")

        def closed(m):
            return m[2] == 0 and m[3] == 0

        total = sum(float(x @ x) for x in self.S[bonds[0]].values())
        core, env = {}, {m: np.diag(x**2/total).astype(complex) for m, x in self.S[bonds[0]].items()}
        for b in bonds:  # left environment with the bonds already passed kept open
            if b > bonds[0]:
                new = {}
                for (l, s), t in self.B[b-1].items():
                    if l in env:
                        m = advance(b-1, l, s)
                        new[m] = new.get(m, 0) + t.conj().T @ env[l] @ t
                env = new
            core.update({(b, *m[:2]): float(np.trace(e).real) for m, e in env.items() if closed(m)})
            env = {m: e for m, e in env.items() if not closed(m)}
        none = sum(float(np.trace(e).real) for e in env.values())
        far, env = {}, {m: np.eye(len(x), dtype=complex) for m, x in self.S[bonds[-1]].items()}
        for b in reversed(bonds):
            if b < bonds[-1]:
                new = {}
                for (l, s), t in self.B[b].items():
                    m = advance(b, l, s)
                    if m in env:
                        new[l] = new.get(l, 0) + t @ env[m] @ t.conj().T
                env = new
            total = sum(float(x @ x) for x in self.S[b].values())
            far.update({(b, *m[:2]): float(self.S[b][m]**2 @ np.diag(e).real)/total
                        for m, e in env.items() if closed(m)})
            env = {m: e for m, e in env.items() if not closed(m)}
        return none, core, far

    def exists(self, bonds, event):
        """Probability that event(bond, sector) holds on at least one of the bonds."""
        bonds, B = set(bonds), self.B
        first, last = min(bonds), max(bonds)
        total = sum(float(x @ x) for x in self.S[first].values())
        env = {m: np.diag(x**2/total).astype(complex) for m, x in self.S[first].items()}
        for b in range(first, last+1):
            if b > first:
                new = {}
                for (l, s), t in B[b-1].items():
                    if l in env:
                        m = advance(b-1, l, s)
                        new[m] = new.get(m, 0) + t.conj().T @ env[l] @ t
                env = new
            if b in bonds:
                env = {m: e for m, e in env.items() if not event(b, m)}
        none = sum(float(np.trace(e).real) for e in env.values())
        return 1 - none

    def charged_splits(self, bonds):
        """Strings broken into a baryon and a charged meson at some flux-closed bond.

        Keys: side of the meson ('R': the baryon stays left) and its isospin sign.
        A string that only retracted has a neutral empty side and never counts.
        """
        (total,), = [list(self.S[self.L])]
        out = {}
        for side in "RL":
            for name, signs in (("+", (1,)), ("-", (-1,)), ("", (1, -1))):
                def event(b, m, side=side, signs=signs):
                    u, d = (m[0], m[1]) if side == "L" else (total[0]-m[0], total[1]-m[1])
                    return m[2] == 0 and m[3] == 0 and any((u, d) == (z, -z) for z in signs)
                out[side + name] = self.exists(bonds, event)
        return out

    def rungs(self):
        """Joint probability of (left e0, e1, rung state), hence all diagonal rung data."""
        out = []
        for i, b in enumerate(self.B):
            p = defaultdict(float)
            for (l, s), t in b.items():
                p[l[2], l[3], s] += float((abs(self.S[i][l][:, None]*t)**2).sum())
            total = sum(p.values())
            out.append({k: x/total for k, x in p.items()})
        return out

    def densities(self):
        """Site profiles: q, i3, btilde and P(empty junction)."""
        n = 2*self.L
        q, i3, bt, y = (np.zeros(n) for _ in range(4))
        for i, p in enumerate(self.rungs()):
            for (e0, e1, s), w in p.items():
                a, b, c, f, r = RUNG[s]
                out = advance(i, (0, 0, e0, e1), s)
                for leg, nu, nd, div in ((0, a, b, out[2]-e0+r), (1, c, f, out[3]-e1-r)):
                    k, qq = 2*i+leg, nu + nd - 2*background(i, leg)
                    q[k] += w*qq
                    i3[k] += w*(nu-nd)/2
                    bt[k] += w*(qq-div)/3
                    y[k] += w*(qq == 0 and div == -3)
        return dict(q=q, i3=i3, btilde=bt, Y=y)

    def bond_expectation(self, i, blocks):
        """<O> for a two-rung operator {left labels: {key: (pairs, matrix)}}."""
        B1, B2, Sl = self.B[i], self.B[i+1], self.S[i]
        theta = defaultdict(dict)
        for (l, s1), t in B1.items():
            m = advance(i, l, s1)
            for s2 in range(48):
                t2 = B2.get((m, s2))
                if t2 is not None:
                    theta[l, advance(i+1, m, s2)][s1, s2] = (Sl[l][:, None]*t) @ t2
        num = den = 0.
        for (l, r), parts in theta.items():
            pairs, O = blocks[l[2:]][r[0]-l[0], r[1]-l[1], r[2], r[3]]
            keep = [k for k, x in enumerate(pairs) if x in parts]
            X = np.stack([parts[pairs[k]].ravel() for k in keep])
            num += np.vdot(X, O[np.ix_(keep, keep)] @ X).real
            den += np.vdot(X, X).real
        return num/den

    def entropy(self):
        out = []
        for s in self.S[1:-1]:
            x = np.concatenate(list(s.values()))**2
            x = x[x > 1e-30]/x.sum()
            out.append(float(-(x*np.log(x)).sum()))
        return out


class Evolver:
    """Second- or fourth-order Trotter evolution. imaginary=True cools instead."""

    def __init__(self, lat, p: Params, dt, order=4, *, imaginary=False, mobile=(0, 1)):
        self.lat, self.p, self.dt, self.mobile = lat, p, dt, mobile
        self.bonds = [BondGates(i, lat.L, p, mobile) for i in range(lat.L-1)]
        if order == 2:
            steps = [(0, .5), (1, 1.), (0, .5)]
        elif order == 4:  # Suzuki
            a = 1/(4 - 4**(1/3))
            steps = []
            for x in (a, a, 1-4*a, a, a):
                steps += [(0, x/2), (1, x), (0, x/2)]
        else:
            raise ValueError(order)
        merged = []
        for parity, x in steps:
            if merged and merged[-1][0] == parity:
                merged[-1][1] += x
            else:
                merged.append([parity, x])
        self.steps = merged
        self.z = z = -dt if imaginary else -1j*dt
        self.currents = {}
        cache = {}
        for parity, x in merged:
            if (parity, round(x, 12)) not in cache:
                cache[parity, round(x, 12)] = {i: self.bonds[i].exp(z*x) for i in range(parity, lat.L-1, 2)}
        self.gates = cache

    def step(self, psi, chi, cut=1e-10):
        lost = 0.
        for parity, x in self.steps:
            gates = self.gates[parity, round(x, 12)]
            # Right to left keeps the Hastings update canonical within a layer.
            for i in sorted(gates, reverse=True):
                lost += psi.apply(i, gates[i], chi, cut)
        return lost

    def run(self, psi, n, chi, cut=1e-10):
        """n steps with the half layers of neighbouring steps merged (second order only)."""
        if len(self.steps) != 3:
            return sum(self.step(psi, chi, cut) for _ in range(n))
        full = self.gates.get("full")
        if full is None:
            z = self.z*2*self.steps[0][1]
            full = self.gates["full"] = {i: self.bonds[i].exp(z) for i in range(0, self.lat.L-1, 2)}
        half, odd = (self.gates[p, round(x, 12)] for p, x in self.steps[:2])
        lost = 0.
        for k in range(n):
            for gates in ((half,) if k == 0 else ()) + (odd, half if k == n-1 else full):
                for i in sorted(gates, reverse=True):
                    lost += psi.apply(i, gates[i], chi, cut)
        return lost

    def wrap_currents(self, psi, x):
        """Inward improved current of rungs 0..x-1 on its cut: (hop-wrap, plaquette-wrap)."""
        if x not in self.currents:
            self.currents[x] = BondGates.currents(x-1, self.p, self.lat.L, self.mobile)
        return tuple(psi.bond_expectation(x-1, blocks) for blocks in self.currents[x])

    def energy(self, psi):
        return sum(psi.bond_expectation(i, b.blocks) for i, b in enumerate(self.bonds))


def cool(lat, p: Params, chi=100, schedule=((.2, 15), (.05, 30), (.01, 60)), cut=1e-12, psi=None, mobile=(0, 1)):
    """Imaginary-time projection of the bare vacuum (or psi). Returns energy, state, history."""
    psi = RungMPS.vacuum_product(lat) if psi is None else psi
    history = []
    for dtau, n in schedule:
        ev = Evolver(lat, p, dtau, 2, imaginary=True, mobile=mobile)
        for _ in range(3):
            ev.run(psi, n//3, chi, cut)
            psi.canonical_form()
            history.append(ev.energy(psi))
    return history[-1], psi, history
