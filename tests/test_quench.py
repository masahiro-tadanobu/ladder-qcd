"""Isovector potential, wrap controls and cut observables against ED."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from z3ladder import Ladder, Params, baryon_sector

pytest.importorskip("tenpy")
from z3ladder.dmrg import Z3LadderModel  # noqa: E402

V3 = tuple(-.7 * (s // 2 - 1) for s in range(6))


@pytest.mark.parametrize("h,w", [(1., 1.), (0., 1.), (1., 0.), (.3, .6)])
def test_controls_match_dmrg(h, w):
    """Diagonal and off-diagonal matrix elements of the TeNPy MPO."""
    from tenpy.networks.mps import MPS

    lat, p = Ladder(3), Params(v3=V3, wrap_hop=h, wrap_plaq=w, U_dq=2.)
    sec = baryon_sector(lat)
    H = sec.hamiltonian(p)
    assert abs(H - H.getH()).max() < 1e-13
    M = Z3LadderModel(lat, p)

    def product(i):
        conf = [0] * M.lm.N
        for s in range(lat.n_sites):
            conf[M.lm.f_idx[s]] = int(2 * (sec.occ_u[i] >> s & 1) + (sec.occ_d[i] >> s & 1))
        for l in range(lat.n_links):
            conf[M.lm.l_idx[l]] = int(sec.E[i, l] + 1)
        return MPS.from_product_state(M.lat.mps_sites(), conf, bc="finite")

    # ED orders all u modes first; its basis states differ from the MPS ones by a sign.
    h = sp.triu(sec.hamiltonian(Params(v3=V3, U_dq=2.)), 1).tocoo()
    pick = np.random.default_rng(4).choice(len(h.row), 24, replace=False)
    wraps = (abs(sec.E[h.row] - sec.E[h.col]) == 2).any(axis=1)
    assert wraps[pick].any() and not wraps[pick].all()
    for i, j in zip(h.row[pick], h.col[pick]):
        a, b = product(i), product(j)
        mean = (H[i, i] + H[j, j]) / 2
        assert M.H_MPO.expectation_value(a) == pytest.approx(H[i, i], abs=1e-12)
        mixed = M.H_MPO.expectation_value(a.add(b, 2**-.5, 2**-.5)).real
        assert abs(mixed - mean) == pytest.approx(abs(H[i, j]), abs=1e-12)


def test_two_site_tdvp_is_stuck_on_product_states():
    """A gauge-invariant hop changes three tensors, so the projected H vanishes."""
    from z3ladder.dynamics import evolve

    M = Z3LadderModel(Ladder(3), Params())
    out = []
    evolve(M.product_state({0: "u", 3: "u", 4: "d"}), M, .2, .1, 32, .2,
           callback=lambda t, psi, e: out.append(M.densities(psi)["b_naive"]))
    np.testing.assert_allclose(out[1], out[0], atol=1e-13)


def test_no_wrap_conserves_each_site():
    sec = baryon_sector(Ladder(3))
    H = sec.hamiltonian(Params(wrap_hop=0., wrap_plaq=0.))
    full = sec.hamiltonian(Params())
    for s in range(6):
        B = sp.diags(sec.btilde[:, s].astype(float))
        assert abs(H @ B - B @ H).max() < 1e-13
        assert abs(full @ B - B @ full).max() > .1


def _ed_state(sec, states):
    """ED index of a rung product state."""
    from z3ladder.rungtebd import RUNG, VACUUM, advance

    lat, cut, ou, od = sec.lat, VACUUM, 0, 0
    E = np.zeros((1, lat.n_links), dtype=np.int8)
    for i, s in enumerate(states):
        a, b, c, d, r = RUNG[s]
        ou |= a << 2*i | c << 2*i+1
        od |= b << 2*i | d << 2*i+1
        cut = advance(i, cut, s)
        E[0, lat.rung(i)] = r
        if i < lat.L-1:
            E[0, lat.leg(i, 0)], E[0, lat.leg(i, 1)] = cut[2:]
    return sec._lookup(sec._encode(np.array([ou]), np.array([od]), E))[0]


def _compare(psi, sec, v, atol):
    prob = abs(v)**2
    prob = prob / prob.sum()
    d = psi.densities()
    for key, exact in (("q", sec.q), ("i3", (sec.qu-sec.qd)/2), ("btilde", sec.btilde),
                       ("Y", (sec.q == 0) & (sec.divE == -3))):
        np.testing.assert_allclose(d[key], prob @ exact, atol=atol, rtol=0)
    lat = sec.lat
    for x, cut in enumerate(psi.cuts(), 1):
        u, dn = (q[:, :2*x].sum(axis=1) for q in (sec.qu, sec.qd))
        e0, e1 = sec.E[:, lat.leg(x-1, 0)], sec.E[:, lat.leg(x-1, 1)]
        exact = {}
        for *k, w in zip(u, dn, e0, e1, prob):
            exact[tuple(map(int, k))] = exact.get(tuple(map(int, k)), 0.) + w
        assert max(abs(cut.get(k, 0.) - exact.get(k, 0.)) for k in cut.keys() | exact.keys()) < atol
    # Broken strings by their outermost closed cut.
    bonds = range(1, lat.L)
    shut = np.array([(sec.E[:, lat.leg(x-1, 0)] == 0) & (sec.E[:, lat.leg(x-1, 1)] == 0) for x in bonds])
    none, core, far = psi.fragments(bonds)
    assert none == pytest.approx(prob @ ~shut.any(axis=0), abs=atol)
    for got, pick in ((core, shut.argmax(axis=0)), (far, len(shut)-1-shut[::-1].argmax(axis=0))):
        exact = {}
        for i in np.flatnonzero(shut.any(axis=0) & (prob > 0)):
            x = int(pick[i]) + 1
            k = (x, int(sec.qu[i, :2*x].sum()), int(sec.qd[i, :2*x].sum()))
            exact[k] = exact.get(k, 0.) + prob[i]
        assert max(abs(got.get(k, 0.) - exact.get(k, 0.)) for k in got.keys() | exact.keys()) < atol
    iso = np.array([(sec.qu-sec.qd)[:, :2*x].sum(axis=1) for x in bonds])/2
    left_b = np.array([sec.q[:, :2*x].sum(axis=1) for x in bonds])/3
    for key, w in psi.charged_splits(bonds).items():
        z = {"+": (1,), "-": (-1,), "": (1, -1)}[key[1:]]
        i3, b = (iso, left_b) if key[0] == "L" else (sec.qu[0].sum()/2-sec.qd[0].sum()/2-iso, sec.q[0].sum()/3-left_b)
        assert w == pytest.approx(prob @ (shut & np.isin(i3, z) & (b == 0)).any(axis=0), abs=atol)


@pytest.mark.parametrize("h,w", [(1., 1.), (0., 1.), (1., 0.), (.3, .6)])
def test_rung_tebd_from_product_state(h, w):
    from z3ladder.rungtebd import RINDEX, Evolver, RungMPS

    lat = Ladder(3)
    p = Params(gE=1., U_dq=2., v3=V3, v=(.1, 0, .3, 0, 0, -.2), wrap_hop=h, wrap_plaq=w)
    sec = baryon_sector(lat)
    H = sec.hamiltonian(p)
    # uud on the sites (0,0), (1,1), (2,0), with an empty junction at (1,0).
    states = [RINDEX[1, 0, 1, 1, 0], RINDEX[1, 1, 1, 0, -1], RINDEX[0, 1, 1, 1, 0]]
    psi = RungMPS.product(lat, states)
    v = np.zeros(sec.dim, complex)
    v[_ed_state(sec, states)] = 1
    ev = Evolver(lat, p, .1)
    energy = ev.energy(psi)
    assert energy == pytest.approx((v.conj() @ H @ v).real, abs=1e-12)
    for _ in range(12):
        ev.step(psi, 400, 1e-14)
    _compare(psi, sec, expm_multiply(-1.2j*H, v), 3e-5)
    assert ev.energy(psi) == pytest.approx(energy, abs=1e-4)


def test_fragments_L4():
    """Three cuts, so the middle one is filtered on both sides."""
    from z3ladder.rungtebd import RINDEX, Evolver, RungMPS

    lat, p = Ladder(4), Params(gE=1., m=.25)
    sec = baryon_sector(lat)
    # uud on the sites (0,0), (1,1), (2,0) as above, with a bare fourth rung.
    states = [RINDEX[1, 0, 1, 1, 0], RINDEX[1, 1, 1, 0, -1], RINDEX[0, 1, 1, 1, 0], RINDEX[1, 1, 0, 0, 0]]
    psi = RungMPS.product(lat, states)
    v = np.zeros(sec.dim, complex)
    v[_ed_state(sec, states)] = 1
    Evolver(lat, p, .05).run(psi, 12, 600, 1e-13)
    _compare(psi, sec, expm_multiply(-.6j*sec.hamiltonian(p), v), 1e-4)
    none, core, far = psi.fragments(range(1, 4))
    print(psi.charged_splits(range(1, 4)))
    assert none > .05 and len({k[0] for k in core}) == len({k[0] for k in far}) == 3
    with pytest.raises(ValueError):
        psi.fragments([1, 3])


def test_rung_conversion_and_evolution():
    from z3ladder.rungtebd import Evolver, RungMPS

    lat, p = Ladder(3), Params(U_dq=2., v3=(.01, 0, 0, 0, 0, 0))
    sec = baryon_sector(lat)
    _, v = sec.lowest(p)
    M = Z3LadderModel(lat, p)
    E0, mps = M.ground_state({0: "u", 3: "u", 4: "d"}, chi_max=160)
    mps.canonical_form()
    psi = RungMPS.from_tenpy(mps, M)
    _compare(psi, sec, v[:, 0], 1e-5)
    q = Params(gE=.7, U_dq=2., v3=V3)
    ev = Evolver(lat, q, .1)
    H = sec.hamiltonian(q)
    assert ev.energy(psi) == pytest.approx((v[:, 0] @ H @ v[:, 0]).real, abs=1e-5)
    for _ in range(10):
        ev.step(psi, 400, 1e-13)
    _compare(psi, sec, expm_multiply(-1j*H, v[:, 0].astype(complex)), 3e-5)


def test_string_operator_and_wrap_currents():
    """uud string on the interacting vacuum, compared with the same ED operator."""
    from z3ladder.pseudogauge import wrap_currents
    from z3ladder.rungtebd import Evolver, RungMPS

    lat, p = Ladder(3), Params(gE=1., m=.5)
    vac_sec, sec = baryon_sector(lat, ""), baryon_sector(lat)
    vac = vac_sec.lowest(p)[1][:, 0]
    M = Z3LadderModel(lat, p)
    _, mps = M.ground_state({}, chi_max=160)
    mps.canonical_form()
    psi = RungMPS.from_tenpy(mps, M)
    # Centre (1,0); quarks at its left, its rung partner and its right.
    quarks = [(0, "u"), (3, "u"), (4, "d")]
    flux = {lat.leg(0, 0): 1, lat.rung(1): -1, lat.leg(1, 0): -1}
    psi.create(quarks, flux)
    # ED order is all u then all d; signs relative to site order are a basis choice.
    def parity(occ_u, occ_d):
        sign = np.ones(len(occ_u), int)
        for s in range(6):
            below = sum(occ_d >> k & 1 for k in range(s))
            sign *= 1 - 2*((occ_u >> s & 1)*below % 2)
        return sign
    v = np.zeros(sec.dim, complex)
    for k, amp in enumerate(vac*parity(vac_sec.occ_u, vac_sec.occ_d)):
        ou, od, sign = int(vac_sec.occ_u[k]), int(vac_sec.occ_d[k]), 1
        for s, f in reversed(quarks):
            occ = ou if f == "u" else od
            if occ >> s & 1:
                break
            sign *= (-1)**(bin(ou & (1 << s)-1).count("1") + bin(od & (1 << s)-1).count("1")
                           + (f == "d" and ou >> s & 1))
            if f == "u":
                ou |= 1 << s
            else:
                od |= 1 << s
        else:
            E = vac_sec.E[k:k+1].astype(int).copy()
            for l, n in flux.items():
                E[0, l] = (E[0, l] + n + 1) % 3 - 1
            v[sec._lookup(sec._encode(np.array([ou]), np.array([od]), E.astype(np.int8)))[0]] += sign*amp
    v *= parity(sec.occ_u, sec.occ_d)
    v /= np.linalg.norm(v)
    _compare(psi, sec, v, 2e-5)
    H = sec.hamiltonian(p)
    ev = Evolver(lat, p, .05, 2)
    assert ev.energy(psi) == pytest.approx((v.conj() @ H @ v).real, abs=1e-4)
    ev.run(psi, 12, 400, 1e-13)
    v = expm_multiply(-.6j*H, v)
    _compare(psi, sec, v, 1e-3)
    for x in (1, 2):
        ops = wrap_currents(sec, H, range(2*x))
        exact = [(v.conj() @ (op @ v)).real for op in ops]
        assert max(map(abs, exact)) > 1e-3
        np.testing.assert_allclose(ev.wrap_currents(psi, x), exact, atol=2e-3)


def test_static_valence_quarks_match_ed():
    """One hopping flavour plus static d quarks, against ED with external charges."""
    from scripts.carrier_prelim import SEA, arms, outcomes
    from z3ladder import Sector
    from z3ladder.ed import wrap
    from z3ladder.rungtebd import Evolver, cool

    lat, p = Ladder(5), Params(gE=1., gB=.5, m=.5)
    quarks, X = [0, 3, 8], 3
    bg = (1 - lat.eps)//2
    static = np.isin(np.arange(lat.n_sites), quarks).astype(int)
    # N_d = 0 leaves the charge -bg on each site; the external flux restores it.
    vac, out = (Sector(lat, int(bg.sum()), 0, external_flux=-wrap(bg + n)) for n in (0*static, static))
    flux = np.zeros(lat.n_links, int)
    for l, k in arms(lat, 0, 4, X).items():
        flux[l] = k
    v = np.zeros(out.dim, complex)
    v[out._lookup(out._encode(vac.occ_u, vac.occ_d, wrap(vac.E + flux).astype(np.int8)))] = vac.lowest(p)[1][:, 0]
    v = expm_multiply(-1.5j*out.hamiltonian(p), v)
    cuts = range(2, 4)
    shut = np.array([(out.E[:, [lat.leg(x-1, 0), lat.leg(x-1, 1)]] == 0).all(axis=1) for x in cuts])
    B = np.array([(out.nu - bg + static)[:, 2*x:].sum(axis=1) for x in cuts])/3
    w, some = abs(v)**2, shut.any(axis=0)
    exact = [w @ ~some] + [w @ (some & (~shut | (B == b)).all(axis=0)) for b in (1, 0)]

    _, psi, _ = cool(lat, p, 100, ((.2, 30), (.05, 30), (.0125, 30)), 1e-13, mobile=SEA)
    psi.create([(s, "d") for s in quarks], arms(lat, 0, 4, X))
    Evolver(lat, p, .025, 2, mobile=SEA).run(psi, 60, 400, 1e-13)
    np.testing.assert_allclose(outcomes(psi, cuts)[:3], exact, atol=5e-4)
    assert exact[1] > 2e-3 and exact[2] > .05
