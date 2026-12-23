"""Incoming states on the open ladder. All currents use the unpinned MPO."""
import numpy as np
from tenpy.linalg import np_conserved as npc
from tenpy.networks.mpo import MPOEnvironment

from .ed import wrap

OBS = ("b_tilde", "b_naive", "i3")


def cut_quantum_numbers(psi, x):
    """Diagonal left charges in the Schmidt basis after x complete rungs.

    The outgoing links are on the left. Their contributions to the two
    untouched Gauss generators at rung x are -E, hence Btilde is known
    exactly for every Schmidt index, including the flux through the cut.
    """
    L, remainder = divmod(psi.L + 2, 5)
    if remainder or not isinstance(x, (int, np.integer)) or not 0 < x < L:
        raise ValueError("expected an interior cut on an open ladder")
    bond = 5*x
    leg = psi.get_B(bond, form=None).get_leg("vL")
    charges = leg.to_qflat().copy()
    charges -= psi.get_B(0, form=None).get_leg("vL").to_qflat()[0]
    for i in range(bond):
        charges += psi.get_B(i, form=None).qtotal
    u, d = charges[:, 0]-x, charges[:, 1]-x
    electric = -wrap(charges[:, 2+2*x:4+2*x]).sum(axis=1)
    if np.any((u+d-electric) % 3):
        raise ValueError("inconsistent Gauss charges at cut")
    return u, d, electric


def cut_charges(psi, x):
    """Improved baryon number, naive baryon number and I3 per Schmidt index."""
    u, d, electric = cut_quantum_numbers(psi, x)
    return np.array([(u+d-electric)//3, (u+d)/3, (u-d)/2])


def check_sector(psi, model, count):
    L = model.ladder.L
    q = psi.get_total_charge(only_physical_legs=True)
    if model.ladder.periodic or list(q[:2]) != [L+2*count, L+count] or np.any(q[2:]):
        raise ValueError("wrong uud content, geometry or gauge sector")


def measure(psi, model, count):
    """Rung profiles and probability of the integer improved charge on each cut."""
    check_sector(psi, model, count)
    L = model.ladder.L
    prof = model.densities(psi)
    rows = np.stack([prof[k].reshape(L, 2).sum(1) for k in OBS])
    probs = []
    for x in range(1, L):
        q = cut_charges(psi, x)
        p = abs(psi.get_SL(5*x))**2
        np.testing.assert_allclose(q @ p, rows[:, :x].sum(axis=1), atol=2.e-7, rtol=0)
        probs.append(float(p[q[0] == 1].sum()))
    return dict(profiles=dict(zip(OBS, rows.tolist())), prob_one=probs, chi=int(max(psi.chi)))


def transition(bra, ket, model):
    """Return H_ab and <a|[Q_left,H]|b> for each cut; multiply by i for rightward flow."""
    if model.params.v or model.ladder.periodic:
        raise ValueError("currents require the free open ladder")
    env = MPOEnvironment(bra, model.H_MPO, ket)
    axes = [['vR*', 'wR', 'vR'], ['vL*', 'wL', 'vL']]
    L = model.ladder.L
    env.get_RP(0, store=True)
    flow = []
    for x in range(1, L):
        site = 5*x-1
        env.get_LP(site+1, store=True)
        left, right = env._full_contraction_LP_RP(site)
        if x == 1:
            energy = npc.inner(left, right, axes=axes, do_conj=False)
        row = []
        for a, b in zip(cut_charges(bra, x), cut_charges(ket, x)):
            comm = left.scale_axis(a.astype(float), 'vR*') - left.scale_axis(b.astype(float), 'vR')
            row.append(npc.inner(comm, right, axes=axes, do_conj=False))
        flow.append(row)
    return energy, np.array(flow).T


def matrices(states, model):
    """Small variational matrices with physical currents, for real input states."""
    n, L = len(states), model.ladder.L
    gram = np.eye(n)
    h = np.zeros((n, n))
    j = np.zeros((n, n, 3, L-1))
    for a, bra in enumerate(states):
        if not np.isrealobj(bra.get_B(0).to_ndarray()) or abs(bra.norm-1) > 1.e-9:
            raise ValueError("expected real normalized DMRG states")
        h[a, a] = model.H_MPO.expectation_value(bra)
        for b in range(a):
            gram[a, b] = gram[b, a] = bra.overlap(states[b])
            h[a, b], j[a, b] = transition(bra, states[b], model)
            h[b, a], j[b, a] = h[a, b], -j[a, b]
    if np.linalg.eigvalsh(gram).min() < 1.e-6:
        raise ValueError("linearly dependent reference states")
    return gram, h, j


def superpose(states, weights):
    """Coherently sum the real references with complex coefficients."""
    pairs = [states[i].add(states[i+1], weights[i], weights[i+1], cutoff=1.e-12)
             for i in range(0, len(states), 2)]
    if len(pairs) == 2:
        psi = pairs[0].add(pairs[1], 1., 1., cutoff=1.e-12)
    else:
        psi, = pairs
    psi.norm = 1.
    return psi


def incoming_coefficients(gram, current):
    """Choose discrete relative phases to maximize the weaker incoming current.

    Reference order: outer/outer, inner/outer, outer/inner, inner/inner.
    A real sign is not fixed by DMRG. Scan both signs of each quadrature,
    including the sign of the doubly shifted reference.
    """
    from itertools import product

    n = len(gram)
    if n not in (2, 4):
        raise ValueError("expected two or four reference states")
    best = -np.inf
    mid = current.shape[-1]//2
    for signs in product((-1, 1), repeat=n-1):
        c = np.array([1, 1j, 1j, -1][:n])*np.array([1, *signs])
        c /= np.sqrt(np.vdot(c, gram @ c).real)
        j = np.einsum("i,ijax,j->ax", c.conj(), 1j*current, c).real
        if n == 2:
            rates = j[:2].sum(axis=1)
        else:
            rates = np.r_[j[:2, :mid].sum(axis=1), -j[:2, mid+1:].sum(axis=1)]
        if rates.min() > best:
            best = rates.min()
            result = c, j
    return result
