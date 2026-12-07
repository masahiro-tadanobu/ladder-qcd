"""Geometry of the two-leg ladder.

Sites
-----
Rung i = 0..L-1, leg a = 0 (bottom), 1 (top).  Site index s = 2*i + a.
Staggered sign eps_s = (-1)**(i + a):  eps = +1 -> quark site (empty in the
bare vacuum), eps = -1 -> antiquark site (filled in the bare vacuum).

Links (oriented from `src` to `dst`)
------------------------------------
* leg links   (i, a) -> (i+1, a),  index l = a*(L-1) + i,   i = 0..L-2
* rung links  (i, 0) -> (i, 1),    index l = 2*(L-1) + i,   i = 0..L-1

Plaquette p = i (i = 0..L-2), counter-clockwise:
    U_p = U_leg(i,0) U_rung(i+1) U_leg(i,1)^dag U_rung(i)^dag
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Ladder:
    L: int
    n_sites: int = field(init=False)
    n_links: int = field(init=False)
    eps: np.ndarray = field(init=False, repr=False)
    link_src: np.ndarray = field(init=False, repr=False)
    link_dst: np.ndarray = field(init=False, repr=False)
    link_eta: np.ndarray = field(init=False, repr=False)
    plaquettes: tuple = field(init=False, repr=False)

    def __post_init__(self):
        L = self.L
        if L < 2:
            raise ValueError("need at least two rungs")
        object.__setattr__(self, "n_sites", 2 * L)
        object.__setattr__(self, "n_links", 3 * L - 2)
        eps = np.array([(-1) ** (i + a) for i in range(L) for a in range(2)])
        object.__setattr__(self, "eps", eps)

        src, dst, eta = [], [], []
        for a in range(2):
            for i in range(L - 1):
                src.append(self.site(i, a))
                dst.append(self.site(i + 1, a))
                eta.append(1)  # eta_x = 1 along the legs
        for i in range(L):
            src.append(self.site(i, 0))
            dst.append(self.site(i, 1))
            eta.append((-1) ** i)  # eta_y = (-1)^x across the rungs
        object.__setattr__(self, "link_src", np.array(src))
        object.__setattr__(self, "link_dst", np.array(dst))
        object.__setattr__(self, "link_eta", np.array(eta))

        # each plaquette: list of (link, +1/-1) = U or U^dag
        plaqs = tuple(
            (
                (self.leg(i, 0), +1),
                (self.rung(i + 1), +1),
                (self.leg(i, 1), -1),
                (self.rung(i), -1),
            )
            for i in range(L - 1)
        )
        object.__setattr__(self, "plaquettes", plaqs)

    # index helpers -----------------------------------------------------
    def site(self, i: int, a: int) -> int:
        return 2 * i + a

    def leg(self, i: int, a: int) -> int:
        return a * (self.L - 1) + i

    def rung(self, i: int) -> int:
        return 2 * (self.L - 1) + i

    def divergence_matrix(self) -> np.ndarray:
        """D[s, l] = +1 if link l leaves s, -1 if it enters s.  div E = D @ E."""
        D = np.zeros((self.n_sites, self.n_links), dtype=np.int64)
        for l in range(self.n_links):
            D[self.link_src[l], l] += 1
            D[self.link_dst[l], l] -= 1
        return D
