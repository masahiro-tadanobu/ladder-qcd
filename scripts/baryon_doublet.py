"""Untwisted L=4 two-mode evolution. Both modes share one Hamiltonian."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params, baryon_sector
from z3ladder.particle import particle


def main():
    s = baryon_sector(Ladder(4, True))
    h = s.hamiltonian(Params(gE=2, U_dq=20))
    states, info = zip(*(particle(s, h, j) for j in (0, 1)))
    print(info, flush=True)
    splitting = info[0]["energy"] - info[1]["energy"]
    period = 2*np.pi/abs(splitting)
    # Bound on distance from exact evolution via the integrated residual.
    bound = period * sum(r["residual"] for r in info)/np.sqrt(2)
    rows = []
    for t in np.linspace(0, period, 9):
        psi = (np.exp(-1j*splitting*t)*states[0]+states[1])/np.sqrt(2)
        prof = s.profiles(psi)
        rows.append(dict(t=t, norm=np.linalg.norm(psi), energy=np.vdot(psi, h @ psi).real,
                         **{k: prof[k].reshape(4, 2).sum(axis=1).tolist()
                            for k in ("b_naive", "b_tilde", "i3")}))
    result = dict(L=4, U=20, gE=2, m=1, t_hop=1, gB=0.5, modes=info, period=period,
                  state_error_bound=bound, evolution=rows)
    Path("results/doublet_L4_U20.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
