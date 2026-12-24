"""Two-point bandwidths of the baryon and the charged meson on the periodic L=4 ladder.

E(k) is the lowest energy of a flavour sector at k=0 and pi/2 per rung (k is
defined modulo pi). `width` = E(pi/2) - E(0). With wrap_hop = wrap_plaq = 0 the
improved density is conserved on each site, so the baryon width must vanish.

    .venv/bin/python scripts/pg_mobility.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params, Sector

OUT = Path("results/pg_mobility/bands_L4.json")
CASES = [dict(gE=gE, gB=gB, U_dq=U, m=m, wrap_hop=h, wrap_plaq=w)
         for gE, gB, U, m in [(2, .5, 0, 1), (2, .5, 20, 1), (1, .5, 0, 1), (.5, .5, 0, 1), (1, .5, 0, .25)]
         for h, w in [(1, 1), (0, 1), (1, 0), (0, 0)]]
CASES += [dict(gE=gE, gB=gB, U_dq=U, m=1, wrap_hop=1, wrap_plaq=1)
          for gE, U in [(2, 0), (2, 20), (1, 0)] for gB in (0, .25, 1, 1.5)]


def main():
    lat = Ladder(4, periodic=True)
    sectors = {"vac": Sector(lat, 4, 4), "uud": Sector(lat, 6, 5), "pi+": Sector(lat, 5, 3)}
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    for case in CASES:
        if any(r["case"] == case for r in rows):
            continue
        p, E = Params(**case), {}
        for name, sec in sectors.items():
            E[name] = [float(sec.lowest(p, momentum_index=j)[0][0]) for j in ((0,) if name == "vac" else (0, 1))]
        row = dict(case=case, E=E, **{k: dict(gap=min(E[k]) - E["vac"][0], width=E[k][1] - E[k][0])
                                      for k in ("uud", "pi+")})
        rows.append(row)
        OUT.write_text(json.dumps(rows, indent=1) + "\n")
        print(*case.values(), "| B", *np.round(list(row["uud"].values()), 6),
              "| pi", *np.round(list(row["pi+"].values()), 6), flush=True)


if __name__ == "__main__":
    main()
