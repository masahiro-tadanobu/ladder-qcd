"""Observables to the right of each cut from results/pg_string.

closed   P(e0 = e1 = 0): no flux crosses, so window charges are c-independent
B1|closed, B0|closed   right side carries baryon number 1 or 0
q/3, Bt  mean right baryon number for c = 0 and c = -1/3
I3       mean right isospin; tag = I3(far u) - I3(far d) for a matching pair

    .venv/bin/python scripts/pg_string_table.py [name substring ...] [--cut X]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DIR = Path("results/pg_string")


def right(row, x, far):
    """Joint distribution (Q, I3, Phi_out_of_left, closed) of rungs >= x."""
    total = dict(u=(3, 0), d=(2, 1), vac=(0, 0))[far]
    t = np.array(row["cuts"][x-1])
    u, d, w = total[0] - t[:, 0], total[1] - t[:, 1], t[:, 4]/t[:, 4].sum()
    return u + d, (u - d)/2, t[:, 2] + t[:, 3], (t[:, 2] == 0) & (t[:, 3] == 0), w


def summary(row, x, far):
    q, i3, phi, closed, w = right(row, x, far)
    c = w @ closed
    b = (q + phi)/3
    return dict(closed=c, B1=w @ (closed & (q == 3)), B0=w @ (closed & (q == 0)),
                q3=w @ q/3, Bt=w @ b, Phi=w @ phi, I3=w @ i3,
                I3_closed0=w @ (i3*(closed & (q == 0))), I3_closed1=w @ (i3*(closed & (q == 3))))


def load(path):
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--cut", type=int)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    for path in sorted(DIR.glob("*.json")):
        if a.names and not any(n in path.name for n in a.names):
            continue
        run = load(path)
        inp, rows = run["inputs"], run["rows"]
        x = a.cut or inp["centre"] + inp["arm"] - 1
        other = path.with_name(path.name.replace("d_", "u_", 1)) if path.name.startswith("d_") else None
        pair = load(other)["rows"] if other and other.exists() else None
        print(f"\n{path.stem}  cut {x}  E_string={rows[0]['energy']-run['E_vac']:.3f}")
        print("   t closed  B1|cl  B0|cl   q/3     Bt     I3    tag   disc    dE   S")
        for k in range(0, len(rows), a.stride):
            r, s = rows[k], summary(rows[k], x, inp["far"])
            tag = summary(pair[k], x, "u")["I3"] - s["I3"] if pair and k < len(pair) else np.nan
            print(f"{r['t']:5.1f} {s['closed']:.3f} {s['B1']/s['closed'] if s['closed'] else 0:6.3f} "
                  f"{s['B0']/s['closed'] if s['closed'] else 0:6.3f} {s['q3']:+.3f} {s['Bt']:+.3f} {s['I3']:+.3f} "
                  f"{tag:+.3f} {r['discarded']:.0e} {r['energy']-rows[0]['energy']:+.3f} {max(r['S']):.2f}")


if __name__ == "__main__":
    main()
