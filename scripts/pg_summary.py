"""Tabulate c* and window variances from results/pg_static JSON files.

For each file: the central cut (x = L//2), the bulk spread of c* over cuts at
least `--edge` rungs from both ends, and, for vacuum-subtracted uud runs, the
attribution slope <Phi_W>_uud - <Phi_W>_vac on each cut.

    .venv/bin/python scripts/pg_summary.py
    .venv/bin/python scripts/pg_summary.py --edge 3 results/pg_static/vac_L12_*.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def key(d):
    p = d["params"]
    return (d["sector"], p["gE"], p["gB"], p["m"], p["U_dq"], d["kappa"], d["L"], d["chi"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--edge", type=int, default=3, help="rungs excluded at each end for the bulk spread")
    a = ap.parse_args()
    files = a.files or sorted(Path("results/pg_static").glob("*.json"))
    runs = sorted((json.loads(f.read_text()) for f in files), key=key)
    print("sector gE gB U kappa L chi | c*(centre) var_Q3 var_Bt | bulk c* min..max | trunc sweeps")
    for d in runs:
        L, cuts = d["L"], d["cuts"]
        centre = cuts[L // 2 - 1]
        bulk = [c["cstar"] for c in cuts if a.edge <= c["x"] <= L - a.edge and c["cstar"] is not None]
        span = f"{min(bulk):.6f}..{max(bulk):.6f}" if bulk else "-"
        g = d["diagnostics"]
        p = d["params"]
        cs = centre["cstar"]
        print(f"{d['sector']} {p['gE']} {p['gB']} {p['U_dq']} {d['kappa']} {L} {d['chi']} | "
              f"{cs if cs is None else round(cs, 6)} {centre['var_Q3']:.6f} {centre['var_Bt']:.6f} | "
              f"{span} | {g['max_trunc_err_last']:.1e} {g['n_sweeps']}")

    # Vacuum-subtracted window charges of uud runs, same couplings, trap, L and chi.
    vac = {key(d)[1:]: d for d in runs if d["sector"] == "vac"}
    for d in runs:
        if d["sector"] != "uud":
            continue
        v = vac.get(key(d)[1:])
        p = d["params"]
        print(f"\nuud gE={p['gE']} U={p['U_dq']} kappa={d['kappa']} L={d['L']} chi={d['chi']}"
              + ("" if v else "  (no matching vacuum)"))
        print("x  dQ/3  dPhi  dBt  B_W(c=0)  B_W(c=-1/3)")
        for c in d["cuts"]:
            cv = next((w for w in v["cuts"] if w["x"] == c["x"]), None) if v else None
            dq = c["Q3"] - (cv["Q3"] if cv else 0)
            dphi = c["Phi"] - (cv["Phi"] if cv else 0)
            dbt = c["Bt"] - (cv["Bt"] if cv else 0)
            print(f"{c['x']:2d} {dq:+.5f} {dphi:+.5f} {dbt:+.5f} {dq:+.5f} {dq - dphi / 3:+.5f}")


if __name__ == "__main__":
    main()
