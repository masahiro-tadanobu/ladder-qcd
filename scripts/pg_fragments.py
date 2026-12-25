"""Where baryon number and flavour end up once the string is broken.

Input: results/pg_string/fragments (scripts/pg_string.py). A flux-closed cut
alone does not prove a break: if the far quark hops inwards the string only
retracts and leaves nothing behind. Counted here are configurations with a
closed cut in the arm that has a charged meson (B = 0, I3 = +-1) on one side:

    kept      baryon on the junction side, charged meson on the far side
    crossed   charged meson on the junction side, baryon on the far side
    flavour   kept events whose meson carries the isospin sign of the far quark

All three are c-independent and do not single out a cut.

    .venv/bin/python scripts/pg_fragments.py      # writes fragments/summary.json
"""
import json
from pathlib import Path

import numpy as np

DIR = Path("results/pg_string/fragments")
CASES = {"gE1_m1_U0": (1, 1, 0, .1), "gE1_m0_U0": (1, 0, 0, .1), "gE2_m1_U0": (2, 1, 0, .1),
         "gE2_m0_U0": (2, 0, 0, .1), "gE2_m1_U20": (2, 1, 20, .05)}
SHOW = ("kept", "crossed", "share", "flavour", "closed")


def load(case, far="d", wrap=1, chi=400, dt=None):
    gE, m, U, dt0 = CASES[case]
    path = DIR / f"{far}_L12_c3_arm5_gE{gE}_gB0.5_m{m}_U{U}_wh{wrap}_wp{wrap}_chi{chi}_dt{dt or dt0:g}.json"
    run = json.loads(path.read_text()) if path.exists() else None
    return run if run and run["complete"] else None


def series(run):
    rows, own = run["rows"], "R" + {"u": "+", "d": "-"}[run["inputs"]["far"]]
    P = {k: np.array([r["splits"][k] for r in rows]) for k in rows[0]["splits"]}
    out = dict(t=np.array([r["t"] for r in rows]), kept=P["R"], crossed=P["L"], share=P["L"]/(P["L"] + P["R"]),
               flavour=P[own]/P["R"], closed=np.array([1 - r["frag"]["none"] for r in rows]),
               discarded=np.array([r["discarded"] for r in rows]),
               dE=np.array([r["energy"] - rows[0]["energy"] for r in rows]))
    return out


def deviation(a, b, tmax, key):
    """Largest difference of two runs on common times up to tmax."""
    i = [(int(np.argmin(abs(b["t"] - t))), k) for k, t in enumerate(a["t"]) if t <= tmax + 1e-9]
    assert all(abs(b["t"][j] - a["t"][k]) < 1e-9 for j, k in i)
    return max(abs(a[key][k] - b[key][j]) for j, k in i)


def main():
    out = {}
    for case in CASES:
        for far, wrap in (("d", 1), ("u", 1), ("d", 0)):
            runs = {chi: load(case, far, wrap, chi) for chi in (200, 400, 600)}
            runs = {k: series(v) for k, v in runs.items() if v}
            if not runs:
                continue
            best = max(runs)
            s = runs[best]
            key = f"{case}_far{far}_wrap{wrap}"
            out[key] = dict(chi=best, **{k: v.tolist() for k, v in s.items()})
            print(f"\n{key} chi={best}\n   t   " + "  ".join(f"{k:>7s}" for k in SHOW) + "   disc     dE")
            for k in range(0, len(s["t"]), 5):
                print(f"{s['t'][k]:5.1f}  " + "  ".join(f"{s[n][k]:7.4f}" for n in SHOW)
                      + f"  {s['discarded'][k]:.0e} {s['dE'][k]:+.3f}")
            for chi in sorted(runs)[:-1]:
                err = {tm: {k: float(deviation(runs[chi], s, tm, k)) for k in SHOW} for tm in (2, 3, 4)}
                out[key][f"error_chi{chi}"] = err
                for tm, e in err.items():
                    print(f"  |chi{chi}-chi{best}| t<={tm} " + " ".join(f"{k} {v:.4f}" for k, v in e.items()))
    # One step finer dt, a longer lattice and a colder vacuum, all against chi = 200, L = 12.
    print("\nother errors, wrap = 1, far d: largest change for t <= 3 (dt) or t <= tmax")
    for case, (gE, m, U, dt) in CASES.items():
        base = series(load(case, chi=200))
        core = f"arm5_gE{gE}_gB0.5_m{m}_U{U}_wh1_wp1_chi200"
        for name, path in dict(dt=DIR/f"d_L12_c3_{core}_dt{dt/2:g}.json", L14=DIR/f"d_L14_c4_{core}_dt{dt:g}.json",
                               vacuum=DIR/"slow4"/f"d_L12_c3_{core}_dt{dt:g}.json").items():
            if path.exists():
                other = series(json.loads(path.read_text()))
                tm = min(4., other["t"][-1])
                e = {k: float(deviation(other, base, tm, k)) for k in SHOW}
                out[f"{case}_fard_wrap1"][f"error_{name}"] = dict(tmax=tm, **e)
                print(f"  {case:11s} {name:7s} t<={tm:g} " + " ".join(f"{k} {v:.4f}" for k, v in e.items()))
    (DIR / "summary.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
