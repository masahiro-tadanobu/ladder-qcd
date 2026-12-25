"""Numerical errors, transported charges and mechanism controls of pg_string.

Writes results/pg_string/analysis.json. Right side = rungs >= x of cut x.

    .venv/bin/python scripts/pg_string_analysis.py
"""
import json
from pathlib import Path

import numpy as np

from pg_string_table import DIR, load, right, summary

GROUPS = {"gE1_U0": ("gE1_gB0.5_m1_U0", "dt0.1"), "gE2_U0": ("gE2_gB0.5_m1_U0", "dt0.1"),
          "gE2_U20": ("gE2_gB0.5_m1_U20", "dt0.05")}
KEYS = ("closed", "q3", "Bt", "I3")
CUTS = range(3, 10)


def get(group, far="d", wh=1, wp=1, chi=300, dt=None, post=""):
    core, dt0 = GROUPS[group]
    path = DIR / f"{far}_L12_c3_arm5_{core}_wh{wh}_wp{wp}_chi{chi}_{dt or dt0}{post}.json"
    return load(path) if path.exists() else None


def table(run):
    far = run["inputs"]["far"]
    return np.array([r["t"] for r in run["rows"]]), \
        {k: np.array([[summary(r, x, far)[k] for x in CUTS] for r in run["rows"]]) for k in KEYS}


def difference(a, b, tmax):
    """Largest |a-b| over cuts and times t <= tmax, per observable."""
    t, A = table(a)
    s, B = table(b)
    pick = [int(np.argmin(abs(s - x))) for x in t]
    assert np.allclose(s[pick], t)
    on = t <= tmax + 1e-9
    return {k: float(abs(A[k][on] - B[k][pick][on]).max()) for k in KEYS}


def average(run, x, lo=2., hi=3.):
    """Window charges averaged over lo <= t <= hi."""
    S = [summary(r, x, run["inputs"]["far"]) for r in run["rows"] if lo - 1e-9 <= r["t"] <= hi + 1e-9]
    return {k: float(np.mean([v[k] for v in S])) for k in S[0]}


def longer(group):
    """L=14 with the string one rung further from both ends; its cut x+1 matches cut x."""
    core, dt = GROUPS[group]
    path = DIR / f"d_L14_c4_arm5_{core}_wh1_wp1_chi300_{dt}.json"
    return load(path) if path.exists() else None


def integer_b(row, x, far):
    """Distribution of the integer right charge (c = -1/3)."""
    q, _, phi, _, w = right(row, x, far)
    b = np.rint((q + phi)/3).astype(int)
    assert np.all((q + phi) % 3 == 0)
    return {int(n): float(w[b == n].sum()) for n in np.unique(b)}


def continuity(run):
    """Max mismatch of Bt(t)-Bt(0) and the integrated wrap currents, over tracked cuts."""
    rows, far = run["rows"], run["inputs"]["far"]
    t = np.array([r["t"] for r in rows])
    out = {}
    for x in rows[0]["wrap"]:
        J = np.array([r["wrap"][x] for r in rows])
        cum = np.vstack([[0, 0], np.cumsum((J[1:] + J[:-1])/2*np.diff(t)[:, None], axis=0)])
        dB = np.array([summary(r, int(x), far)["Bt"] for r in rows])
        dB = -(dB - dB[0])  # charge gained by the left side
        out[x] = dict(left_gain=float(dB[-1]), hop=float(cum[-1, 0]), plaq=float(cum[-1, 1]),
                      mismatch=float(abs(dB - cum.sum(axis=1)).max()))
    return out


def main():
    out = {}
    for g in GROUPS:
        base = get(g)
        far = "d"
        t, T = table(base)
        o = out[g] = {}
        o["chi_error"] = {tm: difference(get(g, chi=150), base, tm) for tm in (2, 3, 4)}
        fine = get(g, dt="dt0.05") if g == "gE2_U0" else None
        if fine:
            o["dt_error"] = {tm: difference(base, fine, tm) for tm in (2, 3, 4)}
        o["continuity"] = continuity(base)
        u = get(g, "u")
        k3 = int(np.argmin(abs(t - 3)))
        o["t3"] = {}
        for x in CUTS:
            d3, u3 = summary(base["rows"][k3], x, "d"), summary(u["rows"][k3], x, "u")
            tag0 = u3["I3_closed0"]/u3["B0"] - d3["I3_closed0"]/d3["B0"]
            o["t3"][x] = dict(closed=d3["closed"], B0=d3["B0"], B1=d3["B1"], tag=u3["I3"] - d3["I3"],
                              tag_closed_B0=tag0, dq3=d3["q3"] - T["q3"][0][x-3], dBt=d3["Bt"] - T["Bt"][0][x-3])
            q3, bt = T["q3"][:k3+1, x-3], T["Bt"][:k3+1, x-3]
            phi = 3*(bt - q3)  # B(c) = q3 - c*phi for the right side
            o["t3"][x]["c_dyn"] = float(np.cov(q3, phi)[0, 1]/phi.var(ddof=1)) if phi.std() > 1e-3 else None
        o["average"] = {"full": {x: average(base, x) for x in CUTS}, "chi150": {x: average(get(g, chi=150), x) for x in CUTS},
                        "far_u": {x: average(u, x) for x in CUTS}}
        if longer(g):
            big = longer(g)
            o["average"]["L14"] = {x: average(big, x+1) for x in CUTS}
        o["controls_t3"] = {}
        for name, kw in {"full": {}, "nohop": dict(wh=0), "noplaq": dict(wp=0), "nowrap": dict(wh=0, wp=0),
                         "gB0": dict(post="_post0"), "gB1": dict(post="_post1")}.items():
            run = get(g, **kw)
            if run is None:
                continue
            o["average"][name] = {x: average(run, x) for x in CUTS}
            r0, r3 = run["rows"][0], min(run["rows"], key=lambda r: abs(r["t"] - 3))
            o["controls_t3"][name] = {x: dict(
                P_b1_0=integer_b(r0, x, far).get(1, 0.), P_b1=integer_b(r3, x, far).get(1, 0.),
                P_bm1=integer_b(r3, x, far).get(-1, 0.),
                **{k: float(v) for k, v in summary(r3, x, far).items()}) for x in CUTS}
    fine = load(DIR/"fine_L12_c3_arm5_gE2_U20_chi150_dt0.05_every1.json")
    out["gE2_U20"]["continuity_fine_sampling"] = continuity(fine)
    Path(DIR/"analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for g, o in out.items():
        print("\n==", g)
        for k in ("chi_error", "dt_error"):
            for tm, v in o.get(k, {}).items():
                print(k, "t <=", tm, {a: round(b, 4) for a, b in v.items()})
        print("continuity", {x: round(v["mismatch"], 4) for x, v in o["continuity"].items()})
        for x, v in o["t3"].items():
            print("t=3 cut", x, {k: None if a is None else round(float(a), 3) for k, a in v.items()})
        for x in (4, 5, 6, 7):
            print("mean over t = 2..3, cut", x)
            for n, v in o["average"].items():
                v = v[x]
                print(f"  {n:7s} closed {v['closed']:.4f} B1 {v['B1']:.4f} B0 {v['B0']:.4f} "
                      f"I3|B0 {v['I3_closed0']/v['B0']:+.3f} q3 {v['q3']:+.4f} Bt {v['Bt']:+.4f} I3 {v['I3']:+.4f}")


if __name__ == "__main__":
    main()
