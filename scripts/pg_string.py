"""Break a stretched baryon arm in the dressed vacuum of an open ladder.

A uu + flux-junction core sits at rungs c-1, c. The third quark (`--far u|d`)
sits at the end of a string of `--arm` links (odd). `--far vac` evolves the
vacuum itself. The post-quench couplings may rescale the wrapping matrix
elements (--wh, --wp); the initial state always belongs to the full theory.

Every cut stores P(u, d, e0, e1): net flavours of the left window and the two
leg fluxes. Any c-dependent or c-independent window observable follows.
`frag` classifies the state by the outermost flux-closed cuts of the arm, `splits` counts breaks into a baryon and a charged meson.

    .venv/bin/python scripts/pg_string.py --gE 1 --far d --tmax 6
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params
from z3ladder.rungtebd import Evolver, cool

MPS = Path("results/mps")


def vacuum(lat, p, chi, slow=1):
    """slow multiplies the imaginary time; light quarks need more than the default 2.55."""
    key = [lat.L, vars(p), chi] + ([slow] if slow != 1 else [])
    tag = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    path = MPS / f"rungvac_{tag}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    E, psi, hist = cool(lat, p, chi, ((.2, 9*slow), (.05, 12*slow), (.0125, 12)), 1e-11)
    out = dict(E=E, history=hist, psi=psi)
    MPS.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_bytes(pickle.dumps(out, protocol=5))
    tmp.replace(path)
    return out


def string_state(lat, psi, c, arm, far):
    """Junction at the eps=-1 site of rung c, leg a. Arm to the right along leg a."""
    a = 1 - c % 2  # eps = (-1)^(c+a) = -1
    quarks = [(lat.site(c-1, a), "u"), (lat.site(c, 1-a), "u"), (lat.site(c+arm, a), far)]
    flux = {lat.leg(c-1, a): 1, lat.rung(c): 1 if a else -1}
    flux.update({lat.leg(x, a): -1 for x in range(c, c+arm)})
    return psi.create(quarks, flux)


def record(psi, ev, t, cuts, lost):
    d = psi.densities()
    none, core, far = psi.fragments(cuts)
    frag = dict(none=none, **{n: [[*map(int, k), round(w, 9)] for k, w in sorted(f.items()) if w > 1e-8]
                              for n, f in (("core", core), ("far", far))})
    return dict(t=round(t, 10), discarded=psi.discarded, energy=float(ev.energy(psi)), chi=max(psi.chi()),
                S=[round(x, 6) for x in psi.entropy()], frag=frag, splits=psi.charged_splits(cuts),
                **{k: np.round(v, 8).tolist() for k, v in d.items()},
                cuts=[[[*k, round(w, 9)] for k, w in sorted(cut.items()) if w > 1e-7] for cut in psi.cuts()],
                wrap={x: [float(y) for y in ev.wrap_currents(psi, x)] for x in cuts})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--gE", type=float, required=True)
    ap.add_argument("--gB", type=float, default=.5)
    ap.add_argument("--m", type=float, default=1.)
    ap.add_argument("--U", type=float, default=0.)
    ap.add_argument("--centre", type=int, default=4)
    ap.add_argument("--arm", type=int, default=3)
    ap.add_argument("--far", choices=("u", "d", "vac"), required=True)
    ap.add_argument("--wh", type=float, default=1.)
    ap.add_argument("--wp", type=float, default=1.)
    ap.add_argument("--gB-post", type=float, help="plaquette coupling after the quench (default: --gB)")
    ap.add_argument("--chi", type=int, default=200)
    ap.add_argument("--chi-vac", type=int, default=96)
    ap.add_argument("--slow", type=int, default=1, help="multiplies the cooling time of the vacuum")
    ap.add_argument("--dt", type=float, default=.1)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--tmax", type=float, default=6.)
    ap.add_argument("--save", type=Path, help="directory for the MPS at integer times")
    ap.add_argument("--out", type=Path, default=Path("results/pg_string"))
    a = ap.parse_args()
    name = (f"{a.far}_L{a.L}_c{a.centre}_arm{a.arm}_gE{a.gE:g}_gB{a.gB:g}_m{a.m:g}_U{a.U:g}"
            f"_wh{a.wh:g}_wp{a.wp:g}_chi{a.chi}_dt{a.dt:g}")
    if a.gB_post is not None:
        name += f"_post{a.gB_post:g}"
    path = a.out / f"{name}.json"
    if path.exists():
        print("exists", path)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    lat, start = Ladder(a.L), time.monotonic()
    p0 = Params(gE=a.gE, gB=a.gB, m=a.m, U_dq=a.U)
    vac = vacuum(lat, p0, a.chi_vac, a.slow)
    psi = vac["psi"].copy()
    if a.far != "vac":
        string_state(lat, psi, a.centre, a.arm, a.far)
    psi.discarded = 0.
    p = Params(gE=a.gE, gB=a.gB if a.gB_post is None else a.gB_post, m=a.m, U_dq=a.U, wrap_hop=a.wh, wrap_plaq=a.wp)
    ev = Evolver(lat, p, a.dt, 2)
    # Track the wrap current on every cut of the arm.
    cuts = range(a.centre+1, a.centre+a.arm+1)
    rows, n = [record(psi, ev, 0., cuts, 0.)], round(a.tmax/a.dt)
    data = dict(inputs={k: v for k, v in vars(a).items() if k not in ("out", "save")}, E_vac=vac["E"], rows=rows)
    for k in range(a.every, n+1, a.every):
        ev.run(psi, a.every, a.chi, 1e-9)
        rows.append(record(psi, ev, k*a.dt, cuts, 0.))
        data.update(seconds=time.monotonic()-start, complete=k + a.every > n)
        if a.save and abs(k*a.dt - round(k*a.dt)) < 1e-9:
            (a.save/f"{name}_t{round(k*a.dt)}.pkl").write_bytes(pickle.dumps(psi, protocol=5))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data) + "\n")
        print(name, k, rows[-1]["chi"], f"{psi.discarded:.1e}", round(rows[-1]["energy"]-rows[0]["energy"], 5),
              round(data["seconds"]), flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
