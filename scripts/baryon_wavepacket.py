"""Single baryon wave packet: release the trapped, boosted baryon and evolve with TDVP.

Both the B=1 state and the vacuum are boosted and evolved with the same
Hamiltonian (kappa = 0); rung profiles are vacuum-subtracted.  Records the
centres of mass of q/3, b~ and I3, widths, energy and truncation.

usage: .venv/bin/python scripts/baryon_wavepacket.py --L 11 --gE 2 --U 20 --kappa 0.25 --k 1.57 --tmax 20
(needs results/mps/trapped_*.pkl from baryon_dispersion.py)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from z3ladder import Ladder, Params  # noqa: E402
from z3ladder.dmrg import Z3LadderModel  # noqa: E402
from z3ladder.dynamics import boost, energy, evolve, rung  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=11)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--gE", type=float, default=2.0)
    ap.add_argument("--gB", type=float, default=0.5)
    ap.add_argument("--U", type=float, default=20.0)
    ap.add_argument("--kappa", type=float, default=0.25)
    ap.add_argument("--chi_gs", type=int, default=300)
    ap.add_argument("--k", type=float, default=np.pi / 2)
    ap.add_argument("--tmax", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--chi", type=int, default=200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    lat = Ladder(a.L)
    L = a.L
    gtag = f"L{a.L}_m{a.m}_gE{a.gE}_gB{a.gB}_U{a.U}_k{a.kappa}_chi{a.chi_gs}"
    tag = f"{gtag}_p{a.k:.3f}_chi{a.chi}"
    M0 = Z3LadderModel(lat, Params(m=a.m, gE=a.gE, gB=a.gB, U_dq=a.U))
    series = {}
    for label in ("vac", "uud"):
        with open(out / "mps" / f"trapped_{label}_{gtag}.pkl", "rb") as f:
            psi = boost(pickle.load(f), M0, a.k, kind="btilde")
        rows = []
        t0 = time.time()

        def cb(t, ps, eng, rows=rows):
            d = M0.densities(ps)
            rows.append({
                "t": t, "E": energy(ps, M0), "chi": int(max(ps.chi)),
                "trunc": float(eng.trunc_err.eps) if hasattr(eng, "trunc_err") else 0.0,
                **{k: rung(d[k], L).tolist() for k in ("b_naive", "b_tilde", "i3")},
            })
            print(f"[{tag}] {label} t={t:5.2f} chi={rows[-1]['chi']} E={rows[-1]['E']:.6f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

        evolve(psi, M0, a.tmax, a.dt, a.chi, a.every, callback=cb)
        series[label] = rows

    x = np.arange(L)
    res = {"L": L, "params": vars(M0.params), "kappa": a.kappa, "k": a.k, "dt": a.dt, "chi": a.chi,
           "t": [r["t"] for r in series["uud"]], "E_uud": [r["E"] for r in series["uud"]],
           "E_vac": [r["E"] for r in series["vac"]], "chi_uud": [r["chi"] for r in series["uud"]],
           "trunc_uud": [r["trunc"] for r in series["uud"]]}
    for key in ("b_naive", "b_tilde", "i3"):
        prof = np.array([r[key] for r in series["uud"]]) - np.array([r[key] for r in series["vac"]])
        res[key] = prof.tolist()
        w = prof / prof.sum(axis=1, keepdims=True)
        xc = w @ x
        res[f"xcm_{key}"] = xc.tolist()
        res[f"width_{key}"] = np.sqrt(np.maximum(w @ x**2 - xc**2, 0)).tolist()
    (out / f"wavepacket_{tag}.json").write_text(json.dumps(res, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array(res["t"])
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, key, lab in zip(axes, ("b_naive", "b_tilde", "i3"), ("naive q/3", "improved b~", "I3")):
        im = ax.imshow(np.array(res[key]), origin="lower", aspect="auto", cmap="RdBu_r",
                       extent=(-0.5, L - 0.5, t[0], t[-1]), vmin=-0.6, vmax=0.6)
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("rung")
        ax.set_ylabel("t")
    fig.colorbar(im, ax=axes[2])
    for key, lab in (("b_naive", "q/3"), ("b_tilde", "b~"), ("i3", "I3")):
        axes[3].plot(t, res[f"xcm_{key}"], label=f"x_cm {lab}")
    axes[3].set_xlabel("t")
    axes[3].legend(fontsize=7)
    axes[3].set_title("centres of mass", fontsize=9)
    fig.suptitle(f"baryon packet, L={L}, gE={a.gE}, U_dq={a.U}, kappa={a.kappa}, k={a.k:.2f}, chi={a.chi}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"wavepacket_{tag}.png", dpi=140)
    print("saved", out / f"wavepacket_{tag}.png")


if __name__ == "__main__":
    main()
