"""B = 1 ground state on a small ladder: compare the quark (naive) baryon
density, the improved (junction) baryon density, and the isospin density.

usage: python3 scripts/baryon_ground_state.py --L 4 --gE 1 --gB 0.5 --U 0 5 20
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params, baryon_sector  # noqa: E402


def ground_multiplet(S, p, k=6, tol=1e-8, momentum_index=None):
    """Probability distribution averaged over the (possibly degenerate) ground multiplet."""
    w, v = S.lowest(p, k=k, momentum_index=momentum_index)
    deg = int(np.sum(w < w[0] + tol))
    prob = np.mean([np.abs(v[:, j]) ** 2 for j in range(deg)], axis=0)
    return w, deg, prob


def analyse(S, prob):
    L = S.lat.L
    jun = S.btilde == 1
    r = lambda a: (prob @ a).reshape(L, 2).T  # (leg, rung)
    return {
        "b_naive": r(S.q / 3.0),
        "b_tilde": r(S.btilde.astype(float)),
        "P_junction": r(jun.astype(float)),
        "i3": r((S.qu - S.qd) / 2.0),
        "Q": r((2 * S.qu - S.qd) / 3.0),
        "P_jun_on_q": {int(k): float(prob @ (jun & (S.q == k)).any(1)) for k in (2, 1, 0)},
        "P_diquark": float(prob @ (S.q == 2).any(1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--periodic", action="store_true", help="close both legs along the rungs (even L)")
    ap.add_argument("--momentum-index", type=int, help="periodic momentum k=2*pi*index/L, 0 <= index < L/2")
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--gE", type=float, default=1.0)
    ap.add_argument("--gB", type=float, default=0.5)
    ap.add_argument("--U", type=float, nargs="+", default=[0.0, 5.0, 20.0])
    ap.add_argument("--flavors", default="uud")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    if a.momentum_index is not None and (not a.periodic or not 0 <= a.momentum_index < a.L // 2):
        ap.error("--momentum-index requires --periodic and 0 <= index < L/2")
    try:
        lat = Ladder(a.L, periodic=a.periodic)
    except ValueError as exc:
        ap.error(str(exc))
    S = baryon_sector(lat, a.flavors)
    boundary = "periodic" if a.periodic else "open"
    print(f"L={a.L} ({boundary}) sector {a.flavors}: dim = {S.dim}")
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("b_naive", "naive  q/3"), ("b_tilde", "improved  b~"), ("P_junction", "P(b~=+1)"), ("i3", "isospin  I3")]
    fig, axes = plt.subplots(len(a.U), len(keys), figsize=(3.2 * len(keys), 1.6 * len(a.U) + 0.6), squeeze=False)
    summary = []
    for row, U in enumerate(a.U):
        p = Params(t=a.t, m=a.m, gE=a.gE, gB=a.gB, U_dq=U)
        w, deg, prob = ground_multiplet(S, p, momentum_index=a.momentum_index)
        res = analyse(S, prob)
        summary.append({"params": vars(p), "periodic": a.periodic, "momentum_index": a.momentum_index,
                        "E0": float(w[0]), "low_energies": w.tolist(), "degeneracy": deg,
                        "P_jun_on_q": res["P_jun_on_q"], "P_diquark": res["P_diquark"],
                        **{k: res[k].tolist() for k, _ in keys}})
        print(f"\nU_dq={U}: E0={w[0]:.6f} (deg {deg})  P(diquark)={res['P_diquark']:.3f}  "
              f"P(junction on q=2/1/0 site)={res['P_jun_on_q']}")
        for k, lab in keys:
            print(f"  {lab:>14}: top {np.round(res[k][1], 3)}\n  {'':>14}  bot {np.round(res[k][0], 3)}")
            ax = axes[row, len(keys) - len(keys) + keys.index((k, lab))]
            vmax = max(0.5, np.abs(res[k]).max())
            im = ax.imshow(res[k], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
            for (y, x), val in np.ndenumerate(res[k]):
                ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=7)
                if lat.eps[lat.site(x, y)] == 1:
                    ax.text(x - 0.42, y + 0.42, "q", ha="left", va="top", fontsize=5, color="dimgray")
            ax.set_xticks(range(a.L))
            ax.set_yticks([0, 1])
            if row == 0:
                ax.set_title(lab, fontsize=9)
            if k == "b_naive":
                ax.set_ylabel(f"U_dq={U}", fontsize=9)
    sector = f"momentum index {a.momentum_index}" if a.momentum_index is not None else "ground state"
    fig.suptitle(f"Sector {a.flavors or 'vacuum'}, {sector}, L={a.L} ({boundary}), "
                 f"m={a.m}, gE={a.gE}, gB={a.gB}  (q = quark sites)", fontsize=9)
    fig.tight_layout()
    tag = f"L{a.L}_{a.flavors}_m{a.m}_gE{a.gE}_gB{a.gB}"
    if a.periodic:
        tag += "_periodic"
    if a.momentum_index is not None:
        tag += f"_p{a.momentum_index}"
    fig.savefig(out / f"gs_{tag}.png", dpi=150)
    (out / f"gs_{tag}.json").write_text(json.dumps(summary, indent=1))
    print(f"\nsaved {out / f'gs_{tag}.png'}")


if __name__ == "__main__":
    main()
