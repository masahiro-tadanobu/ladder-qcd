"""Heatmaps of b_naive, b_tilde, P(junction), I3 from DMRG json files.

usage: .venv/bin/python scripts/plot_profiles.py results/dmrg_L7_*.json -o results/dmrg_L7.png
"""
import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KEYS = [("b_naive", "naive q/3"), ("b_tilde", "improved b~"), ("P_junction", "P(b~=+1)"), ("i3", "isospin I3")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--sector", default="uud")
    a = ap.parse_args()
    recs = [json.loads(pathlib.Path(f).read_text()) for f in a.files]
    fig, axes = plt.subplots(len(recs), len(KEYS), figsize=(3.4 * len(KEYS), 1.5 * len(recs) + 0.7), squeeze=False)
    for row, rec in enumerate(recs):
        L, p, r = rec["L"], rec["params"], rec[a.sector]
        for col, (k, lab) in enumerate(KEYS):
            arr = np.asarray(r[k]).reshape(L, 2).T
            ax = axes[row, col]
            vmax = max(0.5, np.abs(arr).max())
            ax.imshow(arr, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            for (y, x), val in np.ndenumerate(arr):
                ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=6)
                if (x + y) % 2 == 0:  # quark site
                    ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, lw=2, ec="k"))
            ax.set_yticks([0, 1])
            ax.set_xticks(range(L))
            if row == 0:
                ax.set_title(lab, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"gE={p['gE']} U={p['U_dq']}", fontsize=8)
    fig.suptitle(f"B=1 ({a.sector}) DMRG ground state, m={recs[0]['params']['m']}, gB={recs[0]['params']['gB']} (boxed = quark sites)", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
