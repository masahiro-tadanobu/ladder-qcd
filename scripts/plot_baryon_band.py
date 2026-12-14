"""Cross-check independent solves and plot the finite-volume spectrum."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path("results")
    scan = json.loads((directory / "band_L4_U20_n4.json").read_text())
    packet = json.loads((directory / "doublet_L4_U20.json").read_text())
    rows = scan["rows"]
    if len(rows) != 10:
        raise ValueError("incomplete twist scan")
    for row, mode in zip([rows[0], rows[-1]], packet["modes"]):
        np.testing.assert_allclose(row["energies"][0]+row["vacuum"], mode["energy"], atol=1e-8, rtol=0)
    # At half a twist period the two canonical momenta are gauge/TR partners.
    for key in ["energies", "Y_weights"]:
        np.testing.assert_allclose(rows[4][key], rows[5][key], atol=1e-7, rtol=0)
    rows.pop(5)
    x = np.array([r["k"] for r in rows])
    np.testing.assert_allclose(x, np.arange(9)*np.pi/16)
    e = np.array([r["energies"][::2] for r in rows])
    weight = np.array([r["Y_weights"] for r in rows])
    for k, energies, z in zip(x, e, weight):
        print(f"{k/np.pi:.4f}  {energies[0]:.9f}  {energies[1]-energies[0]:.9f}  {z[0]:.6f}")
    print("max residual", max(max(r["residual"], r["vacuum_residual"]) for r in scan["rows"]))
    evolution = packet["evolution"]
    for key, total in [("b_tilde", 1), ("b_naive", 1), ("i3", .5)]:
        profiles = np.array([r[key] for r in evolution])
        np.testing.assert_allclose(profiles.sum(axis=1), total, atol=1e-10, rtol=0)
        np.testing.assert_allclose(profiles[4], np.roll(profiles[0], 2), atol=1e-10, rtol=0)
    print("energy drift", np.ptp([r["energy"] for r in evolution]))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    colors = ["#006965", "#9b6134", "#667392"]
    for i, label in enumerate(["Lowest", "Second", "Third"]):
        ax.plot(x, e[:, i], color=colors[i], lw=1.5, label=label)
        ax.scatter(x, e[:, i], s=10+105*weight[:, i], c=colors[i], zorder=4)
    ax.set_xticks(x[::2], ["0", "π/8", "π/4", "3π/8", "π/2"])
    ax.set(xlabel="Momentum per rung", ylabel="Energy above twisted vacuum",
           title="Three doublets  ·  marker area grows with Y weight")
    ax.legend(frameon=False, loc="lower left")
    time = [r["t"] for r in evolution]
    for i, name in enumerate(["b_tilde", "i3"]):
        for site, style in [(1, "-"), (3, "--")]:
            bx.plot(time, [r[name][site] for r in evolution], style, marker="o", ms=4,
                    color=colors[i], label=f"{['B̃','I₃'][i]}  rung {site}")
    bx.legend(frameon=False, ncol=2, loc="upper center")
    bx.set(xlabel="Time", ylabel="Signed density per rung", ylim=(0, .86),
           title="Two-mode oscillation  ·  untwisted ring")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=.18)
    fig.suptitle("Periodic ladder    L = 4   /   uud   /   U = 20   /   gE = 2", fontweight="bold")
    fig.savefig(directory / "band_L4_U20.png", dpi=160)


if __name__ == "__main__":
    main()
