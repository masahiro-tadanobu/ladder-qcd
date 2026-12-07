"""端への束縛の評価: dmrg_*.json（--vac 付きで計算したもの）を集計する。

各ファイルについて、真空を差し引いた横木ごとの naive / 改良バリオン数と I3、
重心 x_cm、端の重み（両端 2 本ずつの横木の和）、質量 M_B = E_B - E_vac、
収束診断（最後の 3 スイープのエネルギー変化、打ち切り誤差）を表にする。
κ > 0 のファイルからは M_B(κ) を κ -> 0 に外挿したバルク質量を出す。

usage: .venv/bin/python scripts/analyze_boundary.py results/dmrg_*.json -o results/boundary
"""
import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rung_profile(rec, key, sector="uud"):
    L = rec["L"]
    b = np.asarray(rec[sector][key]).reshape(L, 2).sum(axis=1)
    v = np.asarray(rec["vac"][key]).reshape(L, 2).sum(axis=1)
    return b - v


def summary(rec, sector="uud"):
    L = rec["L"]
    r = rung_profile(rec, "b_naive", sector)
    rt = rung_profile(rec, "b_tilde", sector)
    i3 = rung_profile(rec, "i3", sector)
    x = np.arange(L)
    edge = [0, 1, L - 2, L - 1]
    d = rec[sector]["diagnostics"]
    dv = rec["vac"]["diagnostics"]
    dE = max(np.ptp(d["E_last_sweeps"]), np.ptp(dv["E_last_sweeps"]))
    return {
        "L": L, "gE": rec["params"]["gE"], "U": rec["params"]["U_dq"], "kappa": rec.get("kappa", 0.0),
        "chi": rec["chi_max"], "M_B": rec["mass_B"],
        "x_cm": float(x @ r / r.sum()), "x_cm_tilde": float(x @ rt / rt.sum()), "x_cm_i3": float(x @ i3 / i3.sum()),
        "edge_w": float(r[edge].sum()), "edge_w_tilde": float(rt[edge].sum()),
        "dE_sweeps": float(dE), "trunc": max(d["max_trunc_err_last"], dv["max_trunc_err_last"]),
        "chi_sat": d["chi_saturated"] or dv["chi_saturated"],
        "r": r, "rt": rt, "i3": i3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="results/boundary")
    a = ap.parse_args()
    recs = [json.loads(pathlib.Path(f).read_text()) for f in a.files]
    rows = sorted((summary(r) for r in recs if "vac" in r and "mass_B" in r),
                  key=lambda s: (s["gE"], s["U"], s["kappa"], s["L"], s["chi"]))

    hdr = f"{'gE':>4} {'U':>4} {'kappa':>5} {'L':>3} {'chi':>4} {'M_B':>12} {'x_cm':>6} {'x_cm~':>6} {'x_cmI3':>6} " \
          f"{'edge':>6} {'edge~':>6} {'dE_sw':>8} {'trunc':>8} sat"
    lines = [hdr]
    for s in rows:
        lines.append(f"{s['gE']:>4} {s['U']:>4} {s['kappa']:>5} {s['L']:>3} {s['chi']:>4} {s['M_B']:>12.7f} "
                     f"{s['x_cm']:>6.2f} {s['x_cm_tilde']:>6.2f} {s['x_cm_i3']:>6.2f} {s['edge_w']:>6.3f} "
                     f"{s['edge_w_tilde']:>6.3f} {s['dE_sweeps']:>8.1e} {s['trunc']:>8.1e} {'*' if s['chi_sat'] else ''}")

    # κ -> 0 extrapolation of the bulk mass (only points where the baryon sits in the bulk)
    lines.append("")
    for gE, U, L in sorted({(s["gE"], s["U"], s["L"]) for s in rows if s["kappa"] > 0}):
        pts = [s for s in rows if (s["gE"], s["U"], s["L"]) == (gE, U, L) and s["kappa"] > 0 and s["edge_w"] < 0.1]
        free = [s for s in rows if (s["gE"], s["U"], s["L"]) == (gE, U, L) and s["kappa"] == 0]
        if len(pts) >= 2:
            k = np.array([s["kappa"] for s in pts])
            M = np.array([s["M_B"] for s in pts])
            c1 = np.polyfit(k, M, 1)
            msg = f"gE={gE} U={U} L={L}: bulk M_B(kappa->0) linear = {c1[1]:.5f}"
            if len(pts) >= 3:
                c2 = np.polyfit(k, M, 2)
                msg += f", quadratic = {c2[2]:.5f}"
            if free:
                msg += f";  M_B(kappa=0, open ends) = {free[0]['M_B']:.5f}  -> edge binding ~ {c1[1] - free[0]['M_B']:.4f}"
            lines.append(msg)
        else:
            lines.append(f"gE={gE} U={U} L={L}: fewer than 2 bulk-localised kappa points (edge_w < 0.1)")
    text = "\n".join(lines)
    print(text)
    out = pathlib.Path(a.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.with_suffix(".txt").write_text(text + "\n")

    # profiles: one panel per (gE, U, kappa), curves for each L
    groups = sorted({(s["gE"], s["U"], s["kappa"]) for s in rows})
    fig, axes = plt.subplots(len(groups), 3, figsize=(12, 2.2 * len(groups)), squeeze=False)
    for g, key in enumerate(groups):
        for s in [s for s in rows if (s["gE"], s["U"], s["kappa"]) == key]:
            lab = f"L={s['L']} chi={s['chi']}"
            for col, (k, name) in enumerate((("r", "naive q/3"), ("rt", "improved b~"), ("i3", "I3"))):
                axes[g, col].plot(np.arange(s["L"]), s[k], "o-", ms=3, label=lab)
                axes[g, col].set_title(f"{name}  gE={key[0]} U={key[1]} kappa={key[2]}", fontsize=8)
        for col in range(3):
            axes[g, col].axhline(0, color="gray", lw=0.5)
            axes[g, col].set_xlabel("rung i", fontsize=8)
        axes[g, 0].legend(fontsize=6)
    fig.suptitle("vacuum-subtracted rung profiles of the B=1 ground state", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out.with_suffix(".png"), dpi=140)
    print("saved", out.with_suffix(".txt"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
