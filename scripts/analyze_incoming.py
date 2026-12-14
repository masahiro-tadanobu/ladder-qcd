"""Compare charge transport, profile stability and time-step sensitivity."""
import json
import hashlib
from pathlib import Path

import numpy as np

OUT = Path("results/incoming")
PREFIX = "in_L24_U20_c128_v0.006_"


def load(name):
    return json.loads((OUT / (PREFIX+name+".json")).read_text())


def snapshot(row, count, vac):
    x = np.arange(24)
    windows = [slice(None)] if count == 1 else [slice(0, 12), slice(12, 24)]
    answer = dict(t=row["t"], survival=row["survival"], energy=row["energy"],
                  truncation=row["truncation"], prob_one_left=row["prob_one"][11])
    for key in ("b_tilde", "b_naive", "i3"):
        values = np.array(row["profiles"][key])-vac["densities"][key]
        np.testing.assert_allclose(values.sum(), count*(.5 if key == "i3" else 1.), atol=1.e-7)
        centers, widths, charges = [], [], []
        for window in windows:
            z, w = x[window], values[window]
            center = z @ w / w.sum()
            centers.append(center)
            charges.append(w.sum())
            if key == "b_tilde":
                widths.append(np.sqrt((z-center)**2 @ w / w.sum()))
        answer[key] = dict(centers=centers, charges=charges)
        if widths:
            answer[key].update(widths=widths, edge_abs=np.abs(values[[0,1,-2,-1]]).sum(),
                               gap_abs=np.abs(values[10:14]).sum())
    return answer


def summarize(name, vac):
    rec = load(name+"_chi160")
    n = rec["count"]
    velocity = {}
    for k, j in rec["current"].items():
        velocity[k] = [sum(j)] if n == 1 else [sum(j[:11]), sum(j[12:])]
    head = dict(mass=rec["energy"]-vac["energy"], initial_currents=velocity,
                compression_fidelity=rec["fidelity"], sigma=load(name+"_chi160_variance")["sigma"])
    by_method = {}
    for path in sorted(OUT.glob(PREFIX+name+"_chi160_dt*.json")):
        run = json.loads(path.read_text())
        if run["status"] != "complete":
            raise ValueError(f"unfinished: {path}")
        if run["source"] != str(OUT / (PREFIX+name+"_chi160.json")):
            raise ValueError("different initial state")
        series = [snapshot(row, n, vac) for row in run["rows"]]
        for row in series:
            row["dE"] = row["energy"]-series[0]["energy"]
            for key in ("b_tilde", "b_naive", "i3"):
                row[key]["dx"] = (np.array(row[key]["centers"])-series[0][key]["centers"]).tolist()
        by_method[path.stem.split("_chi160_")[1]] = series
    head["runs"] = by_method
    main = by_method["dt0.4_one"]
    check = json.loads(
        (OUT / ("check_"+PREFIX+name+"_chi160_dt0.4_one.json")).read_text())
    if check["sha256"] != hashlib.sha256(Path(check["source"]).read_bytes()).hexdigest():
        raise ValueError("stale current measurement")
    head["final_projection"] = check["projection"]
    head["final_currents"] = {k: [sum(j)] if n == 1 else [sum(j[:11]), sum(j[12:])]
                               for k, j in check["current"].items()}
    for key in ("initial_currents", "final_currents"):
        if not np.all(np.array(head[key]["b_tilde"])*np.array([1, -1][:n]) > 0):
            raise ValueError("wrong direction")
    for key, fine in [("step", "dt0.2_one"), ("bond_and_method", "dt0.2_two192")]:
        ref = by_method["dt0.2_one"] if key != "step" else main
        shared = {r["t"]: np.array(r["b_tilde"]["dx"]) for r in ref}
        errors = [max(abs(shared[r["t"]]-r["b_tilde"]["dx"])) for r in by_method[fine]
                  if r["t"] in shared and r["t"] > 0]
        head[key+"_max_dx_difference"] = max(errors)
    head["max_abs_energy_change"] = max(abs(r["dE"]) for r in main)
    head["max_width_change"] = max(max(abs(np.array(r["b_tilde"]["widths"])-main[0]["b_tilde"]["widths"]))
                                    for r in main)
    head["min_prob_one_left"] = min(r["prob_one_left"] for r in main)
    for method, rows in by_method.items():
        end = rows[-1]
        print(name, method, end["t"], end["survival"], end["dE"], end["b_tilde"])
    return head


def plot(summary, vac):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for col, name in enumerate(["single", "pair"]):
        first = load(name+"_chi160")
        top, bottom = axes[:, col]
        x = np.arange(24)
        for k, label, color, f in [("b_tilde", "B̃", "#006965", 1),
                                   ("b_naive", "q/3", "#587590", 1), ("i3", "2 I₃", "#b96521", 2)]:
            y = np.array(first["profiles"][k])-vac["densities"][k]
            top.plot(x, f*y, label=label, color=color, marker="o", ms=3)
        top.axhline(0, color="#333333", lw=.5)
        top.set(xlabel="Rung", ylabel="Signed density at release", xticks=[0,5,10,15,20,23],
                title=["One uud packet", "Two incoming uud packets"][col])
        top.legend(frameon=False, ncol=3, fontsize=9, loc="upper center")
        top.set_ylim(-.27, .98)
        for key, rows in summary[name]["runs"].items():
            t = [r["t"] for r in rows]
            dx = np.array([r["b_tilde"]["dx"] for r in rows])
            for i in range(dx.shape[1]):
                label = ("Left" if i == 0 else "Right") if col else "Single"
                marker, line = {"dt0.4_one":("o","-"), "dt0.2_one":("x",":"),
                                "dt0.2_two192":("+","--")}[key]
                desc = key.replace("dt","Δt=").replace("_one","").replace("_two192"," 2-site")
                bottom.plot(t, dx[:, i], marker=marker, ls=line, ms=6, lw=1.4,
                            color=["#006965","#b96521"][i], label=label+"  "+desc)
        bottom.axhline(0, color="#333333", lw=.6)
        bottom.set(xlabel="Time after release", ylabel="B̃ centroid shift (rungs)")
        if col:
            bottom.set_ylim(-.058, .082)
        bottom.legend(frameon=False, fontsize=8, ncol=2 if col else 1)
        for ax in [top, bottom]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Open ladder   /   L = 24    U = 20    gE = 2    χ = 160", weight="bold")
    fig.savefig(OUT/"incoming.png", dpi=150)


if __name__ == "__main__":
    vac = load("vac")
    data = {k:summarize(k, vac) for k in ("single", "pair")}
    data["nonadditivity"] = data["pair"]["mass"]-2*data["single"]["mass"]
    data["vacuum_sigma"] = load("vac_variance")["sigma"]
    (OUT/"summary.json").write_text(json.dumps(data, indent=2)+"\n")
    plot(data, vac)
