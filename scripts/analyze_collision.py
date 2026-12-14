"""Compare the interaction region with isolated-packet controls. No fitted trajectories."""
from pathlib import Path
import json
import numpy as np

ROOT = Path("results/scattering")
CASES = {
    "fixed": "pair_chi112_dt0.8_two0", "adaptive": "pair_chi112_dt0.8_two128",
    "expanded": "expanded_dt0.8_two0", "short": "pair_chi112_dt0.4_two0",
    "close": "close_chi128_dt0.8_two0", "close_short": "close_chi128_dt0.4_two0",
    "isolated": "isolated_chi128_dt0.8_two0",
    "single": "single_chi112_dt0.8_two0", "control": "single_chi112_dt0.8_two128",
}


def read(path):
    return json.loads(path.read_text())


def summarize(data, count, vac):
    rows=[]
    for r in data["rows"]:
        b = np.array(r["profiles"]["b_tilde"])-vac["densities"]["b_tilde"]
        np.testing.assert_allclose(b.sum(), count, atol=1.e-7)
        x=np.arange(len(b))
        y=np.array(r["Y"])-vac["Y"]
        p = dict(t=round(r["t"],6), centers=[], edge=float(abs(b[[0,1,-2,-1]]).sum()),
                 central4=r["central4"], central6=r["central6"], near=sum(r["near_y"]),
                 junctions=y.sum()/count, dE=r["energy"]-data["rows"][0]["energy"],
                 prob_one=r["prob_one"][7], trunc=r["truncation"])
        for sl in ([slice(None)] if count==1 else [slice(0,8),slice(8,16)]):
            p["centers"].append(float(b[sl]@x[sl]/b[sl].sum()))
        if count==2:
            p["distance"]=p["centers"][1]-p["centers"][0]
        else:
            p["width"] = float(np.sqrt(max(0.,(x-p["centers"][0])**2@b/b.sum())))
        rows.append(p)
    return rows


def compare(a, b, key):
    other = {p["t"]:p[key] for p in b}
    diffs = [(p["t"], abs(p[key]-other[p["t"]])) for p in a if p["t"] in other]
    return dict(last_common=diffs[-1][0], max_difference=max(d[1] for d in diffs))


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs=plt.subplots(2,2,figsize=(11,6.9),layout="constrained",sharex=True)
    colors=["#126d6a","#ac4f23","#53488e"]
    labels=["Fixed χ=112","Two-site χ≤128","Expanded χ≤160"]
    for ax,(k,title,f) in zip(axs.flat, [
            ("distance","Separation of half-chain centroids (rungs)",1),
            ("central4","Both inside the middle four rungs (%)",100),
            ("near","Nearby junction pairs per 100 states",100),
            ("junctions","Excess empty junctions per baryon",1)]):
        for i, name in enumerate(["fixed","adaptive","expanded"]):
            ax.plot([r["t"] for r in rows[name]],[f*r[k] for r in rows[name]],
                    lw=1.7,ms=4,marker=["o","s","^"][i],linestyle=["-","--",":"][i],
                    color=colors[i],label=labels[i],mfc="white")
        ax.set(title=title,xlim=(-1,53))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
    axs[0,0].legend(fontsize=9,frameon=False)
    axs[0,1].plot([r["t"] for r in rows["control"]],[100*r["central4"]**2 for r in rows["control"]],
                  color="#545b63",linestyle="-.",lw=1.4,label="Isolated probability squared")
    axs[0,1].legend(handles=axs[0,1].lines[-1:],loc="upper left",fontsize=9,frameon=False)
    axs[1,1].set_ylim(0.49,.62)
    for ax in axs[1]:
        ax.set_xlabel("Time after release")
    fig.suptitle("Two incoming uud packets    /    L = 16,  m = 1,  gE = 2,  gB = 0.3,  U = 3",weight="bold")
    fig.savefig(ROOT/"contact.png",dpi=150)
    plt.close(fig)

    series = [read(ROOT/f"hit16_{CASES[name]}.json")["rows"] for name in ("fixed","single")]
    t = [r["t"] for r in series[0]]
    if len(t)!=len(series[1]):
        return
    pair,one = [np.array([r["profiles"]["b_tilde"] for r in run]) for run in series]
    y = np.array([r["Y"] for r in series[0]])
    fig,axes = plt.subplots(1,3,figsize=(11,5.1),layout="constrained",sharey=True)
    delta=pair-one-one[:,::-1]
    for i,(ax,values,name) in enumerate(zip(axes,[pair,y,delta],
              ["Improved baryon density","Junctions at q = 0","Density minus isolated sum"])):
        bound=np.abs(values).max()
        im=ax.imshow(values, origin="lower",interpolation="nearest",aspect="auto",
                     cmap="RdBu_r" if i==2 else "viridis",vmin=-bound if i==2 else 0,vmax=bound,
                     extent=(-.5,15.5,-t[1]/2,t[-1]+t[1]/2))
        ax.set(title=name,xlabel="Rung",xticks=[0,3,6,9,12,15])
        ax.axhline(35.2,color="white" if i!=2 else "black",alpha=.8,lw=1,ls="--")
        fig.colorbar(im,ax=ax,orientation="horizontal",shrink=.9,pad=.04)
    axes[0].set_ylabel("Time after release")
    fig.suptitle("L = 16    /    Fixed χ = 112    /    Dashed line at t = 35.2",fontweight="bold")
    fig.savefig(ROOT/"profiles.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for ax,k,title in zip(axes,["distance","central6","near"],
                           ["Centroid separation","Both in central six (%)","Nearby Y pairs per 100 states"]):
        for name,color,label in [("close","#ae5929","Closer start"),("fixed","#006965","Wider start")]:
            row=rows[name]
            ax.plot([r["t"] for r in row],[r[k]*(1 if k=="distance" else 100) for r in row],
                    marker="o",lw=1.6,ms=4,color=color,label=label)
        ax.set(xlim=(-.5,39),xlabel="Time after release",title=title)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
    axes[0].legend(frameon=False)
    fig.suptitle("Initial spacing check    /    L = 16    /    One-site TDVP",weight="bold")
    fig.savefig(ROOT/"spacing.png",dpi=150)
    plt.close(fig)


def main():
    vac=read(Path("results/incoming/hit16_vac.json"))
    result={}
    for k,name in CASES.items():
        data=read(ROOT/f"hit16_{name}.json")
        n=1 if k in ("single","control","isolated") else 2
        rows=summarize(data,n,vac)
        rate=(rows[1]["centers"][0]-rows[0]["centers"][0])/rows[1]["t"]
        item=dict(seconds=data["seconds"],status=data["status"],initial_rate=rate,
                  max_drift=max(abs(r["dE"]) for r in rows),
                  y_range=[min(r["junctions"] for r in rows),max(r["junctions"] for r in rows)],rows=rows)
        if n==2:
            item.update(closest=min(rows,key=lambda r:r["distance"]),
                        peak4=max(rows,key=lambda r:r["central4"]),peak_near=max(rows,key=lambda r:r["near"]))
        result[k]=item
        print(k,item["status"],rows[-1]["t"],item["seconds"],item["y_range"])
    rows={k:v["rows"] for k,v in result.items()}
    for n in ("short","adaptive","expanded"):
        result[n]["vs_fixed"]={k:compare(rows["fixed"],rows[n],k)
                                for k in ("distance","central4","near","junctions")}
    result["close_short"]["vs_close"]={k:compare(rows["close"],rows["close_short"],k)
                                       for k in ("distance","central4","near","junctions")}
    scan=[]
    for path in sorted(ROOT.glob("scan*.json")):
        d=read(path)
        scan.append(dict(file=path.name,params=d["params"],chi=d["chi"],curvature=d["curvature"],
                         velocity=d["velocity"][0],Y_mean=float(np.mean([a["Y_sum"] for a in d["refs"]])),
                         edge_max=max(a["edge"] for a in d["refs"])))
    result["scan"]=scan
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    figure(rows)


if __name__=="__main__":
    main()
