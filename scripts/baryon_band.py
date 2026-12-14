"""Twisted periodic ED at fixed canonical momentum. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from z3ladder import Ladder, Params, baryon_sector
from z3ladder.spectroscopy import junction, solve


def measure(vac, baryon, p, phase, indices):
    b = vac.momentum_basis(0)
    h = (b.T @ vac.hamiltonian(p, baryon_phase=phase) @ b).tocsr()
    w, v, err = solve(h, 1)
    source = junction(vac, baryon, b @ v[:, 0])
    e0 = w[0]
    del h, b, v
    full = baryon.hamiltonian(p, baryon_phase=phase)
    for j in indices:
        b = baryon.momentum_basis(j)
        h = (b.T @ full @ b).tocsr()
        w, v, residual = solve(h, 6)
        src = b.T @ source
        weight = np.abs(v.conj().T @ src)**2 / np.vdot(src, src).real
        if np.max(np.abs(w[1::2] - w[::2])) > 1e-7:
            raise RuntimeError(f"incomplete doublet: {w}")
        k = phase if j == 0 else np.pi/2 - phase
        yield dict(k=float(k), j=j, phase=phase, vacuum=e0, vacuum_residual=err,
                   energies=(w-e0).tolist(), residual=residual,
                   Y_weights=weight.reshape(-1, 2).sum(axis=1).tolist(),
                   gap=w[2]-w[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--U", type=float, default=20.)
    parser.add_argument("--intervals", type=int, default=4, help="steps to pi/4")
    args = parser.parse_args()
    if args.intervals < 1:
        parser.error("intervals must be positive")
    p = Params(gE=2, U_dq=args.U)
    lat = Ladder(4, True)
    path = Path(f"results/band_L4_U{args.U:g}_n{args.intervals}.json")
    inputs = [Path(__file__), Path("z3ladder/spectroscopy.py"), Path("z3ladder/ed.py"), Path("z3ladder/lattice.py")]
    digest = hashlib.sha256(b''.join(f.read_bytes() for f in inputs)).hexdigest()
    data = dict(L=4, params=vars(p), sha256=digest, rows=[])
    if path.exists():
        data = json.loads(path.read_text())
        if data["sha256"] != digest:
            raise ValueError(f"source changed, move previous output {path} before rerunning")
    vac, baryon = [baryon_sector(lat, f) for f in ("", "uud")]
    for i, phase in enumerate(np.linspace(0., np.pi/4, args.intervals+1)):
        if any(row["phase"] == phase for row in data["rows"]):
            continue
        rows = list(measure(vac, baryon, p, phase, [0, 1]))
        print(rows, flush=True)
        data["rows"].extend(rows)
        data["rows"].sort(key=lambda r: r["k"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2)+"\n")
        tmp.replace(path)


if __name__ == "__main__":
    main()
