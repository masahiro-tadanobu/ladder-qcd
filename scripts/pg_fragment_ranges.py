"""Dependence of the break counting on the range of cuts.

Reads the MPS written by `pg_string.py --save DIR` and repeats charged_splits
with the outermost cuts of the arm removed. The vacuum dressing of the junction
and of the far quark sits mostly on those cuts.

    .venv/bin/python scripts/pg_fragment_ranges.py DIR
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RANGES = ((4, 8), (5, 8), (4, 7), (5, 7))


def main():
    out = {}
    for path in sorted(Path(sys.argv[1]).glob("[du]_*.pkl")):
        psi = pickle.loads(path.read_bytes())
        row = out[path.stem] = {}
        for lo, hi in RANGES:
            s = psi.charged_splits(range(lo, hi+1))
            row[f"{lo}-{hi}"] = dict(kept=s["R"], crossed=s["L"], share=s["L"]/(s["L"] + s["R"]),
                                     flavour=s["R-" if path.name[0] == "d" else "R+"]/s["R"])
    Path("results/pg_string/fragments/ranges.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
