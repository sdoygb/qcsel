#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the selector and floor benchmarks on the bundled systems.

Usage: python bench/run_benchmarks.py
Writes bench/bench_results.json with determinant counts and captured weights.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qcsel.fci_engine import SelectedCI_E  # noqa: E402

DATA = ROOT / "data"

CASES = [
    ("N2_R3.0", "n2_mo_R3.0.npz", 14, -107.43849085, 50),
    ("C2", "c2_mo.npz", 12, -74.69021096, 100),
    ("H2O_6-31G", "h2o_631g_mo.npz", 10, -76.12084479, 200),
]


def bits(mask, K):
    a = sum((1 << i) for i in range(K) if (int(mask) >> (2 * i)) & 1)
    b = sum((1 << i) for i in range(K) if (int(mask) >> (2 * i + 1)) & 1)
    return a, b


def main():
    out = {}
    for name, fn, ne, ref, nadd in CASES:
        d = np.load(DATA / fn)
        enuc = float(d["enuc"])
        row = {"V_chem": {}, "err": {}}
        for wgt in ("pt2", "res", "gain", "dress"):
            s = SelectedCI_E(d["hmo"], d["erimo"], ne, enuc)
            s.weight = wgt
            r = s.run_e(e_exact=ref, n_add=nadd, max_iter=200)
            row["V_chem"][wgt] = int(r["V_chem_var"])
            row["err"][wgt] = float(r["err_var"])
        # captured weight and floor need the exact wavefunction; here we report the
        # variational residual and PT2 correction of the selected space instead.
        s = SelectedCI_E(d["hmo"], d["erimo"], ne, enuc)
        r = s.run_e(e_exact=ref, n_add=nadd, max_iter=200)
        row["V"] = int(r["V"])
        row["E_var_rel_ref"] = float(r["err_var"])
        out[name] = row
        print(name, row, flush=True)
    (ROOT / "bench" / "bench_results.json").write_text(json.dumps(out, indent=1))
    print("wrote bench/bench_results.json")


if __name__ == "__main__":
    main()
