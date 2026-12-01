#!/usr/bin/env python3
"""Matrix-free (sparse H) eigen-solver must reproduce the dense path."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qcsel.fci_engine import SelectedCI_E  # noqa: E402


def main():
    d = np.load(ROOT / "data" / "p_sym_mo_h2o.npz")
    e_ref = -75.01243743
    out = {}
    for kind in ("dense", "free"):
        s = SelectedCI_E(d["hmo"], d["erimo"], 10, 9.193913160623385)
        s.eig_kind = kind
        r = s.run_e(e_exact=e_ref, n_add=20, max_iter=40)
        out[kind] = (r["V"], r["err_var"])
    print(out)
    assert abs(out["dense"][1] - out["free"][1]) < 1e-9
    assert out["dense"][0] == out["free"][0]
    print("PASS: matrix-free matches dense")


if __name__ == "__main__":
    main()
