#!/usr/bin/env python3
"""Smoke test: N2/STO-3G at R=3.0 A must reach 1.6 mHa with ~151 determinants."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qcsel.fci_engine import SelectedCI_E


def main():
    d = np.load(ROOT / "data" / "n2_mo_R3.0.npz")
    s = SelectedCI_E(d["hmo"], d["erimo"], int(d["nelec"]), float(d["enuc"]))
    r = s.run_e(e_exact=-107.43849085, n_add=50, max_iter=200)
    assert 100 <= r["V_chem_var"] <= 200, r["V_chem_var"]
    assert abs(r["err_var"]) < 1.6e-3
    print("PASS", r["V_chem_var"], f"{r['err_var']:+.2e}")


if __name__ == "__main__":
    main()
