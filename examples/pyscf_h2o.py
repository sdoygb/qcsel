#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare qcsel with PySCF's FCI on H2O/STO-3G.

Requires pyscf. Usage:
    python examples/pyscf_h2o.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pyscf import ao2mo, gto, scf  # noqa: E402
from pyscf.fci import direct_spin1  # noqa: E402

from qcsel.fci_engine import SelectedCI_E  # noqa: E402
from qcsel.pyscf import kernel  # noqa: E402


def main():
    mol = gto.M(atom="O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0",
                basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    norb, nelec = C.shape[1], mol.nelectron

    e_ref = direct_spin1.kernel(h1e, eri, norb, nelec)[0]
    e_q, ci = kernel(h1e, eri, norb, nelec, n_add=50, max_iter=80)
    s = SelectedCI_E(h1e, eri, nelec, 0.0)
    r = s.run_e(e_exact=None, n_add=50, max_iter=80)
    print(f"RHF electronic energy   : {mf.e_tot - mol.energy_nuc():.8f} Ha")
    print(f"PySCF FCI (electronic)  : {e_ref:.8f} Ha")
    print(f"qcsel    (electronic)   : {e_q:.8f} Ha   |V|={r['V']}")
    print(f"difference              : {e_q - e_ref:+.2e} Ha")
    print(f"civec shape {ci.shape}, norm {np.linalg.norm(ci):.6f}")
    assert abs(e_q - e_ref) < 2e-3, (e_q, e_ref)
    print("PASS: qcsel reproduces PySCF FCI within 2 mHa")


if __name__ == "__main__":
    main()
