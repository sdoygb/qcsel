#!/usr/bin/env python3
"""PySCF interface test: qcsel must reproduce pyscf's FCI on H2O/STO-3G.

Skipped when pyscf is not installed.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from pyscf import ao2mo, gto, scf
    from pyscf.fci import direct_spin1
except ImportError:
    print("SKIP: pyscf not installed")
    sys.exit(0)


def main():
    mol = gto.M(atom="O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0",
                basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    e_ref = direct_spin1.kernel(h1e, eri, C.shape[1], mol.nelectron)[0]

    from qcsel.pyscf import kernel
    e_q, ci = kernel(h1e, eri, C.shape[1], mol.nelectron, n_add=50, max_iter=80)
    assert abs(e_q - e_ref) < 2e-3, (e_q, e_ref)
    assert abs(np.linalg.norm(ci) - 1.0) < 1e-3
    print(f"PASS: qcsel {e_q:.8f} vs pyscf {e_ref:.8f}")


if __name__ == "__main__":
    main()
