#!/usr/bin/env python3
"""PySCF interface tests: qcsel must reproduce pyscf's FCI on H2O/STO-3G,
respect the e_ref stopping criterion, and agree on the 1-RDM.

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

from qcsel.pyscf import kernel, make_rdm1  # noqa: E402


def main():
    mol = gto.M(atom="O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0",
                basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    norb, nelec = C.shape[1], mol.nelectron
    e_ref, ci_ref = direct_spin1.kernel(h1e, eri, norb, nelec)

    # 1) energy without reference
    e_q, ci = kernel(h1e, eri, norb, nelec, n_add=50, max_iter=80)
    assert abs(e_q - e_ref) < 2e-3, (e_q, e_ref)
    assert abs(np.linalg.norm(ci) - 1.0) < 1e-3

    # 2) e_ref stopping
    e_s, _, info = kernel(h1e, eri, norb, nelec, e_ref=e_ref, tol=1e-8,
                          n_add=50, max_iter=80, return_info=True)
    assert info["converged"] is True
    assert abs(e_s - e_ref) < 1e-6

    # 3) 1-RDM
    rdm = make_rdm1(ci_ref, norb, nelec)
    rdm_p = direct_spin1.make_rdm1(ci_ref, norb, nelec)
    assert abs(np.trace(rdm) - nelec) < 1e-8
    assert np.abs(rdm - rdm_p).max() < 1e-8
    print(f"PASS: E {e_q:.8f} vs {e_ref:.8f}; rdm max|diff| {np.abs(rdm - rdm_p).max():.1e}")


if __name__ == "__main__":
    main()
