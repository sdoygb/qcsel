#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""N2/STO-3G dissociation: qcsel vs PySCF FCI with a reference-energy stopping criterion.

Shows how the number of determinants needed for a target accuracy changes along
the dissociation path (non-monotonic: it peaks at the recoupling region).

Usage: python examples/pyscf_n2.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pyscf import ao2mo, gto, scf  # noqa: E402
from pyscf.fci import direct_spin1  # noqa: E402

from qcsel.pyscf import kernel  # noqa: E402


def run(R, tol=1.6e-3):
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {R}", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    norb, nelec = C.shape[1], mol.nelectron
    e_ref = direct_spin1.kernel(h1e, eri, norb, nelec)[0]
    e_q, ci, info = kernel(h1e, eri, norb, nelec, e_ref=e_ref, tol=tol,
                           n_add=50, max_iter=200, return_info=True)
    return e_ref, e_q, info


def main():
    print(f"{'R (A)':>6} {'E_FCI':>14} {'E_qcsel':>14} {'err (mHa)':>10} {'|V|':>6} {'iters':>6}")
    for R in (1.1, 1.5, 2.0, 3.0):
        e_ref, e_q, info = run(R)
        print(f"{R:6.1f} {e_ref:14.8f} {e_q:14.8f} {(e_q - e_ref) * 1e3:10.3f} {info['V']:6d} {info['iterations']:6d}")


if __name__ == "__main__":
    main()
