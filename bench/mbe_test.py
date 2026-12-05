#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mbe_test.py -- fragmentation (many-body expansion) error measured against exact FCI.

For a system of 3 fragments we compute:
    exact      : full FCI of the whole system
    MBE(1)     : sum of fragment FCI energies
    MBE(2)     : MBE(1) + sum_{i<j} [E_ij - E_i - E_j]
and report the errors. The fragment energies are themselves exact, so whatever
error is left is the *stitching* error -- which is the question the "slide the
window and merge" proposal has to answer.

All systems are chosen so that the exact FCI is affordable.
"""
import argparse
import itertools
import json

import numpy as np
from pyscf import gto, scf, ao2mo
from pyscf.fci import direct_spin1


def fci_energy(atoms, basis, charge=0, spin=0, verbose=0):
    """Exact FCI energy (total, with nuclear repulsion) of an atom list."""
    mol = gto.M(atom=atoms, basis=basis, charge=charge, spin=spin, verbose=verbose)
    mf = scf.RHF(mol).run(conv_tol=1e-11) if spin == 0 else scf.ROHF(mol).run(conv_tol=1e-11)
    n = mol.nao
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n)
    f = direct_spin1.FCI(); f.conv_tol = 1e-10; f.max_cycle = 2000
    e, _ = f.kernel(h1e, eri, n, mol.nelectron)
    return float(e + mol.energy_nuc()), n, mol.nelectron


def fragments_of(atoms, groups):
    return [[atoms[i] for i in g] for g in groups]


def run_case(name, atoms, groups, basis):
    print('=' * 70)
    print(name, ' basis', basis)
    e_exact, n, ne = fci_energy(atoms, basis)
    print('  整体: %d 轨道 %d 电子  dim=%.2e  E_exact=%.9f' % (n, ne, __import__('math').comb(n, ne // 2) ** 2, e_exact))
    frags = fragments_of(atoms, groups)
    e1 = [fci_energy(f, basis)[0] for f in frags]
    mbe1 = sum(e1)
    print('  MBE(1) = %.9f   err = %+8.3f mHa' % (mbe1, 1e3 * (mbe1 - e_exact)))
    pair = {}
    for i, j in itertools.combinations(range(len(frags)), 2):
        eij = fci_energy(frags[i] + frags[j], basis)[0]
        pair[(i, j)] = eij - e1[i] - e1[j]
        print('    对 (%d,%d): E_ij=%.9f  Δ=%+.4f mHa' % (i, j, eij, 1e3 * pair[(i, j)]))
    mbe2 = mbe1 + sum(pair.values())
    print('  MBE(2) = %.9f   err = %+8.3f mHa' % (mbe2, 1e3 * (mbe2 - e_exact)))
    return {'name': name, 'basis': basis, 'norb': n, 'nelec': ne,
            'dim': float(__import__('math').comb(n, ne // 2) ** 2),
            'E_exact': e_exact, 'E_mbe1': mbe1, 'E_mbe2': mbe2,
            'err_mbe1_mHa': 1e3 * (mbe1 - e_exact), 'err_mbe2_mHa': 1e3 * (mbe2 - e_exact)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json')
    a = ap.parse_args()
    out = []

    # A: 三条 H2，弱相互作用（间距 3.0 A），三个片段
    atoms = []
    for k in range(3):
        z = k * 3.0
        atoms += [('H', (0.0, 0.0, z)), ('H', (0.0, 0.0, z + 0.74))]
    out.append(run_case('(H2)3 @3.0A', atoms, [[0, 1], [2, 3], [4, 5]], 'sto-3g'))

    # B: H2O + H2 + H2（混合相互作用），三个片段
    atoms = [('O', (0.0, 0.0, 0.0)), ('H', (0.757, 0.0, 0.587)), ('H', (-0.757, 0.0, 0.587)),
             ('H', (0.0, 0.0, 4.0)), ('H', (0.0, 0.0, 4.74)),
             ('H', (0.0, 3.0, 0.0)), ('H', (0.0, 3.0, 0.74))]
    out.append(run_case('H2O + 2 H2', atoms, [[0, 1, 2], [3, 4], [5, 6]], 'sto-3g'))

    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
    print()
    for r in out:
        print('%-16s  dim=%.1e  MBE(1) err=%+8.2f mHa   MBE(2) err=%+8.2f mHa'
              % (r['name'], r['dim'], r['err_mbe1_mHa'], r['err_mbe2_mHa']))


if __name__ == '__main__':
    main()
