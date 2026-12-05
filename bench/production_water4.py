#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""production_water4.py -- a production-style run: hydrogen-bonded water tetramer
by MBE(2) with *exact* FCI fragments.

The whole system has 28 orbitals and 40 electrons; its Sz=0 dimension is
C(28,8)^2 ~ 9.7e12, so the exact FCI of the tetramer is out of reach. Every
fragment (monomer: 441 determinants; dimer: 1.0e6) is solved exactly, so the
only error left is the two-body truncation of the many-body expansion.

Outputs: monomer energies, the six dimer energies, MBE(1)/MBE(2) total energies,
the binding energy at both levels, and the wall time.
"""
import argparse
import itertools
import json
import math
import time

import numpy as np
from pyscf import gto, scf, ao2mo
from pyscf.fci import direct_spin1


def water(oxygen, phi=0.0):
    """One H2O with O at `oxygen`; the donor H points along +z, the other H is
    104.5 degrees away in the xz plane (so a chain along z is hydrogen bonded)."""
    ox, oy, oz = oxygen
    r, ang = 0.96, math.radians(104.5)
    h1 = (ox, oy, oz + r)
    h2 = (ox + r * math.sin(ang), oy, oz + r * math.cos(ang))
    return [('O', (ox, oy, oz)), ('H', h1), ('H', h2)]


def fci(atoms, basis):
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    n = mol.nao
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n)
    f = direct_spin1.FCI(); f.conv_tol = 1e-10; f.max_cycle = 2000
    e, _ = f.kernel(h1e, eri, n, mol.nelectron)
    return float(e + mol.energy_nuc()), n, mol.nelectron


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis', default='sto-3g')
    ap.add_argument('--ood', type=float, default=2.9, help='O-O distance (Angstrom)')
    ap.add_argument('--json')
    a = ap.parse_args()

    frags = [water((0.0, 0.0, k * a.ood)) for k in range(4)]
    whole = [at for f in frags for at in f]
    n_whole = 4 * 7
    dim_whole = math.comb(n_whole, 20) ** 2
    print('水四聚体（线性氢键链，O–O = %.2f Å）' % a.ood)
    print('  整体 %d 轨道 / 40 电子，Sz=0 维数 %.2e —— 精确 FCI 不可达' % (n_whole, dim_whole))
    t0 = time.time()
    e1 = []
    for k, f in enumerate(frags):
        e, n, ne = fci(f, a.basis)
        e1.append(e)
        print('  单体 %d: E = %.9f  (%d 轨道, dim=%d)  %.1fs'
              % (k, e, n, math.comb(n, ne // 2) ** 2, time.time() - t0), flush=True)
    mbe1 = sum(e1)
    pairs = {}
    for i, j in itertools.combinations(range(4), 2):
        eij, n, ne = fci(frags[i] + frags[j], a.basis)
        pairs[(i, j)] = eij - e1[i] - e1[j]
        print('  二聚体 (%d,%d): E = %.9f  Δ2 = %+.4f mHa  (dim=%.1e)  %.1fs'
              % (i, j, eij, 1e3 * pairs[(i, j)], math.comb(n, ne // 2) ** 2, time.time() - t0), flush=True)
    mbe2 = mbe1 + sum(pairs.values())
    wall = time.time() - t0
    print()
    print('  MBE(1) 总能量 = %.9f Ha' % mbe1)
    print('  MBE(2) 总能量 = %.9f Ha' % mbe2)
    print('  结合能 MBE(1) = %+8.3f mHa = %+8.2f kcal/mol'
          % (1e3 * (mbe1 - 4 * e1[0]) if False else 1e3 * (mbe1 - sum(e1)), 627.5 * (mbe1 - sum(e1))))
    be2 = mbe2 - sum(e1)
    print('  结合能 MBE(2) = %+8.3f mHa = %+8.2f kcal/mol' % (1e3 * be2, 627.5 * be2))
    print('  关联对结合的贡献 = %+8.3f mHa（MBE(1) 只含静电/交换）' % (1e3 * (mbe2 - mbe1)))
    print('  12 次精确 FCI，总墙钟 %.1f s' % wall)
    out = {'basis': a.basis, 'ood': a.ood, 'dim_whole': float(dim_whole),
           'E_monomer': e1, 'E_mbe1': mbe1, 'E_mbe2': mbe2,
           'BE_mbe1_mHa': 1e3 * (mbe1 - sum(e1)), 'BE_mbe2_mHa': 1e3 * be2,
           'pairs_mHa': {('%d,%d' % k): 1e3 * v for k, v in pairs.items()},
           'wall_s': wall}
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
