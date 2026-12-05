#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""water4_631g.py -- production chain: cyclic water tetramer in 6-31G.

Monomer  : exact FCI (13 orbitals)
Dimer    : 26 orbitals  -> 128-bit selected CI with exact PT2
Trimer   : 39 orbitals  -> 128-bit selected CI with exact PT2

Collects E(MBE1), E(MBE2), E(MBE3) and the error bars that the CI truncation
itself provides (the plateau spread of the last iterations).

Usage:
    python3 water4_631g.py --stage mono
    python3 water4_631g.py --stage dimer --vmax 2000
    python3 water4_631g.py --stage trimer --vmax 1000
    python3 water4_631g.py --assemble
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'data', 'water4_631g.json')


def tetramer(ring_radius=1.98, r_oh=0.96, tilt_deg=45.0):
    """Cyclic tetramer: four O on a square, one H of each water points at the next
    O (linear O-H...O), the second H points outward and tilted out of plane."""
    atoms = []
    for k in range(4):
        th = math.radians(90.0 * k)
        O = np.array([ring_radius * math.cos(th), ring_radius * math.sin(th), 0.0])
        th2 = math.radians(90.0 * (k + 1))
        O2 = np.array([ring_radius * math.cos(th2), ring_radius * math.sin(th2), 0.0])
        d1 = (O2 - O) / np.linalg.norm(O2 - O)
        rad = O / np.linalg.norm(O)
        e = rad - np.dot(rad, d1) * d1; e /= np.linalg.norm(e)
        a = math.radians(104.5); t = math.radians(tilt_deg)
        d2 = math.cos(a) * d1 + math.sin(a) * (math.cos(t) * e + math.sin(t) * np.array([0.0, 0.0, 1.0]))
        d2 /= np.linalg.norm(d2)
        atoms += [('O', tuple(O)), ('H', tuple(O + r_oh * d1)), ('H', tuple(O + r_oh * d2))]
    return atoms


def exact_fci(atoms, basis):
    from pyscf import gto, scf, ao2mo
    from pyscf.fci import direct_spin1
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    n = mol.nao
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n)
    f = direct_spin1.FCI(); f.conv_tol = 1e-10; f.max_cycle = 2000
    e, _ = f.kernel(h1e, eri, n, mol.nelectron)
    return float(e + mol.energy_nuc())


def build_npz(atoms, tag, basis='6-31g'):
    from pyscf import gto, scf, ao2mo
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    K = mol.nao
    h = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), K)
    path = os.path.join(ROOT, 'data', 'w4_%s.npz' % tag)
    np.savez_compressed(path, hmo=h, erimo=eri, enuc=mol.energy_nuc(), nelec=mol.nelectron)
    return path, K, mol.nelectron


def selci_energy(atoms, tag, basis='6-31g', vmax=2000, nadd=200):
    """Exact-PT2 selected CI up to |V| = vmax; returns (E+PT2, plateau spread)."""
    import bench.run128 as R
    path, K, ne = build_npz(atoms, tag, basis)
    deg = 1 + 2 * (ne // 2) * (K - ne // 2)
    iters = max(3, int(vmax // nadd) + 1)
    hist, enuc = R.run(path, nadd=nadd, iters=iters)
    tail = [h['Ept'] for h in hist[-3:]]
    return hist[-1]['Ept'], (max(tail) - min(tail)) * 1e3, hist[-1]['V'], hist[-1]['T']


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(d):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(d, open(OUT, 'w'), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='mono')
    ap.add_argument('--basis', default='6-31g')
    ap.add_argument('--vmax', type=int, default=2000)
    ap.add_argument('--nadd', type=int, default=200)
    a = ap.parse_args()
    at = tetramer()
    frags = [at[0:3], at[3:6], at[6:9], at[9:12]]
    d = load()
    d.setdefault('basis', a.basis)
    d.setdefault('geometry', [[x[0], list(map(float, x[1]))] for x in at])
    if a.stage == 'mono':
        d['mono'] = [exact_fci(f, a.basis) for f in frags]
        print('单体（精确 FCI，13 轨道）:')
        for i, e in enumerate(d['mono']):
            print('  %d: %.9f' % (i, e))
        save(d); return
    if a.stage == 'dimer':
        d.setdefault('dimer', {})
        for i, j in itertools.combinations(range(4), 2):
            if ('%d,%d' % (i, j)) in d['dimer']:
                continue
            t0 = time.time()
            e, spread, V, T = selci_energy(frags[i] + frags[j], 'd%d%d' % (i, j), a.basis, a.vmax, a.nadd)
            d['dimer']['%d,%d' % (i, j)] = {'E': e, 'spread_mHa': spread, 'V': V, 'T': T}
            save(d)
            print('二聚体 (%d,%d): E=%.9f  |V|=%d T=%.2e 平台宽 %.2f mHa  %.0fs'
                  % (i, j, e, V, T, spread, time.time() - t0), flush=True)
        return
    if a.stage == 'trimer':
        d.setdefault('trimer', {})
        for tri in itertools.combinations(range(4), 3):
            key = ','.join(map(str, tri))
            if key in d['trimer']:
                continue
            atoms = frags[tri[0]] + frags[tri[1]] + frags[tri[2]]
            t0 = time.time()
            e, spread, V, T = selci_energy(atoms, 't' + key.replace(',', ''), a.basis, a.vmax, a.nadd)
            d['trimer'][key] = {'E': e, 'spread_mHa': spread, 'V': V, 'T': T}
            save(d)
            print('三聚体 (%s): E=%.9f  |V|=%d T=%.2e 平台宽 %.2f mHa  %.0fs'
                  % (key, e, V, T, spread, time.time() - t0), flush=True)
        return
    if a.stage == 'assemble':
        m = d['mono']; dm = d['dimer']; tm = d.get('trimer', {})
        mbe1 = sum(m)
        mbe2 = mbe1 + sum(v['E'] - m[int(k.split(',')[0])] - m[int(k.split(',')[1])] for k, v in dm.items())
        print('单体总和      = %.9f' % mbe1)
        print('MBE(2) 总能量 = %.9f   结合能 = %+8.3f kcal/mol'
              % (mbe2, 627.5 * (mbe2 - mbe1)))
        e3 = 0.0; spread3 = 0.0
        if tm:
            for key, v in tm.items():
                tri = [int(x) for x in key.split(',')]
                e3 += v['E'] - sum(dm['%d,%d' % p]['E'] for p in itertools.combinations(tri, 2)) \
                      + sum(m[i] for i in tri) - 0.0
                # 三体项定义：E_tri - ΣE_ij + ΣE_i  （相对二体超额）
                spread3 += v['spread_mHa']
            mbe3 = mbe2 + e3
            print('三体项总和    = %+8.3f kcal/mol （4 个三体，误差 ±%.2f mHa 量级）'
                  % (627.5 * e3, spread3))
            print('MBE(3) 总能量 = %.9f   结合能 = %+8.3f kcal/mol'
                  % (mbe3, 627.5 * (mbe3 - mbe1)))
            d['mbe3'] = mbe3
        d['mbe2'] = mbe2
        save(d)
        return


if __name__ == '__main__':
    main()
