#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""blind_records.py -- blind record selection and its error bar (Zc072 Sec. 2.3).

Selection never reads FCI weights: seeds come from the SCF density diagonal in the
stage basis, and each step adds the record with the largest block-resolved
    dE_r = sum_{d in r} w_d^2 / (E_V - H_dd),      w_d = <d|H|v>
(the diagonal form; Zc072 reports the exact block differs by <10%).

Also reports the error estimate E2 = sum_r dE_r against the true error, which is the
question step 2 has to answer: is the error bar usable when v is the variational
ground state of the space (blind) rather than the FCI restricted to it (oracle)?
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from record_ci import Engine, error_mha  # noqa: E402


def seed_records(eng):
    """Records suggested by the SCF density diagonal in the stage basis."""
    mol = eng.mol
    C_occ = eng.mf.mo_coeff[:, :eng.ne // 2]
    D_ao = 2.0 * (C_occ @ C_occ.T)   # total (alpha+beta) density
    S = mol.intor_symmetric('int1e_ovlp')
    Cs = eng.C                                    # stage orbitals in the AO basis
    D = Cs.T @ S @ D_ao @ S @ Cs
    occ = np.diag(D)                              # population of each stage orbital
    d = s = 0
    for i, o in enumerate(occ):
        if o > 1.5:
            d |= 1 << i
        elif o > 0.5:
            s |= 1 << i
    for rid, (rd, rs) in enumerate(eng.rec_keys):
        if rd == d and rs == s:
            return [rid], occ, (d, s)
    return [], occ, (d, s)


def run(eng, E_ref, targets=(1.6, 0.31), max_rec=60):
    keep, occ, seed = seed_records(eng)
    seed_id = keep[0] if keep else None
    keep = set(keep)
    diag = eng.all_diag()
    rows = []
    if not keep:
        print('seed record not found; occ =', np.round(occ, 3))
        return rows
    print('seed record: doubles=%s singles=%s  |V|=%d'
          % (bin(seed[0]).count('1'), bin(seed[1]).count('1'), len(eng.rec_members[seed_id])))
    hits = {}
    for step in range(max_rec):
        dets = [ia * eng.nb + ib for ia in range(eng.na) for ib in range(eng.nb)
                if eng.rec_of[ia, ib] in keep]
        H = eng.h_block(dets)
        w, U = np.linalg.eigh(H)
        E = float(w[0])
        v = np.zeros(eng.dim)
        v[dets] = U[:, 0]
        sig = eng.sigma(v)
        den = E - diag
        inV = np.zeros(eng.dim, dtype=bool)
        inV[dets] = True
        mask = (~inV) & (den < -1e-10)
        val = np.zeros(eng.dim)
        val[mask] = sig[mask] ** 2 / den[mask]
        # aggregate per record
        agg = np.zeros(len(eng.rec_keys))
        np.add.at(agg, eng.rec_of.ravel()[mask], val[mask])
        for rid in keep:
            agg[rid] = 0.0
        E2 = float(agg.sum())
        err = error_mha(E, E_ref)
        for t in targets:
            if err <= t and t not in hits:
                hits[t] = {'target': t, 'm': len(keep), 'V': len(dets),
                           'err_mHa': err, 'E2_mHa': 1e3 * E2,
                           'true_over_E2': (err / (1e3 * abs(E2))) if E2 else None}
                rows.append(hits[t])
        if len(hits) == len(targets):
            break
        best = int(np.argmin(agg))
        if agg[best] >= 0:
            break
        keep.add(best)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', default='n2')
    ap.add_argument('--r', type=float, default=3.0)
    ap.add_argument('--bas', default='lowdin')
    ap.add_argument('--targets', default='1.6,0.31')
    ap.add_argument('--json')
    a = ap.parse_args()
    eng = Engine(a.system, a.r, a.bas)
    E_ref, _ = eng.fci_vector()
    tg = [float(x) for x in a.targets.split(',')]
    print('%s r=%s bas=%s  E_FCI=%.9f' % (a.system, a.r, a.bas, E_ref + eng.e_nuc))
    rows = run(eng, E_ref, tg)
    for r in rows:
        print('  target=%.2f mHa  m=%2d |V|=%4d err=%7.3f  E2=%7.3f  true/|E2|=%.2f'
              % (r['target'], r['m'], r['V'], r['err_mHa'], r['E2_mHa'], r['true_over_E2']))
    if a.json:
        json.dump(rows, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
