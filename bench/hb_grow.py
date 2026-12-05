#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hb_grow.py -- grow the selected space with a chosen importance measure and
report |V| versus the variational error against exact FCI.

  --measure pt2  : CIPSI / Epstein-Nesbet weight
  --measure res  : |sum_i H_ki c_i|
  --measure hb   : max_i |H_ki c_i|   (heat-bath)

Usage:
  python3 hb_grow.py --npz data/n2_mo_R3.0.npz --measure hb --iters 14 --nadd 20
"""
import argparse
import json
import time

import numpy as np

from qcsel.fci_selected import SelectedCI
from hb_rank import build_H, measures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--measure', default='pt2', choices=['pt2', 'res', 'hb'])
    ap.add_argument('--iters', type=int, default=14)
    ap.add_argument('--nadd', type=int, default=20)
    ap.add_argument('--efci', type=float, default=None, help='total FCI energy (with enuc)')
    ap.add_argument('--json')
    a = ap.parse_args()

    sci = SelectedCI.from_npz(a.npz)
    enuc = getattr(sci, 'enuc', 0.0)
    V = [sci.hf_mask()]
    t0 = time.time()
    traj = []
    for it in range(a.iters):
        H = build_H(sci, V)
        w, U = np.linalg.eigh(H)
        E = float(w[0])
        c = U[:, 0]
        err = (E + enuc - a.efci) * 1e3 if a.efci is not None else None
        traj.append({'it': it, 'V': len(V), 'E_tot': E + enuc, 'err_mHa': err,
                     't': round(time.time() - t0, 1)})
        print('it%2d |V|=%4d  E=%.9f  err=%s  %.0fs'
              % (it, len(V), E + enuc,
                 ('%.3f mHa' % err) if err is not None else 'n/a', time.time() - t0), flush=True)
        keys, pt2, res, hb = measures(sci, V, c, E)
        score = {'pt2': pt2, 'res': res, 'hb': hb}[a.measure]
        order = np.argsort(-score)
        cur = set(V)
        added = 0
        for j in order:
            k = keys[int(j)]
            if k in cur:
                continue
            V.append(k)
            cur.add(k)
            added += 1
            if added >= a.nadd:
                break
        if added == 0:
            break
    if a.json:
        json.dump(traj, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
