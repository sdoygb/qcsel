#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hb_rank.py -- compare three importance measures on the same selected space.

  CIPSI (PT2)   f = |sum_i H_ki c_i|^2 / (E - H_kk)
  residual      f = |sum_i H_ki c_i|
  heat-bath     f = max_i |H_ki c_i|          (Holmes, Tubman, Umrigar 2016)

The question this answers: do the three measures rank the external determinants
differently?  If the top-k sets overlap almost completely, determinant counts at
fixed accuracy cannot differ much between them, and a CIPSI trajectory is a fair
stand-in for the state of the art.

Usage: python3 hb_rank.py --npz data/n2_mo_R3.0.npz --iters 10 --nadd 40 --topk 100
"""
import argparse
import json
import math
import time

import numpy as np

from qcsel.fci_selected import SelectedCI


def build_H(sci, V):
    """Dense H restricted to V, built from the sparse connection lists."""
    idx = {d: n for n, d in enumerate(V)}
    n = len(V)
    H = np.zeros((n, n))
    for j, dj in enumerate(V):
        for (k, hv) in sci.connections(dj):
            i = idx.get(k)
            if i is not None:
                H[i, j] = hv
    return H


def measures(sci, V, c, E):
    """Score every external determinant under the three measures."""
    idx = set(V)
    ssum = {}
    smax = {}
    for i, di in enumerate(V):
        ci = c[i]
        if abs(ci) < 1e-12:
            continue
        for (k, hv) in sci.connections(di):
            if k in idx:
                continue
            term = hv * ci
            ssum[k] = ssum.get(k, 0.0) + term
            a = abs(term)
            if a > smax.get(k, 0.0):
                smax[k] = a
    keys = list(ssum.keys())
    pt2, res, hb = [], [], []
    for k in keys:
        s = ssum[k]
        den = E - sci.diagonal(k)
        res.append(abs(s))
        pt2.append(s * s / abs(den) if abs(den) > 1e-14 else 0.0)
        hb.append(smax.get(k, 0.0))
    return keys, np.array(pt2), np.array(res), np.array(hb)


def top_overlap(a, b, topk):
    ta = set(np.argsort(-np.asarray(a))[:topk].tolist())
    tb = set(np.argsort(-np.asarray(b))[:topk].tolist())
    return len(ta & tb) / topk


def run(npz, iters, nadd, topk, enuc=None):
    sci = SelectedCI.from_npz(npz)
    V = [sci.hf_mask()]
    t0 = time.time()
    traj = []
    for it in range(iters):
        H = build_H(sci, V)
        w, U = np.linalg.eigh(H)
        E = float(w[0])
        c = U[:, 0]
        keys, pt2, res, hb = measures(sci, V, c, E)
        order = np.argsort(-pt2)
        ov_res = top_overlap(pt2, res, topk)
        ov_hb = top_overlap(pt2, hb, topk)
        traj.append({'it': it, 'V': len(V), 'E': E, 'n_ext': len(keys),
                     'top%d_overlap_PT2_res' % topk: round(ov_res, 4),
                     'top%d_overlap_PT2_hb' % topk: round(ov_hb, 4),
                     't': round(time.time() - t0, 1)})
        print('it%2d |V|=%4d  ext=%7d  overlap(PT2,res)=%.3f  overlap(PT2,hb)=%.3f  %.0fs'
              % (it, len(V), len(keys), ov_res, ov_hb, time.time() - t0), flush=True)
        for j in order[:nadd]:
            k = keys[int(j)]
            if k not in set(V):
                V.append(k)
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='data/n2_mo_R3.0.npz')
    ap.add_argument('--iters', type=int, default=10)
    ap.add_argument('--nadd', type=int, default=40)
    ap.add_argument('--topk', type=int, default=100)
    ap.add_argument('--json')
    a = ap.parse_args()
    tr = run(a.npz, a.iters, a.nadd, a.topk)
    if a.json:
        json.dump(tr, open(a.json, 'w'), indent=1)
    if tr:
        m = np.mean([x['top%d_overlap_PT2_hb' % a.topk] for x in tr[-5:]])
        r = np.mean([x['top%d_overlap_PT2_res' % a.topk] for x in tr[-5:]])
        print('\n后 5 轮平均重叠：PT2∩res=%.3f   PT2∩hb=%.3f' % (r, m))


if __name__ == '__main__':
    main()
