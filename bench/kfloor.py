#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kfloor.py -- determinant-count floor k(eps) of a wavefunction expansion.

Given the coefficients of an expansion in Slater determinants, report how many
determinants carry weight 1 - eps. This is the yardstick used in
"Determinant-count calibration of selected CI" (results.json, `floor`).

Weight of determinant i:
  Hermitian Hamiltonian      w_i = |c_i|^2,                     normalised to 1
  non-Hermitian (TC, biortho) w_i = |c^L_i * c^R_i| / <c^L|c^R>,  give both vectors

Usage
-----
    python3 kfloor.py right.dat
    python3 kfloor.py right.dat --left left.dat
    python3 kfloor.py right.dat --eps 1e-3,1e-4,1e-5 --out floor.json

Input: plain text, one coefficient per line (any columns before the coefficient are
ignored, so "det coef" files work as they are); lines starting with # are skipped.
Relative signs do not matter, only magnitudes.

Self-test: python3 kfloor.py --selftest
"""
import argparse
import json
import sys

import numpy as np


def read_coeffs(path):
    vals = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            tok = s.split()
            try:
                vals.append(float(tok[-1]))
            except ValueError:
                continue
    if not vals:
        raise SystemExit(f'no numeric coefficient found in {path}')
    return np.asarray(vals, dtype=float)


def weights(c_right, c_left=None):
    if c_left is None:
        w = c_right ** 2
    else:
        if len(c_left) != len(c_right):
            raise SystemExit(f'left/right lengths differ: {len(c_left)} vs {len(c_right)}')
        w = np.abs(c_left * c_right)
    s = w.sum()
    if s <= 0:
        raise SystemExit('zero total weight')
    return w / s


def floor(w, eps_list):
    order = np.argsort(-w)
    cum = np.cumsum(w[order])
    out = {}
    for eps in eps_list:
        # first index whose cumulative weight reaches 1 - eps
        idx = np.searchsorted(cum, 1.0 - eps, side='left')
        k = int(min(idx, len(w) - 1)) + 1
        out[eps] = {'k': k, 'captured_weight_at_km1': float(cum[k - 2]) if k >= 2 else 0.0,
                    'captured_weight_at_k': float(cum[k - 1]),
                    'fraction_of_space': k / len(w)}
    return out


def quality(w):
    """A few diagnostics that catch the usual input mistakes."""
    c = np.cumsum(np.sort(w)[::-1])
    return {
        'N': int(len(w)),
        'weight_sum': float(w.sum()),
        'top1': float(c[0]),
        'k_at_0.9': int(np.searchsorted(c, 0.9) + 1),
        'k_at_0.99': int(np.searchsorted(c, 0.99) + 1),
        'k_at_0.999': int(np.searchsorted(c, 0.999) + 1),
        'k_at_0.9999': int(np.searchsorted(c, 0.9999) + 1),
    }


def selftest():
    rng = np.random.default_rng(7)
    # exponentially decaying exact weights: k(1e-4) is known by construction
    n = 4000
    t = np.arange(n)
    w_true = np.exp(-t / 200.0)
    w_true /= w_true.sum()
    c = np.sqrt(w_true) * rng.choice([-1.0, 1.0], size=n)
    w = weights(c)
    f = floor(w, [1e-4])
    k = f[1e-4]['k']
    cum = np.cumsum(np.sort(w)[::-1])
    assert abs(cum[k - 1] - (1 - 1e-4)) < 2e-4 or cum[k - 1] >= 1 - 1e-4
    assert f[1e-4]['captured_weight_at_km1'] < 1 - 1e-4 <= f[1e-4]['captured_weight_at_k']
    # biorthogonal: same magnitude product must give the same floor
    wb = weights(c, c / np.abs(c).clip(1e-30) * np.abs(c) + 1e-30)  # |cL cR| proportional
    fb = floor(wb, [1e-4])
    assert abs(fb[1e-4]['k'] - k) <= 1
    # normalisation is enforced
    assert abs(w.sum() - 1) < 1e-12
    print('selftest OK: k(1e-4) =', k, 'of', n, '| 0.99 at k =', quality(w)['k_at_0.99'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('right', nargs='?', help='file with coefficients (right vector)')
    ap.add_argument('--left', help='left vector for a biorthogonal (non-Hermitian) case')
    ap.add_argument('--eps', default='1e-3,1e-4,1e-5', help='comma-separated eps values')
    ap.add_argument('--out', help='write results to this JSON file')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    if not a.right:
        ap.error('give a coefficient file (or --selftest)')

    cr = read_coeffs(a.right)
    cl = read_coeffs(a.left) if a.left else None
    eps = [float(x) for x in a.eps.split(',') if x.strip()]
    w = weights(cr, cl)
    res = {'right': a.right, 'left': a.left, 'eps': eps,
           'quality': quality(w), 'floor': {str(e): v for e, v in floor(w, eps).items()}}

    print(f"N = {res['quality']['N']}")
    print(f"{'eps':>8} {'k(eps)':>10} {'captured at k':>16} {'fraction of space':>18}")
    for e in eps:
        f = res['floor'][str(e)]
        print(f"{e:>8.0e} {f['k']:>10d} {f['captured_weight_at_k']:>16.9f} "
              f"{f['fraction_of_space']:>18.3e}")
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=1)
        print('written', a.out)


if __name__ == '__main__':
    main()
