#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command line entry point for the exact-PT2 selected-CI engine.

    python3 -m qcsel.cli --npz data/n2_mo_R3.0.npz --target-mHa 0.1 --iters 9

The threshold is chosen from the target accuracy by the measured square law
(relative deviation ~ C * eps**2.07, C fixed after the first iteration), so the
caller only says how accurate the answer has to be.
"""
import argparse
import json
import sys
import time

from .engine128 import run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--npz', required=True, help='integrals file (hmo, erimo, enuc, nelec)')
    ap.add_argument('--target-mHa', type=float, default=0.1,
                    help='target deviation in mHa (default 0.1)')
    ap.add_argument('--iters', type=int, default=9)
    ap.add_argument('--nadd', type=int, default=200)
    ap.add_argument('--out', help='optional JSON output path')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args(argv)

    t0 = time.time()
    hist, enuc = run(a.npz, nadd=a.nadd, iters=a.iters, verbose=not a.quiet,
                     target_mHa=a.target_mHa)
    last = hist[-1]
    out = {'npz': a.npz, 'target_mHa': a.target_mHa, 'nadd': a.nadd,
           'iters': a.iters, 'V': last['V'], 'T': last['T'],
           'E_var': last['E'], 'E_plus_PT2': last['Ept'],
           'seconds': round(time.time() - t0, 2), 'trajectory': hist}
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
    if not a.quiet:
        print('V=%d  E+PT2=%.9f  %.1f s' % (last['V'], last['Ept'], out['seconds']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
