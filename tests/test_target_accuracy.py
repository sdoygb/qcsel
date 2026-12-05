#!/usr/bin/env python3
"""Regression test: the automatic threshold must meet the requested accuracy.

Two runs on the water dimer/6-31G at different targets; each must land within
its target of the reference value obtained with a very tight threshold.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qcsel.engine128 import run  # noqa: E402

NPZ = ROOT / 'data' / 'w4_g_adj.npz'
REF = -152.247873883          # tight-threshold value at V=1601, Ha


def main():
    ok = True
    for target, tol in ((0.05, 0.05), (0.5, 0.5)):
        hist, _ = run(str(NPZ), nadd=200, iters=9, verbose=False, target_mHa=target)
        e = hist[-1]['Ept']
        d = abs(e - REF) * 1e3
        good = d <= tol
        ok &= good
        print('target %.2f mHa -> 实际 %.3f mHa  %s' % (target, d, 'PASS' if good else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
