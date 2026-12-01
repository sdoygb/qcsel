#!/usr/bin/env python3
"""Test the PT2 extrapolation helper."""
import sys
from pathlib import Path

import numpy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qcsel.extrapolate import extrapolate  # noqa: E402


def main():
    # synthetic data: E_var = E_FCI + alpha * PT2 with alpha = 0.98
    e_fci, alpha = -76.2436, 0.98
    pt2 = numpy.array([-0.013, -0.011, -0.009, -0.007, -0.005])
    e_var = e_fci - alpha * pt2
    r = extrapolate(e_var, pt2)
    assert abs(r['alpha'] - alpha) < 1e-10
    assert abs(r['E_fci'] - e_fci) < 1e-10
    assert r['r2'] > 0.999999
    # a noisy but still valid data set
    e_var2 = e_var + 1e-5 * numpy.array([1, -1, 1, -1, 1])
    r2 = extrapolate(e_var2, pt2)
    assert abs(r2['E_fci'] - e_fci) < 1e-4
    print(f"PASS alpha={r['alpha']:.6f} E_fci={r['E_fci']:.6f} r2={r['r2']:.8f}")


if __name__ == '__main__':
    main()
