#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qp2_crosscheck.py -- run QP2 and our exact engine on the same geometry and
compare E+PT2 at matched determinant count.

The point of the exercise: QP2 is fast and stochastic (it reports an error bar),
our engine is slower and exact. Running both turns QP2's error bar from an
*estimate* into a *verified* statement, which is the one thing our side can add.

Integrating through the process boundary keeps QP2's AGPL-3.0 out of our code:
we only read its output file.

Usage:
    python3 qp2_crosscheck.py --xyz /tmp/wd.xyz --basis 6-31g --ndet 2000
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QP_RC = os.path.expanduser('~/Downloads/quantum_package/quantum_package.rc')


def run_qp2(xyz, basis, ndet, workdir):
    """Run QP2 CIPSI to `ndet` determinants; return its (N_det, E_var, E+PT2, err) trajectory."""
    env = dict(os.environ)
    sh = ('source "%s" >/dev/null 2>&1; export EZFIO_FILE=%s/wd.ezfio; '
          'qp run fci' % (QP_RC, workdir))
    subprocess.run(['bash', '-lc',
                    'source "%s" >/dev/null 2>&1; qp create_ezfio -b %s %s -o %s/wd.ezfio'
                    % (QP_RC, basis, xyz, workdir)], check=True,
                   env=env, capture_output=True)
    subprocess.run(['bash', '-lc',
                    'source "%s" >/dev/null 2>&1; export EZFIO_FILE=%s/wd.ezfio; '
                    'qp set determinants n_det_max %d; qp set perturbation pt2_max 1e-9; '
                    'qp set determinants s2_eig false; qp run scf'
                    % (QP_RC, workdir, ndet)], check=True, env=env, capture_output=True)
    out = subprocess.run(['bash', '-lc', sh], env=env, capture_output=True, text=True)
    log = out.stdout + out.stderr
    open(os.path.join(workdir, 'qp.log'), 'w').write(log)

    traj = []
    for blk in re.split(r'Summary at N_det\s*=\s*', log)[1:]:
        m = re.match(r'(\d+)', blk)
        if not m:
            continue
        n = int(m.group(1))
        def grab(key):
            mm = re.search(r'^\s*%s\s*=\s*(-?\d+\.?\d*(?:[EeDd][+-]?\d+)?)'
                           % re.escape(key), blk, re.M)
            return float(mm.group(1).replace('D', 'E').replace('d', 'e')) if mm else None
        e = grab('E'); ept = grab('E+PT2')
        err = None
        mm = re.search(r'E\+PT2\s*=\s*(-?\d+\.?\d*)\s*\+/-\s*(-?\d+\.?\d*(?:[Ee][+-]?\d+)?)', blk)
        if mm:
            err = float(mm.group(2))
        traj.append({'N': n, 'E_var': e, 'E_pt2': ept, 'err': err})
    return traj


def run_ours(xyz, basis, ndet, workdir):
    """Our exact engine on the same geometry; returns (N, E_var, E+PT2)."""
    sys.path.insert(0, ROOT)
    import numpy as np
    from pyscf import gto, scf, ao2mo
    import bench.run128 as R

    mol = gto.M(atom=xyz, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    K = mol.nao
    h = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), K)
    npz = os.path.join(workdir, 'ours.npz')
    np.savez_compressed(npz, hmo=h, erimo=eri, enuc=mol.energy_nuc(), nelec=mol.nelectron)
    nadd = 200
    iters = max(2, int(ndet // nadd))
    hist, enuc = R.run(npz, nadd=nadd, iters=iters)
    last = hist[-1]
    return last['V'], last['E'], last['Ept']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xyz', required=True)
    ap.add_argument('--basis', default='6-31g')
    ap.add_argument('--ndet', type=int, default=2000)
    a = ap.parse_args()

    work = tempfile.mkdtemp(prefix='qp2x_')
    print('工作目录', work)
    print('== QP2 ==')
    traj = run_qp2(a.xyz, a.basis, a.ndet, work)
    for t in traj[-4:]:
        print('  N=%6d  E_var=%.8f  E+PT2=%.8f ± %.1e'
              % (t['N'], t['E_var'] or 0, t['E_pt2'] or 0, t['err'] or 0))
    qp_best = max(traj, key=lambda t: t['N'])
    print('== 我们的精确引擎 ==')
    n, ev, ept = run_ours(a.xyz, a.basis, a.ndet, work)
    print('  N=%6d  E_var=%.8f  E+PT2=%.8f （确定值）' % (n, ev, ept))
    d = ept - (qp_best['E_pt2'] or 0)
    print('== 对照 ==')
    print('  QP2  N=%d  E+PT2=%.8f ± %.1e' % (qp_best['N'], qp_best['E_pt2'], qp_best['err'] or 0))
    print('  我们 N=%d  E+PT2=%.8f' % (n, ept))
    print('  差值 %+.2f mHa  ⟹ %s' % (1e3 * d,
          '落在 QP2 误差条内' if abs(d) <= 3 * (qp_best['err'] or 0) else '超出 3σ（两者 |V| 不同或 QP2 有偏）'))
    print('（注意：两者行列式数不同，差值含 |V| 差异）')


if __name__ == '__main__':
    main()
