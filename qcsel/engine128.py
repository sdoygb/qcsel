#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""engine128.py -- the 128-bit engine driver (K up to 64, i.e. 2K up to 128 bits).

Same selection loop as qcsel.fci_engine.run_e, but every mask is passed to C as an
interleaved (lo, hi) pair, so determinants with more than 64 spin orbitals work.

Usage:
    python3 run128.py --npz data/c2h6_631g_mo.npz --nadd 200 --iters 16 [--json out.json]
"""
import argparse
import ctypes
import json
import time

import numpy as np
from scipy.linalg import eigh as seigh
from scipy.sparse.linalg import LinearOperator, eigsh

import os as _os
import sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__))
_EXT = 'dylib' if _sys.platform == 'darwin' else 'so'
LIB = ctypes.CDLL(_os.path.join(HERE, 'fci_fast128.' + _EXT))

c_dblp = ctypes.POINTER(ctypes.c_double)
c_u64p = ctypes.POINTER(ctypes.c_uint64)
c_longp = ctypes.POINTER(ctypes.c_long)

LIB.eng_new.argtypes = [c_dblp, c_dblp, ctypes.c_int]
LIB.eng_new.restype = ctypes.c_void_p
LIB.eng_free.argtypes = [ctypes.c_void_p]
LIB.eng_add_v128.argtypes = [ctypes.c_void_p, c_u64p]
LIB.eng_add_sources.argtypes = [ctypes.c_void_p]
LIB.eng_build_h.argtypes = [ctypes.c_void_p, ctypes.c_long, c_dblp]
LIB.eng_build_h_direct.argtypes = [ctypes.c_void_p, ctypes.c_long, c_dblp]
LIB.eng_set_max_sources.argtypes = [ctypes.c_long]
LIB.eng_pt2_select.argtypes = [ctypes.c_void_p, c_dblp, ctypes.c_long, ctypes.c_double,
                               ctypes.c_long, ctypes.POINTER(ctypes.c_long), c_dblp]
LIB.eng_pt2_select.restype = ctypes.c_long
LIB.eng_set_amp_threshold.argtypes = [ctypes.c_double]
LIB.eng_set_coef.argtypes = [c_dblp]
LIB.eng_sigma.argtypes = [ctypes.c_void_p, c_dblp, ctypes.c_long]
LIB.eng_T.argtypes = [ctypes.c_void_p]; LIB.eng_T.restype = ctypes.c_long
LIB.eng_nV.argtypes = [ctypes.c_void_p]; LIB.eng_nV.restype = ctypes.c_long
LIB.eng_sigma_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_sigma_ptr.restype = c_dblp
LIB.eng_diag_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_diag_ptr.restype = c_dblp
LIB.eng_vidx_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_vidx_ptr.restype = c_longp
LIB.eng_tab_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_tab_ptr.restype = c_u64p


def arr(ptr, dtype, n):
    return np.ctypeslib.as_array(ptr, shape=(n,))


def mask_to_pair(mask, buf):
    buf[0] = mask & ((1 << 64) - 1)
    buf[1] = mask >> 64


def hf_mask(n2):
    m = 0
    for i in range(n2):
        m |= (1 << (2 * i)) | (1 << (2 * i + 1))
    return m


def davidson(mv, diag, n, v0=None, tol=1e-9, maxiter=60, maxsub=20):
    """最低本征值的 Davidson（对角预条件 + 子空间重启）。"""
    rng = np.random.default_rng(0)
    if v0 is None or np.size(v0) != n:
        v = np.ones(n) / np.sqrt(n)
    else:
        v = np.asarray(v0, dtype=float).copy()
    v /= np.linalg.norm(v)
    V = [v]; VH = [mv(v)]
    E = 0.0; x = v
    for _ in range(maxiter):
        m = len(V)
        A = np.empty((m, m))
        for i in range(m):
            for j in range(i, m):
                A[i, j] = A[j, i] = float(V[i] @ VH[j])
        w, U = seigh(A, subset_by_index=[0, 0])
        E = float(w[0]); cvec = U[:, 0]
        x = sum(cvec[i] * V[i] for i in range(m))
        r = sum(cvec[i] * VH[i] for i in range(m)) - E * x
        if np.linalg.norm(r) < tol:
            return E, x / np.linalg.norm(x)
        d = np.divide(r, E - diag, out=np.zeros_like(r),
                      where=np.abs(E - diag) > 1e-8)
        if not np.any(d):
            d = r.copy()
        for _ in range(2):
            for u in V:
                d = d - u * (u @ d)
        nd = np.linalg.norm(d)
        if nd < 1e-12:
            d = rng.standard_normal(n)
            for u in V:
                d = d - u * (u @ d)
            nd = np.linalg.norm(d)
        d /= nd
        V.append(d); VH.append(mv(d))
        if len(V) >= maxsub:
            base = x / np.linalg.norm(x)
            V = [base]; VH = [mv(base)]
    return E, x / np.linalg.norm(x)


def run(npz, nadd=200, iters=16, verbose=True, target_mHa=None):
    d = np.load(npz)
    h, eri = d['hmo'], d['erimo']
    nelec, enuc = int(d['nelec']), float(d['enuc'])
    K = h.shape[0]
    from qcsel.fci_general import spin_extend
    hs, es = spin_extend(h, eri)
    hs_c = np.ascontiguousarray(hs.ravel(), dtype=np.float64)
    es_c = np.ascontiguousarray(es.ravel(), dtype=np.float64)
    m = 2 * K
    assert m <= 128, 'm=%d 超过 128 位' % m

    import os as _os
    _ms = int(_os.environ.get('QC_MAX_SRC', '-1'))
    LIB.eng_set_max_sources(_ms)
    LIB.eng_set_amp_threshold(float(_os.environ.get('QC_AMP_THRESH', '1e-14')))
    eng = LIB.eng_new(hs_c.ctypes.data_as(c_dblp), es_c.ctypes.data_as(c_dblp), m)
    pair = (ctypes.c_uint64 * 2)()
    mask_to_pair(hf_mask(nelec // 2), pair)
    LIB.eng_add_v128(eng, pair)
    t0 = time.time()
    hist = []
    prev = None
    for it in range(iters):
        n = int(LIB.eng_nV(eng))
        # 1) 先解（H 用直接装配，不依赖前沿），拿到当前系数
        H = np.zeros((n, n))
        LIB.eng_build_h_direct(eng, n, H.ctypes.data_as(c_dblp))
        if n <= 400:
            w, U = seigh(H, subset_by_index=[0, 0])
        else:
            v0 = prev if (prev is not None and np.size(prev) == n) else None
            w, U = eigsh(H, k=1, which="SA", v0=v0, tol=1e-8, maxiter=max(300, 20 * n))
        E = float(np.atleast_1d(w)[0])
        c = np.ascontiguousarray(U[:, 0])
        prev = c
        # 2) 用 |H·c| 尺度的加权阈值展开前沿
        cptr = c.ctypes.data_as(c_dblp)
        LIB.eng_set_coef(cptr)
        LIB.eng_add_sources(eng)
        T = int(LIB.eng_T(eng))
        # 3) σ + PT2 + top-k 一次完成
        obuf = np.empty(nadd, dtype=np.int64)
        _pt2 = ctypes.c_double(0.0)
        got = int(LIB.eng_pt2_select(eng, cptr, n, E, nadd,
                                     obuf.ctypes.data_as(ctypes.POINTER(ctypes.c_long)),
                                     ctypes.byref(_pt2)))
        pt2 = float(_pt2.value)
        hist.append({'it': it, 'V': n, 'T': T, 'E': E + enuc, 'Ept': E + pt2 + enuc,
                     'pt2': pt2, 't': round(time.time() - t0, 1)})
        if verbose:
            print('it%2d V=%5d T=%10d E=%.8f E+PT2=%.8f  %.0fs'
                  % (it, n, T, E + enuc, E + pt2 + enuc, time.time() - t0), flush=True)
        # 按目标精度自动定阈值：ρ ≈ C·ε^2，C 由本体系当前 PT2 定标
        if target_mHa is not None and it == 1 and abs(pt2) > 1e-12:
            rel = (target_mHa / 1e3) / abs(pt2)          # 目标相对偏差
            eps = float((rel / 3.9e7) ** (1.0 / 2.07))
            eps = max(1e-7, min(eps, 1e-2))
            LIB.eng_set_amp_threshold(eps)
            if verbose:
                print('  [自动阈值] 目标 %.3f mHa → ε=%.2e' % (target_mHa, eps), flush=True)
        tab = arr(LIB.eng_tab_ptr(eng), ctypes.c_uint64, 2 * T).reshape(T, 2)
        for j in obuf[:got]:
            pair[0] = int(tab[j, 0]); pair[1] = int(tab[j, 1])
            LIB.eng_add_v128(eng, pair)
    LIB.eng_free(eng)
    return hist, enuc
