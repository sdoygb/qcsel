#!/usr/bin/env python3
"""Zc048 核验：通用 FCI 的三件。

(1) 多通道耦合：一般 Slater–Condon 矩阵元（d=0/1/2 三条公式）与 36 维 FCI 矩阵逐元核对。
(2) 自旋分块：S^2 算符（S_z=0 块上用 S^-S^+）、[H,S^2]=0、S=0/1/2 的维数；宇称分块：g/u 选择定则。
(3) 尺寸一致性：两个无相互作用 H2 的 FCI = 2 x 单分子；CISD != 2 x；关联能广延。

复用 fci_zero.py 的 STO-3G 积分与通用 FCI 构建。口径：原子单位，Ha。
"""
import itertools
import json
import math
import sys

import numpy as np

OUT = {}


def popcount(x):
    return bin(x).count("1")


def spin_extend(h_sp, e_sp):
    """空间 -> 自旋轨道：h 同自旋；eri 用物理记号 <pq|rs>=(pr|qs)。"""
    K = h_sp.shape[0]
    m = 2 * K
    hs = np.zeros((m, m))
    es = np.zeros((m, m, m, m))
    for p in range(m):
        for q in range(m):
            hs[p, q] = h_sp[p // 2, q // 2] if p % 2 == q % 2 else 0.0
    for p in range(m):
        for q in range(m):
            for r in range(m):
                for s in range(m):
                    if p % 2 == r % 2 and q % 2 == s % 2:
                        es[p, q, r, s] = e_sp[p // 2, r // 2, q // 2, s // 2]
    return hs, es


def apply_one(det, p, q):
    """a†_p a_q |det>。"""
    if not (det & (1 << q)):
        return None, 0
    sign = (-1) ** popcount(det & ((1 << q) - 1))
    d1 = det ^ (1 << q)
    if d1 & (1 << p):
        return None, 0
    sign *= (-1) ** popcount(d1 & ((1 << p) - 1))
    return d1 | (1 << p), sign


def apply_two(det, p, q, r, s):
    """a†_p a†_q a_s a_r |det>（作用序 a_r,a_s,a†q,a†p）。"""
    d = det
    sign = 1
    if not (d & (1 << r)):
        return None, 0
    sign *= (-1) ** popcount(d & ((1 << r) - 1))
    d ^= 1 << r
    if not (d & (1 << s)):
        return None, 0
    sign *= (-1) ** popcount(d & ((1 << s) - 1))
    d ^= 1 << s
    if d & (1 << q):
        return None, 0
    sign *= (-1) ** popcount(d & ((1 << q) - 1))
    d |= 1 << q
    if d & (1 << p):
        return None, 0
    sign *= (-1) ** popcount(d & ((1 << p) - 1))
    d |= 1 << p
    return d, sign


def matrix_element_rule(detA, detB, hs, es, m):
    """<detA|H|detB>：Slater–Condon 三条公式（d=0/1/2）。"""
    diff = detA ^ detB
    d = popcount(diff) // 2
    if d == 0:
        if detA != detB:
            return 0.0
        v = 0.0
        for p in range(m):
            if detA & (1 << p):
                v += hs[p, p]
        for p in range(m):
            if not (detA & (1 << p)):
                continue
            for q in range(m):
                if not (detA & (1 << q)):
                    continue
                v += 0.5 * (es[p, q, p, q] - es[p, q, q, p])
        return v
    if d == 1:
        # detA = detB - i + a（i 在 B，a 在 A）
        i = next(p for p in range(m) if (detB >> p) & 1 and not ((detA >> p) & 1))
        a = next(p for p in range(m) if (detA >> p) & 1 and not ((detB >> p) & 1))
        d1, sign = apply_one(detB, a, i)
        if d1 != detA:
            return 0.0
        v = hs[a, i]
        for j in range(m):
            if (detB & (1 << j)) and j != i:
                v += es[a, j, i, j] - es[a, j, j, i]
        return sign * v
    if d == 2:
        ii = [p for p in range(m) if (detB >> p) & 1 and not ((detA >> p) & 1)]
        aa = [p for p in range(m) if (detA >> p) & 1 and not ((detB >> p) & 1)]
        if len(ii) != 2 or len(aa) != 2:
            return 0.0
        i, j = ii
        a, b = aa
        d2, sign = apply_two(detB, a, b, i, j)
        if d2 != detA:
            return 0.0
        return sign * (es[a, b, i, j] - es[a, b, j, i])
    return 0.0


def ladder_plus(det, m):
    """S^+ = sum_i a†_{i up} a_{i dn}。"""
    out = {}
    for i in range(m // 2):
        up, dn = 2 * i, 2 * i + 1
        d1, s1 = apply_one(det, up, dn)
        if d1 is not None:
            out[d1] = out.get(d1, 0.0) + s1
    return out


def ladder_minus(det, m):
    """S^- = sum_i a†_{i dn} a_{i up}。"""
    out = {}
    for i in range(m // 2):
        up, dn = 2 * i, 2 * i + 1
        d1, s1 = apply_one(det, dn, up)
        if d1 is not None:
            out[d1] = out.get(d1, 0.0) + s1
    return out


def build_s2(occ0, occ1, m):
    """S_z=0 块的 S^2 = S^- S^+（36x36）。"""
    idx0 = {tuple(s): i for i, s in enumerate(occ0)}
    idx1 = {tuple(s): i for i, s in enumerate(occ1)}
    Sp = np.zeros((len(occ1), len(occ0)))
    for j, s in enumerate(occ0):
        det = sum(1 << x for x in s)
        for t, amp in ladder_plus(det, m).items():
            tup = tuple(x for x in range(m) if t & (1 << x))
            if tup in idx1:
                Sp[idx1[tup], j] += amp
    Sm = np.zeros((len(occ0), len(occ1)))
    for j, s in enumerate(occ1):
        det = sum(1 << x for x in s)
        for t, amp in ladder_minus(det, m).items():
            tup = tuple(x for x in range(m) if t & (1 << x))
            if tup in idx0:
                Sm[idx0[tup], j] += amp
    return Sm @ Sp


def cisd_basis(hf, virt, m):
    """CISD：HF + 单激发 + 双激发（自旋守恒）。"""
    basis = {tuple(sorted(hf))}
    for i in hf:
        for a in virt:
            if i % 2 == a % 2:
                basis.add(tuple(sorted([p for p in hf if p != i] + [a])))
    for i, j in itertools.combinations(hf, 2):
        for a, b in itertools.combinations(virt, 2):
            up_occ = sum(1 for x in (i, j) if x % 2 == 0)
            up_virt = sum(1 for x in (a, b) if x % 2 == 0)
            if up_occ == up_virt:
                basis.add(tuple(sorted([p for p in hf if p not in (i, j)] + [a, b])))
    return sorted(basis)
