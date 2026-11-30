#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fci_selected.py -- support-driven selected CI (Python reference implementation).

背景（Zc047/Zc049/Zc053）：WCI 的「波包」= H|D_c> 的整球支撑。第一轮的球心是最低对角
行列式（HF），于是第一轮变分空间 **就是 CISD 全空间**——H2O 141、NH3 316、CH4 2140
（= Zc053 表 1 的化学精度 |V|）。也就是说，Zc053 的 kappa 实际是 CISD 占比：
「支撑」被当成了「d≤2 的球」，而真正的支撑比球薄得多。

本模块把支撑当作可测对象：V 从 HF 出发，只加「当前支撑的 H-闭包」里 PT2 权重最大的
若干行列式，直到变分能量到化学精度。变分空间只碰 V 的闭包，不需要全空间 H。

用法
----
    from .fci_selected import SelectedCI
    s = SelectedCI.from_npz(".../p_sym_mo_ch4.npz", nelec=10)
    out = s.run(e_exact=-39.80599489, tol=1.6e-3)
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass, field

from pathlib import Path

import numpy as np

_DATA = Path(__file__).resolve().parent.parent / "data"

from .fci_general import apply_one, apply_two, popcount, spin_extend  # noqa: E402

CHEM_TOL = 1.6e-3   # 化学精度（Ha）


@dataclass
class SelectedCI:
    hmo: np.ndarray
    erimo: np.ndarray
    nelec: int
    enuc: float = 0.0
    spin_extend_cache: bool = True

    def __post_init__(self):
        self.hs, self.es = spin_extend(self.hmo, self.erimo)
        self.m = 2 * self.hmo.shape[0]
        self._conn: dict[int, list[tuple[int, float]]] = {}
        self._diag: dict[int, float] = {}

    # ---------- 基本对象 ----------
    @classmethod
    def from_npz(cls, path: str, nelec: int | None = None, enuc: float | None = None):
        d = np.load(path)
        ne = int(d["nelec"]) if nelec is None else nelec
        en = float(d["enuc"]) if enuc is None else enuc
        return cls(d["hmo"], d["erimo"], ne, en)

    def hf_mask(self) -> int:
        """HF 行列式：闭壳层（每空间轨道双占）里对角能量最低的那个。

        不能按单粒子 h_pp 排序取最低——那是核心哈密顿量，不是 Fock；C2H4 上会错选
        一个高 3.5 Ha 的行列式当起点。闭壳层候选只有 C(K,N/2) 个（C2H4: 3003），全扫。
        """
        K = self.m // 2
        n2 = self.nelec // 2
        best, best_e = None, None
        for occ in itertools.combinations(range(K), n2):
            mask = 0
            for i in occ:
                mask |= (1 << (2 * i)) | (1 << (2 * i + 1))
            e = self.diagonal(mask)
            if best_e is None or e < best_e:
                best, best_e = mask, e
        return best

    def diagonal(self, det: int) -> float:
        if det in self._diag:
            return self._diag[det]
        occ = [p for p in range(self.m) if det >> p & 1]
        e = sum(self.hs[p, p] for p in occ)
        e += 0.5 * sum(self.es[p, q, p, q] - self.es[p, q, q, p] for p in occ for q in occ)
        self._diag[det] = e
        return e

    def connections(self, det: int) -> list[tuple[int, float]]:
        """H|det> 的稀疏表示（含对角），按 bitmask 给出目标与振幅。"""
        if det in self._conn:
            return self._conn[det]
        hs, es, m = self.hs, self.es, self.m
        occ = [p for p in range(m) if det >> p & 1]
        vir = [p for p in range(m) if not (det >> p & 1)]
        out: list[tuple[int, float]] = [(det, self.diagonal(det))]
        for i in occ:
            for a in vir:
                if a % 2 != i % 2:
                    continue
                d2, sign = apply_one(det, a, i)
                if d2 is None:
                    continue
                amp = hs[a, i] + sum(es[a, j, i, j] - es[a, j, j, i] for j in occ if j != i)
                out.append((d2, sign * amp))
        for i, j in itertools.combinations(occ, 2):
            for a, b in itertools.combinations(vir, 2):
                if (i % 2 + j % 2) != (a % 2 + b % 2):
                    continue
                d2, sign = apply_two(det, a, b, i, j)
                if d2 is None:
                    continue
                amp = es[a, b, i, j] - es[a, b, j, i]
                out.append((d2, sign * amp))
        # 合并同目标（对角只出现一次；同目标来自不同通道时相加）
        merged: dict[int, float] = {}
        for t, amp in out:
            merged[t] = merged.get(t, 0.0) + amp
        res = [(t, a) for t, a in merged.items() if abs(a) > 1e-14]
        self._conn[det] = res
        return res

    # ---------- 主循环 ----------
    def run(self, e_exact: float | None = None, tol: float = CHEM_TOL,
            n_add: int = 20, max_iter: int = 400, seed: int | None = None,
            verbose: bool = False) -> dict:
        hf = self.hf_mask() if seed is None else seed
        V = [hf]
        inside = {hf: 0}
        hist = []
        t0 = time.time()
        sigma_calls = 0
        elements = 0
        for it in range(max_iter):
            n = len(V)
            # H_VV：用 connections 组装（|V|×degree）
            Hv = np.zeros((n, n))
            for j, det in enumerate(V):
                for t, amp in self.connections(det):
                    k = inside.get(t)
                    if k is not None:
                        Hv[k, j] += amp
            Hv = 0.5 * (Hv + Hv.T)
            ev, U = np.linalg.eigh(Hv)
            E = float(ev[0]); c = U[:, 0]
            # Hψ 的闭包：σ 一次
            acc: dict[int, float] = {}
            for j, det in enumerate(V):
                cj = c[j]
                if abs(cj) < 1e-12:
                    continue
                cn = self.connections(det)
                elements += len(cn)
                for t, amp in cn:
                    acc[t] = acc.get(t, 0.0) + cj * amp
            sigma_calls += 1
            # 残差与 PT2（Epstein–Nesbet 分母）
            pt2 = 0.0
            cand: list[tuple[float, int]] = []
            for t, val in acc.items():
                k = inside.get(t)
                r = val - (E * c[k] if k is not None else 0.0)
                if k is not None:
                    continue
                d = E - self.diagonal(t)
                if abs(d) < 1e-10:
                    d = -1e-10
                w = r * r / -d if d < 0 else r * r / 1e-10
                pt2 += r * r / d
                cand.append((w, t))
            hist.append({"it": it, "V": n, "E": E, "Ept": E + pt2, "pt2": pt2,
                         "elements": elements, "t": round(time.time() - t0, 1)})
            if verbose:
                ee = "" if e_exact is None else (
                    f" err={E + self.enuc - e_exact:+.6f} errP={E + pt2 + self.enuc - e_exact:+.6f}")
                print(f"  it{it:2d} |V|={n:5d} E={E + self.enuc:.8f}{ee} pt2={pt2:+.2e}", file=sys.stderr)
            if e_exact is not None and abs(E + self.enuc - e_exact) < tol and it > 0:
                break
            if n >= self._dim_bound():
                break
            cand.sort(reverse=True)
            added = 0
            for _, t in cand:
                if t in inside:
                    continue
                inside[t] = len(V)
                V.append(t)
                added += 1
                if added >= n_add:
                    break
            if added == 0:
                break
        out = {
            "dim": self._dim_bound(),
            "V": len(V),
            "kappa": len(V) / self._dim_bound(),
            "E_var": hist[-1]["E"] + self.enuc,
            "E_pt2": hist[-1]["Ept"] + self.enuc,
            "sigma_calls": sigma_calls,
            "elements": elements,
            "seconds": round(time.time() - t0, 1),
            "hist": hist,
        }
        if e_exact is not None:
            out["err_var"] = out["E_var"] - e_exact
            out["err_pt2"] = out["E_pt2"] - e_exact
        # 化学精度所需 |V|（变分与 PT2 各一条）
        out["V_chem_var"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["E"] + self.enuc - e_exact) < tol),
                                 None)
        out["V_chem_pt2"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["Ept"] + self.enuc - e_exact) < tol),
                                 None)
        return out

    def _dim_bound(self) -> int:
        """Sz=0 块维数 C(K,N/2)^2（只用于 kappa 的分母）。"""
        K = self.m // 2
        n2 = self.nelec // 2
        from math import comb
        return comb(K, n2) ** 2


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("molecule")
    ap.add_argument("--nelec", type=int, default=None)
    ap.add_argument("--e-exact", type=float, default=None)
    ap.add_argument("--tol", type=float, default=CHEM_TOL)
    ap.add_argument("--n-add", type=int, default=20)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    paths = {k: str(_DATA / f"p_sym_mo_{k}.npz") for k in ("h2o","nh3","ch4","h2o2")}
    paths.update({"n2": str(_DATA / "n2_mo_R1.1.npz"), "c2": str(_DATA / "c2_mo.npz"), "c2h4": str(_DATA / "c2h4_mo.npz")})
    d = np.load(paths[a.molecule])
    ne = a.nelec or int(d["nelec"])
    if "enuc" in d.files:
        enuc = float(d["enuc"])
    else:
        ref = np.load(_DATA / f"pyscf_ref_{a.molecule}.npz")
        enuc = float(ref["enuc"])
    s = SelectedCI(d["hmo"], d["erimo"], ne, enuc)
    e_ref = a.e_exact
    out = s.run(e_exact=e_ref, tol=a.tol, n_add=a.n_add, max_iter=a.max_iter, verbose=True)
    print(json.dumps({k: v for k, v in out.items() if k != "hist"}, indent=2, ensure_ascii=False))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
