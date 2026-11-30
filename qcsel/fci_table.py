#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fci_table.py —— 第三轮：全局行列式表 + 下标映射（pyscf 路线）。

与 `fci_c.run_c` 的区别：
  · 每个新进 V 的行列式，其连接（目标表下标、振幅）只算一次并缓存；
  · 每轮 σ 变成一次 `np.bincount(flat_idx, weights=flat_amp*coef_tab[flat_own])`，
    不再逐目标哈希；对角能量也在入表时算一次；
  · H 用同一批下标向量化装配；
  · n 大时用 ARPACK（eigsh，带上一轮特征向量热启动）代替稠密 eigh。
"""
import ctypes
import sys
import time
from pathlib import Path

_DATA = Path(__file__).resolve().parent.parent / "data"

import numpy as np
from scipy.linalg import eigh as _seigh
from scipy.sparse.linalg import eigsh as _eigsh, lobpcg as _lobpcg

from .fci_c import LIB, SelectedCI_C, c_dblp, c_u64p  # noqa: E402
from .fci_selected import CHEM_TOL  # noqa: E402


class SelectedCI_T(SelectedCI_C):
    EIGH_MAX = 400   # n ≤ 400 用稠密子集 eigh；更大用 ARPACK

    def run_t(self, e_exact: float | None = None, tol: float = CHEM_TOL,
              n_add: int = 20, max_iter: int = 400, verbose: bool = False) -> dict:
        hs_p = self.hs_c.ctypes.data_as(c_dblp)
        es_p = self.es_c.ctypes.data_as(c_dblp)
        m = self.m
        hf = self.hf_mask()
        # 全局表
        tab = [hf]
        tabi = {hf: 0}
        diag_tab = [self.diagonal(hf)]
        # V
        V_tab = [0]
        Vpos = {0: 0}
        src_idx: list[np.ndarray] = []
        src_amp: list[np.ndarray] = []
        flat_idx = np.zeros(0, dtype=np.int64)
        flat_amp = np.zeros(0)
        flat_own = np.zeros(0, dtype=np.int64)
        built = 0          # 已建连接缓存的 V 个数
        hist = []
        t0 = time.time()
        prev = None
        H = None

        tab_masks = np.array([hf], dtype=np.uint64)
        sort_order = np.array([0], dtype=np.int64)
        tab_sorted = tab_masks.copy()
        diag_arr = np.array([self.diagonal(hf)])

        def dump_one(ti: int):
            mask = np.array([tab[ti]], dtype=np.uint64)
            cap = 4096
            while True:
                dm = np.empty(cap, dtype=np.uint64); dv = np.empty(cap)
                cnt = LIB.c_conn_dump(mask.ctypes.data_as(c_u64p),
                                      np.ones(1).ctypes.data_as(c_dblp), 1,
                                      hs_p, es_p, m, dm.ctypes.data_as(c_u64p),
                                      dv.ctypes.data_as(c_dblp), cap)
                if cnt >= 0:
                    break
                cap *= 2
            return dm[:cnt], dv[:cnt]

        def add_sources(tis):
            """把一批表下标 tis 的行列式加入 V：一次 C 调用倒出全部连接，向量化查表。"""
            nonlocal flat_idx, flat_amp, flat_own, tab_masks, tab_sorted, diag_arr, sort_order
            ntis = len(tis)
            if ntis == 0:
                return
            pm = np.asarray([tab[ti] for ti in tis], dtype=np.uint64)
            lens = np.zeros(ntis, dtype=ctypes.c_long)
            cap = max(4096, ntis * 1200)
            while True:
                dm = np.empty(cap, dtype=np.uint64)
                dv = np.empty(cap)
                cnt = LIB.c_conn_dump_multi(pm.ctypes.data_as(c_u64p), ntis, hs_p, es_p, m,
                                            dm.ctypes.data_as(c_u64p), dv.ctypes.data_as(c_dblp),
                                            cap, lens.ctypes.data_as(ctypes.POINTER(ctypes.c_long)))
                if cnt >= 0:
                    break
                cap *= 2
            nm = dm[:cnt]
            na = dv[:cnt]
            um = np.unique(nm)
            pos = np.searchsorted(tab_sorted, um)
            posc = np.clip(pos, 0, len(tab_sorted) - 1)
            found = tab_sorted[posc] == um
            miss = um[~found]
            if miss.size:
                tab_masks = np.concatenate([tab_masks, miss])
                dd = np.empty(miss.size)
                LIB.c_diag_batch(miss.ctypes.data_as(c_u64p), miss.size, hs_p, es_p, m,
                                 dd.ctypes.data_as(c_dblp))
                diag_arr = np.concatenate([diag_arr, dd])
                for mk in miss:
                    tab.append(int(mk))
                sort_order = np.argsort(tab_masks)
                tab_sorted = tab_masks[sort_order]
            pos = np.searchsorted(tab_sorted, nm)
            idx = sort_order[pos]
            own = np.repeat(np.asarray(tis, dtype=np.int64), lens)
            flat_idx = np.concatenate([flat_idx, idx.astype(np.int64)])
            flat_amp = np.concatenate([flat_amp, na])
            flat_own = np.concatenate([flat_own, own])

        for it in range(max_iter):
            n = len(V_tab)
            # 1) 为新进 V 建缓存（向量化查表）
            if built < n:
                add_sources(V_tab[built:n])
                built = n
            T = len(tab_masks)
            # 2) H（n×n，用下标向量化装配）
            inv = np.full(T, -1, dtype=np.int64)
            inv[np.asarray(V_tab, dtype=np.int64)] = np.arange(n)
            tgt = inv[flat_idx]
            src = inv[flat_own]
            keep = tgt >= 0
            flat_h = tgt[keep] * n + src[keep]
            H = np.bincount(flat_h, weights=flat_amp[keep], minlength=n * n).reshape(n, n)
            H = 0.5 * (H + H.T)
            # 3) 本征对
            if n <= self.EIGH_MAX:
                ev, U = _seigh(H, subset_by_index=[0, 0])
                E = float(ev[0])
                c = U[:, 0].astype(np.float64)
            else:
                v0 = prev if (prev is not None and len(prev) == n) else None
                try:
                    ev, U = _eigsh(H, k=1, which='SA', v0=v0, tol=1e-10, maxiter=max(300, 20 * n))
                    E = float(ev[0])
                    c = U[:, 0].astype(np.float64)
                except Exception:
                    ev, U = np.linalg.eigh(H)
                    E = float(ev[0])
                    c = U[:, 0].astype(np.float64)
            prev = c
            # 4) σ（一次 bincount）
            coef_tab = np.zeros(T)
            coef_tab[np.asarray(V_tab, dtype=np.int64)] = c
            weights = flat_amp * coef_tab[flat_own]
            sigma = np.bincount(flat_idx, weights=weights, minlength=T)
            # 5) V 外
            isV = np.zeros(T, dtype=bool)
            isV[np.asarray(V_tab, dtype=np.int64)] = True
            out = ~isV
            so = sigma[out]
            dg = diag_arr[out]
            den = E - dg
            pt2 = float(np.sum(so * so / den))
            w = so * so / np.maximum(np.abs(den), 1e-12)
            hist.append({"it": it, "V": n, "E": E, "Ept": E + pt2, "pt2": pt2, "T": T,
                         "t": round(time.time() - t0, 2)})
            if verbose:
                ee = "" if e_exact is None else (
                    f" err={E + self.enuc - e_exact:+.6f} errP={E + pt2 + self.enuc - e_exact:+.6f}")
                print(f"  it{it:2d} |V|={n:5d} T={T:6d} E={E + self.enuc:.8f}{ee} pt2={pt2:+.2e}",
                      file=sys.stderr)
            if e_exact is not None and abs(E + self.enuc - e_exact) < tol and it > 0:
                break
            # 6) 选点
            order = np.argsort(-w)[:n_add]
            out_idx = np.where(out)[0]
            for k in order:
                ti = int(out_idx[k])
                if ti in Vpos:
                    continue
                Vpos[ti] = len(V_tab)
                V_tab.append(ti)
        out = {"dim": self._dim_bound(), "V": len(V_tab), "kappa": len(V_tab) / self._dim_bound(),
               "E_var": hist[-1]["E"] + self.enuc, "E_pt2": hist[-1]["Ept"] + self.enuc,
               "sigma_calls": len(hist), "seconds": round(time.time() - t0, 2),
               "table": len(tab), "hist": hist, "backend": "C-table"}
        if e_exact is not None:
            out["err_var"] = out["E_var"] - e_exact
            out["err_pt2"] = out["E_pt2"] - e_exact
        out["V_chem_var"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["E"] + self.enuc - e_exact) < tol), None)
        out["V_chem_pt2"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["Ept"] + self.enuc - e_exact) < tol), None)
        return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "ch4"
    paths = {
        "h2o": ("p_sym_mo_h2o.npz", -75.01243743),
        "nh3": ("p_sym_mo_nh3.npz", -55.51878745),
        "ch4": ("p_sym_mo_ch4.npz", -39.80599489),
        "n2": ("n2_mo_R1.1.npz", -107.65412245),
        "c2": ("c2_mo.npz", -74.69021096),
        "h2o2": ("h2o2_mo.npz", -148.74774246786154),
        "c2h4": ("c2h4_mo.npz", -77.23536942460328),
    }
    fn, eref = paths[name]
    d = np.load(f"{_DATA}/{fn}")
    enuc = (float(d["enuc"]) if "enuc" in d.files
            else float(np.load(_DATA / f"pyscf_ref_{name}.npz")["enuc"]))
    s = SelectedCI_T(d["hmo"], d["erimo"], int(d["nelec"]), enuc)
    t = time.time()
    r = s.run_t(e_exact=eref, max_iter=int(sys.argv[2]) if len(sys.argv) > 2 else 400, verbose=True)
    print(f"total {time.time() - t:.3f}s", {k: v for k, v in r.items() if k != "hist"})
