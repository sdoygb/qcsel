#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fci_engine.py —— 第四轮：表装配与 σ 全部在 C 里（`eng_*`），Python 只做对角化与选点。

与 `fci_table.run_t` 的区别：表、哈希、flat 数组、H 装配、σ 都在 C 的 `Eng` 里；
Python 每轮只做：取指针 → eigh → 一次 C σ → numpy 选点（T 个元素的 argsort）。
"""
import ctypes
import sys
import time
from pathlib import Path

_DATA = Path(__file__).resolve().parent.parent / "data"

import numpy as np
from scipy.linalg import eigh as _seigh
from scipy.sparse.linalg import eigsh as _eigsh

from .fci_c import LIB, SelectedCI_C, c_dblp, c_u64p  # noqa: E402
from .fci_selected import CHEM_TOL  # noqa: E402

c_longp = ctypes.POINTER(ctypes.c_long)

LIB.eng_new.argtypes = [c_dblp, c_dblp, ctypes.c_int]
LIB.eng_new.restype = ctypes.c_void_p
LIB.eng_free.argtypes = [ctypes.c_void_p]
LIB.eng_add_v.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
LIB.eng_add_sources.argtypes = [ctypes.c_void_p]
LIB.eng_build_h.argtypes = [ctypes.c_void_p, ctypes.c_long, c_dblp]
LIB.eng_sigma.argtypes = [ctypes.c_void_p, c_dblp, ctypes.c_long]
LIB.eng_T.argtypes = [ctypes.c_void_p]; LIB.eng_T.restype = ctypes.c_long
LIB.eng_nV.argtypes = [ctypes.c_void_p]; LIB.eng_nV.restype = ctypes.c_long
LIB.eng_sigma_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_sigma_ptr.restype = c_dblp
LIB.eng_diag_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_diag_ptr.restype = c_dblp
LIB.eng_vidx_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_vidx_ptr.restype = c_longp
LIB.eng_tab_ptr.argtypes = [ctypes.c_void_p]; LIB.eng_tab_ptr.restype = c_u64p
LIB.c_rdm_spin.argtypes = [c_u64p, c_dblp, ctypes.c_int, ctypes.c_int, c_dblp]
LIB.c_rdm_spin.restype = None


def _arr(ptr, dtype, n):
    return np.ctypeslib.as_array(ptr, shape=(n,))


class SelectedCI_E(SelectedCI_C):
    EIGH_MAX = 400
    eig_kind = "auto"     # "auto" | "dense" | "arpack"
    weight = "pt2"        # "pt2"（Epstein–Nesbet）、"amp"、"res"、"closure"（全闭包增长）

    def run_e(self, e_exact: float | None = None, tol: float = CHEM_TOL,
              n_add: int = 180, max_iter: int = 400, verbose: bool = False) -> dict:
        hs_p = self.hs_c.ctypes.data_as(c_dblp)
        es_p = self.es_c.ctypes.data_as(c_dblp)
        eng = LIB.eng_new(hs_p, es_p, self.m)
        try:
            hf = self.hf_mask()
            LIB.eng_add_v(eng, ctypes.c_uint64(hf))
            hist = []
            t0 = time.time()
            prev = None
            for it in range(max_iter):
                n = int(LIB.eng_nV(eng))
                LIB.eng_add_sources(eng)
                T = int(LIB.eng_T(eng))
                if self.eig_kind == "free" and n > 50:
                    H = None
                else:
                    H = np.zeros((n, n), dtype=np.float64)
                    LIB.eng_build_h(eng, n, H.ctypes.data_as(c_dblp))
                    H = 0.5 * (H + H.T)
                if self.eig_kind == "free" and n > 50:
                    from scipy.sparse.linalg import LinearOperator, eigsh as _eigsh_op
                    vv = np.ctypeslib.as_array(LIB.eng_vidx_ptr(eng), shape=(n,))
                    def _mv(x):
                        LIB.eng_sigma(eng, np.ascontiguousarray(x, dtype=np.float64).ctypes.data_as(c_dblp), n)
                        sig = np.ctypeslib.as_array(LIB.eng_sigma_ptr(eng), shape=(T,))
                        return sig[vv].copy()
                    op = LinearOperator((n, n), matvec=_mv, dtype=np.float64)
                    v0 = None
                    if prev is not None and prev.size == n:
                        v0 = prev
                    ev, U = _eigsh_op(op, k=1, which='SA', v0=v0, tol=1e-10,
                                      maxiter=max(300, 20 * n))
                    E = float(ev[0]); c = U[:, 0].astype(np.float64)
                elif self.eig_kind in ("dense", "free") or (self.eig_kind == "auto" and n <= self.EIGH_MAX):
                    ev, U = _seigh(H, subset_by_index=[0, 0]) if self.weight != "gain" else _seigh(H)
                    E = float(ev[0]); c = U[:, 0].astype(np.float64)
                else:
                    v0 = None
                    if prev is not None and len(prev) <= n:
                        v0 = np.concatenate([prev, np.zeros(n - len(prev))])
                        nv = np.linalg.norm(v0)
                        v0 = v0 / nv if nv > 0 else None
                    try:
                        ev, U = _eigsh(H, k=1, which='SA', v0=v0, tol=1e-10, maxiter=max(300, 20 * n))
                        E = float(ev[0]); c = U[:, 0].astype(np.float64)
                    except Exception:
                        ev, U = np.linalg.eigh(H)
                        E = float(ev[0]); c = U[:, 0].astype(np.float64)
                prev = c
                LIB.eng_sigma(eng, c.ctypes.data_as(c_dblp), n)
                sigma = _arr(LIB.eng_sigma_ptr(eng), ctypes.c_double, T)
                diag = _arr(LIB.eng_diag_ptr(eng), ctypes.c_double, T)
                vidx = _arr(LIB.eng_vidx_ptr(eng), ctypes.c_long, n)
                isV = np.zeros(T, dtype=bool)
                isV[vidx] = True
                out = ~isV
                so = sigma[out]
                den = E - diag[out]
                pt2 = float(np.sum(so * so / den))
                if self.weight == "amp":
                    w = np.abs(so) / np.maximum(np.abs(den), 1e-12)
                elif self.weight == "res":
                    w = np.abs(so)
                elif self.weight == "res2":
                    w = so * so
                else:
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
                tab = _arr(LIB.eng_tab_ptr(eng), np.uint64, T)
                out_idx = np.where(out)[0]
                if self.weight == "dress":
                    hf = int(self.hf_mask())
                    K = min(3 * n_add, out_idx.size)
                    cand = out_idx[np.argsort(-np.abs(so))[:K]]
                    d_of = lambda m: bin(int(m) ^ hf).count("1") // 2
                    tid = {int(m): j for j, m in enumerate(tab)}
                    sig = np.empty(K); dd = np.empty(K); rr = np.empty(K)
                    for kk, ti in enumerate(cand):
                        mk = int(tab[ti]); dk = d_of(mk); dd[kk] = diag[ti]
                        rr[kk] = float(so[kk]) if False else float(sigma[ti])
                        dm = np.empty(4096, dtype=np.uint64); dv = np.empty(4096)
                        cnt = LIB.c_conn_dump(np.array([mk], dtype=np.uint64).ctypes.data_as(c_u64p),
                                              np.ones(1).ctypes.data_as(c_dblp), 1,
                                              self.hs_c.ctypes.data_as(c_dblp),
                                              self.es_c.ctypes.data_as(c_dblp), self.m,
                                              dm.ctypes.data_as(c_u64p), dv.ctypes.data_as(c_dblp), 4096)
                        if cnt < 0: cnt = 0
                        ssum = 0.0
                        for mm, aa in zip(dm[:cnt], dv[:cnt]):
                            mi = int(mm)
                            if d_of(mi) != dk: continue
                            j = tid.get(mi)
                            if j is None or isV[j]: continue
                            dg = diag[j]
                            if abs(E - dg) < 1e-9: continue
                            ssum += float(aa) * float(aa) / (E - dg)
                        sig[kk] = ssum
                    w_cand = (rr * rr) / np.maximum(np.abs(E - dd - sig), 1e-9)
                    order2 = np.argsort(-w_cand)[:n_add]
                    for kk in order2:
                        LIB.eng_add_v(eng, ctypes.c_uint64(int(tab[int(cand[kk])])))
                    continue
                if self.weight == "gain":
                    # 候选：|r| 前 K 个
                    K = min(3 * n_add, out_idx.size)
                    cand = out_idx[np.argsort(-np.abs(so))[:K]]
                    # V 的表下标集合与掩码→位置
                    vm = tab[vidx]
                    pos = {int(m): j for j, m in enumerate(vm)}
                    ncol = K
                    Hc = np.zeros((n, ncol))
                    dmask = np.empty(K, dtype=np.uint64)
                    cap = 4096
                    for kk, ti in enumerate(cand):
                        dm = np.empty(cap, dtype=np.uint64); dv = np.empty(cap)
                        m1 = np.array([int(tab[ti])], dtype=np.uint64)
                        cnt = LIB.c_conn_dump(m1.ctypes.data_as(c_u64p),
                                              np.ones(1).ctypes.data_as(c_dblp), 1,
                                              self.hs_c.ctypes.data_as(c_dblp),
                                              self.es_c.ctypes.data_as(c_dblp), self.m,
                                              dm.ctypes.data_as(c_u64p), dv.ctypes.data_as(c_dblp), cap)
                        if cnt < 0:
                            cnt = 0
                        for mm, aa in zip(dm[:cnt], dv[:cnt]):
                            j = pos.get(int(mm))
                            if j is not None:
                                Hc[j, kk] += float(aa)
                        dmask[kk] = tab[ti]
                    # 久期方程（向量化）
                    dd = np.empty(K); LIB.c_diag_batch(dmask.ctypes.data_as(c_u64p), K,
                                                      self.hs_c.ctypes.data_as(c_dblp),
                                                      self.es_c.ctypes.data_as(c_dblp), self.m,
                                                      dd.ctypes.data_as(c_dblp))
                    B = U.T @ Hc          # n×K
                    nb = np.sum(B * B, axis=0)
                    gap = max(1e-8, float(ev[1] - ev[0])) if (n > 1 and ev.size > 1) else 1.0
                    Rad = np.abs(dd - ev[0]) + nb / gap + 1.0
                    lo = ev[0] - Rad; hi = np.full(K, ev[0] - 1e-10)
                    for _ in range(80):
                        mid = 0.5 * (lo + hi)
                        F = dd - mid - np.sum(B * B / (ev[:, None] - mid), axis=0)
                        up = F > 0
                        lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
                    Ei = 0.5 * (lo + hi)
                    score = Ei - E
                    order = np.argsort(score)[:n_add]
                    for kk in order:
                        LIB.eng_add_v(eng, ctypes.c_uint64(int(tab[int(cand[kk])])))
                    continue
                if self.weight == "closure":
                    for k in out_idx:
                        LIB.eng_add_v(eng, ctypes.c_uint64(int(tab[k])))
                else:
                    order = np.argsort(-w)[:n_add]
                    for k in order:
                        LIB.eng_add_v(eng, ctypes.c_uint64(int(tab[out_idx[k]])))
            nV = int(LIB.eng_nV(eng)); TT = int(LIB.eng_T(eng))
            _tab = np.ctypeslib.as_array(LIB.eng_tab_ptr(eng), shape=(TT,)).copy()
            _vidx = np.ctypeslib.as_array(LIB.eng_vidx_ptr(eng), shape=(nV,)).copy()
            outd = {"dim": self._dim_bound(), "V": int(LIB.eng_nV(eng)),
                    "V_masks": _tab[_vidx], "coeffs": prev.copy() if prev is not None else np.zeros(1),
                    "kappa": int(LIB.eng_nV(eng)) / self._dim_bound(),
                    "E_var": hist[-1]["E"] + self.enuc, "E_pt2": hist[-1]["Ept"] + self.enuc,
                    "sigma_calls": len(hist), "seconds": round(time.time() - t0, 2),
                    "table": int(LIB.eng_T(eng)), "hist": hist, "backend": "C-engine"}
            if e_exact is not None:
                outd["err_var"] = outd["E_var"] - e_exact
                outd["err_pt2"] = outd["E_pt2"] - e_exact
            outd["V_chem_var"] = next((h["V"] for h in hist
                                       if e_exact is not None and abs(h["E"] + self.enuc - e_exact) < tol), None)
            outd["V_chem_pt2"] = next((h["V"] for h in hist
                                       if e_exact is not None and abs(h["Ept"] + self.enuc - e_exact) < tol), None)
            return outd
        finally:
            LIB.eng_free(eng)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "ch4"
    nadd = int(sys.argv[2]) if len(sys.argv) > 2 else 180
    paths = {
        "h2o": ("p_sym_mo_h2o.npz", -75.01243743),
        "nh3": ("p_sym_mo_nh3.npz", -55.51878745),
        "ch4": ("p_sym_mo_ch4.npz", -39.80599489),
        "n2": ("n2_mo_R1.1.npz", -107.65412245),
        "c2": ("c2_mo.npz", -74.69021096),
        "h2o2": ("h2o2_mo.npz", -148.74774246786154),
        "c2h4": ("c2h4_mo.npz", -77.23536942460328),
        "h2o631g": ("h2o_631g_mo.npz", -76.12084479),
        "h2o_ccpvdz": ("h2o_ccpvdz_mo.npz", None),
    }
    fn, eref = paths[name]
    d = np.load(f"{_DATA}/{fn}")
    enuc = (float(d["enuc"]) if "enuc" in d.files
            else float(np.load(_DATA / f"pyscf_ref_{name}.npz")["enuc"]))
    s = SelectedCI_E(d["hmo"], d["erimo"], int(d["nelec"]), enuc)
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else (16 if eref is None else 400)
    t = time.time()
    r = s.run_e(e_exact=eref, n_add=nadd, max_iter=cap, verbose=True)
    print(f"total {time.time() - t:.3f}s", {k: v for k, v in r.items() if k not in ("hist", "V_masks", "coeffs")})
