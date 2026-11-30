#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fci_c.py —— fci_fast.dylib 的 ctypes 包装；与 `SelectedCI.run` 同算法的 C 版。

只替换两个热内核：H_VV 装配（c_hvv）与 σ=Hψ（c_sigma）。
选点、判停、输出格式与 Python 版一致，便于逐轮对照。
"""
import ctypes
import sys
import time
from pathlib import Path

_DATA = Path(__file__).resolve().parent.parent / "data"

import numpy as np
from scipy.linalg import eigh as _seigh

from .fci_selected import CHEM_TOL, SelectedCI  # noqa: E402

def _lib_path():
    import os
    env = os.environ.get("QCSEL_LIB")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    import sys as _sys
    order = (("fci_fast.dylib", "fci_fast.so", "fci_fast.dll") if _sys.platform == "darwin"
             else ("fci_fast.so", "fci_fast.dll", "fci_fast.dylib"))
    for name in order:
        if (here / name).exists():
            return here / name
    raise FileNotFoundError(
        "fci_fast library not built; run: cc -O3 -shared -fPIC -o qcsel/fci_fast.so qcsel/fci_fast.c")


LIB = ctypes.CDLL(str(_lib_path()))
c_u64p = ctypes.POINTER(ctypes.c_uint64)
c_dblp = ctypes.POINTER(ctypes.c_double)

LIB.c_hvv.argtypes = [c_u64p, ctypes.c_int, c_dblp, c_dblp, ctypes.c_int, c_dblp]
LIB.c_hvv.restype = ctypes.c_int
LIB.c_sigma.argtypes = [c_u64p, c_dblp, ctypes.c_int, c_dblp, c_dblp, ctypes.c_int, c_dblp,
                        ctypes.POINTER(c_u64p), ctypes.POINTER(c_dblp),
                        ctypes.POINTER(c_dblp), ctypes.POINTER(ctypes.c_size_t)]
LIB.c_sigma.restype = ctypes.c_int
LIB.c_hvv_cols.argtypes = [c_u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           c_dblp, c_dblp, ctypes.c_int, c_dblp]
LIB.c_hvv_cols.restype = ctypes.c_int
LIB.c_conn_dump.argtypes = [c_u64p, c_dblp, ctypes.c_int, c_dblp, c_dblp, ctypes.c_int,
                            c_u64p, c_dblp, ctypes.c_long]
LIB.c_conn_dump.restype = ctypes.c_long
LIB.c_diag_batch.argtypes = [c_u64p, ctypes.c_long, c_dblp, c_dblp, ctypes.c_int, c_dblp]
LIB.c_diag_batch.restype = None
LIB.c_conn_dump_multi.argtypes = [c_u64p, ctypes.c_int, c_dblp, c_dblp, ctypes.c_int,
                                  c_u64p, c_dblp, ctypes.c_long, ctypes.POINTER(ctypes.c_long)]
LIB.c_conn_dump_multi.restype = ctypes.c_long
LIB.c_free.argtypes = [ctypes.c_void_p]


class SelectedCI_C(SelectedCI):
    """在 SelectedCI 上加一个 run_c：热内核走 C，其余（选点/判停）留在 Python。"""

    def hf_mask(self) -> int:
        """闭壳层候选的批量对角（C），取最低；比逐行列式 Python 快一个量级。"""
        import itertools
        K = self.m // 2
        n2 = self.nelec // 2
        masks = []
        for occ in itertools.combinations(range(K), n2):
            msk = 0
            for i in occ:
                msk |= (1 << (2 * i)) | (1 << (2 * i + 1))
            masks.append(msk)
        mm = np.asarray(masks, dtype=np.uint64)
        dd = np.empty(len(masks))
        LIB.c_diag_batch(mm.ctypes.data_as(c_u64p), len(masks),
                         self.hs_c.ctypes.data_as(c_dblp), self.es_c.ctypes.data_as(c_dblp),
                         self.m, dd.ctypes.data_as(c_dblp))
        return int(mm[int(np.argmin(dd))])

    def __post_init__(self):
        super().__post_init__()
        self.hs_c = np.ascontiguousarray(self.hs, dtype=np.float64)
        self.es_c = np.ascontiguousarray(self.es, dtype=np.float64)

    def run_c(self, e_exact: float | None = None, tol: float = CHEM_TOL,
              n_add: int = 20, max_iter: int = 400, verbose: bool = False) -> dict:
        hf = self.hf_mask()
        V = [hf]
        inside = {hf: 0}
        hist = []
        t0 = time.time()
        rounds = 0
        H = None
        n_old = 0
        for it in range(max_iter):
            n = len(V)
            masks = np.asarray(V, dtype=np.uint64)
            if H is None:
                H = np.zeros((n, n), dtype=np.float64)
                LIB.c_hvv_cols(masks.ctypes.data_as(c_u64p), n, 0, n,
                               self.hs_c.ctypes.data_as(c_dblp), self.es_c.ctypes.data_as(c_dblp),
                               self.m, H.ctypes.data_as(c_dblp))
            else:
                n_new = n - n_old
                block = np.zeros((n, n_new), dtype=np.float64)
                LIB.c_hvv_cols(masks.ctypes.data_as(c_u64p), n, n_old, n_new,
                               self.hs_c.ctypes.data_as(c_dblp), self.es_c.ctypes.data_as(c_dblp),
                               self.m, block.ctypes.data_as(c_dblp))
                B = block[:n_old, :]
                C = block[n_old:, :]
                H = np.block([[H, B], [B.T, C]])
            n_old = n
            H = 0.5 * (H + H.T)
            ev, U = _seigh(H, subset_by_index=[0, 0])
            E = float(ev[0])
            c = U[:, 0].astype(np.float64)
            sig_in = np.zeros(n, dtype=np.float64)
            om_p = c_u64p()
            ov_p = c_dblp()
            od_p = c_dblp()
            on = ctypes.c_size_t()
            LIB.c_sigma(masks.ctypes.data_as(c_u64p), c.ctypes.data_as(c_dblp), n,
                        self.hs_c.ctypes.data_as(c_dblp), self.es_c.ctypes.data_as(c_dblp),
                        self.m, sig_in.ctypes.data_as(c_dblp),
                        ctypes.byref(om_p), ctypes.byref(ov_p), ctypes.byref(od_p),
                        ctypes.byref(on))
            rounds += 1
            cnt = int(on.value)
            om = np.ctypeslib.as_array(om_p, shape=(cnt,)).copy()
            ov = np.ctypeslib.as_array(ov_p, shape=(cnt,)).copy()
            od = np.ctypeslib.as_array(od_p, shape=(cnt,)).copy()
            LIB.c_free(om_p)
            LIB.c_free(ov_p)
            LIB.c_free(od_p)
            # 残差（V 外 ψ=0）与 Epstein–Nesbet
            denom = E - od
            with np.errstate(divide="ignore", invalid="ignore"):
                pt2 = float(np.sum(ov * ov / np.where(np.abs(denom) > 1e-12, denom, -1e-12)))
                w = ov * ov / np.maximum(np.abs(denom), 1e-12)
            hist.append({"it": it, "V": n, "E": E, "Ept": E + pt2, "pt2": pt2,
                         "t": round(time.time() - t0, 2)})
            if verbose:
                ee = "" if e_exact is None else (
                    f" err={E + self.enuc - e_exact:+.6f} errP={E + pt2 + self.enuc - e_exact:+.6f}")
                print(f"  it{it:2d} |V|={n:5d} E={E + self.enuc:.8f}{ee} pt2={pt2:+.2e}",
                      file=sys.stderr)
            if e_exact is not None and abs(E + self.enuc - e_exact) < tol and it > 0:
                break
            order = np.argsort(-w)[:n_add]
            for k in order:
                t = int(om[k])
                if t in inside:
                    continue
                inside[t] = len(V)
                V.append(t)
        out = {"dim": self._dim_bound(), "V": len(V), "kappa": len(V) / self._dim_bound(),
               "E_var": hist[-1]["E"] + self.enuc, "E_pt2": hist[-1]["Ept"] + self.enuc,
               "sigma_calls": rounds, "seconds": round(time.time() - t0, 2),
               "hist": hist, "backend": "C"}
        if e_exact is not None:
            out["err_var"] = out["E_var"] - e_exact
            out["err_pt2"] = out["E_pt2"] - e_exact
        out["V_chem_var"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["E"] + self.enuc - e_exact) < tol), None)
        out["V_chem_pt2"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["Ept"] + self.enuc - e_exact) < tol), None)
        return out



    def run_v(self, e_exact: float | None = None, tol: float = CHEM_TOL,
              n_add: int = 20, max_iter: int = 400, verbose: bool = False) -> dict:
        """向量化版：连接倒进数组 → numpy 去重；不含哈希。"""
        hf = self.hf_mask()
        V = [hf]
        inside = {hf: 0}
        hist = []
        t0 = time.time()
        H = None
        n_old = 0
        m = self.m
        hs_p = self.hs_c.ctypes.data_as(c_dblp)
        es_p = self.es_c.ctypes.data_as(c_dblp)
        for it in range(max_iter):
            n = len(V)
            masks = np.asarray(V, dtype=np.uint64)
            if H is None:
                H = np.zeros((n, n), dtype=np.float64)
                LIB.c_hvv_cols(masks.ctypes.data_as(c_u64p), n, 0, n, hs_p, es_p, m,
                               H.ctypes.data_as(c_dblp))
            else:
                n_new = n - n_old
                block = np.zeros((n, n_new), dtype=np.float64)
                LIB.c_hvv_cols(masks.ctypes.data_as(c_u64p), n, n_old, n_new, hs_p, es_p, m,
                               block.ctypes.data_as(c_dblp))
                B = block[:n_old, :]
                H = np.block([[H, B], [B.T, block[n_old:, :]]])
            n_old = n
            H = 0.5 * (H + H.T)
            ev, U = _seigh(H, subset_by_index=[0, 0])
            E = float(ev[0])
            c = U[:, 0].astype(np.float64)
            cap = max(4096, n * 1200)
            while True:
                dm = np.empty(cap, dtype=np.uint64)
                dv = np.empty(cap, dtype=np.float64)
                cnt = LIB.c_conn_dump(masks.ctypes.data_as(c_u64p), c.ctypes.data_as(c_dblp), n,
                                      hs_p, es_p, m, dm.ctypes.data_as(c_u64p),
                                      dv.ctypes.data_as(c_dblp), cap)
                if cnt >= 0:
                    break
                cap *= 2
            dm = dm[:cnt]
            dv = dv[:cnt]
            sm = np.sort(masks)
            pos = np.searchsorted(sm, dm)
            np.clip(pos, 0, n - 1, out=pos)
            hit = sm[pos] == dm
            om = dm[~hit]
            ov = dv[~hit]
            if om.size:
                um, inv = np.unique(om, return_inverse=True)
                uv = np.bincount(inv, weights=ov, minlength=um.size)
                ud = np.empty(um.size, dtype=np.float64)
                LIB.c_diag_batch(um.ctypes.data_as(c_u64p), um.size, hs_p, es_p, m,
                                 ud.ctypes.data_as(c_dblp))
                den = E - ud
                pt2 = float(np.sum(uv * uv / den))
                w = uv * uv / np.maximum(np.abs(den), 1e-12)
            else:
                pt2 = 0.0
                w = np.zeros(0)
            hist.append({"it": it, "V": n, "E": E, "Ept": E + pt2, "pt2": pt2,
                         "t": round(time.time() - t0, 2)})
            if verbose:
                ee = "" if e_exact is None else (
                    f" err={E + self.enuc - e_exact:+.6f} errP={E + pt2 + self.enuc - e_exact:+.6f}")
                print(f"  it{it:2d} |V|={n:5d} E={E + self.enuc:.8f}{ee} pt2={pt2:+.2e}",
                      file=sys.stderr)
            if e_exact is not None and abs(E + self.enuc - e_exact) < tol and it > 0:
                break
            if w.size == 0:
                break
            order = np.argsort(-w)[:n_add]
            for k in order:
                t = int(um[k])
                if t in inside:
                    continue
                inside[t] = len(V)
                V.append(t)
        out = {"dim": self._dim_bound(), "V": len(V), "kappa": len(V) / self._dim_bound(),
               "E_var": hist[-1]["E"] + self.enuc, "E_pt2": hist[-1]["Ept"] + self.enuc,
               "sigma_calls": len(hist), "seconds": round(time.time() - t0, 2),
               "hist": hist, "backend": "C-vec"}
        if e_exact is not None:
            out["err_var"] = out["E_var"] - e_exact
            out["err_pt2"] = out["E_pt2"] - e_exact
        out["V_chem_var"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["E"] + self.enuc - e_exact) < tol), None)
        out["V_chem_pt2"] = next((h["V"] for h in hist
                                  if e_exact is not None and abs(h["Ept"] + self.enuc - e_exact) < tol), None)
        return out

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "h2o"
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
    s = SelectedCI_C(d["hmo"], d["erimo"], int(d["nelec"]), enuc)
    t = time.time()
    r = s.run_c(e_exact=eref, verbose=True)
    print(f"total {time.time() - t:.2f}s", {k: v for k, v in r.items() if k != "hist"})
