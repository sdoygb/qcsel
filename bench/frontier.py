#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""|V|-error frontier from the e_ref/tol stopping criterion.

For N2/STO-3G at two bond lengths (weak and strong correlation), run the
selected-CI driver with a sweep of tolerances and record the determinant count
and the achieved error against the exact FCI.

Writes bench/frontier.json and bench/figures/frontier.png.
Requires pyscf and matplotlib.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pyscf import ao2mo, gto, scf  # noqa: E402
from pyscf.fci import direct_spin1  # noqa: E402

from qcsel.pyscf import kernel  # noqa: E402

TOLS = [3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]


def integrals(R):
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {R}", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    e_ref = direct_spin1.kernel(h1e, eri, C.shape[1], mol.nelectron)[0]
    return h1e, eri, C.shape[1], mol.nelectron, e_ref


def main():
    out = {}
    for R in (1.1, 3.0):
        h1e, eri, norb, nelec, e_ref = integrals(R)
        rows = []
        for tol in TOLS:
            e, ci, info = kernel(h1e, eri, norb, nelec, e_ref=e_ref, tol=tol,
                                 n_add=50, max_iter=400, return_info=True)
            err = abs(e - e_ref)
            rows.append({"tol": tol, "V": info["V"], "err": err,
                         "iterations": info["iterations"]})
            print(f"R={R} tol={tol:.0e} V={info['V']:5d} err={err*1e3:8.3f} mHa", flush=True)
        out[f"R{R}"] = rows
    (ROOT / "bench" / "frontier.json").write_text(json.dumps(out, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for key, label, color in (("R1.1", "N$_2$, R = 1.1 A (weak)", "tab:blue"),
                              ("R3.0", "N$_2$, R = 3.0 A (strong)", "tab:red")):
        rows = out[key]
        v = [r["V"] for r in rows]
        e = [max(r["err"], 1e-8) * 1e3 for r in rows]
        ax.plot(v, e, "o-", color=color, label=label, ms=4)
    ax.axhline(1.6, color="gray", ls="--", lw=1)
    ax.text(ax.get_xlim()[0], 1.8, "chemical accuracy (1.6 mHa)", color="gray", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("determinants |V|")
    ax.set_ylabel("error vs exact FCI (mHa)")
    ax.set_title("N$_2$/STO-3G: |V| vs error (e_ref/tol stopping)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "bench" / "figures" / "frontier.png", dpi=160)
    print("wrote bench/frontier.json and bench/figures/frontier.png")


if __name__ == "__main__":
    main()
