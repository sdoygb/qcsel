#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""record_ci.py -- record-space truncation for CI (port of Zc072's protocol).

Determinants are grouped into *records*: a record is the spatial occupancy pattern
(double-occupied set, singly-occupied set); the determinants of one record differ only
by the spin assignment, and there are C(s, s/2) of them.

The protocol (Zc072 Sec. 2):
  oracle : keep the m records carrying most FCI weight, v = FCI restricted to V
  blind  : seeds = SCF records; grow by the largest block-resolved |dE_r| computed from
           the variational ground state of V (never reads FCI weights)

Energies and sigma come from pyscf's matrix-free FCI kernels (validated code), so no
Slater-Condon rules are re-implemented here.

Usage:
    python3 record_ci.py --system n2 --r 3.0 --oracle 1,3,10,20
    python3 record_ci.py --system h2o --blind 1,3,10
"""
import argparse
import itertools
import json

import numpy as np
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import cistring, direct_spin1

SYSTEMS = {
    'n2':   dict(atom='N 0 0 0; N 0 0 {r}', basis='sto-3g', ne=14),
    'h2o':  dict(atom='O 0 0 0; H 0.757 0 0.587; H -0.757 0 0.587', basis='sto-3g', ne=10),
    'ch4':  dict(atom='C 0 0 0; H 0.6291 0.6291 0.6291; H -0.6291 -0.6291 0.6291;'
                      ' H -0.6291 0.6291 -0.6291; H 0.6291 -0.6291 -0.6291',
                 basis='sto-3g', ne=10),
    'c2':   dict(atom='C 0 0 0; C 0 0 1.25', basis='sto-3g', ne=12),
}


class Engine:
    """Matrix-free FCI in the Sz=0 sector, with a record index."""

    def __init__(self, system, r=1.2, bas='lowdin'):
        spec = SYSTEMS[system]
        mol = gto.M(atom=spec['atom'].format(r=r), basis=spec['basis'], verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        self.mol, self.mf = mol, mf
        self.norb = mol.nao
        self.ne = spec['ne']
        self.ne_a = self.ne // 2
        if bas == 'canonical':
            C = mf.mo_coeff
        elif bas == 'lowdin':
            S = mol.intor_symmetric('int1e_ovlp')
            ev, evec = np.linalg.eigh(S)
            C = evec @ np.diag(ev ** -0.5) @ evec.T          # S^{-1/2}: Loewdin AOs
        elif bas == 'boys':
            from pyscf import lo
            C = lo.orth.orth_ao(mol, 'boys')
        else:
            raise ValueError(bas)
        self.bas, self.C = bas, C
        self.h1e = C.T @ mf.get_hcore() @ C
        eri = ao2mo.restore(1, ao2mo.kernel(mol, C), self.norb)
        self.eri = eri
        self.e_nuc = mol.energy_nuc()
        # pyscf's FCI op: h1e folded into the (packed) 2e tensor, factor 0.5 as in kernel()
        self.h2e = direct_spin1.absorb_h1e(self.h1e, self.eri, self.norb, self.ne, 0.5)
        self.strs_a = cistring.gen_strings4orblist(range(self.norb), self.ne_a)
        self.strs_b = self.strs_a
        self.na, self.nb = len(self.strs_a), len(self.strs_b)
        self.dim = self.na * self.nb
        # record id for every determinant
        self.rec_of = np.empty(self.dim, dtype=np.int64)
        keys = {}
        recs = []
        for ia, sa in enumerate(self.strs_a):
            for ib, sb in enumerate(self.strs_b):
                d = sa & sb
                s = sa ^ sb
                key = (d, s)
                if key not in keys:
                    keys[key] = len(recs)
                    recs.append(key)
                self.rec_of[ia * self.nb + ib] = keys[key]
        self.rec_keys = recs
        self.rec_of = self.rec_of.reshape(self.na, self.nb)
        # record -> list of (ia, ib)
        self.rec_members = [[] for _ in recs]
        for ia in range(self.na):
            for ib in range(self.nb):
                self.rec_members[self.rec_of[ia, ib]].append((ia, ib))

    # ---------- linear algebra ----------
    def sigma(self, vec):
        """H applied to vec (flat length dim), matrix-free."""
        c = np.asarray(vec, dtype=float).reshape(self.na, self.nb)
        out = direct_spin1.contract_2e(self.h2e, c, self.norb, self.ne)
        return np.asarray(out).ravel()

    def fci_vector(self):
        f = direct_spin1.FCI()
        f.max_cycle = 2000
        f.conv_tol = 1e-11
        e, c = f.kernel(self.h1e, self.eri, self.norb, self.ne)
        return float(e), np.asarray(c).ravel()

    def unit_sigma(self, d):
        cache = getattr(self, '_sig_cache', None)
        if cache is None:
            cache = self._sig_cache = {}
        if d not in cache:
            v = np.zeros(self.dim)
            v[d] = 1.0
            cache[d] = self.sigma(v)
        return cache[d]

    def h_block(self, dets):
        """Dense H restricted to the given determinant indices."""
        n = len(dets)
        H = np.zeros((n, n))
        for j, dj in enumerate(dets):
            H[:, j] = self.unit_sigma(dj)[dets]
        return H

    def solve_in(self, dets):
        H = self.h_block(dets)
        w, U = np.linalg.eigh(H)
        return w, U, H


    # ---------- diagonal of H for every determinant (needed by the PT2 weight) ----------
    def all_diag(self):
        if getattr(self, '_diag', None) is not None:
            return self._diag
        n, h, eri = self.norb, self.h1e, self.eri
        occ_a = np.zeros((self.na, n)); occ_b = np.zeros((self.nb, n))
        for i, m in enumerate(self.strs_a):
            for p in range(n):
                occ_a[i, p] = (m >> p) & 1
        occ_b = occ_a
        caa = occ_a @ h @ occ_a.T                       # (na, na) one-electron, alpha
        cbb = occ_b @ h @ occ_b.T
        # two-electron: Coulomb and exchange via precomputed (ii|jj) and (ij|ji)
        coul = np.einsum('ijkl->ik', eri, optimize=True) if False else None
        # (ii|jj) matrix in orbital space
        J = np.array([[eri[i, i, j, j] for j in range(n)] for i in range(n)])
        K = np.array([[eri[i, j, j, i] for j in range(n)] for i in range(n)])
        caa = np.zeros((self.na, self.na)); cbb = np.zeros((self.nb, self.nb))
        cab = np.zeros((self.na, self.nb))
        # vectorised: for each pair of strings compute sum_{ij} occ_i occ_j J_ij etc.
        tot_a = np.zeros((self.na, self.na)); tot_b = np.zeros((self.nb, self.nb))
        for x in range(self.na):
            ea = occ_a[x] @ h
            for y in range(self.na):
                pass
        diag = np.zeros(self.dim)
        # do it the simple, readable way
        for ia in range(self.na):
            oa = occ_a[ia]
            e1a = oa @ np.diag(h)
            for ib in range(self.nb):
                ob = occ_b[ib]
                e1 = e1a + ob @ np.diag(h)
                e2 = 0.5 * ((oa @ J @ oa) + (ob @ J @ ob) - (oa @ K @ oa) - (ob @ K @ ob)
                            + 2.0 * (oa @ J @ ob))
                diag[ia * self.nb + ib] = e1 + e2
        self._diag = diag
        return diag
    # ---------- records ----------
    def record_weight(self, vec):
        w2 = np.asarray(vec, dtype=float) ** 2
        out = np.zeros(len(self.rec_keys))
        np.add.at(out, self.rec_of.ravel(), w2.ravel())
        return out


def error_mha(E, E_ref):
    return (E - E_ref) * 1e3


def run_oracle(eng, c_fci, E_ref, ms, eps=0.0):
    rw = eng.record_weight(c_fci)
    order = np.argsort(-rw)
    rows = []
    for m in ms:
        keep = set(order[:m].tolist())
        dets = [ia * eng.nb + ib for ia in range(eng.na) for ib in range(eng.nb)
                if eng.rec_of[ia, ib] in keep]
        v = c_fci.copy()
        mask = np.zeros(eng.dim, dtype=bool)
        mask[dets] = True
        v[~mask] = 0.0
        nrm = np.linalg.norm(v)
        v /= nrm
        E = float(v @ eng.sigma(v))
        rows.append({'m': m, 'V': len(dets), 'E': E, 'err_mHa': error_mha(E, E_ref),
                     'weight_captured': float(rw[order[:m]].sum())})
    return rows


def run_blind(eng, c_fci, E_ref, ms, seed_dets, max_m=None):
    """Grow the record set by the largest block-resolved |dE_r|."""
    max_m = max_m or max(ms)
    keep = set()
    # seed records from SCF occupations (stage-basis idea approximated by MO occupations)
    occ = eng.mf.mo_occ
    d = s = 0
    for i, o in enumerate(occ):
        if o > 1.5:
            d |= 1 << i
        elif o > 0.5:
            s |= 1 << i
    for rid, (rd, rs) in enumerate(eng.rec_keys):
        if rd == d and rs == s:
            keep.add(rid)
    rows = []
    for step in range(max_m):
        dets = [ia * eng.nb + ib for ia in range(eng.na) for ib in range(eng.nb)
                if eng.rec_of[ia, ib] in keep]
        w, U, _ = eng.solve_in(dets)
        E = float(w[0])
        v = np.zeros(eng.dim)
        v[dets] = U[:, 0]
        sig = eng.sigma(v)
        # block-resolved dE_r for records outside the space
        inV = np.zeros(eng.dim, dtype=bool)
        inV[dets] = True
        ev = E
        best, best_val = None, 0.0
        for rid in range(len(eng.rec_keys)):
            if rid in keep:
                continue
            mem = eng.rec_members[rid]
            if not mem:
                continue
            idx = [ia * eng.nb + ib for ia, ib in mem]
            w_r = sig[idx]
            if not np.any(w_r):
                continue
            # diagonal of the record block
            Hb = eng.h_block(idx) if len(idx) <= 24 else None
            if Hb is None:
                continue
            dd = np.diag(Hb)
            den = ev - dd
            if np.any(den >= -1e-12):
                val = np.inf
            else:
                val = float(w_r @ (w_r / den))
            if abs(val) > abs(best_val):
                best, best_val = rid, val
        if best is None:
            break
        keep.add(best)
        nrec = len(keep)
        if nrec in ms:
            rows.append({'m': nrec, 'V': len(dets) + len(eng.rec_members[best]),
                         'E': E, 'err_mHa': error_mha(E, E_ref),
                         'dE_r': best_val})
    return rows


def run_pt2(eng, E_ref, n_add=8, max_v=700, targets=(1.6, 0.3, 0.1)):
    """Standard CIPSI-style selection: add the determinants with the largest
    Epstein-Nesbet weight |<d|H|v>|^2/(E - H_dd); record (|V|, error) as it grows."""
    diag = eng.all_diag()
    occ = sum(1 << i for i in range(eng.ne_a))
    ia = int(np.searchsorted(eng.strs_a, occ))
    hf = ia * eng.nb + ia
    V = [hf]
    seen = {hf}
    rows = []
    E = float(diag[hf])
    while len(V) < max_v:
        H = eng.h_block(V)
        w, U = np.linalg.eigh(H)
        E = float(w[0])
        v = np.zeros(eng.dim)
        v[V] = U[:, 0]
        sig = eng.sigma(v)
        den = E - diag
        mask = np.ones(eng.dim, dtype=bool)
        mask[V] = False
        mask &= den < -1e-10
        val = np.zeros(eng.dim)
        val[mask] = sig[mask] ** 2 / den[mask]
        for t in targets:
            if error_mha(E, E_ref) <= t and not any(abs(r['target'] - t) < 1e-9 for r in rows):
                rows.append({'target': t, 'V': len(V), 'E': E,
                             'err_mHa': error_mha(E, E_ref)})
        order = np.argsort(val)              # PT2 contributions are negative
        added = 0
        for d in order:
            if d in seen or val[d] >= 0:
                continue
            V.append(int(d)); seen.add(int(d)); added += 1
            if added >= n_add:
                break
        if added == 0:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', default='n2')
    ap.add_argument('--r', type=float, default=3.0)
    ap.add_argument('--bas', default='lowdin', choices=['canonical', 'lowdin', 'boys'])
    ap.add_argument('--oracle', default='1,3,10,20')
    ap.add_argument('--blind', default='')
    ap.add_argument('--pt2', default='')
    ap.add_argument('--json')
    a = ap.parse_args()

    eng = Engine(a.system, a.r, a.bas)
    E_ref, c = eng.fci_vector()
    print(f'{a.system} r={a.r} bas={a.bas}: dim={eng.dim} records={len(eng.rec_keys)} '
          f'E_FCI(elec)={E_ref:.9f} total={E_ref + eng.e_nuc:.9f}',
          flush=True)
    out = {'system': a.system, 'r': a.r, 'bas': a.bas, 'dim': eng.dim,
           'n_records': len(eng.rec_keys), 'E_fci': E_ref}
    if a.oracle:
        ms = [int(x) for x in a.oracle.split(',') if x.strip()]
        rows = run_oracle(eng, c, E_ref, ms)
        out['oracle'] = rows
        print('oracle:', flush=True)
        for r in rows:
            print(f"  m={r['m']:3d} |V|={r['V']:5d} err={r['err_mHa']:8.3f} mHa "
                  f"w={r['weight_captured']:.6f}")
    if a.pt2:
        tg = [float(x) for x in a.pt2.split(',') if x.strip()]
        rows = run_pt2(eng, E_ref, targets=tg)
        out['pt2'] = rows
        print('pt2 selection:', flush=True)
        for r in rows:
            print(f"  target={r['target']:.2f} mHa |V|={r['V']:5d} err={r['err_mHa']:8.3f}")
    if a.blind:
        ms = [int(x) for x in a.blind.split(',') if x.strip()]
        rows = run_blind(eng, c, E_ref, ms)
        out['blind'] = rows
        print('blind:', flush=True)
        for r in rows:
            print(f"  m={r['m']:3d} |V|={r['V']:5d} err={r['err_mHa']:8.3f} mHa")
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
        print('written', a.json)


if __name__ == '__main__':
    main()
