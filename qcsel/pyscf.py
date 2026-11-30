"""PySCF-style solver interface for qcsel.

The function :func:`kernel` follows the calling convention of
``pyscf.fci.direct_spin1.kernel``::

    e, civec = kernel(h1e, eri, norb, nelec, ecore=0.0, ...)

so it can be used as a drop-in selected-CI solver in a PySCF workflow.
PySCF is an optional dependency; it is imported lazily and only for the
determinant-string addressing of the returned vector.

Notes
-----
* ``h1e`` and ``eri`` are spatial-orbital integrals in chemist notation
  (``eri[p,q,r,s] = (pq|rs)``), exactly as PySCF's ``fci`` module expects.
* The returned ``civec`` is laid out as a ``(C(norb, nalpha), C(norb, nbeta))``
  array in PySCF's determinant addressing, with the sign convention of the
  blocked (alpha-then-beta) ordering. The energy does not depend on these
  signs; the vector is provided for diagnostics and for computing RDMs.
"""
from __future__ import annotations

import numpy as np

from .fci_engine import SelectedCI_E


def _bits(mask: int, K: int):
    """Split a spin-orbital bitmask into alpha and beta spatial bitmasks."""
    a = sum((1 << i) for i in range(K) if (int(mask) >> (2 * i)) & 1)
    b = sum((1 << i) for i in range(K) if (int(mask) >> (2 * i + 1)) & 1)
    return a, b


def _perm_sign(mask: int, K: int) -> float:
    """Sign of the permutation between interleaved (a0,b0,a1,b1,...) and
    blocked (a0..aK-1,b0..bK-1) orbital orderings."""
    inv = 0
    for i in range(K):
        if (int(mask) >> (2 * i)) & 1:
            inv += sum(1 for j in range(i) if (int(mask) >> (2 * j + 1)) & 1)
    return -1.0 if inv % 2 else 1.0


def kernel(h1e, eri, norb, nelec, ecore: float = 0.0, n_add: int = 50,
           max_iter: int = 80, weight: str = "pt2", verbose: bool = False):
    """Run selected CI on the given integrals.

    Parameters
    ----------
    h1e : (norb, norb) ndarray
        One-electron integrals (electronic part, without nuclear repulsion).
    eri : (norb, norb, norb, norb) ndarray
        Two-electron integrals in chemist notation ``(pq|rs)``.
    norb : int
        Number of spatial orbitals.
    nelec : int
        Number of electrons (closed shell assumed; ``nelec`` must be even).
    ecore : float
        Core energy added to the returned energy (e.g. frozen-core
        contributions). PySCF's ``fci.kernel`` uses the same argument.
    n_add : int
        Number of determinants added per iteration.
    max_iter : int
        Maximum number of growth iterations. Accuracy is controlled by this
        parameter when no reference energy is given (see ``tol``).
    weight : str
        Selection weight: ``"pt2"`` (default), ``"res"``, or ``"gain"``.
    verbose : bool
        Print one line per iteration.

    Returns
    -------
    (energy, civec)
        ``energy`` is the variational energy (electronic, plus ``ecore``);
        ``civec`` is the determinant vector in PySCF addressing.
    """
    if nelec % 2:
        raise NotImplementedError("qcsel.pyscf.kernel currently supports closed-shell (even nelec) only")
    from pyscf.fci import cistring

    s = SelectedCI_E(np.asarray(h1e), np.asarray(eri), int(nelec), 0.0)
    s.weight = weight
    r = s.run_e(e_exact=None, n_add=n_add, max_iter=max_iter, verbose=verbose)

    na = nelec // 2
    nb = nelec - na
    ci = np.zeros((cistring.num_strings(norb, na), cistring.num_strings(norb, nb)))
    for mask, coef in zip(r["V_masks"], r["coeffs"]):
        a, b = _bits(int(mask), norb)
        ci[cistring.str2addr(norb, na, a), cistring.str2addr(norb, nb, b)] = coef * _perm_sign(int(mask), norb)
    return float(r["E_var"]) + float(ecore), ci


def solve_mf(mf, **kwargs):
    """Run selected CI on the MO integrals of a converged PySCF mean-field object.

    ``mf`` must have ``mo_coeff`` and a molecule (``mf.mol``). The returned
    energy is electronic (add ``mf.mol.energy_nuc()`` for the total energy).
    """
    from pyscf import ao2mo

    mol = mf.mol
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    return kernel(h1e, eri, C.shape[1], mol.nelectron, **kwargs)


__all__ = ["kernel", "solve_mf"]
