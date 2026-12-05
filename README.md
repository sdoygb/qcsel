[![ci](https://github.com/sdoygb/qcsel/actions/workflows/ci.yml/badge.svg)](https://github.com/sdoygb/qcsel/actions/workflows/ci.yml)

# qcsel — determinant-space selected CI

A small, dependency-light selected-CI engine: it grows a determinant space from a Hartree–Fock
reference by Slater–Condon couplings, selects external determinants by an importance weight,
and stops when the variational energy is within a tolerance of a reference.

Two engines live in this repository:

| engine | what it is | cost at the accuracy you ask for |
|:--|:--|:--|
| `qcsel.fci_engine` (Python) | the original driver: four importance weights, determinant-count floor analysis, benchmark scripts | small systems, research |
| **`qcsel.engine128` (C kernel)** | exact 128-bit selected CI: no sampling, deterministic second-order correction, threshold chosen from a target accuracy | water dimer/6-31G, 26 orbitals, 6 threads: **5.8 s at 1.0 mHa**, 8.6 s at 0.15 mHa, **15.8 s exact** |

The 128-bit engine is the one to use when the answer has to be reproducible: the same
threshold always gives the same energy, and the deviation from the exact frontier is a
smooth function of the threshold, so it can be requested rather than measured.

```bash
python3 -m qcsel.cli --npz data/w4_g_adj.npz --target-mHa 0.15 --iters 9
```

Four weights are implemented and can be compared on the same run:

| weight | definition |
|:--|:--|
| `pt2` (default) | wᵢ = σᵢ² / \|E − dᵢ\|, σᵢ = (H_{V,out} c)ᵢ (Epstein–Nesbet) |
| `res` | wᵢ = \|σᵢ\| (residual) |
| `gain` | exact variational lowering from the bordered (n+1)-dimensional problem |
| `dress` | PT2 with an intra-channel self-energy in the denominator |

The exact-gain selector solves

    Eᵢ = dᵢ − Σₖ |bₖ|²/(eₖ − Eᵢ)

by bisection in (−∞, e₀) on F(E) = dᵢ − E − Σₖ |bₖ|²/(eₖ − E), where b = Uᵀ H_{V,i}.


## Exact 128-bit engine (`qcsel/engine128.py`, `qcsel/fci_fast128.c`)

A second engine with a different design: every determinant mask is a 128-bit integer
(up to 64 spatial orbitals), the frontier of connections is built **exactly** (no
sampling), and the second-order correction is a deterministic sum. It is the reference
side of the comparison, not a production code.

    python3 -m qcsel.cli --npz data/w4_g_adj.npz --target-mHa 0.1 --iters 9

The threshold `eps` is chosen from the requested accuracy by a measured square law
(relative deviation ~ C·eps^2.07, C fixed after the first iteration), so the caller only
states how accurate the answer has to be.

Measured on the water dimer in 6-31G (26 orbitals, 20 electrons, 6 threads, V = 1601
determinants):

| target | eps chosen | measured deviation | wall time |
|:--|--:|--:|--:|
| 0.05 mHa | 3.95e-6 | 0.031 mHa | 10.4 s |
| 0.2 mHa | 7.71e-6 | 0.153 mHa | 8.6 s |
| 1.0 mHa | 1.68e-5 | 0.689 mHa | 5.8 s |
| exact (no threshold) | — | 0 | 15.8 s |

*All wall times in this file were measured on one machine — a 6-core Intel iMac (2019),
16 GB RAM, no GPU — with 6 OpenMP threads. They are quoted as orders of magnitude, not as
a portable benchmark: a different core count or memory bandwidth will move them.*

The same run cost 152 s before the optimisation pass documented in
`docs/engine_optimisation.md` (direct H assembly, partial selection, incremental
diagonal, fused sigma/top-k, coefficient-weighted heat-bath threshold).

## Comparison with a production CIPSI code

`bench/qp2_crosscheck.py` builds a geometry, runs Quantum Package 2 as an **external
process** (it is AGPL-3.0; no code from it is linked or redistributed here, and its output
is only parsed), then runs this engine on the same integrals.

Water dimer in 6-31G, 26 orbitals, 20 electrons, same machine, both codes on 6 threads:

| | this repo (`engine128`) | Quantum Package 2 (CIPSI) |
|:--|--:|--:|
| wall time at ~0.1 mHa | **8.6 s** | 9 s |
| determinants | 1,601 | 2,367 |
| stochastic | no — same threshold always gives the same energy | yes, reports ±0.07 mHa |
| deviation from the exact frontier | 0.15 mHa (threshold, smooth in eps) | 0.09–0.16 mHa, measured against this engine |
| cost at 1 mHa | 5.8 s | — |
| cost at 0 (exact frontier) | 15.8 s | — |

*All wall times in this file were measured on one machine — a 6-core Intel iMac (2019),
16 GB RAM, no GPU — with 6 OpenMP threads. They are quoted as orders of magnitude, not as
a portable benchmark: a different core count or memory bandwidth will move them.*

The two codes agree on the second-order correction to 0.1–0.2 mHa at comparable
determinant counts. The difference is in what the number means: a CIPSI error bar
measures sampling noise, while the deviation measured here is the distance to the
deterministic frontier sum, and it can be requested through `--target-mHa`.

## Benchmarks

Determinant count at chemical accuracy (1.6 mHa), same integrals and stopping criterion
(n_add = 50 / 100 / 200; reproduced by `bench/run_benchmarks.py`):

| System | PT2 | residual | exact gain | channel-dressed |
|:--|--:|--:|--:|--:|
| N₂, R = 3.0 Å | **151** | 251 | 151 | 301 |
| C₂ | **501** | 501 | 501 | 601 |
| H₂O/6-31G | 2,001 | 2,001 | 2,001 | 2,201 |

Missing weight and the determinant-count floor k(ε) (number of exact-wavefunction determinants
carrying weight 1 − ε):

| System | \|V\| | ε | k(ε) | \|V\|/k |
|:--|--:|--:|--:|--:|
| H₂O/STO-3G | 49 | 2.1 × 10⁻⁴ | 26 | 1.88 |
| C₂ | 501 | 4.3 × 10⁻⁴ | 474 | 1.06 |
| N₂, R = 3.0 | 151 | 1.7 × 10⁻³ | 66 | 2.29 |

N₂ dissociation path (STO-3G): 151, 251, 301, 151 determinants at R = 1.1, 1.4, 2.0, 3.0 Å
(non-monotonic; peaks at the recoupling region).

## Install and use

```bash
cc -O3 -shared -fPIC -o qcsel/fci_fast.so qcsel/fci_fast.c   # Linux; macOS: fci_fast.dylib
python bench/run_benchmarks.py
```

```python
import numpy as np
from qcsel.fci_engine import SelectedCI_E

d = np.load("data/n2_mo_R3.0.npz")
s = SelectedCI_E(d["hmo"], d["erimo"], int(d["nelec"]), float(d["enuc"]))
s.weight = "gain"                      # or "pt2", "res", "dress"
r = s.run_e(e_exact=-107.43849085, n_add=50, max_iter=200)
print(r["V_chem_var"], r["err_var"])
```

`run_e(e_exact=None, ...)` runs without a reference and returns the history (variational energy
and PT2 correction per iteration).


## PySCF interface

`qcsel.pyscf.kernel` follows the calling convention of `pyscf.fci.direct_spin1.kernel`:

```python
import numpy as np
from pyscf import gto, scf, ao2mo
from qcsel.pyscf import kernel

mol = gto.M(atom="O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
C = mf.mo_coeff
h1e = C.T @ mf.get_hcore() @ C
eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])

e, civec = kernel(h1e, eri, C.shape[1], mol.nelectron, n_add=50, max_iter=80)
print(e + mol.energy_nuc())      # total electronic + nuclear
```

`examples/pyscf_h2o.py` compares it with `pyscf.fci.direct_spin1.kernel` and reproduces the
FCI energy to `1e-12` Ha on H2O/STO-3G (|V| = 133, the full symmetry sector).

When a reference energy is known, growth stops on a tolerance instead of a fixed iteration count:

```python
e, civec, info = kernel(h1e, eri, norb, nelec, e_ref=e_ref, tol=1.6e-3, return_info=True)
# info = {"V": 151, "E_var": ..., "iterations": 4, "converged": True}
```

The spin-summed one-particle density matrix in the MO basis (trace = `nelec`) is available as

```python
from qcsel.pyscf import make_rdm1
rdm1 = make_rdm1(civec, norb, nelec)   # agrees with pyscf.fci.make_rdm1 to 1e-15
```

`examples/pyscf_n2.py` applies the tolerance criterion along the N2/STO-3G dissociation path;
the determinant count at 1.6 mHa is non-monotonic:

| R (A) | |V| at 1.6 mHa |
|--:|--:|
| 1.1 | 151 |
| 1.5 | 251 |
| 2.0 | 301 |
| 3.0 | 151 |

Sweeping the tolerance gives the |V|-error frontier (`bench/frontier.py`, data in
`bench/frontier.json`):

![frontier](bench/figures/frontier.png)

In the weakly correlated case (R = 1.1 A) the error falls smoothly with |V|; in the strongly
correlated case (R = 3.0 A) the space saturates quickly because the wavefunction is compact, so
the same number of determinants buys a much lower error.


## Extrapolating to the PT2 limit

`qcsel.extrapolate` fits the variational energies against the PT2 corrections,

    E_var = E_FCI + alpha * PT2,

and returns the extrapolated energy, the slope `alpha` and the fit quality:

```python
from qcsel.extrapolate import extrapolate
r = extrapolate(E_var, PT2)   # e.g. from a sweep of e_ref/tol
# {'E_fci': -76.24361, 'alpha': 0.98, 'r2': 0.99999, 'n': 10}
```

`alpha` close to 1 means that `E_var + PT2` is close to the exact energy because the
perturbation theory is accurate, not because of error cancellation.

## Reproducing the tables

```bash
python bench/run_benchmarks.py        # writes bench/bench_results.json
python examples/reproduce_tables.py  # prints the selector table
```

The notebook `examples/quickstart.ipynb` runs the same comparison interactively.

## Data

Bundled integrals (spatial MO basis, `hmo`/`erimo`, chemist notation, Hartree):

- `p_sym_mo_h2o.npz` — H₂O/STO-3G, K = 7
- `n2_mo_R1.1.npz`, `n2_mo_R3.0.npz` — N₂/STO-3G, K = 10
- `c2_mo.npz` — C₂/STO-3G, K = 10
- `h2o_631g_mo.npz` — H₂O/6-31G, K = 13

All reference full-CI energies used for the stopping criterion are listed in
`bench/bench_results.json` and in the companion preprint.

## Limitations

- Serial; no point-group or S² symmetry.
- The coupling table is stored per determinant; memory scales as |V| × deg
  (deg ≈ 12,636 for H₂O/cc-pVDZ). About 10⁴ determinants need roughly 3 GB.
- The C library must be built for the target platform (macOS `.dylib`, Linux `.so`).

## Citation

If you use this code, cite the companion preprint:

> Ouyang, G. *Determinant-count calibration of selected CI: exact second-order selection is
> near-optimal in the determinant basis.* Zenodo (2026). DOI 10.5281/zenodo.24690194 (concept, latest version)

## License

MIT.
