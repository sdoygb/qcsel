[![ci](https://github.com/sdoygb/qcsel/actions/workflows/ci.yml/badge.svg)](https://github.com/sdoygb/qcsel/actions/workflows/ci.yml)

# qcsel — determinant-space selected CI

A small, dependency-light selected-CI engine: it grows a determinant space from a Hartree–Fock
reference by Slater–Condon couplings, selects external determinants by an importance weight,
and stops when the variational energy is within a tolerance of a reference.

Three selectors are implemented and can be compared on the same run:

| weight | definition |
|:--|:--|
| `pt2` (default) | $w_i = \sigma_i^2 / \lvert E - d_i\rvert$, $\sigma_i = (H_{V,\text{out}}\,c)_i$ (Epstein–Nesbet) |
| `res` | $w_i = \lvert\sigma_i\rvert$ (residual) |
| `gain` | exact variational lowering from the bordered $(n{+}1)$-dimensional problem |
| `dress` | PT2 with an intra-channel self-energy in the denominator |

The exact-gain selector solves
$E_i = d_i - \sum_k |b_k|^2/(e_k - E_i)$ by bisection in $(-\infty, e_0)$ on
$F(E) = d_i - E - \sum_k |b_k|^2/(e_k - E)$, where $b = U^{\mathsf T} H_{V,i}$.

## Benchmarks

Determinant count at chemical accuracy (1.6 mHa), same integrals and stopping criterion
(`n_add` = 50 / 100 / 200; reproduced by `bench/run_benchmarks.py`):

| System | PT2 | residual | exact gain | channel-dressed |
|:--|--:|--:|--:|--:|
| N$_2$, $R=3.0$ Å | **151** | 251 | 151 | 301 |
| C$_2$ | **501** | 501 | 501 | 601 |
| H$_2$O/6-31G | 2,001 | 2,001 | 2,001 | 2,201 |

Missing weight and the determinant-count floor $k(\varepsilon)$ (number of exact-wavefunction
determinants carrying weight $1-\varepsilon$):

| System | $\lvert V\rvert$ | $\varepsilon$ | $k(\varepsilon)$ | $\lvert V\rvert/k$ |
|:--|--:|--:|--:|--:|
| H$_2$O/STO-3G | 49 | $2.1\times10^{-4}$ | 26 | 1.88 |
| C$_2$ | 501 | $4.3\times10^{-4}$ | 474 | 1.06 |
| N$_2$, $R=3.0$ | 151 | $1.7\times10^{-3}$ | 66 | 2.29 |

N$_2$ dissociation path (STO-3G): 151, 251, 301, 151 determinants at $R = 1.1, 1.4, 2.0, 3.0$ Å
(non-monotonic; peaks at the recoupling region).

## Install and use

```bash
cd qcsel
cc -O3 -shared -fPIC -o qcsel/fci_fast.dylib qcsel/fci_fast.c   # macOS; use -fPIC -shared on Linux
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

## Reproducing the tables

```bash
python bench/run_benchmarks.py        # writes bench/bench_results.json
python examples/reproduce_tables.py  # prints Table 1
```

The notebook `examples/quickstart.ipynb` runs the same comparison interactively.

## Data

Bundled integrals (spatial MO basis, `hmo`/`erimo`, chemist notation, Hartree):

- `p_sym_mo_h2o.npz` — H$_2$O/STO-3G, $K=7$
- `n2_mo_R1.1.npz`, `n2_mo_R3.0.npz` — N$_2$/STO-3G, $K=10$
- `c2_mo.npz` — C$_2$/STO-3G, $K=10$
- `h2o_631g_mo.npz` — H$_2$O/6-31G, $K=13$

All references (full-CI energies) are in the JSON files produced by the benchmark script.

## Limitations

- Serial; no point-group or $S^2$ symmetry.
- The coupling table is stored per determinant; memory scales as
  $\lvert V\rvert\times\deg$ ($\deg \approx 12{,}636$ for H$_2$O/cc-pVDZ). $10^4$ determinants need
  about 3 GB.
- `fci_fast.dylib` must be rebuilt for the target platform.

## Citation

If you use this code, cite the Zenodo record: *Determinant-count calibration of selected CI*
(DOI 10.5281/zenodo.24690195).

## License

MIT.
