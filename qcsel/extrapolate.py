"""Linear extrapolation of the selected-CI energy to the PT2 limit.

Given a family of wave functions with variational energies ``E_var`` and
Epstein-Nesbet corrections ``PT2`` (both negative for the correction), fit

    E_var = E_FCI - alpha * |PT2|        i.e.  E_var = E_FCI + alpha * PT2

and return ``E_FCI`` and ``alpha``. ``alpha`` close to 1 means that the
higher-order terms are small, so that ``E_var + PT2`` is close to the exact
energy *because the perturbation theory is good*, not because of error
cancellation.
"""
import numpy


def extrapolate(E_var, PT2):
    """Fit ``E_var = E_FCI + alpha * PT2`` and return the extrapolated energy.

    Parameters
    ----------
    E_var : array-like
        Variational energies (electronic part).
    PT2 : array-like
        Second-order corrections (negative for the ground state).

    Returns
    -------
    dict with ``E_fci``, ``alpha``, ``r2`` and ``n``.
    """
    x = numpy.asarray(PT2, dtype=float)
    y = numpy.asarray(E_var, dtype=float)
    if x.shape != y.shape:
        raise ValueError('E_var and PT2 must have the same shape')
    if x.size < 3:
        raise ValueError('need at least three points for an extrapolation')
    slope, intercept = numpy.polyfit(x, y, 1)
    pred = intercept + slope * x
    ss_res = numpy.sum((y - pred) ** 2)
    ss_tot = numpy.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {'E_fci': float(intercept), 'alpha': float(-slope), 'r2': float(r2),
            'n': int(x.size)}


def extrapolate_history(hist):
    """Extrapolate from a list of ``{'E': ..., 'Ept': ...}`` records."""
    e = numpy.array([h['E'] for h in hist])
    pt2 = numpy.array([h['Ept'] - h['E'] for h in hist])
    return extrapolate(e, pt2)
