"""
==========================================================================
CoQuí: Correlated Quantum ínterface

Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==========================================================================
"""

"""
Causal pole fits of Matsubara data, built on adapol >= 0.2 (https://github.com/flatironinstitute/adapol).

A function on the imaginary axis is approximated by a sum of real poles,

    fermions:  F(z) = sum_p X_p / (z - e_p),
    bosons:    F(z) = sum_p X_p e_p / (z - e_p)    (= -sum_p X_p at z = 0),

with Hermitian weight matrices X_p, positive semidefinite for a causal fit. These are the forms of the
adapol 0.1 ``hybfit`` / ``anacont`` routines that CoQui used before (``statistics="Boson"`` existed only
on the adapol main branch before 0.2). adapol 0.2 removed those routines and only provides the pole
step, ``adapol.approx_freq_aaa``, without a positivity constraint; this module adds the rest:

  1. poles: conjugate-pair constrained AAA (``approx_freq_aaa``) on the data with Im z > 0. Like adapol
     0.1, the z = 0 point and the z < 0 half are not used as AAA support points (the fitted form is
     Hermitian under z -> z*, so the upper half carries all the information). AAA is run with
     max_n_poles = 1, 3, ..., n_poles and the truncation with the smallest error after step 2 is used;
  2. weights: least squares with Hermitian X_p on all data points; if ``psd=True`` and a weight has a
     negative eigenvalue (below -psd_atol), the least squares problem constrained to X_p >= 0 is
     solved instead (accelerated projected gradient, no extra dependency; adapol 0.1 used cvxpy/SCS);
  3. poles refined by L-BFGS on the residual of step 2, first unconstrained, then with the PSD
     constraint (adapol 0.1 hybfit's two stages; its gradient was only correct for fermions), starting
     from the best and from the largest AAA truncation. The fit with the smallest max error is kept.

The number of poles is odd and at most ``n_poles`` if it is odd, ``n_poles + 1`` otherwise (adapol 0.1
used exactly that many; here fewer are used when they fit better, or when AAA's cleanup removes poles).
"""

import numpy as np


def _approx_freq_aaa():
    """Return adapol.approx_freq_aaa, with a clear error if adapol is missing or older than 0.2."""
    try:
        import adapol
    except ImportError as exc:
        raise ImportError(
            "Pole fitting (causal projection, bath fitting, AAA continuation) requires adapol >= 0.2 "
            "(https://github.com/flatironinstitute/adapol): pip install 'adapol>=0.2'.") from exc
    fn = getattr(adapol, "approx_freq_aaa", None)
    if fn is None:
        try:
            from importlib.metadata import version
            ver = version("adapol")
        except Exception:
            ver = "unknown"
        raise ImportError(
            f"adapol {ver} ({getattr(adapol, '__file__', '?')}) is too old: CoQui needs adapol >= 0.2 "
            "(adapol.approx_freq_aaa). The adapol 0.1 API (hybfit, anacont) is no longer supported; "
            "upgrade with pip install 'adapol>=0.2', or put an adapol 0.2 install first on PYTHONPATH.")
    return fn


def _statistics(statistics):
    s = str(statistics).lower()
    if s in ("f", "fermion", "fermionic"):
        return "fermion"
    if s in ("b", "boson", "bosonic"):
        return "boson"
    raise ValueError(f"Invalid statistics: {statistics!r}. Use 'fermion' or 'boson'.")


def pole_kernel(z, poles, statistics):
    """Kernel matrix K[w, p] of the pole form (see the module docstring), shape (len(z), len(poles))."""
    z = np.asarray(z, dtype=complex).ravel()
    poles = np.asarray(poles, dtype=float).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        if _statistics(statistics) == "fermion":
            return 1.0 / (z[:, None] - poles[None, :])
        K = poles[None, :] / (z[:, None] - poles[None, :])
    K[z == 0, :] = -1.0
    return K


def _kernel_derivative(z, poles, statistics):
    """dK[w, p] / d poles[p]."""
    z = np.asarray(z, dtype=complex).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 1.0 / (z[:, None] - poles[None, :]) ** 2
        if _statistics(statistics) == "boson":
            d = z[:, None] * d
            d[z == 0, :] = 0.0
    return d


def eval_poles(z, poles, weights, statistics):
    """Evaluate the pole form at the points z; weights of shape (Np, n, n) give (len(z), n, n)."""
    K = pole_kernel(z, poles, statistics)
    return np.einsum("wp,p...->w...", K, weights)


def _herm_lstsq(K, F):
    """Least squares sum_p K[w,p] X_p = F_w over Hermitian X_p. F: (Nw, n, n). Returns (Np, n, n)."""
    n = F.shape[-1]
    A = np.vstack([K.real, K.imag])
    # X = S + i T with S real symmetric and T real antisymmetric: K S fits the complex-symmetric part of
    # F and i K T its complex-antisymmetric part, one real least squares per independent element
    # (as adapol 0.1 get_weight).
    S_rhs = 0.5 * (F + np.swapaxes(F, -1, -2))
    T_rhs = 0.5 * (F - np.swapaxes(F, -1, -2))
    iu = np.triu_indices(n)
    b_s = S_rhs[:, iu[0], iu[1]]                          # (Nw, nu)
    sol_s = np.linalg.lstsq(A, np.vstack([b_s.real, b_s.imag]), rcond=None)[0]
    X = np.zeros((K.shape[1], n, n), dtype=complex)
    X[:, iu[0], iu[1]] = sol_s
    X[:, iu[1], iu[0]] = sol_s
    if n > 1:
        ju = np.triu_indices(n, k=1)
        b_t = T_rhs[:, ju[0], ju[1]] / 1j                 # K T = -i T_rhs
        sol_t = np.linalg.lstsq(A, np.vstack([b_t.real, b_t.imag]), rcond=None)[0]
        X[:, ju[0], ju[1]] += 1j * sol_t
        X[:, ju[1], ju[0]] -= 1j * sol_t
    return X


def _psd_project(X):
    lam, U = np.linalg.eigh(X)
    return np.einsum("pab,pb,pcb->pac", U, np.clip(lam, 0.0, None), U.conj())


def _psd_lstsq(K, F, X0, maxiter=20000, rtol=1e-10):
    """
    min_X  sum_w || sum_p K[w,p] X_p - F_w ||_F^2   subject to X_p Hermitian positive semidefinite,
    by FISTA with adaptive restart, started from the projection of X0.
    """
    npole, n = K.shape[1], F.shape[-1]
    Fm = F.reshape(F.shape[0], -1)
    KhK = K.conj().T @ K
    KhF = (K.conj().T @ Fm).reshape(npole, n, n)
    L = max(np.linalg.eigvalsh(KhK)[-1], 1e-300)

    def grad(X):
        G = np.einsum("pq,qab->pab", KhK, X) - KhF
        return 0.5 * (G + np.conj(np.swapaxes(G, -1, -2)))

    def obj(X):
        return np.linalg.norm(K @ X.reshape(npole, -1) - Fm) ** 2

    X = _psd_project(0.5 * (X0 + np.conj(np.swapaxes(X0, -1, -2))))
    Y, t, f_old = X.copy(), 1.0, obj(X)
    for _ in range(maxiter):
        X_new = _psd_project(Y - grad(Y) / L)
        f_new = obj(X_new)
        if f_new > f_old:                                 # adaptive restart (O'Donoghue & Candes)
            Y, t = X.copy(), 1.0
            continue
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Y = X_new + ((t - 1.0) / t_new) * (X_new - X)
        step = np.linalg.norm(X_new - X)
        X, t, f_old = X_new, t_new, f_new
        if step <= rtol * max(np.linalg.norm(X), 1e-300):
            break
    return X


def _is_psd(X, atol=0.0):
    return bool(np.all(np.linalg.eigvalsh(0.5 * (X + np.conj(np.swapaxes(X, -1, -2))))[:, 0] >= -atol))


def _weights(K, F, psd, X0=None, maxiter=20000, psd_atol=0.0):
    """Hermitian least squares weights; constrained to X_p >= 0 if psd and the unconstrained ones have an
    eigenvalue below -psd_atol."""
    X = _herm_lstsq(K, F)
    if psd and not _is_psd(X, psd_atol):
        X = _psd_lstsq(K, F, X if X0 is None or X0.shape != X.shape else X0, maxiter=maxiter)
    return X


def _residual(K, X, F):
    return F - np.einsum("wp,pab->wab", K, X)


def _refine_poles(poles, z, F, statistics, maxiter, psd, psd_atol=0.0):
    """
    L-BFGS on the pole positions of || F - K(poles) X(poles) ||_2, X(poles) the Hermitian least squares
    weights (psd=False) or the positive semidefinite ones (psd=True). X is optimal for given poles, so
    the gradient needs no dX/dpoles (envelope theorem; it also holds with the PSD constraint).
    """
    from scipy.optimize import minimize
    last = {"X": None}

    def fun(p):
        K = pole_kernel(z, p, statistics)
        X = _weights(K, F, psd, last["X"], maxiter=2000, psd_atol=psd_atol)
        last["X"] = X
        r = _residual(K, X, F)
        y = np.linalg.norm(r)
        dK = _kernel_derivative(z, p, statistics)
        g = -np.real(np.einsum("wk,wab,kab->k", dK, np.conj(r), X)) / max(y, 1e-300)
        return y, g

    res = minimize(fun, poles, method="L-BFGS-B", jac=True,
                   options={"maxiter": maxiter, "gtol": 1e-10, "ftol": 1e-10})
    return np.sort(res.x)


def fit_poles(F, z, n_poles, statistics="fermion", *, psd=True, psd_atol=0.0, refine=True, maxiter=500):
    """
    Fit Matsubara data with a sum of real poles (see the module docstring).

    Parameters
    ----------
    F : array (Nw,) or (Nw, n, n)
        Data at the points z.
    z : array (Nw,) complex
        Matsubara frequencies (1j * w_n).
    n_poles : int
        Maximum number of poles; an even value is raised by one, as in adapol 0.1.
    statistics : 'fermion'/'f' or 'boson'/'b'
    psd : bool
        Constrain the weights to be positive semidefinite (causal fit).
    psd_atol : float
        Least squares weights whose eigenvalues are all >= -psd_atol are kept as they are (adapol 0.1
        anacont used 1e-6; its hybfit with solver="sdp" always projected, i.e. 0, the default).
    refine : bool
        Optimise the AAA poles by L-BFGS (at most ``maxiter`` iterations per stage): first on the
        unconstrained least squares residual, then, if psd and the weights are not yet positive, on
        the constrained one (the two stages of adapol 0.1 hybfit with solver="sdp"). This is done from
        the best AAA truncation and from the largest one; the candidate (AAA, stage 1 or stage 2 poles)
        with the smallest final max error is returned, so refinement never makes that error larger.

    Returns
    -------
    poles : (Np,) float
    weights : (Np,) or (Np, n, n) complex Hermitian
    error : float
        max_w |F_fit(z_w) - F(z_w)|, over all matrix elements.
    """
    stats = _statistics(statistics)
    approx_freq_aaa = _approx_freq_aaa()
    z = np.asarray(z, dtype=complex).ravel()
    F = np.asarray(F, dtype=complex)
    scalar = F.ndim == 1
    if scalar:
        F = F[:, None, None]
    if F.ndim != 3 or F.shape[1] != F.shape[2] or F.shape[0] != z.shape[0]:
        raise ValueError(f"fit_poles: F must have shape (Nw,) or (Nw, n, n) with Nw = len(z); got {F.shape}.")
    n_poles = int(n_poles)
    if n_poles < 1:
        raise ValueError(f"fit_poles: n_poles must be >= 1, got {n_poles}.")
    n_poles += 1 - n_poles % 2

    upper = z.imag > 0
    max_poles = min(n_poles, 2 * int(np.count_nonzero(upper)) - 3)   # AAA: at most len(z_upper) - 1 steps
    if max_poles < 1:
        raise ValueError("fit_poles: need data at Matsubara frequencies with Im z > 0.")

    def final(p, fista_maxiter=20000):
        K = pole_kernel(z, p, stats)
        X = _weights(K, F, psd, maxiter=fista_maxiter, psd_atol=psd_atol)
        return float(np.max(np.abs(_residual(K, X, F)))), p, K, X

    # AAA truncations with 1, 3, ..., max_poles poles. adapol 0.2's AAA is not monotonic in the number of
    # steps once the data is resolved (its cleanup can then remove most poles), so the truncation with the
    # smallest final error is used, rather than always the largest one.
    best, largest, seen = None, None, set()
    for m in range(1, max_poles + 1, 2):
        poles, _, _ = approx_freq_aaa(F[upper], z[upper], max_n_poles=m)
        poles = np.sort(np.real(np.asarray(poles)))
        key = tuple(np.round(poles, 12))
        if poles.size == 0 or key in seen:
            continue
        seen.add(key)
        cand = final(poles, fista_maxiter=2000)
        largest = cand
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        raise RuntimeError("fit_poles: AAA returned no poles.")

    # refine the best truncation and the largest one (more poles may end up better after refinement)
    starts = [best[1]] + ([largest[1]] if largest[1].size != best[1].size else [])
    best = None
    for poles in starts:
        cands = [final(poles)]
        if refine and maxiter > 0:
            cands.append(final(_refine_poles(poles, z, F, stats, maxiter, psd=False)))
            top = min(cands, key=lambda c: c[0])
            if psd and not _is_psd(_herm_lstsq(top[2], F), psd_atol):
                cands.append(final(_refine_poles(top[1], z, F, stats, maxiter, psd=True, psd_atol=psd_atol)))
        for c in cands:
            if best is None or c[0] < best[0]:
                best = c
    err, poles, _, X = best
    return poles, (X[:, 0, 0] if scalar else X), err


def bath_orbitals(poles, weights, svdtol=1e-7):
    """
    Split each weight matrix into rank-1 bath orbitals, X_p = sum_j V_pj V_pj^dagger, keeping the
    eigenvalues above svdtol (adapol 0.1 hybfit's ``obtain_orbitals``).

    Returns
    -------
    energies : (Nb,) float
        Bath energies (the pole of each orbital).
    hyb : (Nb, n) complex
        Bath hybridization vectors, hyb[b] = sqrt(lambda) * eigenvector.
    weights_trunc : (Nb, n, n) complex
        hyb[b] hyb[b]^dagger, the truncated weights (energies, weights_trunc) for ``eval_poles``.
    """
    weights = np.asarray(weights)
    if weights.ndim == 1:
        weights = weights[:, None, None]
    energies, hyb = [], []
    for p, X in zip(np.asarray(poles), weights):
        Xh = 0.5 * (X + X.conj().T)
        lam, U = np.linalg.eigh(Xh.real if not np.any(Xh.imag) else Xh)
        for j in range(lam.size):
            if lam[j] > svdtol:
                energies.append(p)
                hyb.append(U[:, j] * np.sqrt(lam[j]))
    n = weights.shape[-1]
    energies = np.asarray(energies, dtype=float)
    hyb = np.asarray(hyb, dtype=complex).reshape(-1, n)
    return energies, hyb, np.einsum("ba,bc->bac", hyb, hyb.conj())
