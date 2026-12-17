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

Numpy/scipy core of the C3L impurity-solver adapter.

This file imports neither TRIQS, coqui nor the C3L library, so that the same code runs in the CoQui/TRIQS
interpreter (bath fit, problem assembly, post-processing) and in the C3L interpreter (``c3l_runner.py``), and so
that it can be unit-tested anywhere numpy and scipy exist. Arrays use the CoQui layout:

    h0       (2, norb, norb)              one-body impurity term, spin first (0 = "up", 1 = "down")
    delta    (nw, 2, norb, norb)          hybridization on the Matsubara points iw_n of ``wn``
    blocks   [(spin, (o_0, o_1, ...)), ]  the gf_struct blocks as (spin, impurity orbitals)

Spin-orbital index of the impurity used for the interaction terms and the density matrix: ``P = 2 * o + s``
(C3L's site-major / spin-minor order). The impurity occupies the first sites of the C3L model, bath sites follow.
"""

import json

import numpy as np

# --------------------------------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------------------------------

#: Every key of the ``c3l`` table of ``[gw_edmft.edmft.impurity]`` with its default. Energies in Hartree.
DEFAULTS = {
    # --- how C3L is run
    "launcher": "auto",              # "auto" | "inprocess" | "subprocess"
    "python": None,                  # python of the C3L environment (default: env COQUI_C3L_PYTHON)
    "command_prefix": "",            # e.g. "srun -n1 -c8 --gpus=1" (prepended to the subprocess command)
    "env": {},                       # extra environment variables for the subprocess (e.g. JAX_PLATFORMS = "cpu")
    "workdir": "c3l_work",           # problem / result / log files of every solve
    # --- bath fit (Delta(iw) -> pseudomodes)
    "bath_modes_per_branch": None,   # occupied (and empty) modes per gf_struct block; None -> 2 * block size
    "bath_max_modes_per_branch": None,  # with bath_fit_tol: increase the modes up to this number
    "bath_fit_tol": None,            # target max |Delta_fit - Delta| (Ha) for the adaptive mode count
    "bath_occupation": "ground_state",  # "ground_state": discrete bath, dissipators that keep the T = 0 HF ground state
                                     # stationary | "mode": each pseudomode filled or empty by the sign of its energy
    "bath_gamma": 1.0e-3,            # damping scale of the "ground_state" dissipators (Ha)
    "hf_reference": "auto",          # "ground_state" HF: "auto" (restricted; unrestricted if the restricted aufbau has
                                     # no solution, e.g. a local moment) | "restricted" | "unrestricted"
    "uhf_moment": 1.0,               # n_up - n_down of the unrestricted HF seed per impurity orbital (number or list)
    "uhf_min_moment": 0.5,           # "auto": smallest UHF moment taken as a local moment; below it (a level at the
                                     # Fermi level of a metallic discrete bath) the solve falls back to "mode"
    "spin_average": "auto",          # paramagnetic projection of the results: "auto" (if the reference is unrestricted
                                     # and the input spin symmetric) | true | false
    "bath_gamma_min": 1.0e-3,        # damping floor of every pseudomode (Ha), "mode" only
    "bath_e_max": None,              # bound on |pole energy| (Ha); None -> w_max of the impurity mesh
    "bath_n_starts": 8,              # least-squares starts (first = NNLS-derived guess)
    "bath_seed": 0,
    "bath_max_nfev": 4000,
    "bath_weight_floor": 1.0e-3,     # residual weight 1/max(|Delta(iw)|, floor * max|Delta|)
    "bath_low_freq": 0.2,            # |w_n| below which the 'low-frequency' fit error is reported (Ha)
    "bath_complex": "auto",          # complex couplings: "auto" (if Delta(iw) is not symmetric) | true | false
    # --- interaction
    "interaction": "density_density",  # "density_density" (what CT-SEG receives) | "full" (4-index tensor)
    "static_u": "u0",                # "u0": static U(inu = 0) = V + D(0) | "vloc": drop the retarded part
    # --- solver
    "platform": "cpu",               # "cpu" | "gpu" (JAX) | "numpy" (C3L reference kernels)
    "rank": "S13",                   # "S13" | "S135"
    "spin_mode": "auto",             # "auto" | "spin" | "charge"
    "spin_tol": 1.0e-8,              # max |X_up - X_down| (Ha) for the spin mode in "auto"
    "hf_guess": "auto",              # "auto" (lattice occupations if given, else noninteracting) | "lattice" |
                                     # "noninteracting" | "half" | a list of 2*norb occupations (order P = 2 o + s)
    "hf_damping": 0.3,
    "hf_max_iter": 4000,
    "hf_tol": 1.0e-9,
    "newton_tol": 1.0e-10,
    "newton_max": 60,
    "gmres_restart": 320,
    "gmres_cycles": 8,
    "homotopy": [1.0],               # frozen-reference interaction ramp s_1 < ... < 1
    "krylov_max": 20000,             # Arnoldi dimension = min(response dimension, krylov_max)
    "arnoldi_tol": 1.0e-10,
    "arnoldi_accept": 1.0e-6,        # fail if the largest Arnoldi relative residual exceeds this
    "sigma_infty": "hf",             # "hf": HF with the CCSD density matrix | "tail": fit of Sigma at high w_n
    "warm_start": False,             # start CCSD from the amplitudes of the previous solve of this impurity
    "allow_zero_pi": False,          # C3L returns Pi_imp = 0: see io.py
}

_CHOICES = {
    "launcher": ("auto", "inprocess", "subprocess"),
    "bath_occupation": ("ground_state", "mode"),
    "hf_reference": ("auto", "restricted", "unrestricted"),
    "spin_average": ("auto", True, False),
    "interaction": ("density_density", "full"),
    "static_u": ("u0", "vloc"),
    "platform": ("cpu", "gpu", "numpy"),
    "rank": ("S13", "S135"),
    "spin_mode": ("auto", "spin", "charge"),
    "sigma_infty": ("hf", "tail"),
}


def resolve_params(user):
    """Defaults + validation of the ``c3l`` parameter table. Unknown keys are an error."""
    user = dict(user or {})
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"c3l: unknown parameter(s) {unknown}; valid keys: {sorted(DEFAULTS)}")
    p = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in DEFAULTS.items()}
    p.update(user)
    for key, choices in _CHOICES.items():
        if p[key] not in choices:
            raise ValueError(f"c3l.{key} must be one of {choices} (got {p[key]!r}).")
    if p["bath_complex"] not in ("auto", True, False):
        raise ValueError(f"c3l.bath_complex must be \"auto\", true or false (got {p['bath_complex']!r}).")
    if not float(p["bath_gamma_min"]) > 0.0:
        raise ValueError("c3l.bath_gamma_min must be positive: undamped pseudomodes make the Lindblad problem singular.")
    if not float(p["bath_gamma"]) > 0.0:
        raise ValueError("c3l.bath_gamma must be positive: an undamped bath makes the Lindblad problem singular.")
    if p["bath_occupation"] == "mode" and p["hf_reference"] == "unrestricted":
        raise ValueError("c3l.hf_reference = \"unrestricted\" needs bath_occupation = \"ground_state\" (with "
                         "\"mode\" the reference is C3L's own HF: restricted in spin mode, unrestricted in charge "
                         "mode).")
    m = np.atleast_1d(np.asarray(p["uhf_moment"], dtype=float))
    if m.ndim != 1 or not np.all(np.isfinite(m)) or np.any(np.abs(m) > 1.0):
        raise ValueError(f"c3l.uhf_moment must be a number or a list of numbers in [-1, 1] (got {p['uhf_moment']!r}).")
    if not 0.0 <= float(p["uhf_min_moment"]) <= 1.0:
        raise ValueError(f"c3l.uhf_min_moment must lie in [0, 1] (got {p['uhf_min_moment']!r}).")
    nodes = [float(s) for s in p["homotopy"]]
    if not nodes or nodes[-1] != 1.0 or any(not 0.0 < s <= 1.0 for s in nodes) or sorted(nodes) != nodes:
        raise ValueError(f"c3l.homotopy must be increasing values in (0, 1] ending at 1 (got {p['homotopy']}).")
    p["homotopy"] = nodes
    if not isinstance(p["env"], dict):
        raise ValueError("c3l.env must be a table of environment variables.")
    return p


# --------------------------------------------------------------------------------------------------------------------
# Block layout
# --------------------------------------------------------------------------------------------------------------------

def block_layout(gf_struct):
    """(norb, blocks) of a TRIQS-style gf_struct [(name, dim), ...]: spin 0 for names starting with 'up'."""
    offsets = [0, 0]
    blocks = []
    for name, dim in gf_struct:
        s = 0 if str(name)[:2] == "up" else 1
        blocks.append((s, tuple(range(offsets[s], offsets[s] + int(dim)))))
        offsets[s] += int(dim)
    if offsets[0] != offsets[1]:
        raise ValueError(f"c3l: both spins need the same number of orbitals (gf_struct {gf_struct}).")
    return offsets[0], blocks


def spin_orbital(o, s):
    return 2 * o + s


def is_spin_symmetric(h0, delta, tol):
    """max |X_up - X_down| over h0 and Delta (Ha)."""
    d = max(float(np.abs(h0[0] - h0[1]).max()), float(np.abs(delta[:, 0] - delta[:, 1]).max()))
    return d <= tol, d


# --------------------------------------------------------------------------------------------------------------------
# Bath fit: Delta(iw) of one block -> pseudomodes  Delta(z) = sum_l v_l v_l^dag / (z - e_l + i gamma_l)
# --------------------------------------------------------------------------------------------------------------------

def pole_delta(z, e, gamma, v):
    """sum_l v_l v_l^dag / (z - e_l + i gamma_l) for points z in the upper half plane; v has shape (M, d)."""
    z = np.asarray(z, dtype=complex)
    g = 1.0 / (z[:, None] - e[None, :] + 1j * gamma[None, :])
    R = v[:, :, None] * v.conj()[:, None, :]
    return np.einsum("kl,lab->kab", g, R)


def delta_on_grid(wn, e, gamma, v):
    """Pseudomode hybridization on Matsubara frequencies of both signs: Delta(i w < 0) = Delta(i |w|)^dag."""
    wn = np.asarray(wn, dtype=float)
    d = pole_delta(1j * np.abs(wn), e, gamma, v)
    neg = wn < 0
    d[neg] = d[neg].conj().transpose(0, 2, 1)
    return d


class _BlockFit:
    """Least-squares problem of one block, p = [e (M), gamma (M), v_re (M d), v_im (M d, complex only)].

    Box bounds keep occupied poles at e <= 0, empty poles at e >= 0, |e| <= e_max and gamma >= gamma_min.
    ``hermitian``: real poles (gamma = 0, not a parameter), p = [e (M), v_re (M d), v_im (M d, complex only)].
    """

    def __init__(self, w, D, branch, gamma_min, e_max, weight_floor, complex_v, hermitian=False):
        self.w = np.asarray(w, dtype=float)                   # positive Matsubara frequencies
        self.D = np.asarray(D, dtype=complex)                 # (nk, d, d)
        self.branch = np.asarray(branch, dtype=float)         # -1 occupied (e < 0), +1 empty (e > 0)
        self.M = self.branch.size
        self.d = self.D.shape[1]
        self.gmin, self.emax, self.cplx = float(gamma_min), float(e_max), bool(complex_v)
        self.herm = bool(hermitian)
        self.ng = 0 if self.herm else self.M                  # number of damping parameters
        amp = np.abs(self.D).reshape(len(self.w), -1).max(1)
        self.scale = np.maximum(amp, weight_floor * amp.max())
        nv = self.M * self.d * (2 if self.cplx else 1)
        occ = self.branch < 0
        self.lower = np.r_[np.where(occ, -self.emax, 0.0), np.full(self.ng, self.gmin), np.full(nv, -np.inf)]
        self.upper = np.r_[np.where(occ, 0.0, self.emax), np.full(self.ng, np.inf), np.full(nv, np.inf)]

    def unpack(self, p):
        M, d, o = self.M, self.d, self.M + self.ng
        e = p[:M]
        gamma = np.zeros(M) if self.herm else p[M:2 * M]
        v = p[o:o + M * d].reshape(M, d).astype(complex)
        if self.cplx:
            v = v + 1j * p[o + M * d:].reshape(M, d)
        return e, gamma, v

    def pack(self, e, gamma, v):
        parts = [np.asarray(e, dtype=float)]
        if not self.herm:
            parts.append(np.asarray(gamma, dtype=float))
        parts.append(np.real(v).ravel())
        if self.cplx:
            parts.append(np.imag(v).ravel())
        return self.clip(np.concatenate(parts))

    def clip(self, p):
        span = np.where(np.isfinite(self.upper - self.lower), self.upper - self.lower, 1.0)
        return np.clip(p, self.lower + 1e-9 * span, self.upper - 1e-9 * span)

    def residual(self, p):
        e, gamma, v = self.unpack(p)
        r = (pole_delta(1j * self.w, e, gamma, v) - self.D) / self.scale[:, None, None]
        return np.concatenate([r.real.ravel(), r.imag.ravel()])

    def jacobian(self, p):
        M, d, nk = self.M, self.d, len(self.w)
        e, gamma, v = self.unpack(p)
        g = 1.0 / (1j * self.w[:, None] - e[None, :] + 1j * gamma[None, :])        # (nk, M)
        g2 = g * g
        R = v[:, :, None] * v.conj()[:, None, :]                                     # (M, d, d)
        cols = [np.einsum("kl,lab->klab", g2, R)]                                    # d/de_l
        if not self.herm:
            cols.append(np.einsum("kl,lab->klab", -1j * g2, R))                      # d/dgamma_l
        eye = np.eye(d)
        # dR[a,b]/d(vr_{l,c}) = delta_ac conj(v_b) + v_a delta_bc ; d/d(vi) = i delta_ac conj(v_b) - i v_a delta_bc
        t1 = eye[None, :, :, None] * v.conj()[:, None, None, :]                      # (M, c, a, b): delta_ac conj v_b
        t2 = v[:, None, :, None] * eye[None, :, None, :]                             # (M, c, a, b): v_a delta_bc
        cols.append(np.einsum("kl,lcab->klcab", g, t1 + t2).reshape(nk, M * d, d, d))
        if self.cplx:
            cols.append(np.einsum("kl,lcab->klcab", g, 1j * (t1 - t2)).reshape(nk, M * d, d, d))
        J = np.concatenate(cols, axis=1) / self.scale[:, None, None, None]          # (nk, P, d, d)
        J = np.moveaxis(J, 1, -1).reshape(nk * d * d, -1)
        return np.concatenate([J.real, J.imag], axis=0)


def nnls_poles(w, D_diag, eps_grid, scale):
    """Causal NNLS pole weights of a scalar Delta(i w_k), w_k > 0, on a real energy grid."""
    from scipy.optimize import nnls
    K = 1.0 / (1j * w[:, None] - eps_grid[None, :])
    A = np.vstack([K.real, K.imag]) / np.r_[scale, scale][:, None]
    b = np.r_[D_diag.real, D_diag.imag] / np.r_[scale, scale]
    x, _ = nnls(A, b, maxiter=50 * len(eps_grid))
    return x


def _initial_guess(w, D, n_occ, n_emp, gamma_min, e_max, scale):
    """Per-orbital NNLS pole fit, poles grouped into the requested number of modes per orbital and branch."""
    nk, d = D.shape[0], D.shape[1]
    g = np.geomspace(max(w[0] / 20.0, 1e-6 * e_max), e_max * 0.999, 600)
    eps = np.r_[-g[::-1], g]
    e_l, gam_l, v_l, br_l = [], [], [], []
    for branch, M in ((-1.0, n_occ), (1.0, n_emp)):
        per_orb = [M // d + (1 if a < M % d else 0) for a in range(d)]
        for a in range(d):
            m = per_orb[a]
            if m == 0:
                continue
            x = nnls_poles(w, D[:, a, a], eps, scale)
            sel = (np.sign(eps) == branch) & (x > 1e-14 * max(x.max(), 1e-300))
            ee, ww = eps[sel], x[sel]
            order = np.argsort(ee)
            ee, ww = ee[order], ww[order]
            if ww.sum() <= 0.0:
                for j in range(m):
                    e_l.append(branch * e_max * (j + 1) / (m + 2))
                    gam_l.append(2.0 * gamma_min)
                    v_l.append(1e-3 * np.eye(d)[a])
                    br_l.append(branch)
                continue
            cum = np.cumsum(ww) / ww.sum()
            edges = np.searchsorted(cum, np.linspace(0, 1, m + 1)[1:-1])
            for grp in np.split(np.arange(ee.size), edges):
                if grp.size == 0:
                    grp = np.array([ee.size // 2])
                wg = ww[grp].sum()
                em = float(np.sum(ee[grp] * ww[grp]) / max(wg, 1e-300))
                sd = float(np.sqrt(np.sum(ww[grp] * (ee[grp] - em) ** 2) / max(wg, 1e-300)))
                em = branch * min(max(abs(em), 1e-6 * e_max), 0.99 * e_max)
                e_l.append(em)
                gam_l.append(max(2.0 * gamma_min, min(sd, 0.5 * abs(em))))
                v_l.append(np.sqrt(max(wg, 1e-12)) * np.eye(d)[a])
                br_l.append(branch)
    return np.array(e_l), np.array(gam_l), np.array(v_l, dtype=complex), np.array(br_l)


def fit_block(w, D, n_occ, n_emp, *, gamma_min, e_max, weight_floor=1e-3, complex_v=False, n_starts=8, seed=0,
              max_nfev=4000, hermitian=False):
    """Fit one block Delta(i w_k) (w_k > 0, shape (nk, d, d)) with n_occ occupied and n_emp empty pseudomodes.

    ``hermitian``: real poles (a discrete bath, gamma = 0) instead of damped pseudomodes.
    Returns dict(e, gamma, v (M, d), branch, cost).
    """
    from scipy.optimize import least_squares
    w = np.asarray(w, dtype=float)
    D = np.asarray(D, dtype=complex)
    e0, g0, v0, br = _initial_guess(w, D, n_occ, n_emp, gamma_min, e_max,
                                    np.maximum(np.abs(D).reshape(len(w), -1).max(1),
                                               weight_floor * np.abs(D).max()))
    prob = _BlockFit(w, D, br, gamma_min, e_max, weight_floor, complex_v, hermitian)
    rng = np.random.default_rng(seed)
    p_guess = prob.pack(e0, g0, v0)
    best = None
    for trial in range(max(1, int(n_starts))):
        p0 = p_guess.copy()
        if trial > 0:
            M, d, o = prob.M, prob.d, prob.M + prob.ng
            p0[:M] *= np.exp(rng.normal(0.0, 0.7, M))
            if not prob.herm:
                p0[M:2 * M] = gamma_min + (p0[M:2 * M] - gamma_min) * np.exp(rng.normal(0.0, 1.0, M))
            vv = p0[o:o + M * d].reshape(M, d)
            mag = np.abs(vv).max(1, keepdims=True)
            vv = vv * np.exp(rng.normal(0.0, 0.3, vv.shape)) + 0.1 * mag * rng.normal(0.0, 1.0, vv.shape)
            p0[o:o + M * d] = vv.ravel()
            if prob.cplx:
                p0[o + M * d:] = 0.1 * np.repeat(mag, d, axis=1).ravel() * rng.normal(0.0, 1.0, M * d)
            p0 = prob.clip(p0)
        r = least_squares(prob.residual, p0, jac=prob.jacobian, bounds=(prob.lower, prob.upper), method="trf",
                          x_scale="jac", max_nfev=int(max_nfev), xtol=1e-10, ftol=1e-12, gtol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    e, gamma, v = prob.unpack(best.x)
    return {"e": e, "gamma": gamma, "v": v, "branch": br, "cost": float(best.cost)}


def matsubara_hermiticity(wn, X):
    """max |X(i w_n) - X(-i w_n)^dag| over the pairs (w, -w) present on the grid (nan if there are none)."""
    wn = np.asarray(wn, dtype=float)
    key = {round(float(w) * 1e6) / 1e6: i for i, w in enumerate(wn)}
    worst = float("nan")
    for i, w in enumerate(wn):
        j = key.get(round(-float(w) * 1e6) / 1e6)
        if w > 0 and j is not None:
            d = float(np.abs(X[i] - np.conj(X[j]).T).max())
            worst = d if worst != worst else max(worst, d)
    return worst


def fit_bath(wn, delta, blocks, *, spin_list, gamma_min, e_max, modes_per_branch=None, max_modes_per_branch=None,
             fit_tol=None, weight_floor=1e-3, low_freq=0.2, complex_v="auto", n_starts=8, seed=0, max_nfev=4000,
             hermitian=False):
    """Fit every block of the requested spins. Returns a list of dicts (one per block) with the modes and diagnostics.

    ``delta`` has shape (nw, 2, norb, norb) on the frequencies ``wn`` (both signs allowed, only w > 0 are fitted).
    """
    wn = np.asarray(wn, dtype=float)
    pos = wn > 0
    order = np.argsort(wn[pos])
    w = wn[pos][order]
    low = np.abs(wn) < low_freq
    out = []
    for ib, (s, orbs) in enumerate(blocks):
        if s not in spin_list:
            continue
        idx = np.ix_(np.arange(len(wn)), list(orbs), list(orbs))
        Dfull = delta[:, s][idx]
        D = Dfull[pos][order]
        d = len(orbs)
        cplx = complex_v
        if cplx == "auto":
            asym = float(np.abs(D - D.transpose(0, 2, 1)).max())
            cplx = asym > 1e-10 * max(float(np.abs(D).max()), 1e-300)
        m = int(modes_per_branch) if modes_per_branch else 2 * d
        m_max = int(max_modes_per_branch) if (max_modes_per_branch and fit_tol) else m
        while True:
            res = fit_block(w, D, m, m, gamma_min=gamma_min, e_max=e_max, weight_floor=weight_floor,
                            complex_v=bool(cplx), n_starts=n_starts, seed=seed + 1000 * ib + m, max_nfev=max_nfev,
                            hermitian=hermitian)
            fit = delta_on_grid(wn, res["e"], res["gamma"], res["v"])
            err = np.abs(fit - Dfull).reshape(len(wn), -1).max(1)
            res.update(
                block=ib, spin=s, orbitals=tuple(orbs), n_occ=m, n_emp=m, complex=bool(cplx),
                err_max=float(err.max()),
                err_low_max=float(err[low].max()) if low.any() else float("nan"),
                err_rel_w0=float(err[np.argmin(np.abs(wn))] / max(np.abs(Dfull[np.argmin(np.abs(wn))]).max(), 1e-300)),
                delta_max=float(np.abs(Dfull).max()),
                gamma_min_fit=float(res["gamma"].min()),
                input_hermiticity=matsubara_hermiticity(wn, Dfull),
            )
            if fit_tol is None or res["err_max"] <= float(fit_tol) or m >= m_max:
                break
            m += 1
        out.append(res)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Interaction: two-body terms (P, Q, R, S, c) meaning c a^dag_P a^dag_Q a_S a_R  (C3L SparseTwoBodyInteraction order)
# --------------------------------------------------------------------------------------------------------------------

def dd_terms(U_pairs, norb):
    """Terms of H = sum_{c1 < c2} U[c1, c2] n_c1 n_c2 for a color matrix in the order c = s * norb + o."""
    U = 0.5 * (np.asarray(U_pairs) + np.asarray(U_pairs).T)
    idx, coef = [], []
    for c1 in range(2 * norb):
        for c2 in range(c1 + 1, 2 * norb):
            val = U[c1, c2]
            if abs(val) < 1e-14:
                continue
            P = spin_orbital(c1 % norb, c1 // norb)
            Q = spin_orbital(c2 % norb, c2 // norb)
            idx.append((P, Q, P, Q))
            coef.append(complex(val))
    return np.array(idx, dtype=np.int64).reshape(-1, 4), np.array(coef, dtype=complex)


def full_terms(W_pb, force_real=True, tol=1e-12):
    """Terms of H = 1/2 sum_{ijkl, s s'} W[i,j,k,l] c^dag_{j s} c^dag_{k s'} c_{l s'} c_{i s} (CoQui product basis).

    The tensor is first made Hermitian, W[i,j,k,l] = conj(W[j,i,l,k]).
    """
    W = np.asarray(W_pb, dtype=complex)
    if force_real:
        W = W.real.astype(complex)
    W = 0.5 * (W + W.transpose(1, 0, 3, 2).conj())
    n = W.shape[0]
    idx, coef = [], []
    for i, j, k, l in zip(*np.nonzero(np.abs(W) > tol)):
        for s in (0, 1):
            for sp in (0, 1):
                P, Q = spin_orbital(j, s), spin_orbital(k, sp)
                R, S = spin_orbital(i, s), spin_orbital(l, sp)
                if P == Q or R == S:
                    continue
                idx.append((P, Q, R, S))
                coef.append(0.5 * W[i, j, k, l])
    return np.array(idx, dtype=np.int64).reshape(-1, 4), np.array(coef, dtype=complex)


def self_term_full(u0_pb, force_real=True):
    """One-body term of the non-normal-ordered retarded part, 1/2 sum u0[i,j,k,l] (c^dag_j c_i)(c^dag_k c_l):
    h[j, l] = 1/2 sum_i u0[i, j, i, l] (same for both spins)."""
    u = np.asarray(u0_pb, dtype=complex)
    if force_real:
        u = u.real.astype(complex)
    h = 0.5 * np.einsum("ijil->jl", u)
    h = 0.5 * (h + h.conj().T)
    return np.array([h, h])


def hf_potential(idx, coef, gamma):
    """Mean-field potential F[x, y] (coefficient of a^dag_x a_y) of the terms for gamma[p, q] = <a^dag_q a_p>."""
    F = np.zeros_like(np.asarray(gamma, dtype=complex))
    g = np.asarray(gamma, dtype=complex)
    for (P, Q, R, S), c in zip(idx, coef):
        F[Q, S] += c * g[R, P]
        F[P, R] += c * g[S, Q]
        F[Q, R] -= c * g[S, P]
        F[P, S] -= c * g[R, Q]
    return F


def so_to_spin_blocks(X, norb):
    """(..., 2 norb, 2 norb) in the order P = 2 o + s -> (..., 2, norb, norb) spin-diagonal blocks."""
    X = np.asarray(X)
    return np.stack([X[..., s::2, s::2] for s in (0, 1)], axis=-3)


def spin_blocks_to_so(X):
    """(..., 2, norb, norb) -> (..., 2 norb, 2 norb) block-diagonal in spin, order P = 2 o + s."""
    X = np.asarray(X)
    norb = X.shape[-1]
    out = np.zeros(X.shape[:-3] + (2 * norb, 2 * norb), dtype=X.dtype)
    for s in (0, 1):
        out[..., s::2, s::2] = X[..., s, :, :]
    return out


# --------------------------------------------------------------------------------------------------------------------
# Problem assembly
# --------------------------------------------------------------------------------------------------------------------

def assemble_model(h0, h_self, fits, norb, spin_mode):
    """Lindblad matrices of the impurity + pseudomode model.

    spin mode : sites = norb impurity orbitals + bath sites of the spin-0 blocks (C3L replicates them for spin 1).
    charge mode: sites = 2 norb impurity spin-orbitals (P = 2 o + s) + bath sites of all blocks.
    Occupied modes (e < 0) carry their damping as gain, empty modes (e > 0) as loss: the T = 0 occupation of the
    "mode" construction. For a discrete (hermitian) fit all dampings are zero; see ground_state_dissipators.
    """
    n_imp = norb if spin_mode == "spin" else 2 * norb
    nb = sum(f["e"].size for f in fits)
    n = n_imp + nb
    E = np.zeros((n, n), dtype=complex)
    loss = np.zeros((n, n), dtype=complex)
    gain = np.zeros((n, n), dtype=complex)
    if spin_mode == "spin":
        E[:norb, :norb] = h0[0] + h_self[0]
    else:
        E[:n_imp, :n_imp] = spin_blocks_to_so(h0 + h_self)
    k = n_imp
    for f in fits:
        s, orbs = f["spin"], f["orbitals"]
        sites = [o if spin_mode == "spin" else spin_orbital(o, s) for o in orbs]
        for l in range(f["e"].size):
            E[k, k] = f["e"][l]
            E[sites, k] = f["v"][l]
            E[k, sites] = np.conj(f["v"][l])
            if f["branch"][l] < 0:
                gain[k, k] = f["gamma"][l]
            else:
                loss[k, k] = f["gamma"][l]
            k += 1
    return E, loss, gain


def _range_projector(X, rtol=1e-10):
    """Orthogonal projector onto the column space of X."""
    if X.shape[1] == 0:
        return np.zeros((X.shape[0], X.shape[0]), dtype=complex)
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    u = u[:, sv > rtol * max(float(sv.max()), 1e-300)]
    return u @ u.conj().T


def ground_state_dissipators(E_ref, n_imp, gamma, mix=1.0e-6):
    """Bath-only gain and loss for which the T = 0 ground state of the hermitian one-body matrix E_ref is stationary.

    With the eigenvectors u_k of E_ref, phi_k their bath components, S_occ = span{phi_k: e_k < 0} and
    S_emp = span{phi_k: e_k >= 0}, the gain is gamma times the projector onto S_emp^perp and the loss gamma times the
    projector onto S_occ^perp. Both are positive semidefinite, act on the bath sites only and have no matrix element
    between an occupied and an empty eigenvector of E_ref, so A = -i E_ref - loss - gain is block diagonal in that
    split and the steady covariance of the quadratic Lindbladian is exactly the projector onto the occupied
    eigenvectors, for any gamma. (A damping that only depends on the sign of each pseudomode energy gives every
    eigenvector the damping-weighted fraction of its occupied-bath character instead: wrong for impurity-like
    states below the Fermi level that hybridize with empty bath states, e.g. in a gapped bath.)
    ``mix``: a fraction mix of gamma * 1 is added to both, so that the steady state is not exactly pure (C3L rejects
    covariances whose eigenvalues leave [0, 1] by roundoff); the occupations then deviate by O(mix).

    Returns (loss, gain, info); info["min_relative_damping"] is the smallest <u|loss + gain|u> / (gamma |phi|^2)
    over the eigenvectors with bath weight (0 would leave a conserved mode, i.e. no unique steady state).
    """
    E_ref = np.asarray(E_ref, dtype=complex)
    n = E_ref.shape[0]
    lam, U = np.linalg.eigh(0.5 * (E_ref + E_ref.conj().T))
    B = U[n_imp:]
    occ = lam < 0.0
    I = np.eye(n - n_imp)
    Q_gain = I - _range_projector(B[:, ~occ])
    Q_loss = I - _range_projector(B[:, occ])
    loss = np.zeros((n, n), dtype=complex)
    gain = np.zeros((n, n), dtype=complex)
    gain[n_imp:, n_imp:] = gamma * ((1.0 - mix) * 0.5 * (Q_gain + Q_gain.conj().T) + mix * I)
    loss[n_imp:, n_imp:] = gamma * ((1.0 - mix) * 0.5 * (Q_loss + Q_loss.conj().T) + mix * I)
    wb = np.sum(np.abs(B) ** 2, axis=0)
    damp = np.real(np.einsum("ik,ij,jk->k", U.conj(), loss + gain, U))
    has_bath = wb > 1e-12
    rel = damp[has_bath] / (gamma * wb[has_bath]) if has_bath.any() else np.array([1.0])
    info = {"n_occupied_states": int(occ.sum()), "n_states": int(n), "gain_rank": int(round(np.trace(Q_gain).real)),
            "loss_rank": int(round(np.trace(Q_loss).real)), "min_relative_damping": float(rel.min()),
            "homo": float(lam[occ].max()) if occ.any() else float("nan"),
            "lumo": float(lam[~occ].min()) if (~occ).any() else float("nan")}
    return loss, gain, info


def charge_mode_spin_sites(fits, norb):
    """Site indices of spin 0 and spin 1 in the charge-mode model (impurity P = 2 o + s first, then the bath sites of
    the fits in order). Returns ([sites of spin 0], [sites of spin 1]), impurity sites first in each list."""
    sites = [[spin_orbital(o, s) for o in range(norb)] for s in (0, 1)]
    k = 2 * norb
    for f in fits:
        sites[f["spin"]].extend(range(k, k + f["e"].size))
        k += f["e"].size
    return sites


def collinear_ground_state_dissipators(E_ref, sites, n_imp_per_spin, gamma, mix=1.0e-6):
    """ground_state_dissipators applied to each spin block of a collinear (spin-diagonal) charge-mode model.

    ``sites`` = the two site lists of charge_mode_spin_sites (impurity sites first). Gain and loss are exactly
    spin-diagonal even when up and down levels are degenerate. Returns (loss, gain, info) with info summed / minimized
    over the spins and the per-spin entries in info["spins"].
    """
    E_ref = np.asarray(E_ref, dtype=complex)
    n = E_ref.shape[0]
    loss = np.zeros((n, n), dtype=complex)
    gain = np.zeros((n, n), dtype=complex)
    per = []
    for idx in sites:
        ix = np.ix_(idx, idx)
        l_s, g_s, i_s = ground_state_dissipators(E_ref[ix], n_imp_per_spin, gamma, mix)
        loss[ix], gain[ix] = l_s, g_s
        per.append(i_s)
    info = {"n_occupied_states": sum(i["n_occupied_states"] for i in per), "n_states": int(n),
            "gain_rank": sum(i["gain_rank"] for i in per), "loss_rank": sum(i["loss_rank"] for i in per),
            "min_relative_damping": min(i["min_relative_damping"] for i in per),
            "homo": max(i["homo"] for i in per), "lumo": min(i["lumo"] for i in per), "spins": per}
    return loss, gain, info


def spin_mode_splitting(E_ref, loss, gain, sites):
    """Smallest |lambda_up - lambda_down| over the eigenvalues of A_s = -i E_s - loss_s - gain_s of the two spin blocks
    (the normal-mode frequencies C3L builds its reference from), relative to max(||E||_2, 1). C3L's charge mode fails
    when an up and a down mode are degenerate (their eigenvectors mix): this is the margin of a collinear reference."""
    lam = []
    for idx in sites:
        ix = np.ix_(idx, idx)
        lam.append(np.linalg.eigvals(-1j * E_ref[ix] - loss[ix] - gain[ix]))
    d = np.abs(lam[0][:, None] - lam[1][None, :])
    return float(d.min() / max(float(np.linalg.norm(E_ref, 2)), 1.0))


def _imp_hf_shift(idx, coef, D_imp, norb, spin_mode):
    """HF potential on the impurity sites of the model for the impurity density matrix D_imp (site basis)."""
    if spin_mode == "spin":
        g = spin_blocks_to_so(np.stack([D_imp, D_imp]))
        F = hf_potential(idx, coef, g)
        return 0.5 * (F[0::2, 0::2] + F[1::2, 1::2])
    return hf_potential(idx, coef, D_imp)


def hf_ground_state(E, norb, spin_mode, idx, coef, *, occ_guess=None, damping=0.3, max_iter=4000, tol=1e-9):
    """T = 0 restricted (spin mode) or unrestricted (charge mode) Hartree-Fock of the hermitian impurity + discrete
    bath model: E + V_HF[D] on the impurity sites, aufbau filling of the eigenvectors below 0 (the Fermi level).

    Returns (E_hf, D_imp, info). Linear mixing of the impurity density matrix with weight 1 - damping, falling back
    to stronger mixing if the aufbau map oscillates. Raises RuntimeError if no self-consistent aufbau solution is
    found (an eigenvector at the Fermi level that changes occupation with its own Hartree shift).
    """
    n_imp = norb if spin_mode == "spin" else 2 * norb
    E = np.asarray(E, dtype=complex)

    def aufbau(D):
        Eh = E.copy()
        if len(coef):
            Eh[:n_imp, :n_imp] += _imp_hf_shift(idx, coef, D, norb, spin_mode)
        lam, U = np.linalg.eigh(0.5 * (Eh + Eh.conj().T))
        Uo = U[:n_imp, lam < 0.0]
        D = Uo @ Uo.conj().T
        if spin_mode == "charge":
            # the adapter's models and interactions conserve S_z: drop the roundoff of eigh between degenerate up /
            # down levels so that the HF matrix (and the dissipators built from it) stay exactly spin diagonal
            D[0::2, 1::2] = 0.0
            D[1::2, 0::2] = 0.0
        return Eh, D, lam

    if not len(coef):
        Eh, D, lam = aufbau(np.zeros((n_imp, n_imp), dtype=complex))
        return Eh, D, {"iterations": 0, "residual": 0.0, "mixing": None}
    if occ_guess is not None and np.min(occ_guess) >= 0.0:
        occ = np.asarray(occ_guess, dtype=float)
        D0 = np.diag(occ[0::2]).astype(complex) if spin_mode == "spin" else np.diag(occ).astype(complex)
    else:
        D0 = aufbau(np.zeros((n_imp, n_imp), dtype=complex))[1]
    best = None
    for alpha in sorted({min(max(1.0 - float(damping), 0.05), 1.0), 0.2, 0.05}, reverse=True):
        D = D0.copy()
        for it in range(int(max_iter)):
            Eh, Dn, lam = aufbau(D)
            res = float(np.abs(Dn - D).max())
            if best is None or res < best[0]:
                best = (res, alpha, it)
            if res <= tol:
                # converged: the aufbau projector of E + V_HF[D] reproduces D
                return Eh, Dn, {"iterations": it, "residual": res, "mixing": alpha,
                                "gap_at_fermi": float(np.min(np.abs(lam)))}
            D = (1.0 - alpha) * D + alpha * Dn
    raise RuntimeError(f"c3l: the T = 0 Hartree-Fock of the discrete bath model has no self-consistent aufbau solution "
                       f"(smallest density change {best[0]:.2e} at mixing {best[1]}); an impurity-like level sits at "
                       f"the Fermi level (in a restricted HF typically a local moment: use hf_reference = \"auto\" or "
                       f"\"unrestricted\").")


#: Parameters the C3L runner needs (copied into the problem file).
RUNNER_KEYS = ("platform", "rank", "hf_damping", "hf_max_iter", "hf_tol", "newton_tol", "newton_max", "gmres_restart",
               "gmres_cycles", "homotopy", "krylov_max", "arnoldi_tol", "arnoldi_accept")


def _polarized_guess(occ_guess, norb, moment):
    """Occupations (order P = 2 o + s) of the unrestricted HF seed: the spin average of occ_guess (0.5 without one)
    split by +- moment / 2 per orbital (moment = n_up - n_down; a number or norb numbers), clipped to [0, 1]."""
    base = np.full(norb, 0.5) if occ_guess is None else 0.5 * (occ_guess[0::2] + occ_guess[1::2])
    m = np.broadcast_to(np.asarray(moment, dtype=float), (norb,))
    out = np.empty(2 * norb)
    out[0::2] = np.clip(base + 0.5 * m, 0.0, 1.0)
    out[1::2] = np.clip(base - 0.5 * m, 0.0, 1.0)
    return out


def _replicate_spin0_fits(fits, blocks):
    """Spin-1 copies of spin-0 block fits (same modes on the spin-1 block with the same orbitals)."""
    out = list(fits)
    for f in fits:
        ib = next(i for i, (s, orbs) in enumerate(blocks) if s == 1 and tuple(orbs) == tuple(f["orbitals"]))
        g = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
        g.update(spin=1, block=ib, replica_of_block=f["block"])
        out.append(g)
    return out


def build_problem(*, beta, wn, h0, delta, blocks, terms, h_self, params, e_max, occ_guess=None, log=print):
    """Bath fit + Lindblad model of one impurity problem.

    terms   : (idx (nt, 4), coef (nt,)) two-body terms on the impurity spin-orbitals (see dd_terms / full_terms)
    h_self  : (2, norb, norb) one-body part of the interaction (non-normal-ordered retarded part), added to E
    occ_guess: (2 norb,) occupations in the order P = 2 o + s for the HF start, or None
    Returns the problem dict consumed by c3l_runner.run_c3l and postprocess.

    bath_occupation = "ground_state": the HF reference of the hermitian impurity + discrete-bath model fixes the bath
    dissipators. hf_reference "restricted" solves spin 0 only (spin mode, spin-symmetric input); "unrestricted" solves
    all spin-orbitals (charge mode) from a spin-polarized seed (uhf_moment), with the spin-0 bath copied to spin 1 if
    the input is spin symmetric; "auto" tries the restricted HF first and falls back to the unrestricted one when the
    restricted aufbau has no solution (a level pinned at the Fermi level: a local moment).
    """
    h0 = np.asarray(h0, dtype=complex)
    delta = np.asarray(delta, dtype=complex)
    h_self = np.asarray(h_self, dtype=complex)
    wn = np.asarray(wn, dtype=float)
    norb = h0.shape[-1]
    sym, dspin = is_spin_symmetric(h0, delta, float(params["spin_tol"]))
    sym = sym and float(np.abs(h_self[0] - h_self[1]).max()) <= float(params["spin_tol"])
    ground = params["bath_occupation"] == "ground_state"
    href = params.get("hf_reference", "auto") if ground else "restricted"
    spin_mode = params["spin_mode"]
    if spin_mode == "spin" and href == "unrestricted":
        raise ValueError("c3l.hf_reference = \"unrestricted\" needs spin_mode = \"auto\" or \"charge\" (an "
                         "unrestricted reference is solved in charge mode).")
    if spin_mode == "auto":
        spin_mode = "spin" if (sym and href != "unrestricted") else "charge"
    elif spin_mode == "spin" and not sym:
        raise ValueError(f"c3l.spin_mode = \"spin\" needs spin-symmetric h0 and Delta (max difference {dspin:.3e} Ha "
                         f"> spin_tol = {params['spin_tol']}); use \"charge\" or \"auto\".")
    elif spin_mode == "charge" and dspin == 0.0 and href != "unrestricted":
        # C3L builds the reference normal modes of all spin-orbitals at once; exactly degenerate up/down modes mix
        # and its tilde map fails ("tilde action is not monomial in the accepted normal modes"). A spin-polarized
        # reference lifts the degeneracy (hf_reference = "unrestricted").
        raise ValueError("c3l.spin_mode = \"charge\" does not work for a spin-degenerate problem in C3L (degenerate "
                         "normal modes); use \"spin\" or \"auto\", or hf_reference = \"unrestricted\".")
    # a spin-symmetric problem solved in spin mode or with an unrestricted reference: one bath for both spins
    one_bath = sym and (spin_mode == "spin" or ground)
    if one_bath:
        # symmetrize what differs below spin_tol instead of dropping spin 1
        h0 = np.repeat(h0.mean(0, keepdims=True), 2, axis=0)
        delta = np.repeat(delta.mean(1, keepdims=True), 2, axis=1)
        h_self = np.repeat(h_self.mean(0, keepdims=True), 2, axis=0)
    fits = fit_bath(wn, delta, blocks, spin_list=(0,) if one_bath else (0, 1),
                    gamma_min=float(params["bath_gamma_min"]), e_max=float(e_max),
                    modes_per_branch=params["bath_modes_per_branch"],
                    max_modes_per_branch=params["bath_max_modes_per_branch"], fit_tol=params["bath_fit_tol"],
                    weight_floor=float(params["bath_weight_floor"]), low_freq=float(params["bath_low_freq"]),
                    complex_v=params["bath_complex"], n_starts=int(params["bath_n_starts"]),
                    seed=int(params["bath_seed"]), max_nfev=int(params["bath_max_nfev"]), hermitian=ground)
    for f in fits:
        log(f"C3L bath fit: block {f['block']} (spin {f['spin']}, orbitals {list(f['orbitals'])}): "
            f"{f['n_occ']} occupied + {f['n_emp']} empty modes, max |Delta_fit - Delta| = {f['err_max']:.3e} Ha "
            f"(|w_n| < {params['bath_low_freq']} Ha: {f['err_low_max']:.3e}; relative at the lowest w_n "
            f"{f['err_rel_w0']:.2e}; max |Delta| {f['delta_max']:.3e})"
            + ("" if ground else f", smallest damping {f['gamma_min_fit']:.3e} Ha")
            + (", complex couplings" if f["complex"] else ""))
    idx, coef = terms
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, 4)
    coef = np.asarray(coef, dtype=complex)
    if occ_guess is not None:
        occ_guess = np.clip(np.real(np.asarray(occ_guess, dtype=float)).ravel(), 0.0, 1.0)
        if occ_guess.size != 2 * norb:
            raise ValueError(f"c3l: occupation guess needs {2 * norb} entries (got {occ_guess.size}).")
    hf_kw = dict(damping=float(params["hf_damping"]), max_iter=int(params["hf_max_iter"]), tol=float(params["hf_tol"]))
    gamma = float(params["bath_gamma"])
    reference = None
    dm_guess = None
    if not ground:
        log(f"C3L: {norb} impurity orbitals, spin mode \"{spin_mode}\" (max |up - down| of h0, Delta = {dspin:.2e} Ha)")
        E, loss, gain = assemble_model(h0, h_self, fits, norb, spin_mode)
    else:
        # Discrete bath: gain / loss built from the eigenvectors of the HF one-body matrix, so that the HF ground state
        # of the hermitian model is the mean-field steady state (exact at U = 0); C3L's HF starts from its density.
        hf_kind = "restricted" if spin_mode == "spin" else "unrestricted"
        fallback = None
        if spin_mode == "spin":
            E = assemble_model(h0, h_self, fits, norb, "spin")[0]
            try:
                E_hf, D_hf, hf_info = hf_ground_state(E, norb, "spin", idx, coef, occ_guess=occ_guess, **hf_kw)
            except RuntimeError as exc:
                if href != "auto":
                    raise
                fallback = str(exc)
                log(f"C3L: {exc} -> hf_reference \"auto\": unrestricted (spin-polarized) reference in charge mode")
                spin_mode, hf_kind = "charge", "unrestricted"
        if spin_mode == "charge":
            if one_bath:
                fits = _replicate_spin0_fits(fits, blocks)
            E = assemble_model(h0, h_self, fits, norb, "charge")[0]
            seeds = []
            if not sym:     # a spin-polarized input: start from its own occupations (or the noninteracting ones)
                seeds.append(("guess", occ_guess) if occ_guess is not None else ("noninteracting", None))
            seeds.append(("polarized", _polarized_guess(occ_guess, norb, params.get("uhf_moment", 1.0))))
            errors = []
            for label, seed in seeds:
                try:
                    E_hf, D_hf, hf_info = hf_ground_state(E, norb, "charge", idx, coef, occ_guess=seed, **hf_kw)
                    hf_info = dict(hf_info, seed=label, seed_occupations=None if seed is None else list(seed))
                    break
                except RuntimeError as exc:
                    errors.append(f"{label} seed: {exc}")
            else:
                raise RuntimeError("c3l: no unrestricted discrete-bath HF solution: " + "; ".join(errors))
            occ_hf = np.real(np.diag(D_hf))
            moment = float(np.abs(occ_hf[0::2] - occ_hf[1::2]).max())
            min_moment = float(params.get("uhf_min_moment", 0.5))
            if sym and fallback is not None and moment < min_moment:
                # The restricted aufbau failed but the UHF moment is weak: not a local moment but a level at the
                # Fermi level of a metallic discrete bath (e.g. the particle-hole symmetric zero mode of 1 + 2 m
                # states per spin), with a tiny HF gap on which CCSD does not converge. Use "mode" for this solve.
                msg = (f"restricted discrete-bath HF has no aufbau solution and the unrestricted moment {moment:.3f} "
                       f"< uhf_min_moment = {min_moment} (no local moment: a level at the Fermi level of the discrete "
                       f"bath)")
                log(f"C3L: {msg} -> bath_occupation \"mode\" for this solve")
                prob = build_problem(beta=beta, wn=wn, h0=h0, delta=delta, blocks=blocks, terms=terms, h_self=h_self,
                                     params=dict(params, bath_occupation="mode", hf_reference="auto"), e_max=e_max,
                                     occ_guess=occ_guess, log=log)
                prob["bath_fallback"] = msg
                return prob
            if sym and fallback is None and 1e-6 <= moment < min_moment:
                log(f"C3L warning: weak unrestricted moment {moment:.3f} < uhf_min_moment = {min_moment}: the "
                    f"reference may be a Fermi-level degeneracy of the discrete bath rather than a local moment")
            if sym and moment < 1e-6:
                # the unrestricted HF collapsed onto a spin-symmetric solution: that one is restricted, and C3L's
                # charge mode cannot handle the exactly degenerate up / down modes
                if fallback is not None:
                    raise RuntimeError(f"c3l: the restricted discrete-bath HF has no aufbau solution ({fallback}) and "
                                       f"the unrestricted one converged to a spin-symmetric state (moment "
                                       f"{moment:.1e}); try another uhf_moment or bath_occupation = \"mode\".")
                log(f"C3L: the unrestricted HF has no moment ({moment:.1e}): restricted reference (spin mode)")
                return build_problem(beta=beta, wn=wn, h0=h0, delta=delta, blocks=blocks, terms=terms, h_self=h_self,
                                     params=dict(params, hf_reference="restricted"), e_max=e_max,
                                     occ_guess=occ_guess, log=log)
        n_imp = norb if spin_mode == "spin" else 2 * norb
        if spin_mode == "spin":
            loss, gain, d_info = ground_state_dissipators(E_hf, n_imp, gamma)
            occ_hf = np.real(np.diag(D_hf))
            occ_guess = np.repeat(occ_hf, 2)
            dm_guess = spin_blocks_to_so(np.stack([D_hf, D_hf]))
        else:
            sites = charge_mode_spin_sites(fits, norb)
            loss, gain, d_info = collinear_ground_state_dissipators(E_hf, sites, norb, gamma)
            occ_guess = np.real(np.diag(D_hf))
            dm_guess = D_hf
            d_info["spin_mode_splitting"] = spin_mode_splitting(E_hf, loss, gain, sites)
        moment = float(np.abs(occ_guess[0::2] - occ_guess[1::2]).max())
        reference = dict(hf_info, **d_info, kind=hf_kind, occupations=occ_guess.tolist(), moment=moment, gamma=gamma,
                         restricted_failure=fallback)
        log(f"C3L: {norb} impurity orbitals, spin mode \"{spin_mode}\" (max |up - down| of h0, Delta = {dspin:.2e} Ha)")
        log(f"C3L bath occupation \"ground_state\": {hf_kind} discrete-bath HF ({hf_info['iterations']} iterations) "
            f"occupations {np.round(occ_guess, 5).tolist()}"
            + (f" (moment {moment:.4f}, normal-mode spin splitting {d_info['spin_mode_splitting']:.2e})"
               if spin_mode == "charge" else "")
            + f", {d_info['n_occupied_states']} of {d_info['n_states']} states occupied (HOMO {d_info['homo']:+.4f}, "
              f"LUMO {d_info['lumo']:+.4f} Ha), gain / loss rank {d_info['gain_rank']} / {d_info['loss_rank']}, "
              f"smallest relative damping {d_info['min_relative_damping']:.2e}")
        if spin_mode == "charge" and d_info["spin_mode_splitting"] < 1e-8:
            # tested down to ~7e-6 (a pole with 1e-4 of the hybridization weight); below that C3L's normal-mode
            # eigenvectors of up and down may mix ("tilde action is not monomial")
            log(f"C3L warning: up / down normal modes of the reference are nearly degenerate (relative splitting "
                f"{d_info['spin_mode_splitting']:.1e}); C3L's charge mode may fail to separate them")
        if d_info["min_relative_damping"] < 1e-8:
            raise ValueError("c3l: bath_occupation = \"ground_state\" leaves an undamped eigenvector (too few bath "
                             "modes on one side of the Fermi level); increase bath_modes_per_branch.")
    spin_average = params.get("spin_average", "auto")
    if spin_average == "auto":
        spin_average = bool(sym and reference is not None and reference["kind"] == "unrestricted")
    elif spin_average and not sym:
        log(f"C3L: spin_average = true on a spin-polarized input (max |up - down| {dspin:.2e} Ha)")
    prob = {
        "beta": float(beta), "wn": wn, "n_indices": matsubara_indices(wn, beta), "norb": int(norb),
        "spin_mode": spin_mode, "h0": h0, "h_self": h_self, "delta": delta,
        "E": E, "gamma_loss": loss, "gamma_gain": gain,
        "terms_idx": idx, "terms_coef": coef,
        "occ_guess": occ_guess if occ_guess is not None else np.full(2 * norb, -1.0),
        "low_freq": float(params["bath_low_freq"]),
        "bath_occupation": params["bath_occupation"], "bath_reference": reference, "bath_fallback": None,
        "spin_average": bool(spin_average),
        "runner": {k: params[k] for k in RUNNER_KEYS},
        "bath": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()
                  if k not in ("e", "gamma", "v", "branch")} for f in fits],
        "bath_modes": [{"e": f["e"].tolist(), "gamma": f["gamma"].tolist(), "branch": f["branch"].tolist(),
                        "v_re": np.real(f["v"]).tolist(), "v_im": np.imag(f["v"]).tolist()} for f in fits],
    }
    if dm_guess is not None:
        prob["dm_guess"] = np.asarray(dm_guess, dtype=complex)
    return prob


def matsubara_indices(wn, beta):
    """Fermionic Matsubara integers n of w_n = (2 n + 1) pi / beta (checked)."""
    n = np.rint((np.asarray(wn) * beta / np.pi - 1.0) / 2.0).astype(np.int64)
    if not np.allclose((2 * n + 1) * np.pi / beta, wn, rtol=1e-10, atol=1e-12):
        raise ValueError("c3l: the frequencies are not fermionic Matsubara frequencies of beta")
    return n


def save_problem(path, prob):
    """Write a problem dict (numpy arrays + json-able 'params' / 'meta') to an npz file."""
    arrays = {k: v for k, v in prob.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in prob.items() if not isinstance(v, np.ndarray)}
    np.savez(path, __meta__=np.array(json.dumps(meta, default=_json_default)), **arrays)


def load_problem(path):
    with np.load(path, allow_pickle=False) as z:
        prob = {k: z[k] for k in z.files if k != "__meta__"}
        prob.update(json.loads(str(z["__meta__"])))
    return prob


def _json_default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (complex, np.complexfloating)):
        return [float(np.real(x)), float(np.imag(x))]
    raise TypeError(f"not json serializable: {type(x)}")


# --------------------------------------------------------------------------------------------------------------------
# Post-processing of the C3L output
# --------------------------------------------------------------------------------------------------------------------

def tail_constant(wn, X, npts=3):
    """Constant a of Herm[X](i w) = a + b / w^2 fitted on the npts highest positive frequencies."""
    wn = np.asarray(wn)
    idx = np.argsort(wn)[-npts:]
    A = 0.5 * (X[idx] + np.conj(np.swapaxes(X[idx], -1, -2)))
    design = np.stack([np.ones(npts), 1.0 / wn[idx] ** 2], axis=1)
    sol = np.linalg.lstsq(design, A.reshape(npts, -1), rcond=None)[0]
    return sol[0].reshape(X.shape[1:])


def spin_average(res):
    """In place: paramagnetic projection of postprocess results (spin axis -3 / first axis of the (2, ...) arrays).

    The physical answer of a spin-symmetric problem whose reference breaks the spin symmetry (a local-moment doublet
    represented by one of its members) is the average of the two members, i.e. of G_up and G_down:
    G_PM = (G_up + G_down) / 2, Sigma_PM = G0^-1 - G_PM^-1 with G0^-1 = i w - h0 - Delta (spin averaged), so that G_PM
    obeys Dyson's equation; Sigma_infty, occupations and the density matrix are averaged (Sigma_infty is linear in the
    density matrix, so it stays the HF potential of the averaged density matrix). Averaging Sigma instead of G would
    keep a meaningless static spin splitting. Returns the moment max |n_up - n_down| before averaging.
    """
    norb = res["G"].shape[-1]
    occ = np.asarray(res["occupations"])
    moment = float(np.abs(occ[0] - occ[1]).max())
    G_avg = 0.5 * (res["G"][:, 0] + res["G"][:, 1])
    g0inv = 0.5 * (np.linalg.inv(res["G0"][:, 0]) + np.linalg.inv(res["G0"][:, 1]))
    sig_inf = 0.5 * (res["Sigma_infty"][0] + res["Sigma_infty"][1])
    sig_tot = g0inv - np.linalg.inv(G_avg)
    two = lambda X: np.repeat(np.asarray(X)[:, None], 2, axis=1)
    res["G"] = two(G_avg)
    res["G0"] = two(np.linalg.inv(g0inv))
    res["G_pm"] = two(0.5 * (res["G_pm"][:, 0] + res["G_pm"][:, 1]))
    res["Sigma_dyn"] = two(sig_tot - sig_inf[None])
    for key in ("Sigma_infty", "Sigma_infty_hf", "Sigma_infty_tail"):
        avg = 0.5 * (res[key][0] + res[key][1])
        res[key] = np.stack([avg, avg])
    res["occupations"] = np.repeat(0.5 * (occ[0] + occ[1])[None], 2, axis=0)
    dm = np.asarray(res["density_matrix"])
    blocks = so_to_spin_blocks(dm, norb)
    avg = 0.5 * (blocks[0] + blocks[1])
    res["density_matrix"] = spin_blocks_to_so(np.stack([avg, avg]))
    return moment


def postprocess(prob, raw, sigma_infty="hf"):
    """Impurity results in the CoQui layout from the raw C3L output.

    raw: green / self_energy / noninteracting / hybridization (nw, ns, ns) on the impurity sites (spin mode: the norb
    orbitals of spin 0; charge mode: the 2 norb spin-orbitals P = 2 o + s), cov_imp (2 norb, 2 norb) = <a^dag_q a_p>.
    C3L's self-energy excludes the one-body self term h_self (it sits in E); it is added here.
    prob["spin_average"]: return the paramagnetic projection (spin_average); the consistency diagnostics refer to the
    polarized solution, occupations_up / _down to the averaged one (the polarized ones and the moment are reported).
    """
    norb = int(prob["norb"])
    wn = np.asarray(prob["wn"])
    h0, h_self, delta = prob["h0"], prob["h_self"], prob["delta"]
    spin_mode = prob["spin_mode"]

    def to_spin(X):
        X = np.asarray(X)
        if spin_mode == "spin":
            return np.stack([X, X], axis=-3)
        return so_to_spin_blocks(X, norb)

    sig_c3l = to_spin(raw["self_energy"])
    sigma_tot = sig_c3l + h_self[None]
    eye = np.eye(norb)
    iw = 1j * wn[:, None, None, None]
    G = np.linalg.inv(iw * eye - h0[None] - delta - sigma_tot)
    G0 = np.linalg.inv(iw * eye - h0[None] - delta)
    G_pm = to_spin(raw["green"])
    delta_pm = to_spin(raw["hybridization"])
    cov = np.asarray(raw["cov_imp"])
    sig_hf = so_to_spin_blocks(hf_potential(prob["terms_idx"], prob["terms_coef"], cov), norb) + h_self
    sig_tail = np.stack([tail_constant(wn, sigma_tot[:, s]) for s in (0, 1)])
    sig_inf = sig_hf if sigma_infty == "hf" else sig_tail
    occ = np.real(np.diag(cov))
    occ_sb = np.array([occ[s::2] for s in (0, 1)])
    low = np.abs(wn) < float(prob.get("low_freq", 0.2))
    top = np.argmax(wn)
    cross = 0.0
    if spin_mode == "charge":
        Xs = np.asarray(raw["self_energy"])
        cross = float(max(np.abs(Xs[:, 0::2, 1::2]).max(), np.abs(Xs[:, 1::2, 0::2]).max()))
    diag = {
        "sigma_max_abs": float(np.abs(sigma_tot).max()),
        "sigma_dyn_max_abs": float(np.abs(sigma_tot - sig_inf[None]).max()),
        "sigma_infty_hf_minus_tail": float(np.abs(sig_hf - sig_tail).max()),
        "sigma_top_minus_infty": float(np.abs(sigma_tot[top] - sig_inf).max()),
        "delta_pm_err_max": float(np.abs(delta_pm - delta).max()),
        "delta_pm_err_low_max": float(np.abs((delta_pm - delta)[low]).max()) if low.any() else float("nan"),
        "g_pm_minus_g_max": float(np.abs(G_pm - G).max()),
        "g_minus_g0_max": float(np.abs(G - G0).max()),
        "occupations_up": occ_sb[0].tolist(),
        "occupations_down": occ_sb[1].tolist(),
        "density": float(occ.sum().real),
        "cross_spin_sigma_max": cross,
    }
    res = {
        "G": G, "G0": G0, "G_pm": G_pm, "Sigma_dyn": sigma_tot - sig_inf[None], "Sigma_infty": sig_inf,
        "Sigma_infty_hf": sig_hf, "Sigma_infty_tail": sig_tail, "occupations": occ_sb, "density_matrix": cov,
        "diagnostics": diag,
    }
    if prob.get("spin_average", False):
        diag["spin_average_moment"] = spin_average(res)
        diag["occupations_up_polarized"], diag["occupations_down_polarized"] = occ_sb[0].tolist(), occ_sb[1].tolist()
        diag["occupations_up"] = res["occupations"][0].tolist()
        diag["occupations_down"] = res["occupations"][1].tolist()
        diag["g_spin_split_max"] = float(np.abs(G[:, 0] - G[:, 1]).max())
    return res
