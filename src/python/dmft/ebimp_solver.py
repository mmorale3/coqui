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
ebimp impurity solver for the EDMFT driver (``[gw_edmft.edmft.impurity] solver = "ebimp"``).

ebimp (electron-boson coupled-cluster impurity solver, https://github.com/mmorale3/CC_EDMFT) fits Delta(iw) by
discrete bath levels and the retarded density-density interaction D0(inu) = U(inu) - V by bosonic modes coupled to
the color densities, and solves the resulting electron-boson Hamiltonian with coupled cluster (ground state, Lambda,
EOM Green function and density response). It is a T = 0 solver: the particle-number sector N minimizes
E(N) (h0 contains -mu); beta only defines the input meshes. Its adapter ``ebimp.edmft.adapter.solve_dynamic_imp``
takes the containers of ``coqui.dmft.ctseg.solve_dynamic_imp`` and returns the same result keys in the coqui sign
conventions, including ``Chi_iw``, ``Pi_iw`` and ``W_iw`` from the CC density response, so (unlike C3L) it can feed
the bosonic Weiss field.

ebimp is imported on first use (put the CC_EDMFT clone on PYTHONPATH; dependencies numpy, scipy, opt_einsum, adapol,
and numba + torch for the default contraction backend).

Options: the ``[gw_edmft.edmft.impurity.ebimp]`` table. Its keys are forwarded unchanged to the adapter (see the
docstring of ``ebimp.edmft.adapter``; energies in the driver's units, Hartree), e.g.
``n_bath``, ``n_poles``, ``bath_tol``, ``boson_tol``, ``ansatz`` (default "ccsd_s3u22"), ``lang_firsov``,
``symmetry``, ``nelec``, ``compute_chi``, ``impurity_perms``. Unknown keys are refused (the adapter would ignore a
misspelled key silently). CoQui-side keys, not forwarded:

  - ``backend`` ("torch" | "fused" | "numpy"): ebimp contraction backend for this solve (default: the environment
    variable ``EBIMP_BACKEND``, else ebimp's default "torch"; "numpy" is the reference).
  - ``workdir`` (str): if set, a JSON file ``ebimp_<n>.diagnostics.json`` per solve is written there.
  - ``spin_average`` (bool, default false): return the paramagnetic projection of a spin-polarized solution (e.g.
    the local-moment ground state that ``symmetry = "general"`` finds for a Mott impurity with a gapped bath):
    G -> (G_up + G_dn)/2 per spin-partner block pair, Sigma = <G0_fit^-1> - <G>^-1 with G0_fit^-1 = Sigma + G^-1
    of each spin (the adapter's own Dyson relation with the fitted bath), Sigma_infty and occupations averaged.
    Chi/Pi/W are spin sums already. The moment max|n_up - n_dn| is reported in the diagnostics.
  - ``real_symmetrize`` (bool, default true): the driver's orbitals are real and its h0 is real (``force_real``), so
    the exact G_ab(iw), Sigma_ab(iw), Sigma_infty and Chi/Pi/W_ab(inu) are symmetric in (a, b). The CC (EOM, Lambda)
    response functions are not (the CC energy functional is not Hermitian): VO2 M2, 2026-12-18, max|G_ab - G_ba|
    = 2.2 of max|G| = 55 at the lowest frequencies, 1.7 % in Sigma, which the lattice turned into a non-Hermitian h0
    one cycle later. Applied before ``spin_average``: G -> (G + G^T)/2, Sigma = Sym[G0_fit^-1] - Sym[G]^-1 -
    Sym[Sigma_infty] (as for spin_average), Chi/Pi/W -> symmetric part. The largest removed asymmetries of G and
    Sigma are reported in the diagnostics (``real_symmetrize_asym``).

Other keys of the impurity block (CT-SEG options, ``degenerate_blk``, ...) are ignored with a log line.

MPI: rank 0 solves, the other ranks wait (without spinning) and receive the result by broadcast.

Impurity chemical-potential search (``chemical_potential`` table): ``compute_mu_impurity_t0`` brackets and bisects
like ``coqui.dmft.compute_mu_impurity`` with occupations from ``ebimp.edmft.adapter.solve_density_dynamic_u``, but
it also stops when the bracket is narrower than ``mu_tol`` (Hartree, default 1e-4): at T = 0 the impurity density
jumps where the ground-state sector N changes, so a target inside the jump cannot be reached. Keys: ``tolerance``
(default 0.1 electrons, as for CT-SEG), ``mu_tol``, ``step`` (initial bracket step, default 0.2 Ha),
``max_evals`` (default 40), ``warm_start`` (default true: start the search at the previous mu_imp of the impurity, or
at the atomic seed's mu_at right after init_imp_results = "atomic"; the "dc"-start levels of a Mott impurity can be
several eV from the level that holds N electrons, i.e. many bracket steps from 0), ``mu0`` (Ha, explicit start).
"""

import json
import os
import time

import numpy as np
import triqs.utility.mpi as mpi
from triqs.gfs import Gf

# Keys of ebimp.edmft.adapter.solve_dynamic_imp (master 9ed216a): adapter DEFAULTS, the keys its _solve reads, and
# the solver keyword arguments it forwards to ebimp.edmft.impurity.solve.
ADAPTER_KEYS = frozenset((
    "n_bath", "n_poles", "solver", "ansatz", "w_cut", "fit", "symmetry",
    "channels", "tau_inputs", "tol_domain", "n_tau", "mode_tol", "boson_tol", "Jperp_iw", "nelec", "bath_tol",
    "impurity_perms", "compute_chi",
    "mf_mode", "nb_max", "tol", "maxiter", "lang_firsov", "lf_alpha2_min", "scan_ansatz", "scan_margin",
    "cc_first_maxiter", "chi_tol", "on_green",
))
COQUI_KEYS = frozenset(("backend", "workdir", "spin_average", "real_symmetrize"))
_BACKENDS = ("torch", "fused", "numpy")
_SOLVE_COUNT = [0]
_NO_SECTOR = "no electron-number sector converged"   # ebimp.edmft.impurity


def _log(msg):
    try:
        from coqui import app_log
        app_log(1, msg)
    except Exception:            # pragma: no cover - coqui logger unavailable
        print(msg, flush=True)


def _adapter():
    try:
        from ebimp.edmft import adapter
    except ImportError as exc:
        raise ImportError("solver = \"ebimp\" needs the ebimp package (github mmorale3/CC_EDMFT) on PYTHONPATH, with "
                          f"its dependencies (opt_einsum, adapol; numba and torch for the default backend): {exc}")
    return adapter


def split_params(solver_params):
    """(adapter options, coqui-side options) from the impurity block. Pops ``ebimp`` and logs the other keys."""
    table = solver_params.pop("ebimp", None) or {}
    if not isinstance(table, dict):
        raise ValueError("[gw_edmft.edmft.impurity.ebimp] must be a table of ebimp options.")
    unknown = sorted(set(table) - ADAPTER_KEYS - COQUI_KEYS)
    if unknown:
        raise ValueError(f"[gw_edmft.edmft.impurity.ebimp]: unknown keys {unknown} (adapter keys: "
                         f"{sorted(ADAPTER_KEYS)}; coqui-side: {sorted(COQUI_KEYS)}).")
    if solver_params:
        _log(f"ebimp: ignoring impurity keys that are not ebimp options: {sorted(solver_params)}")
    adapter_params = {k: v for k, v in table.items() if k in ADAPTER_KEYS}
    coqui_params = {k: v for k, v in table.items() if k in COQUI_KEYS}
    backend = coqui_params.get("backend")
    if backend is not None and backend not in _BACKENDS:
        raise ValueError(f"ebimp.backend must be one of {_BACKENDS} (got {backend!r}).")
    return adapter_params, coqui_params


def _wait_for_root():
    """Non-root ranks wait for the root's solve without spinning on a core (the CC run uses the node's threads)."""
    if mpi.size == 1:
        return
    try:
        req = mpi.world.Ibarrier()
        while not req.Test():
            time.sleep(0.2)
    except AttributeError:
        mpi.barrier()


def _on_root(fn):
    """fn() on rank 0, result (or the exception text) broadcast to all ranks."""
    payload = None
    if mpi.is_master_node():
        try:
            payload = fn()
        except Exception as exc:     # broadcast the failure so that no rank waits forever
            payload = {"error": f"{type(exc).__name__}: {exc}"}
    _wait_for_root()
    payload = mpi.bcast(payload)
    if "error" in payload:
        raise RuntimeError(f"ebimp impurity solver: {payload['error']}")
    return payload


def _set_backend(backend):
    if backend is None:
        return None
    from ebimp.cc import terms
    previous, terms.BACKEND = terms.BACKEND, backend
    return previous


def _restore_backend(previous):
    if previous is not None:
        from ebimp.cc import terms
        terms.BACKEND = previous


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    if isinstance(x, (complex, np.complexfloating)):
        return [float(np.real(x)), float(np.imag(x))]
    if x is None or isinstance(x, str):
        return x
    return repr(x)


def _diagnostics(info, seconds):
    """JSON-safe summary of the adapter's ``ebimp`` entry (the Model object is reduced to its sizes and spectrum)."""
    info = dict(info)
    model = info.pop("model", None)
    out = {"seconds": seconds}
    if model is not None:
        bath = list(model.somap.bath)
        out["model"] = {"n_spin_orbitals": int(len(model.somap)), "n_bath_spin_orbitals": len(bath),
                        "n_modes": int(len(model.omega)), "omega": model.omega,
                        "bath_levels": np.real(np.diag(model.h)[bath])}
    out.update(info)
    return _jsonable(out)


def _arrays(res, gf_struct):
    """Numpy payload of the adapter result (broadcast-friendly)."""
    names = [name for name, _ in gf_struct]
    out = {"G": {b: np.array(res["G_iw"][b].data) for b in names},
           "Sigma": {b: np.array(res["Sigma_iw"][b].data) for b in names},
           "Sigma_infty": [np.array(s) for s in res["Sigma_infty"]],
           "occ": {b: np.array(v, dtype=float) for b, v in res["orbital_occupations"].items()},
           "average_order": float(np.real(res.get("average_order", 0.0))),
           "average_sign": float(np.real(res.get("average_sign", 1.0)))}
    for key in ("Chi_iw", "Pi_iw", "W_iw"):
        if key in res:
            out[key] = np.array(res[key].data)
    return out


def _spin_pairs(gf_struct):
    """[(up block index, down block index)]: the k-th up block with the k-th down block (equal sizes)."""
    up = [i for i, (name, _) in enumerate(gf_struct) if name.lower().startswith("up")]
    dn = [i for i, (name, _) in enumerate(gf_struct) if not name.lower().startswith("up")]
    if len(up) != len(dn) or any(gf_struct[a][1] != gf_struct[b][1] for a, b in zip(up, dn)):
        raise ValueError(f"spin_average: no up/down block pairing in {gf_struct}")
    return list(zip(up, dn))


def spin_average(payload, gf_struct):
    """In place: paramagnetic projection of the numpy payload (see ``spin_average`` in the module docstring).
    Returns the moment max|n_up - n_dn| before averaging."""
    names = [name for name, _ in gf_struct]
    moment = 0.0
    for a, b in _spin_pairs(gf_struct):
        na, nb = names[a], names[b]
        G = {n: payload["G"][n] for n in (na, nb)}
        sinf = {na: payload["Sigma_infty"][a], nb: payload["Sigma_infty"][b]}
        g0inv = [payload["Sigma"][n] + sinf[n][None] + np.linalg.inv(G[n]) for n in (na, nb)]
        g_avg = 0.5 * (G[na] + G[nb])
        sinf_avg = 0.5 * (sinf[na] + sinf[nb])
        sig_avg = 0.5 * (g0inv[0] + g0inv[1]) - np.linalg.inv(g_avg) - sinf_avg[None]
        occ_avg = 0.5 * (payload["occ"][na] + payload["occ"][nb])
        moment = max(moment, float(np.abs(payload["occ"][na] - payload["occ"][nb]).max()))
        for n, i in ((na, a), (nb, b)):
            payload["G"][n] = g_avg.copy()
            payload["Sigma"][n] = sig_avg.copy()
            payload["Sigma_infty"][i] = sinf_avg.copy()
            payload["occ"][n] = occ_avg.copy()
    return moment


def _sym(x):
    """Symmetric part in the last two (orbital) indices."""
    return 0.5 * (x + np.swapaxes(x, -1, -2))


def real_symmetrize(payload, gf_struct):
    """In place: (a, b)-symmetric part of the numpy payload (``real_symmetrize`` in the module docstring).
    Returns {"G": max|G_ab - G_ba|, "Sigma": max|Sigma_ab - Sigma_ba|} before symmetrization."""
    asym = {"G": 0.0, "Sigma": 0.0}
    for i, (name, _) in enumerate(gf_struct):
        G, S, sinf = payload["G"][name], payload["Sigma"][name], np.asarray(payload["Sigma_infty"][i])
        asym["G"] = max(asym["G"], float(np.abs(G - np.swapaxes(G, -1, -2)).max()))
        asym["Sigma"] = max(asym["Sigma"], float(np.abs(S - np.swapaxes(S, -1, -2)).max()))
        g0inv = S + sinf[None] + np.linalg.inv(G)
        g_sym, sinf_sym = _sym(G), _sym(sinf)
        payload["G"][name] = g_sym
        payload["Sigma"][name] = _sym(g0inv) - np.linalg.inv(g_sym) - sinf_sym[None]
        payload["Sigma_infty"][i] = sinf_sym
    for key in ("Chi_iw", "Pi_iw", "W_iw"):
        if key in payload:
            payload[key] = _sym(payload[key])
    return asym


def solve_ebimp_imp(delta_iw, h0, u_weiss_iw, h_int, **solver_params):
    """
    Solve one impurity problem with ebimp (CC, T = 0).

    Same containers as ``coqui.dmft.ctseg.solve_dynamic_imp``; the options are the ``ebimp`` table of
    ``solver_params`` (module docstring). Returns the keys the driver requires, on the input meshes: ``G_iw``,
    ``Sigma_iw`` (Sigma_infty subtracted), ``Sigma_infty`` (list of block matrices), ``Chi_iw`` / ``Pi_iw`` /
    ``W_iw`` ((norb, norb) on the bosonic mesh; zeros if ``compute_chi = false``), ``orbital_occupations``,
    ``average_order = 0``, ``average_sign = 1``, plus ``ebimp_diagnostics`` (JSON string).
    """
    params, cparams = split_params(solver_params)
    gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in delta_iw]
    count = _SOLVE_COUNT[0]
    _SOLVE_COUNT[0] += 1

    def run():
        adapter = _adapter()
        previous = _set_backend(cparams.get("backend"))
        t0 = time.time()
        try:
            res = adapter.solve_dynamic_imp(delta_iw, h0, u_weiss_iw, h_int, **params)
        finally:
            _restore_backend(previous)
        seconds = time.time() - t0
        payload = _arrays(res, gf_struct)
        diag = _diagnostics(res.get("ebimp", {}), seconds)
        if cparams.get("real_symmetrize", True):
            diag["real_symmetrize_asym"] = real_symmetrize(payload, gf_struct)
        if cparams.get("spin_average"):
            diag["spin_average_moment"] = spin_average(payload, gf_struct)
        payload["diagnostics"] = json.dumps(diag)
        if cparams.get("workdir"):
            os.makedirs(cparams["workdir"], exist_ok=True)
            with open(os.path.join(cparams["workdir"], f"ebimp_{count:03d}.diagnostics.json"), "w") as f:
                f.write(payload["diagnostics"])
        return payload

    payload = _on_root(run)
    diag = json.loads(payload["diagnostics"])
    _log(f"ebimp: N = {diag.get('nelec')}, E = {diag.get('energy')}, bath fit error {diag.get('fermion_fit_error')}, "
         f"boson fit error {diag.get('boson_fit_error')}, modes {diag.get('model', {}).get('n_modes')}, "
         f"bath spin-orbitals {diag.get('model', {}).get('n_bath_spin_orbitals')}, {diag.get('seconds', 0.0):.1f} s"
         + (f", spin-averaged (moment {diag['spin_average_moment']:.4f})" if "spin_average_moment" in diag else "")
         + (f", (a,b)-symmetrized (max asym G {diag['real_symmetrize_asym']['G']:.2e}, Sigma "
            f"{diag['real_symmetrize_asym']['Sigma']:.2e})" if "real_symmetrize_asym" in diag else ""))
    return _pack(payload, delta_iw, u_weiss_iw, gf_struct)


def _pack(payload, delta_iw, u_weiss_iw, gf_struct):
    G_iw, Sigma_iw = delta_iw.copy(), delta_iw.copy()
    for name, _ in gf_struct:
        G_iw[name].data[:] = payload["G"][name]
        Sigma_iw[name].data[:] = payload["Sigma"][name]
    out = {"G_iw": G_iw, "Sigma_iw": Sigma_iw, "Sigma_infty": payload["Sigma_infty"],
           "orbital_occupations": payload["occ"], "average_order": payload["average_order"],
           "average_sign": payload["average_sign"], "ebimp_diagnostics": payload["diagnostics"]}
    if u_weiss_iw is not None:
        bmesh = next(iter(u_weiss_iw))[1].mesh
        norb = sum(size for name, size in gf_struct if name.lower().startswith("up"))
        missing = [k for k in ("Chi_iw", "Pi_iw", "W_iw") if k not in payload]
        if missing:
            _log(f"ebimp: no density response (compute_chi = false): {missing} set to zero")
        for key in ("Chi_iw", "Pi_iw", "W_iw"):
            g = Gf(mesh=bmesh, target_shape=[norb, norb])
            g.data[:] = payload[key] if key in payload else 0.0
            out[key] = g
    return out


def solve_ebimp_density(delta_iw, h0, u_weiss_iw, h_int, **solver_params):
    """Orbital occupations only (``ebimp.edmft.adapter.solve_density_dynamic_u``: no chi), rank 0 + broadcast."""
    params, cparams = split_params(solver_params)

    def run():
        adapter = _adapter()
        previous = _set_backend(cparams.get("backend"))
        try:
            res = adapter.solve_density_dynamic_u(delta_iw, h0, u_weiss_iw, h_int, **params)
        finally:
            _restore_backend(previous)
        return {"occ": {b: np.array(v, dtype=float) for b, v in res["orbital_occupations"].items()}}

    return {"orbital_occupations": _on_root(run)["occ"]}


def compute_nelec_from_ebimp(gf_struct, h0_sab, delta_iw, u_weiss_iw, h_int, mu, **solver_params):
    """Impurity density at h0 - mu (the ebimp analogue of ``coqui.dmft.compute_nelec_from_solver``)."""
    from .triqs_utils import h0_operator
    h0_shifted = np.array([h - np.eye(h.shape[0]) * mu for h in h0_sab])
    h0_op = h0_operator(h0_shifted, gf_struct, force_real=True)
    occ = solve_ebimp_density(delta_iw, h0_op, u_weiss_iw, h_int, **solver_params)["orbital_occupations"]
    return float(sum(np.sum(v) for v in occ.values()))


def compute_mu_impurity_t0(nelec_target, compute_nelec_fcn, tolerance=0.1, mu0=0.0, step=0.2, mu_tol=1e-4,
                           max_evals=40):
    """
    mu_imp with |n(mu_imp) - target| < tolerance: bracket from mu0 in steps of ``step``, then bisect. Unlike
    ``coqui.dmft.compute_mu_impurity`` it also stops when the bracket is narrower than ``mu_tol`` (n(mu) of a T = 0
    solver jumps where the ground-state sector changes) and returns the bracket end closest to the target, and it
    stops after ``max_evals`` density evaluations. A density evaluation that finds no converged CC sector is redone
    at mu +- mu_tol, +- 2 mu_tol (the first that converges stands in for mu); if none converges, the bracketing step
    is halved (down to 4 mu_tol), and when no step converges, or a bisection midpoint does not, the solved point
    closest to the target is returned. Any point within ``tolerance`` is accepted as soon as it is found, also while
    bracketing. Returns (mu_imp, n(mu_imp)).
    """
    evals = [0]
    moved = {}                   # mu -> the nearby mu actually solved (see below)

    def solve_at(mu):
        evals[0] += 1
        if evals[0] > max_evals:
            raise RuntimeError(f"ebimp impurity mu search: more than {max_evals} density evaluations")
        return compute_nelec_fcn(mu=mu)

    def n_of(mu):
        # CC finds no converged sector at isolated mu (a degenerate reference where an impurity level crosses a bath
        # level; VO2 M2 dc start, 2026-12-18): solve at mu +- mu_tol, 2 mu_tol instead (n(mu) is piecewise constant)
        try:
            n = solve_at(mu)
        except RuntimeError as exc:
            if _NO_SECTOR not in str(exc):
                raise
            for k in (1, -1, 2, -2):
                mu_k = mu + k * mu_tol
                _log(f"  ebimp mu search: no converged sector at mu_imp = {mu:.6f} Ha; retrying at {mu_k:.6f}")
                try:
                    n = solve_at(mu_k)
                except RuntimeError as exc_k:
                    if _NO_SECTOR not in str(exc_k):
                        raise
                    continue
                moved[mu] = mu_k
                break
            else:
                raise
        _log(f"  ebimp mu search: mu_imp = {moved.get(mu, mu):.6f} Ha, n = {n:.6f} (target {nelec_target:.6f})")
        return n

    def done(mu, n):
        return moved.get(mu, mu), n

    failed = set()               # mu already found without a converged sector (not solved again)

    def try_n(mu):
        # None when no CC sector converges at mu or next to it (the caller then narrows its step or stops)
        if round(mu / mu_tol) in failed:
            return None
        try:
            return n_of(mu)
        except RuntimeError as exc:
            if _NO_SECTOR not in str(exc):
                raise
            failed.add(round(mu / mu_tol))
            return None

    def ok(n):
        return abs(n - nelec_target) < tolerance

    solved = []                  # (mu, n) of every density evaluation that converged

    def keep(mu, n):
        solved.append((mu, n))
        return n

    def closest(why):
        mu, n = min(solved, key=lambda t: abs(t[1] - nelec_target))
        _log(f"  ebimp mu search: {why}; target {nelec_target:.6f} not reachable within {tolerance}, keeping "
             f"mu_imp = {moved.get(mu, mu):.6f}, n = {n:.6f}")
        return done(mu, n)

    n0 = keep(mu0, n_of(mu0))    # nothing to fall back on yet: a failure here propagates
    if ok(n0):
        return done(mu0, n0)
    # bracket: step away from mu0 towards the target; accept any point within tolerance on the way; where no sector
    # converges (VO2 M2 cycle 8, 2026-12-19: a whole mu window), halve the step down to 4 mu_tol
    up = n0 < nelec_target
    s = step if up else -step
    mu_a, n_a = mu0, n0
    while True:
        mu_b = mu_a + s
        n_b = try_n(mu_b)
        if n_b is None:
            if abs(s) <= 4 * mu_tol:
                return closest(f"no converged sector beyond mu_imp = {moved.get(mu_a, mu_a):.6f} Ha")
            s *= 0.5
            continue
        keep(mu_b, n_b)
        if ok(n_b):
            return done(mu_b, n_b)
        if (n_b > nelec_target) == up:
            break
        mu_a, n_a = mu_b, n_b
    (mu1, n1), (mu2, n2) = sorted(((mu_a, n_a), (mu_b, n_b)))
    while mu2 - mu1 >= mu_tol:
        mid = 0.5 * (mu1 + mu2)
        n = try_n(mid)
        if n is None:
            return closest(f"no converged sector between mu_imp = {moved.get(mu1, mu1):.6f} and "
                           f"{moved.get(mu2, mu2):.6f} Ha")
        keep(mid, n)
        if ok(n):
            return done(mid, n)
        if n >= nelec_target:
            mu2, n2 = mid, n
        else:
            mu1, n1 = mid, n
    return closest(f"the density jumps from {n1:.6f} to {n2:.6f} within {mu2 - mu1:.2e} Ha (T = 0 sector change)")
    while mu2 - mu1 >= mu_tol:
        mid = 0.5 * (mu1 + mu2)
        n = n_of(mid)
        if abs(n - nelec_target) < tolerance:
            return done(mid, n)
        if n >= nelec_target:
            mu2, n2 = mid, n
        else:
            mu1, n1 = mid, n
    mu, n = (mu1, n1) if abs(n1 - nelec_target) <= abs(n2 - nelec_target) else (mu2, n2)
    _log(f"  ebimp mu search: the density jumps from {n1:.6f} to {n2:.6f} within {mu2 - mu1:.2e} Ha of "
         f"mu_imp = {moved.get(mu, mu):.6f} (T = 0 sector change); target {nelec_target:.6f} not reachable within "
         f"{tolerance}, keeping n = {n:.6f}")
    return done(mu, n)
