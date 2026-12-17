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

TRIQS-facing part of the C3L adapter: the same containers in and out as ``coqui.dmft.ctseg.solve_dynamic_imp``.
"""

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time

import numpy as np
import triqs.utility.mpi as mpi
from triqs.gfs import BlockGf, Gf
from triqs.operators.util.extractors import block_matrix_from_op, extract_U_dict2, dict_to_matrix

from . import c3l_core as core

_SOLVE_COUNT = {}
_IGNORED_KEYS = ("degenerate_blk", "verbosity")


def _log(msg):
    try:
        from coqui import app_log
        app_log(1, msg)
    except Exception:            # pragma: no cover - coqui logger unavailable
        print(msg, flush=True)


def _arrays_from_containers(delta_iw, h0, gf_struct):
    """beta, wn, delta (nw, 2, norb, norb), h0 (2, norb, norb) and the block layout of the TRIQS inputs."""
    norb, blocks = core.block_layout(gf_struct)
    mesh = delta_iw.mesh
    beta = float(mesh.beta)
    n_idx = np.array([iw.index for iw in mesh], dtype=np.int64)
    wn = (2 * n_idx + 1) * np.pi / beta
    delta = np.zeros((len(n_idx), 2, norb, norb), dtype=complex)
    h0_blk = block_matrix_from_op(h0, gf_struct)
    h0_arr = np.zeros((2, norb, norb), dtype=complex)
    for (name, _), (s, orbs), hb in zip(gf_struct, blocks, h0_blk):
        ix = np.ix_(orbs, orbs)
        delta[(slice(None), s) + ix] = delta_iw[name].data[:]
        h0_arr[(s,) + ix] = hb
    return beta, wn, delta, h0_arr, norb, blocks


def _color_order(blocks, norb):
    """Position in the color index c = s * norb + o of every TRIQS color (gf_struct order)."""
    return [s * norb + o for s, orbs in blocks for o in orbs]


def _dd_interaction(h_int, u_weiss_iw, gf_struct, norb, blocks, static_u):
    """Density-density terms + one-body self term from exactly what CT-SEG receives: the h_int operator and the
    retarded D0(inu) at inu = 0 taken as an instantaneous, non-normal-ordered density interaction."""
    perm = _color_order(blocks, norb)
    nc = 2 * norb
    U_hint = np.zeros((nc, nc))
    U_hint[np.ix_(perm, perm)] = np.real(dict_to_matrix(extract_U_dict2(h_int), gf_struct=gf_struct))
    D0 = np.zeros((nc, nc))
    d_dyn = 0.0
    if static_u == "u0":
        names = [name for name, _ in gf_struct]
        offs = np.cumsum([0] + [d for _, d in gf_struct])
        Dc = np.zeros((nc, nc))
        for i1, n1 in enumerate(names):
            for i2, n2 in enumerate(names):
                g = u_weiss_iw[n1, n2]
                idx = [iw.index for iw in g.mesh]
                if 0 not in idx:
                    raise ValueError("c3l: the bosonic mesh has no inu = 0 point")
                Dc[offs[i1]:offs[i1 + 1], offs[i2]:offs[i2 + 1]] = np.real(g.data[idx.index(0)])
                d_dyn = max(d_dyn, float(np.abs(g.data[:]).max()))
        D0[np.ix_(perm, perm)] = Dc
    pairs = U_hint + D0
    np.fill_diagonal(pairs, 0.0)
    h_self = np.zeros((2, norb, norb), dtype=complex)
    for s in (0, 1):
        for o in range(norb):
            h_self[s, o, o] = 0.5 * D0[s * norb + o, s * norb + o]
    return core.dd_terms(pairs, norb), h_self, float(np.abs(np.diag(U_hint)).max()), d_dyn


def _full_interaction(c3l_inputs, static_u):
    if c3l_inputs is None or c3l_inputs.get("Vloc") is None:
        raise ValueError("c3l.interaction = \"full\" needs the 4-index Vloc from the driver (c3l_inputs['Vloc']).")
    V = np.asarray(c3l_inputs["Vloc"])
    u0 = np.zeros_like(V)
    if static_u == "u0" and c3l_inputs.get("u_weiss_iw") is not None:
        u0 = np.asarray(c3l_inputs["u_weiss_iw"])[0]
    terms = core.full_terms(V + u0, force_real=True)
    return terms, core.self_term_full(u0, force_real=True), float(np.abs(u0).max())


def _occupation_guess(params, c3l_inputs, norb):
    guess = params["hf_guess"]
    dm = None if c3l_inputs is None else c3l_inputs.get("dm")
    if isinstance(guess, (list, tuple, np.ndarray)):
        return np.asarray(guess, dtype=float)
    if guess == "half":
        return np.full(2 * norb, 0.5)
    if guess == "noninteracting":
        return None
    if guess in ("auto", "lattice") and dm is not None:
        dm = np.asarray(dm)
        return np.array([np.real(dm[s][o, o]) for o in range(norb) for s in (0, 1)])
    if guess == "lattice":
        raise ValueError("c3l.hf_guess = \"lattice\" but the driver passed no local density matrix")
    return None


def _c3l_importable():
    return importlib.util.find_spec("c3l") is not None and importlib.util.find_spec("c3l.matsubara") is not None


def _run(prob, params, tag, workdir, amplitudes):
    """Run C3L on one problem in-process or in the C3L interpreter. Returns (raw, record)."""
    launcher = params["launcher"]
    if launcher == "auto":
        launcher = "inprocess" if _c3l_importable() else "subprocess"
    if launcher == "inprocess":
        from . import c3l_runner
        try:
            raw, rec = c3l_runner.run_c3l(prob, log=_log, amplitudes=amplitudes)
        except c3l_runner.C3LNotConverged as exc:
            raise RuntimeError(f"C3L impurity solver did not converge: {exc}") from exc
        rec["launcher"] = "inprocess"
        return raw, rec
    python = params["python"] or os.environ.get("COQUI_C3L_PYTHON")
    if not python:
        raise RuntimeError("C3L is not importable in this interpreter: set c3l.python (or the environment variable "
                           "COQUI_C3L_PYTHON) to the python of the C3L environment.")
    prob_path = os.path.join(workdir, f"{tag}.problem.npz")
    out_path = os.path.join(workdir, f"{tag}.result.npz")
    log_path = os.path.join(workdir, f"{tag}.log")
    core.save_problem(prob_path, prob)
    if os.path.exists(out_path):
        os.remove(out_path)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        env.pop(key, None)          # the CoQui/TRIQS interpreter's paths would shadow the C3L environment
    env["PYTHONNOUSERSITE"] = "1"
    env.update({str(k): str(v) for k, v in params["env"].items()})
    init_path = os.path.join(workdir, f"{tag}.init.npz")
    if amplitudes is not None:
        np.savez(init_path, amplitudes=amplitudes)
        env["COQUI_C3L_INIT_AMPLITUDES"] = init_path
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c3l_runner.py")
    cmd = shlex.split(params["command_prefix"] or "") + [python, runner, prob_path, out_path]
    _log(f"C3L: running {' '.join(cmd)} (log {log_path})")
    t = time.time()
    with open(log_path, "w") as flog:
        rc = subprocess.call(cmd, stdout=flog, stderr=subprocess.STDOUT, env=env, cwd=workdir)
    rec = {}
    if os.path.exists(out_path):
        with np.load(out_path, allow_pickle=False) as z:
            rec = json.loads(str(z["__record__"]))
            raw = {k: z[k] for k in z.files if k != "__record__"}
    if rc != 0 or rec.get("status") != "ok":
        tail = ""
        if os.path.exists(log_path):
            with open(log_path) as f:
                tail = "".join(f.readlines()[-25:])
        msg = rec.get("message", f"exit code {rc}")
        raise RuntimeError(f"C3L impurity solver failed ({msg}). Last lines of {log_path}:\n{tail}")
    rec["launcher"] = "subprocess"
    rec["wall_seconds"] = time.time() - t
    return raw, rec


def _wait_for_root():
    """Non-root ranks wait for the root's solve without spinning on a core (the C3L run may share the node)."""
    if mpi.size == 1:
        return
    try:
        req = mpi.world.Ibarrier()
        while not req.Test():
            time.sleep(0.2)
    except AttributeError:
        mpi.barrier()


def solve_c3l_imp(delta_iw, h0, u_weiss_iw, h_int, *, c3l_inputs=None, **solver_params):
    """
    Solve one impurity problem with C3L (CCSD + EOM on a Lindblad pseudomode bath, T = 0).

    Same containers as ``coqui.dmft.ctseg.solve_dynamic_imp``: ``delta_iw`` (BlockGf on the fermionic DLR mesh),
    ``h0`` (one-body operator, full within each gf_struct block), ``u_weiss_iw`` (Block2Gf of the retarded
    density-density interaction on the bosonic DLR mesh), ``h_int`` (density-density operator). ``c3l_inputs``
    (from the driver) carries what the containers lose: ``Vloc`` and ``u_weiss_iw`` as 4-index product-basis arrays
    (``interaction = "full"``), the local density matrix ``dm`` (HF start) and a ``name``.
    The solver options are the ``c3l`` table of ``solver_params`` (see ``coqui.dmft.c3l``).

    Returns the keys the driver requires, on the input meshes: ``G_iw``, ``Sigma_iw`` (dynamic part, as CT-SEG),
    ``Sigma_infty`` (list of block matrices), ``Pi_iw`` / ``W_iw`` / ``Chi_iw`` (zeros, shape (norb, norb), bosonic
    mesh), ``orbital_occupations``, ``average_order = 0``, ``average_sign = 1``, plus ``c3l_diagnostics`` (json).
    """
    params = core.resolve_params(solver_params.pop("c3l", None))
    for key in _IGNORED_KEYS:
        solver_params.pop(key, None)
    if solver_params:
        _log(f"C3L: ignoring impurity keys that are not C3L options: {sorted(solver_params)}")
    gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in delta_iw]
    name = (c3l_inputs or {}).get("name", "imp")
    count = _SOLVE_COUNT.get(name, 0)
    _SOLVE_COUNT[name] = count + 1
    tag = f"{name}_{count:03d}"

    payload = None
    if mpi.is_master_node():
        try:
            payload = _solve_on_root(delta_iw, h0, u_weiss_iw, h_int, c3l_inputs, params, gf_struct, name, tag)
        except Exception as exc:     # broadcast the failure so that no rank waits forever
            payload = {"error": f"{type(exc).__name__}: {exc}"}
    _wait_for_root()
    payload = mpi.bcast(payload)
    if "error" in payload:
        raise RuntimeError(f"C3L impurity solver ({tag}): {payload['error']}")
    return _pack_results(payload, delta_iw, u_weiss_iw, gf_struct)


def _solve_on_root(delta_iw, h0, u_weiss_iw, h_int, c3l_inputs, params, gf_struct, name, tag):
    beta, wn, delta, h0_arr, norb, blocks = _arrays_from_containers(delta_iw, h0, gf_struct)
    if params["interaction"] == "density_density":
        terms, h_self, diag_hint, d_ret = _dd_interaction(h_int, u_weiss_iw, gf_struct, norb, blocks,
                                                          params["static_u"])
        if diag_hint > 1e-12:
            raise ValueError(f"c3l: h_int has a same-color density term ({diag_hint:.3e} Ha)")
    else:
        terms, h_self, d_ret = _full_interaction(c3l_inputs, params["static_u"])
    if params["static_u"] == "u0" and d_ret > 0.0:
        _log(f"C3L: static interaction U(inu = 0) = V + D(0) (max |D(inu)| = {d_ret:.4e} Ha; the retarded part "
             f"enters at its inu = 0 value, with the one-body self term 1/2 D(0))")
    elif d_ret > 0.0:
        _log(f"C3L: static_u = \"vloc\": the retarded interaction (max |D| = {d_ret:.4e} Ha) is dropped")
    e_max = params["bath_e_max"] or float(getattr(delta_iw.mesh, "w_max", 0.0)) or float(np.abs(wn).max())
    workdir = os.path.abspath(params["workdir"])
    os.makedirs(workdir, exist_ok=True)
    t0 = time.time()
    prob = core.build_problem(beta=beta, wn=wn, h0=h0_arr, delta=delta, blocks=blocks, terms=terms, h_self=h_self,
                              params=params, e_max=e_max, occ_guess=_occupation_guess(params, c3l_inputs, norb),
                              log=_log)
    fit_seconds = time.time() - t0
    amp_path = os.path.join(workdir, f"{name}.amplitudes.npz")
    amplitudes = None
    if params["warm_start"] and os.path.exists(amp_path):
        amplitudes = np.load(amp_path)["amplitudes"]
    raw, rec = _run(prob, params, tag, workdir, amplitudes)
    if params["warm_start"] and "amplitudes" in raw:
        np.savez(amp_path, amplitudes=raw["amplitudes"])
    res = core.postprocess(prob, raw, sigma_infty=params["sigma_infty"])
    diag = dict(res["diagnostics"], tag=tag, bath=prob["bath"], bath_occupation=prob["bath_occupation"],
                bath_reference=prob["bath_reference"], bath_fallback=prob.get("bath_fallback"), c3l=rec,
                bath_fit_seconds=fit_seconds,
                spin_mode=prob["spin_mode"], spin_average=prob["spin_average"], interaction=params["interaction"],
                static_u=params["static_u"])
    with open(os.path.join(workdir, f"{tag}.diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=1, default=core._json_default)
    d = res["diagnostics"]
    _log(f"C3L {tag}: occupations up {np.round(d['occupations_up'], 5).tolist()} down "
         f"{np.round(d['occupations_down'], 5).tolist()}, |Sigma_inf(hf) - Sigma_inf(tail)| = "
         f"{d['sigma_infty_hf_minus_tail']:.2e} Ha, max |Delta_PM - Delta| = {d['delta_pm_err_max']:.2e} Ha "
         f"(low w: {d['delta_pm_err_low_max']:.2e}), |G_PM - G| = {d['g_pm_minus_g_max']:.2e}"
         + (f"; spin-averaged (moment {d['spin_average_moment']:.4f}, polarized occupations up "
            f"{np.round(d['occupations_up_polarized'], 5).tolist()} down "
            f"{np.round(d['occupations_down_polarized'], 5).tolist()})" if "spin_average_moment" in d else ""))
    return {"G": res["G"], "Sigma_dyn": res["Sigma_dyn"], "Sigma_infty": res["Sigma_infty"],
            "occupations": res["occupations"], "blocks": blocks, "norb": norb,
            "diagnostics": json.dumps(diag, default=core._json_default)}


def _pack_results(payload, delta_iw, u_weiss_iw, gf_struct):
    blocks, norb = payload["blocks"], payload["norb"]
    G_iw = BlockGf(mesh=delta_iw.mesh, gf_struct=gf_struct)
    Sigma_iw = BlockGf(mesh=delta_iw.mesh, gf_struct=gf_struct)
    sigma_infty, occupations = [], {}
    for (name, _), (s, orbs) in zip(gf_struct, blocks):
        ix = np.ix_(range(payload["G"].shape[0]), orbs, orbs)
        G_iw[name].data[:] = payload["G"][:, s][ix]
        Sigma_iw[name].data[:] = payload["Sigma_dyn"][:, s][ix]
        si = payload["Sigma_infty"][s][np.ix_(orbs, orbs)]
        sigma_infty.append(si.real.copy() if np.abs(si.imag).max() < 1e-10 else si.copy())
        occupations[name] = np.real(payload["occupations"][s][list(orbs)]).copy()
    mesh_b = next(iter(u_weiss_iw))[1].mesh
    Pi_iw = Gf(mesh=mesh_b, target_shape=(norb, norb))
    Pi_iw.zero()
    return {
        "G_iw": G_iw, "Sigma_iw": Sigma_iw, "Sigma_infty": sigma_infty,
        "Pi_iw": Pi_iw, "W_iw": Pi_iw.copy(), "Chi_iw": Pi_iw.copy(),
        "orbital_occupations": occupations, "average_order": 0.0, "average_sign": 1.0,
        "c3l_diagnostics": payload["diagnostics"],
    }
