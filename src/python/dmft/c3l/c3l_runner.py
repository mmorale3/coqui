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

C3L side of the adapter: Hartree-Fock reference, CCSD steady state and the EOM response on the Matsubara points of
one impurity problem written by ``c3l_core.build_problem``.

Runs in the interpreter where the C3L library (``import c3l``) lives. It needs only numpy, jax and C3L -- not coqui or
TRIQS -- so it can be executed as a script by another python:

    python c3l_runner.py problem.npz result.npz

The result file holds the raw C3L output (green, self_energy, noninteracting, hybridization on the impurity sites,
the impurity density matrix) and a json record. Exit code 0 = converged, 2 = C3L did not converge (the record says
where), 1 = any other error.
"""

import json
import os
import sys
import time

import numpy as np

try:
    from . import c3l_core as core
except ImportError:          # executed as a script: c3l_core.py sits next to this file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import c3l_core as core


class C3LNotConverged(RuntimeError):
    pass


def run_c3l(prob, log=print, amplitudes=None):
    """Solve one problem dict. Returns (raw dict of arrays, record dict)."""
    t_start = time.time()
    opts = prob["runner"]
    platform = None if opts["platform"] == "numpy" else opts["platform"]
    if platform is not None:
        import jax
        jax.config.update("jax_enable_x64", True)
    from c3l import FermionicLindbladModel
    from c3l.interactions import SparseTwoBodyInteraction
    from c3l.gaussian_mean_field import solve_ghf
    from c3l.quadratic_ness import finite_pm_covariance
    from c3l.models import spin_lift, homotopy_model
    from c3l.ci.reference import full_hartree_fock_reference
    from c3l.cc.factorized import factorized_cc_problem
    from c3l.cc.component_tensor import (ComponentStaticProblem, ComponentEOMProblem, component_eom_context,
                                         component_eom_sources, component_static_residual)
    from c3l.cc.newton_krylov import NewtonKrylovPolicy
    from c3l.cc.observables import factorized_ccsd_covariance
    from c3l.cc.eom import eom_ccsd_problem
    from c3l.matsubara import matsubara_grid, component_matsubara_green, matsubara_self_energy

    rec = {"platform": opts["platform"], "rank": opts["rank"], "spin_mode": prob["spin_mode"]}
    norb = int(prob["norb"])
    spin_mode = str(prob["spin_mode"])
    E, loss, gain = prob["E"], prob["gamma_loss"], prob["gamma_gain"]
    n_sites = E.shape[0]
    n_so = 2 * n_sites if spin_mode == "spin" else n_sites
    n_imp_sites = norb if spin_mode == "spin" else 2 * norb
    terms = tuple((int(P), int(Q), int(R), int(S), complex(c))
                  for (P, Q, R, S), c in zip(prob["terms_idx"], prob["terms_coef"]))
    inter = SparseTwoBodyInteraction(n_so, terms)
    model = FermionicLindbladModel(E, loss, gain, U=0.0, impurity_site=0, units="Hartree",
                                   interaction_sites=tuple(range(n_imp_sites)), two_body_interaction=inter,
                                   symmetry=spin_mode)
    rec.update(n_sites=int(n_sites), n_spin_orbitals=int(n_so), n_terms=len(inter.terms))
    log(f"C3L model: {n_sites} sites ({n_sites - n_imp_sites} pseudomodes), {len(inter.terms)} two-body terms, "
        f"symmetry {spin_mode}")

    # ---- Hartree-Fock reference: restricted (spin mode) or unrestricted (charge mode) GHF started from the covariance
    # of h + Sigma_HF[guess]. bath_occupation = "ground_state" passes the full impurity density matrix of its
    # discrete-bath HF (dm_guess): then the start is that HF ground state itself (the fixed point of the GHF).
    idx, coef = prob["terms_idx"], prob["terms_coef"]
    occ_guess = np.asarray(prob["occ_guess"], dtype=float)
    dm_guess = prob.get("dm_guess")

    def guess_covariance(occ):
        Eg = np.array(E, copy=True)
        if occ is not None and len(coef):
            dm = np.asarray(occ, dtype=complex) if np.ndim(occ) == 2 else np.diag(occ.astype(complex))
            F = core.hf_potential(idx, coef, dm)
            if spin_mode == "spin":
                Eg[:norb, :norb] += 0.5 * (F[0::2, 0::2] + F[1::2, 1::2])
            else:
                Eg[:n_imp_sites, :n_imp_sites] += F
        cov0, _ = finite_pm_covariance(Eg, loss, gain)
        return spin_lift(cov0) if spin_mode == "spin" else cov0

    starts = []
    if dm_guess is not None:
        starts.append(("reference", np.asarray(dm_guess, dtype=complex)))
    if occ_guess.min() >= 0.0:
        starts.append(("guess", occ_guess))
    starts += [("noninteracting", None), ("half", np.full(2 * norb, 0.5))]
    hf = None
    rec["hf_attempts"] = []
    for label, occ in starts:
        t = time.time()
        res = solve_ghf(model.physical_E, model.interaction, model.physical_gamma_loss, model.physical_gamma_gain,
                        gamma0=guess_covariance(occ), tolerance=5e-13, max_iterations=int(opts["hf_max_iter"]),
                        damping=float(opts["hf_damping"]), restricted=(spin_mode == "spin"),
                        terminal_least_squares=(spin_mode == "spin"))   # C3L: refinement needs spin restriction
        ok = (res.self_consistency_residual <= float(opts["hf_tol"]) and res.lyapunov_residual <= 1e-10
              and res.physicality_defect <= 1e-10)
        att = dict(start=label, converged=bool(res.converged), accepted=bool(ok), iterations=len(res.iterations),
                   scf_residual=float(res.self_consistency_residual), lyapunov=float(res.lyapunov_residual),
                   physicality=float(res.physicality_defect), seconds=time.time() - t)
        rec["hf_attempts"].append(att)
        log(f"C3L HF ({label} start): {att}")
        if ok:
            hf = res
            break
    if hf is None:
        raise C3LNotConverged("Hartree-Fock reference did not converge from any start: " + json.dumps(rec["hf_attempts"]))
    hf_occ = np.real(np.diag(hf.gamma))[:2 * norb] if spin_mode == "spin" else np.real(np.diag(hf.gamma))[:n_imp_sites]
    rec["hf_occupations"] = hf_occ.tolist()

    # ---- CCSD steady state (optionally along a frozen-reference interaction ramp)
    policy = NewtonKrylovPolicy(tolerance=float(opts["newton_tol"]), maximum_newton_iterations=int(opts["newton_max"]),
                                gmres_restart=int(opts["gmres_restart"]),
                                gmres_maximum_restart_cycles=int(opts["gmres_cycles"]), maximum_line_search_steps=16,
                                minimum_gmres_relative_tolerance=1e-8, maximum_gmres_relative_tolerance=0.5,
                                initial_gmres_relative_tolerance=0.1, forcing_strategy="eisenstat_walker")
    nodes = [float(s) for s in opts["homotopy"]]
    if len(nodes) > 1 and spin_mode != "spin":
        raise ValueError("c3l.homotopy is implemented for the spin mode only")
    template = full_hartree_fock_reference(model, hf.fock, hf.gamma)
    amps = None if amplitudes is None else np.asarray(amplitudes, dtype=np.complex128)
    rec["static_nodes"] = []
    static = reference = None
    for sval in nodes:
        node_model = model if sval == 1.0 else homotopy_model(model, template.E_up, sval)
        reference = full_hartree_fock_reference(node_model, hf.fock, hf.gamma)
        t = time.time()
        cc = factorized_cc_problem(node_model, "CCSD", build_next_rank_masks=False, reference=reference)
        static = ComponentStaticProblem.compile(cc)
        compile_s = time.time() - t
        if amps is not None and amps.shape != (static.oracle.num_amplitudes,):
            log(f"C3L: initial amplitudes have shape {amps.shape}, need ({static.oracle.num_amplitudes},): ignored")
            amps = None

        def cb(it, a, r, _s=sval):
            log(f"C3L CCSD s={_s:g} Newton {it}: residual {r:.3e} ({time.time() - t_start:.0f} s)")

        t = time.time()
        if platform is None:
            from c3l.cc.component_solver import solve_component_ccsd
            sol = solve_component_ccsd(static, amps, policy=policy, accepted_step_callback=cb)
        else:
            from c3l.cc.component_jax import solve_component_ccsd_jax
            sol = solve_component_ccsd_jax(static, amps, policy=policy, platform=platform,
                                           production=(platform == "gpu"), accepted_step_callback=cb)
        node = dict(s=sval, converged=bool(sol.converged), residual=float(sol.packed_residual_norm),
                    iterations=int(sol.iterations), seconds=time.time() - t, compile_seconds=compile_s,
                    num_amplitudes=int(static.oracle.num_amplitudes))
        rec["static_nodes"].append(node)
        log(f"C3L CCSD s={sval:g}: {node}")
        if not sol.converged:
            raise C3LNotConverged(f"static CCSD did not converge at s = {sval} "
                                  f"(residual {sol.packed_residual_norm:.3e}, tolerance {opts['newton_tol']})")
        amps = np.asarray(sol.amplitudes, dtype=np.complex128)
    retained = component_static_residual(static, amps).retained
    rec["static_residual"] = float(np.linalg.norm(static.oracle.tilde.pack(retained, check=False)))
    cov = np.asarray(factorized_ccsd_covariance(reference, static.oracle.cluster_basis, amps))
    if spin_mode == "spin":
        cov_imp = cov[:2 * norb, :2 * norb]
    else:
        cov_imp = cov[:n_imp_sites, :n_imp_sites]
    rec["ccsd_occupations"] = np.real(np.diag(cov_imp)).tolist()

    # ---- EOM response on the Matsubara points (one Krylov space per source and channel for all shifts)
    t = time.time()
    grid = matsubara_grid(float(prob["beta"]), indices=np.asarray(prob["n_indices"], dtype=np.int64))
    if not np.allclose(grid.omega_n, prob["wn"], rtol=1e-10, atol=1e-14):
        raise ValueError("C3L Matsubara grid does not reproduce the input frequencies")
    eom = eom_ccsd_problem(static.oracle, response_spin=0, build_next_rank_masks=False)
    context = component_eom_context(ComponentEOMProblem.compile(eom, static, charge=1), amps)
    sites = tuple(range(n_imp_sites))
    sources = tuple(component_eom_sources(context, site=site) for site in sites)
    if opts["rank"] == "S13":
        if platform is None:
            from c3l.cc.component_response import ComponentSigmaOperator
            operator = ComponentSigmaOperator(context)
        else:
            from c3l.cc.component_jax import JaxRetainedEOMOperator
            operator = JaxRetainedEOMOperator.from_cpu(context, platform=platform, production=(platform == "gpu"))
    else:
        from c3l.cc.s135_full import CompiledFullS135Action, FullS135ResponseOperator
        operator = FullS135ResponseOperator(CompiledFullS135Action(context))
        if platform is not None:
            from c3l.cc.s135_jax import JaxFullS135ResponseOperator
            operator = JaxFullS135ResponseOperator.from_cpu(operator, platform=platform,
                                                            production=(platform == "gpu"))
    dim = int(getattr(operator, "dimension", -1))
    krylov = int(opts["krylov_max"]) if dim <= 0 else max(16, min(dim, int(opts["krylov_max"])))
    rec.update(response_dimension=dim, krylov_dimension=krylov, eom_setup_seconds=time.time() - t)
    log(f"C3L EOM {opts['rank']}: response dimension {dim}, Krylov dimension {krylov}")
    t = time.time()
    resp = component_matsubara_green(operator, sources, grid, maximum_krylov_dimension=krylov,
                                     residual_tolerance=float(opts["arnoldi_tol"]),
                                     minimum_krylov_dimension=min(16, krylov))
    rec["arnoldi_seconds"] = time.time() - t
    rec["arnoldi_max_relative_residual"] = float(resp.max_relative_residual)
    terms_ = matsubara_self_energy(model, grid, resp.green, sites=sites)
    rec["conditioning_limited"] = int(np.sum(terms_.conditioning_limited))
    rec["total_seconds"] = time.time() - t_start
    log(f"C3L Arnoldi: max relative residual {rec['arnoldi_max_relative_residual']:.2e} "
        f"({rec['arnoldi_seconds']:.1f} s); total {rec['total_seconds']:.1f} s")
    if not rec["arnoldi_max_relative_residual"] <= float(opts["arnoldi_accept"]):
        raise C3LNotConverged(f"Arnoldi relative residual {rec['arnoldi_max_relative_residual']:.3e} > "
                              f"arnoldi_accept = {opts['arnoldi_accept']} (Krylov dimension {krylov} of {dim}); "
                              f"raise c3l.krylov_max")
    raw = {
        "green": np.asarray(resp.green), "self_energy": np.asarray(terms_.self_energy),
        "noninteracting": np.asarray(terms_.noninteracting), "hybridization": np.asarray(terms_.hybridization),
        "one_body": np.asarray(terms_.one_body), "cov_imp": cov_imp, "amplitudes": amps,
    }
    return raw, rec


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 1
    prob = core.load_problem(argv[1])
    out = argv[2]
    log = lambda msg: print(msg, flush=True)
    init = None
    if os.environ.get("COQUI_C3L_INIT_AMPLITUDES"):
        path = os.environ["COQUI_C3L_INIT_AMPLITUDES"]
        if os.path.isfile(path):
            init = np.load(path)["amplitudes"]
    try:
        raw, rec = run_c3l(prob, log=log, amplitudes=init)
    except C3LNotConverged as exc:
        np.savez(out, __record__=np.array(json.dumps({"status": "not_converged", "message": str(exc)})))
        log(f"C3L NOT CONVERGED: {exc}")
        return 2
    rec["status"] = "ok"
    np.savez(out, __record__=np.array(json.dumps(rec, default=core._json_default)), **raw)
    log("C3L_RUNNER_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
