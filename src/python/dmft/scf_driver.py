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
from functools import partial
import numpy as np
from h5 import HDFArchive

import triqs_modest as modest

import coqui
from coqui.utils.imag_axes_ft import IAFT
import coqui.dmft as coqui_dmft
from coqui.dmft.io import convert_gw_edmft_params, _normalize_solver_params_list
# Diagnostics of the outer_loop="option2" cycle. Imported by module path, like
# coqui.dmft.io above -- outer_loop.py is numpy-only and pulls in nothing from this
# package.
import coqui.dmft.outer_loop as outer_loop_diag

Hartree_eV = 27.211386245988


def run_gw_edmft(h_int, embedding, inner_loop_alg=1, *, proj_info=None, params: dict):
    """
    Run the GW+EDMFT self-consistency workflow.

    Parameters are passed as a dictionary via ``params``.  

    Parameters
    ----------
    h_int : ThcCoulomb
        Coulomb interaction object for the full system, used in GW and
        downfolding/upfolding steps. Obtained from ``make_thc_coulomb``.
    embedding : triqs_modest.embedding
        Embedding object from TRIQS/ModEST
        (https://github.com/TRIQS/modest) defining mappings between local MLWF
        orbitals and impurity subspaces.
    inner_loop_alg : int, optional
        EDMFT inner-loop mode.

        - ``1``: recompute ``G_loc`` and ``W_loc`` each EDMFT iteration.
        - ``2``: keep ``G_loc`` and ``W_loc`` fixed inside one EDMFT inner loop.

        Default is ``1``.
    proj_info : dict, optional
        Projector metadata for the correlated subspace. If ``None``,
        ``wannier_file`` must be provided in ``params``.
    params : dict
        GW+EDMFT control parameter dictionary.

        Required top-level keys
        ~~~~~~~~~~~~~~~~~~~~~~~
            - ``niter`` (int): total number of outer GW+EDMFT cycles. Must be a positive integer.
            - ``edmft`` (dict): EDMFT subsection containing impurity controls.
            - ``edmft.impurity`` (dict or list[dict]): impurity solver parameter set(s).
            - ``wannier_file`` (str), only when ``proj_info is None``:
                Wannier90 HDF5 file used to build projectors.

        Optional top-level keys and defaults
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            - ``lattice_solver`` (``"gw"``, ``"qpgw"``; default ``"gw"``): solver used
                for the lattice stage.

                - ``"gw"``: ``coqui.run_gw`` is called ``gw_iter_per_loop`` times
                    inside every GW+EDMFT cycle.
                - ``"qpgw"``: a qpGW+BSE lattice stage producing a quasiparticle
                    effective Hamiltonian. With ``outer_loop="option1"`` (default) the
                    effective Hamiltonian is **frozen**: ``coqui.run_qpgw`` runs
                    **once**, before the outer loop, with ``projector_info`` and the
                    current ``local_polarizabilities = dmft_state.local_pi_w``
                    attached; every subsequent outer cycle is EDMFT-only and the GW
                    stage is skipped (the freeze is logged each cycle).
                    ``gw_iter_per_loop`` is ignored and ``edmft_iter_per_loop`` must
                    be ``>= 1``. ``outer_loop="option2"`` moves the qpGW stage inside
                    the cycle instead.

                    **Where the fermionic double counting is set.** Not by a downfold
                    knob: this workflow never calls ``coqui.downfold_1e``, so the
                    ``qp_selfenergy`` / ``dc_type`` parameters of the C++ QP-downfold
                    route (``MBPT_drivers.cpp`` ``downfolding_1e`` /
                    ``embed_t::downfolding``) are inert here and are deliberately not
                    set. The DC is built in python by
                    :func:`coqui.dmft.weiss.solve_gw_dc`:
                    ``Σ_dc = −G_loc·W_loc(τ)`` with the **full dynamical** ``W_loc``,
                    and ``Vhf_dc = eval_hf_dc(dm, V, U(0)+V)`` (Hartree at ``U(0)+V``,
                    exchange at ``V``). This is the local GW self-energy of the
                    impurity, and it is the unique choice under which the DC cancels
                    the impurity self-energy exactly in the clean limit (a "GW
                    impurity" solved by ``solve_gw_dc`` itself). The static-U
                    ``dc_type="gw"`` level applies only to the C++ ``downfold_1e``
                    route (one-shot / model workflows).
            - ``outer_loop`` (``"option1"``, ``"option2"``; default ``"option1"``;
                requires ``lattice_solver="qpgw"``): which outer loop to run.

                - ``"option1"``: the frozen-H_eff stage described above.
                - ``"option2"``: H_eff is **re-derived every outer cycle** from
                    ``Sigma^GW[G_latt, W_corr]`` via the mode-A quasiparticle map. The
                    qpGW+BSE stage moves INSIDE the cycle, with ``restart=True``,
                    ``local_polarizabilities = dmft_state.local_pi_w`` and
                    ``greens_func_source="embed"`` pointing at the previous cycle's
                    upfolded lattice G -- the C++ re-QP-ization step, in which iteration 1
                    of the qp loop consumes that G (and its density matrix) instead of the
                    restart-H_eff's analytic one. The first cycle of a fresh run has no
                    ``embed`` group and falls back to the frozen-stage behaviour (no
                    injection). Outer H_eff damping IS the qp loop's own ``iter_alg``
                    mixing against the checkpointed H_eff (a conservative
                    ``mixing ~ 0.3`` is advisable near a transition, and is the
                    workflow default). Each cycle also emits the Mott-feedback-chain
                    log block and stores its trail under ``q5_outer_loop`` in the impurity
                    checkpoint.
            - ``outer_qpgw_niter`` (int, default ``1``; ``outer_loop="option2"`` only):
                qp iterations of the per-cycle lattice stage. ``1`` is a single re-QP
                step per cycle -- the outer loop supplies the outer iteration.
            - ``qpgw`` (dict, only used when ``lattice_solver="qpgw"``): knobs forwarded
                verbatim to :func:`coqui.run_qpgw` (``qp_map``, ``off_diag_mode``,
                ``eta``, ``Nfit``, the ``qp_modea_*`` family, and the BSE/ladder
                ``pol_vertex_*`` family). ``outdir``, ``prefix``, ``restart``,
                ``screen_type``, ``div_treatment``, ``iter_alg`` and ``niter`` (=10;
                the frozen stage must reach its own qp fixed point) are
                filled in from the top-level settings and may be overridden here.
            - ``gw_iter_per_loop`` (int, default ``1``): number of GW updates per
                GW+EDMFT cycle. Ignored when ``lattice_solver="qpgw"``.
            - ``edmft_iter_per_loop`` (int, default ``1``): number of EDMFT updates
                per GW+EDMFT cycle.
            - ``outdir`` (str, default ``"./"``): output/checkpoint directory.
            - ``prefix`` (str, default ``"coqui"``): checkpoint file prefix.
            - ``restart`` (bool, default ``True``; ``False`` is not implemented):
                continue from an existing GW checkpoint.
            - ``screen_type`` (``"rpa"``, ``"gw_edmft"``; default ``"gw_edmft"``): 
                screening prescription for the lattice irreducible polarization. 
            - ``div_treatment`` (str, default ``"gygi"``): treatment for the
                ``q -> 0`` divergence.
            - ``corr_only`` (bool, default ``True``): embmeding dynamic part of 
                the self-energy only. 

        ``iter_alg`` section (optional): Iterative controls for GW and EDMFT inner loops.
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        ``iter_alg`` defaults to ``{"alg": "damping", "mixing": 0.3}``.
        Currently, only ``alg="damping"`` is supported for GW+EDMFT.

            - ``mixing`` (float, default ``0.3``): fallback damping value.
            - ``gw_mixing`` (float, default ``mixing``): GW-specific damping.
            - ``edmft_mixing`` (float, default ``mixing``): EDMFT-specific damping.
            - ``edmft_mix_in_first_iter`` (bool, default ``True``): whether to mix 
                the EDMFT solution in the first iteration.

        ``edmft`` section
        ~~~~~~~~~~~~~~~~~
            - ``chkpt_h5`` (str, default ``{outdir}/{prefix}.mbpt.h5``): impurity
                solver checkpoint file path. If the file exists and ``restart=True``,
                previous EDMFT impurity results are loaded as the initial guess.
            - ``iaft`` (dict, optional): impurity DLR mesh controls.
                - ``wmax`` (float, default GW ``wmax``): impurity DLR frequency cutoff.
                - ``eps`` (float, default GW ``eps``): impurity DLR precision.
            - ``impurity`` (dict or list[dict], required): per-impurity solver
                configuration. A single dict applies to one impurity; use a list for
                multiple impurities.

                Per-impurity solver parameters (``edmft.impurity``)
                ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                - ``solver`` (``"ctseg"``, ``"c3l"``; default ``"ctseg"``): impurity solver.
                    ``"c3l"`` = C3LindBlad (CCSD + EOM on a Lindblad pseudomode bath, T = 0,
                    static interaction); its options go in the ``c3l`` sub-table
                    (``[gw_edmft.edmft.impurity.c3l]``) and are documented in
                    :mod:`coqui.dmft.c3l`. It needs no Monte Carlo keys, returns
                    ``Pi_iw = W_iw = Chi_iw = 0`` (use it with ``lattice_solver = "lqsgw"``,
                    ``lqsgw.u_mode = "fixed"``) and has no ``chemical_potential`` search.
                    Default bath: discrete poles with dissipators that keep the T = 0 HF ground
                    state stationary (``c3l.bath_occupation = "ground_state"``); local moments get
                    an unrestricted reference and spin-averaged results (``c3l.hf_reference``,
                    ``c3l.spin_average``).
                    ``"ebimp"`` = electron-boson coupled cluster (github mmorale3/CC_EDMFT; T = 0,
                    discrete bath + bosonic modes for the retarded U); options in the ``ebimp``
                    sub-table (``[gw_edmft.edmft.impurity.ebimp]``, documented in
                    :mod:`coqui.dmft.ebimp_solver`). No Monte Carlo keys; returns ``Chi_iw``,
                    ``Pi_iw``, ``W_iw`` from the CC density response; ``chemical_potential`` uses
                    a T = 0 bisection (stops at density jumps).

                The rest of this section describes TRIQS/CT-SEG. Post-processing options are
                part of the same impurity-solver parameter block.

                Required CT-SEG run controls:

                    - ``n_cycles`` (int): total Monte Carlo measurement cycles across MPI.
                    - ``n_warmup_cycles`` (int): warmup Monte Carlo cycles.
                    - ``length_cycle`` (int): updates per Monte Carlo cycle.

                Optional CT-SEG mesh/solver controls:

                    - ``n_iw`` (default ``2 * max_dlr_idx``): Internal uniform Matsubara 
                        mesh size within CT-SEG. 
                    - ``n_tau`` (default ``6 * n_iw + 1``): Internal uniform imaginary-time 
                        mesh size within CT-SEG.
                    - ``n_tau_bosonic`` (default ``n_tau``): Internal bosonic imaginary-time 
                        mesh size within CT-SEG. 
                    - ``perform_tail_fit`` (default ``False``): enable self-energy tail fit.
                    - ``fit_max_moment`` (default ``3``): highest fitted self-energy moment.
                    - ``fit_min_w`` / ``fit_max_w`` / ``fit_min_n`` / ``fit_max_n``
                        (default ``None``): tail-fit window controls.
                    - ``analytic_hf`` (default ``True``): evaluate static self-energy 
                        analytically.
                    - ``truncate_uchi`` (default ``False``): stabilize ``U*Chi`` inversion i
                        n DLR post-processing.

                Additional DMFT workflow options in the same impurity block:

                     - ``retardation`` (``"dynamic"``, ``"static_u_zb"``; default
                         ``"dynamic"``): impurity retardation policy.
                         ``"dynamic"`` (default) hands the solver the
                         full retarded ``U(iν)``. ``"static_u_zb"`` is **impurity mode
                         (a)**: the retarded part is dropped, the static interaction is
                         taken from ``static_u_source``, and the hybridization is
                         renormalized as ``Δ → Z_B Δ`` with the Casula-Werner bandwidth
                         factor (:func:`coqui.dmft.retardation.casula_werner_zb`). The
                         double-counting terms and the checkpointed solver inputs are
                         always built from the *unmodified* ``Vloc`` / ``u_weiss_iw``.
                         With ``static_u_source = "u0"`` the solver's levels also get the polaron
                         shift ``D0_aa(0)/2`` of the dropped retarded part (added back to the
                         returned ``Sigma_infty``); ``static_level_shift = false`` turns it off.
                     - ``static_u_source`` (``"u0"``, ``"u_inf"``; default ``"u0"``):
                         which column of ``U(iν)`` becomes the static interaction in
                         ``retardation="static_u_zb"``. ``"u0"`` is the screened
                         ``U(iν = 0)`` (the Casula-Werner standard); ``"u_inf"`` is the
                         unscreened ``U(iν → ∞) = Vloc``. ⚠ The default is the
                         screened value on purpose: pairing the bare interaction with
                         ``Z_B < 1`` double-counts screening, because ``Z_B`` comes from
                         integrating out the *screening* bosons. Set ``"u_inf"``
                         explicitly if the bare interaction is intended.
                     - ``init_imp_results`` (str, default ``"dc"``): initialization strategy
                         for impurity self-energies (``"dc"``, ``"zero"`` or ``"atomic"``), used when the
                         impurity has no stored solution (fresh run, no solver checkpoint).

                         - ``"dc"``: the first Weiss field uses Sigma_imp = Sigma_DC (qpGW+EDMFT: the DC on
                           G_qp,loc; otherwise the local GW of G_loc), i.e. the first bath is the metallic one.
                         - ``"zero"``: Sigma_imp = 0 (non-qp lattices only).
                         - ``"atomic"`` (Mott-insulating start, :mod:`coqui.dmft.atomic_seed`): a Hubbard-I
                           seed. Before the first cycle one EDMFT pass builds the inputs of a ``"dc"`` start
                           (G_loc, W_loc, U, the Weiss field G0^-1 = G_loc^-1 + Sigma_DC whose h0 is the impurity
                           level h_loc), replaces the solver by the atom H_at = h_loc + h_self + H_int[U(0)]
                           (``triqs.atom_diag``; U(0) = V + D(0) as the solver receives it, h_self = 1/2 D(0) of
                           the non-normal-ordered retarded part) at the run's beta, paramagnetic (thermal
                           average over the ground multiplet, spins averaged), at the target filling N with
                           mu_at in the middle of the atomic charge gap. The seed
                           Sigma_seed = Sigma_at - mu_at = iw - h_loc - G_at^-1 (Sigma_at = iw + mu_at - h_loc -
                           G_at^-1 is the Hubbard-I self-energy; the -mu_at shift centres the atomic gap at the
                           lattice chemical potential) and its usual double counting are stored as impurity
                           iteration 0 of the solver checkpoint, with Pi_imp = Pi_DC (no change of screening),
                           and embedded (dmft_embed). The first cycle therefore starts like a restart from a
                           Mott-insulating impurity solution: its G_loc (bath) and Delta are gapped, its Weiss
                           field holds the seed, and its first solve is damped against the seed (``mixing``).
                           With ``lqsgw.reference = "mott"`` the seed pass uses Sigma_M = 0 (U and DC on G_qp) and
                           the Sigma_M update of cycle 1 fits the gapped G_loc, so G_M, the lattice GW step, U and
                           the DC carry the gap from cycle 1 on: this is the recommended Mott start. With
                           ``reference = "qp"`` the lattice (W, U, DC on G_qp) stays that of the metal and only
                           Sigma_imp - Sigma_DC carries the gap. With ``corr_only = true`` only the dynamic part
                           of the seed is embedded (its static part is set to the static DC); use
                           ``corr_only = false``. Supported: lattice_solver "lqsgw" (reference "qp", "mott"),
                           "gw", and "qpgw" with outer_loop "option1". Options (table
                           ``[gw_edmft.edmft.impurity.init_atomic]``): ``filling`` (int, default: the occupancy
                           of G_qp,loc, or of G_loc without a qp lattice, rounded), ``interaction``
                           (``"auto"`` = the solver's: c3l.interaction / ebimp.interaction, density-density for
                           CT-SEG; ``"density_density"``; ``"full"``), ``degeneracy_tol`` (Hartree, default
                           1e-6, reported ground-multiplet window). The log prints the atomic gap, mu_at, the
                           filling, the multiplet degeneracy and the embedded static correction.
                     - ``degenerate_blk`` (list[list[int]], default ``None``): explicit
                         orbital-degeneracy groups for symmetry enforcement.
                     - ``degenerate_blk_thresh`` (float, default ``None``): infer
                         ``degenerate_blk`` from hybridization when explicit blocks are absent.
                     - ``screen_j`` (bool, default ``False``): include screened Hund's
                         coupling in density-density mapping.
                     - ``causal_projection`` (dict, default ``None``): options for bosonic
                         causal projection. A bath-fitting step is skipped when its
                         ``nbath_per_orbital_*`` key is absent or set to ``-1``; the
                         ``w0_treatment_*`` regularizations are applied whenever they are
                         set, with or without the fit.
                         Keys:

                         - ``nbath_per_orbital_wloc`` (int, default ``-1``): bath orbitals for
                           local screened interaction ``Wloc`` fitting.
                         - ``nbath_per_orbital_u_weiss`` (int, default ``-1``): bath orbitals for
                           bosonic Weiss field ``U_weiss`` fitting.
                         - ``nbath_per_orbital_impurity`` (int, default ``-1``): bath orbitals for
                           impurity ``Pi_iw`` / ``W_iw`` fitting.
                         - ``sigma_causal_fit`` (bool, default ``False``): replace the diagonal of the
                           impurity self-energy's dynamic part by a non-negative pole fit inside the
                           IR window, before mixing and embedding. Monte Carlo noise otherwise leaves
                           Sigma_imp with pole weights of both signs on the IR mesh, and the next
                           Weiss field's h0/Delta extraction can fail (bath_fit.py,
                           ``fit_impurity_results_fermion``). ``sigma_npole`` (default 200) and
                           ``sigma_pole_wmax`` (default the IR w_max) set the pole grid.
                         - ``n_exclude_low_freq_wloc`` / ``n_exclude_low_freq_u_weiss`` /
                           ``n_exclude_low_freq_impurity`` (int, default ``0`` = no exclusion):
                           number of lowest-frequency Matsubara shells to drop from that
                           target's fit input (the fitted function is still evaluated on the
                           full mesh). ``1`` excludes only ``w=0``.
                         - ``w0_treatment_for_pi`` / ``w0_treatment_for_w`` / ``w0_treatment_for_weiss``
                           (str, optional): regularization applied to ``A(iw=0)`` before the
                           bath fit, and on its own when that target is not fitted
                           (``"flatten"`` or ``"extrapolate_order_<n>"``).

                         Example — fit only ``Wloc`` and ``U_weiss`` with 3 poles each::

                             {"nbath_per_orbital_wloc": 3, "nbath_per_orbital_u_weiss": 3}
                     - ``chemical_potential`` (dict, optional): auxiliary impurity chemical-
                         potential solver controls:
                         - ``tolerance`` (float, default ``0.1``)
                         - ``suppress_solver_output`` (bool, default ``True``)
                         - ``solver_output_file`` (str)
                         - ``n_cycles`` / ``n_warmup_cycles`` / ``length_cycle`` (int)

                         If omitted, defaults are derived from the main impurity solver setup:
                         ``n_cycles = int(solver_n_cycles * 0.05)``,
                         ``n_warmup_cycles = solver_n_warmup_cycles``, and
                         ``length_cycle = solver_length_cycle``.

    Returns
    -------
    None
        Results are written to checkpoint files (``{outdir}/{prefix}.mbpt.h5`` 
        and the impurity ``chkpt_h5``).

    Examples
    --------
    Minimal flat ``params`` dictionary:

    .. code-block:: python

        params = {
            "niter": 2,
            "gw_iter_per_loop": 1,
            "edmft_iter_per_loop": 1,
            "outdir": "./",
            "prefix": "svo",
            "screen_type": "gw_edmft",
            "div_treatment": "gygi",
            "wannier_file": "svo.mlwf.h5",
            "iter_alg": {
                "alg": "damping",
                "mixing": 0.4,
                "edmft_mixing": 0.2,
                "edmft_mix_in_first_iter": True,
            },
            "edmft": {
                "chkpt_h5": "./svo.dmft.h5",
                "iaft": {"wmax": 5.0, "eps": 1e-10},
                "impurity": {
                    "init_imp_results": "dc",
                    "n_iw": 3000,
                    "n_tau": 96001,
                    "length_cycle": 60,
                    "n_warmup_cycles": 6000,
                    "n_cycles": 2000000,
                    "chemical_potential": {
                        "tolerance": 0.1,
                        "n_cycles": 100000,
                    },
                },
            },
        }
        run_gw_edmft(h_int, embedding, params=params)
    """
    # Convert parameters to the internal format and set defaults
    params = convert_gw_edmft_params(params)
    coqui_mpi = h_int.mpi()
    mf = h_int.mf()

    if not isinstance(embedding, modest.embedding.Embedding):
        raise TypeError(f"Expected a modest.embedding object for 'embedding', got {type(embedding)}")

    if proj_info is None:
        obe = modest.make_one_body_elements_gw(params.pop("wannier_file"))
        proj_info = coqui_dmft.get_proj_info(obe.P)

    # Convert to the internal format
    niter, gw_iter_per_loop, edmft_iter_per_loop = (
        params.pop('niter'), params.pop('gw_iter_per_loop'), params.pop('edmft_iter_per_loop')
    )
    # Lattice stage selector: "gw" (per-cycle coqui.run_gw) or "qpgw".
    lattice_solver = params.pop('lattice_solver', 'gw')
    qpgw_params = params.pop('qpgw', None)
    lqsgw_params = params.pop('lqsgw', None)
    # Outer-loop selector: "option1" is the frozen-H_eff stage; "option2" re-derives
    # H_eff every cycle.
    outer_loop = params.pop('outer_loop', 'option1')
    params.pop('outer_qpgw_niter', None)   # consumed by convert_gw_edmft_params (qpgw.niter)
    option2 = (lattice_solver == "qpgw" and outer_loop == "option2")

    # http://patorjk.com/software/taag/#p=display&f=Calvin+S&t=COQUI+GW%2BEDMFT&x=none&v=4&h=4&w=80&we=false
    coqui.app_log(1, "╔═╗╔═╗╔═╗ ╦ ╦╦  ╔═╗┬ ┬╔═╗┌┬┐┌┬┐┌─┐┌┬┐\n"
                     "║  ║ ║║═╬╗║ ║║  ║ ╦│││║╣  │││││├┤  │ \n"
                     "╚═╝╚═╝╚═╝╚╚═╝╩  ╚═╝└┴┘╚═╝─┴┘┴ ┴└   ┴ \n")
    coqui.app_log(1, f"  Total GW+EDMFT cycles (niter)       = {niter}")
    coqui.app_log(1, f"  Lattice solver                      = {lattice_solver}")
    if lattice_solver == "qpgw":
        coqui.app_log(1, f"  Outer loop                          = {outer_loop}")
    if option2:
        coqui.app_log(1, f"  qpGW iterations per GW+EDMFT cycle  = "
                         f"{qpgw_params.get('niter') if qpgw_params else '?'} "
                         f"(outer_loop = option2: H_eff re-derived every cycle)")
    elif lattice_solver == "qpgw":
        coqui.app_log(1,  "  GW iterations per GW+EDMFT cycle    = 0 (frozen H_eff, outer_loop = option1)")
    else:
        coqui.app_log(1, f"  GW iterations per GW+EDMFT cycle    = {gw_iter_per_loop}")
    coqui.app_log(1, f"  EDMFT iterations per GW+EDMFT cycle = {edmft_iter_per_loop}")
    coqui.app_log(1, f"    - Fix Gloc and Wloc during EDMFT iterations = {inner_loop_alg==2}\n")

    embedding_2e = embedding.merge_embed_block_by_imp.slice_sigma
    coqui.app_log(1, embedding.description(True))

    try:
        gw_params        = params.pop('gw', None)
        wloc_params      = params.pop('wloc')
        gloc_params      = params.pop('gloc')
        embed_params     = params.pop('dmft_embed')
        impurity_params  = params.pop('impurity')
        imp_iaft_params  = impurity_params.pop('iaft', {})
        # ``convert_gw_edmft_params`` always populates 'iter_alg' (io.py supplies the
        # {"alg": "damping", "mixing": 0.3} default), but a caller may hand
        # ``run_gw_edmft`` an already-internal params dict without the section. Use an
        # empty mapping then, so the per-call-site defaults below (mixing=0.7) apply
        # instead of a ``None`` failing later inside the EDMFT inner loop.
        iterative_params = impurity_params.pop('iter_alg', None) or {}
    except KeyError as e:
        raise KeyError(f"run_gw_edmft: Missing required params key: {e.args[0]}")

    # Scale Monte-Carlo cycle counts by MPI communicator size.
    impurity_params['solver'] = _normalize_solver_params_list(
        impurity_params['solver'], coqui_mpi.comm_size()
    )
    # one solver block per impurity (e.g. the two Cu of an antiferromagnetic cell): the loop indexes the list
    n_imp = getattr(embedding, 'n_impurities', None)
    if n_imp is not None and len(impurity_params['solver']) != n_imp:
        raise ValueError(f"run_gw_edmft: the embedding has {n_imp} impurities but {len(impurity_params['solver'])} "
                         f"[[gw_edmft.edmft.impurity]] block(s) were given: give one block per impurity, in order.")

    coqui_chkpt_h5 = embed_params['outdir']+"/"+embed_params['prefix']+".mbpt.h5"
    solver_chkpt_h5 = impurity_params.pop('chkpt_h5', coqui_chkpt_h5)

    # DMFT state container
    dmft_state = coqui_dmft.DMFTState.make_dmft_state(
        coqui_chkpt_h5, embedding, embedding_2e, 
        wmax_imp=imp_iaft_params.get('wmax', None),
        eps_imp=imp_iaft_params.get('eps', None),
        spin_average=mf.nspin()==1,
        screen_type=wloc_params['screen_type'],
        verbal=coqui_mpi.root()
    )
    if impurity_params.pop('restart', True):
        dmft_state.load(solver_chkpt_h5)

    coqui_mpi.barrier()

    # qpGW+EDMFT, Stage 1a (lattice_solver="lqsgw"): the LQSGW lattice, its full G and the crpa_qp U are
    # built ONCE here and stay frozen; the cycles below only iterate the impurity.
    qp_backbone = None
    if lattice_solver == "lqsgw":
        if inner_loop_alg != 1:
            raise ValueError("lattice_solver=\"lqsgw\" supports inner_loop_alg=1 only.")
        qp_backbone = _lqsgw_lattice_stage(h_int, proj_info, dmft_state, lqsgw_params, coqui_chkpt_h5)
        if qp_backbone['reference'] == 'mott':
            from coqui.dmft.mott_ref import MottReference
            qp_backbone['mott_ref'] = MottReference(
                coqui_chkpt_h5=coqui_chkpt_h5, solver_chkpt_h5=solver_chkpt_h5, qp_iter=qp_backbone['qp_iter'],
                opts=qp_backbone['mott'], dmft_state=dmft_state, embed_params=embed_params, gloc_params=gloc_params)
            qp_backbone['mott_ref'].load()
        elif qp_backbone['reference'] == 'comdmft':
            from coqui.dmft.ghost_ref import comdmft_lattice
            g = qp_backbone['ghost']
            comdmft_lattice(mf=mf, h_int=h_int, proj_info=proj_info, dmft_state=dmft_state, qp_backbone=qp_backbone,
                            coqui_chkpt_h5=coqui_chkpt_h5, embed_params=embed_params, gloc_params=gloc_params,
                            wloc_params=wloc_params, qp_map=g.get('qp_map', 'undo'), n_fit=int(g.get('n_fit', 4)),
                            fit_order=int(g.get('fit_order', 2)))
            # rebuild the bath on H_nl with the warm-start Sigma_imp and no DC (the main embed group holds the old one)
            for i, Res in enumerate(dmft_state.solver_results):
                if Res.get('Sigma_iw_data') is None:
                    raise RuntimeError(f"lqsgw.reference = \"comdmft\": impurity {i} has no solution yet; warm-start "
                                       f"from a Stage 1a run.")
                Res['Sigma_iw_dc_data'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_iw_dc_data']]
                Res['Sigma_infty_dc'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_infty_dc']]
            dmft_state.embed_impurity_results()
            coqui.dmft_embed(mf, embed_params, projector_info=proj_info,
                             local_hf_potentials=dmft_state.local_sigma_infty,
                             local_sigma_dynamic=dmft_state.local_sigma_w)
        elif qp_backbone['reference'] == 'ghost':
            from coqui.dmft.ghost_ref import GhostQSGW
            qp_backbone['af_pair'] = bool(iterative_params.get('af_pair', False))
            qp_backbone['ghost_ref'] = GhostQSGW(
                coqui_chkpt_h5=coqui_chkpt_h5, solver_chkpt_h5=solver_chkpt_h5, qp_iter=qp_backbone['qp_iter'],
                full_iter=qp_backbone['full_iter'], opts=qp_backbone['ghost'], dmft_state=dmft_state,
                embed_params=embed_params, gloc_params=gloc_params, wloc_params=wloc_params,
                imp_mixing=iterative_params.get('mixing', 0.7))
            if qp_backbone['ghost_ref'].ladder is not None:
                # ghost.ladder: the stored static-ladder vertex polarization is also injected in the W of the Weiss
                # field (every downfold_coulomb of the inner loop)
                wloc_params.update(qp_backbone['ghost_ref'].ladder_keys)
        coqui_mpi.barrier()

    if lattice_solver == "qpgw" and not option2:
        # No qp_selfenergy/dc_type knob is set here: the python EDMFT loop never routes
        # through coqui.downfold_1e, so both keys would be inert.
        # The loop's fermionic DC is weiss.solve_gw_dc, called in the inner loop below.
        #
        # The frozen-H_eff lattice stage: ONE qpGW+BSE solve before the outer loop.
        _qpgw_lattice_stage(h_int, proj_info, dmft_state, qpgw_params)
        coqui_mpi.barrier()

    if _atomic_seed_needed(dmft_state, impurity_params['solver']):
        # init_imp_results = "atomic": the Hubbard-I seed is the impurity solution of a pass before the first cycle,
        # embedded like a restart's, so the first bath (G_loc, Delta) and, with lqsgw.reference = "mott", the first
        # reference G_M already carry the Mott gap.
        _atomic_seed_pass(mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, gloc_params,
                          wloc_params, impurity_params['solver'], embed_params, iterative_params, lattice_solver,
                          option2, qp_backbone)
        coqui_mpi.barrier()

    # outer_loop="option2": per-cycle diagnostics carried across the outer loop.
    diag_prev = {'sigma_dc': None, 'pi_dc': None, 'mo_skia': None, 'proj_mo_c': None}
    diag_trail = []

    for iteration in range(niter):

        if option2:
            # outer_loop="option2": H_eff is RE-DERIVED from Sigma^GW[G_latt, W_corr] this cycle.
            # The lattice G of the previous cycle -- the embedded one when an "embed" group
            # exists -- is injected into iteration 1 of the qp loop through
            # greens_func_source; the first cycle has no embed group and therefore falls
            # back to the frozen-stage behaviour (no injection, C = empty set).
            _qpgw_lattice_stage(h_int, proj_info, dmft_state, qpgw_params,
                                coqui_chkpt_h5=coqui_chkpt_h5,
                                cycle=iteration + 1, niter=niter)
            coqui_mpi.barrier()
        elif lattice_solver == "qpgw":
            # outer_loop="option1": H_eff, the qpGW+BSE W and the checkpoint were
            # produced once before the loop and are NOT refreshed per cycle.
            coqui.app_log(1, f"[GW+EDMFT cycle {iteration+1}/{niter}] lattice_solver = \"qpgw\": "
                             f"H_eff is FROZEN (outer_loop = \"option1\").\n"
                             f"  --> skipping the per-cycle lattice update; "
                             f"the qpGW+BSE stage ran once before the outer loop.\n")
        elif lattice_solver == "lqsgw" and qp_backbone['reference'] == 'ghost':
            coqui.app_log(1, f"[GW+EDMFT cycle {iteration+1}/{niter}] ghost-QSGW reference: lattice re-derived from GW "
                             f"on the embedded G (coqui.dmft.ghost_ref)\n")
            local_pi = dmft_state.local_pi_w if qp_backbone['ghost'].get('lattice_pi', False) else None
            qp_backbone['ghost_ref'].cycle_step(mf, h_int, proj_info, qp_backbone, local_pi)
            coqui_mpi.barrier()
            if qp_backbone['ghost_ref'].refresh_done:
                coqui.app_log(1, "ghost.ladder mode = \"refresh\": the static-ladder store and its double counting are "
                                 "written; stopping before the impurity step (run the cycles with mode = \"inject\").\n")
                return
        elif lattice_solver == "lqsgw" and qp_backbone['reference'] == 'mott':
            _mott_reference_cycle(mf, h_int, proj_info, dmft_state, qp_backbone, coqui_chkpt_h5, gloc_params,
                                  iteration + 1)
            coqui_mpi.barrier()
        elif lattice_solver == "lqsgw":
            coqui.app_log(1, f"[GW+EDMFT cycle {iteration+1}/{niter}] lattice_solver = \"lqsgw\" (Stage 1a): "
                             f"the LQSGW lattice (scf/iter{qp_backbone['qp_iter']}), its full G "
                             f"(scf/iter{qp_backbone['full_iter']}) and U are frozen.\n")
        elif gw_params is not None and gw_iter_per_loop >= 1:
            # update GW solution with fixed impurity self-energies and polarizabilities
            _gw_loop(
                mf, h_int, proj_info, 
                dmft_state, coqui_chkpt_h5, 
                gw_params, embed_params, gw_iter_per_loop
            )

        if edmft_iter_per_loop >= 1:
            _set_wloc_source(lattice_solver, qp_backbone, coqui_chkpt_h5, wloc_params, embed_params)
            coqui_mpi.barrier()

            # inner EDMFT loop
            edmft_alg = {1: _edmft_loop, 2: _edmft_loop_fixed_gloc_and_wloc}
            try:
                edmft_impl = edmft_alg[inner_loop_alg]
            except KeyError:
                raise ValueError(f"Unknown inner_loop_alg={inner_loop_alg!r} (expected 1, or 2)")
            if iterative_params.get('af_pair', False) and inner_loop_alg != 1:
                raise NotImplementedError("iter_alg.af_pair is implemented for inner_loop_alg = 1 only.")
        
            edmft_impl(
                mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5,
                gloc_params, wloc_params, impurity_params['solver'], embed_params,
                iterative_params, edmft_iter_per_loop,
                **({'qp_backbone': qp_backbone} if qp_backbone is not None else {})
            )

        if option2:
            # ONE consolidated Mott-feedback-chain block + checkpoint trail per cycle.
            diag_trail.append(_option2_cycle_diagnostics(
                mf, proj_info, dmft_state, coqui_chkpt_h5,
                impurity_params['solver'], diag_prev,
                cycle=iteration + 1, niter=niter, verbose=coqui_mpi.root()
            ))
            coqui_mpi.barrier()

    if option2 and coqui_mpi.root():
        _save_mott_chain_trail(solver_chkpt_h5, diag_trail)
    if option2:
        coqui_mpi.barrier()


def _set_wloc_source(lattice_solver, qp_backbone, coqui_chkpt_h5, wloc_params, embed_params):
    """The lattice G of the W_loc downfold (wloc_params greens_func_source / iteration / prefix) of an EDMFT step."""
    # Set the Green's function for the non-local RPA polarizability
    if lattice_solver == "qpgw":
        # The qp SCF loop writes "scf/iter{N}" through chkpt::dump_scf
        # (tools/chkpt_utils.cpp) with Dm_skij/Heff_skij/MO_skia/E_ska/mu and
        # stores NEITHER "greens_func_source" NOR "input_grp". The G that W_loc's
        # RPA bubble must use is the qpGW lattice G itself, which
        # read_greens_function rebuilds on the fly from (MO_skia, E_ska, mu)
        # (SCF/scf_common.cpp).
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            gf_for_wloc_source = "scf"
            gf_for_wloc_iteration = ar["scf/final_iter"]
    elif lattice_solver == "lqsgw":
        # W_loc of the double counting is the lattice RPA W of G_qp: the LQSGW iteration, rebuilt
        # from (MO_skia, E_ska, mu) -- never the full G of the next iteration.
        gf_for_wloc_source = "scf"
        gf_for_wloc_iteration = qp_backbone['qp_iter']
    else:
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            mbpt_final_iter = ar["scf/final_iter"]
            try:
                gf_for_wloc_source = ar[f"scf/iter{mbpt_final_iter}/greens_func_source"]
                gf_for_wloc_iteration = ar[f"scf/iter{mbpt_final_iter}/greens_func_iteration"]
            except KeyError:
                gf_for_wloc_source = ar[f"scf/iter{mbpt_final_iter}/input_grp"]
                gf_for_wloc_iteration = ar[f"scf/iter{mbpt_final_iter}/input_iter"]
    wloc_params["greens_func_source"] = gf_for_wloc_source
    wloc_params["greens_func_iteration"] = gf_for_wloc_iteration
    wloc_params["prefix"] = embed_params['prefix']
    if lattice_solver == "lqsgw" and qp_backbone['reference'] == 'ghost':
        # ghost reference: W_loc (EDMFT U) from the current bath lattice G (main embed)
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            wloc_params.update({'greens_func_source': 'embed',
                                'greens_func_iteration': ar['embed/final_iter']})
        if qp_backbone.get('ghost_w') is not None:
            # ghost.fold_cut: W of the pole-folded G_F of the bath lattice (coqui.dmft.ghost_ref)
            gw_src = qp_backbone['ghost_w']
            wloc_params.update({'prefix': gw_src['prefix'], 'greens_func_source': gw_src['source'],
                                'greens_func_iteration': gw_src['iteration']})
    if lattice_solver == "lqsgw" and qp_backbone.get('ref') is not None:
        # Mott reference: W_loc of the double counting (and W_emb of the EDMFT U) is the RPA W of G_M
        ref = qp_backbone['ref']
        wloc_params.update({'prefix': ref['prefix'], 'greens_func_source': ref['source'],
                            'greens_func_iteration': ref['iteration']})


def qpgw_stage_greens_func_source(coqui_chkpt_h5):
    """
    Pick the checkpoint group whose Green's function ITERATION 1 of the per-cycle qpGW
    stage (``outer_loop="option2"``) must consume.

    ``"embed"`` -- the upfolded lattice G of the previous outer cycle, ``G_latt`` -- as
    soon as ``coqui.dmft_embed`` has written one. Before that (the first cycle of a fresh
    run) there is no embed group, and the stage falls back to the frozen-stage behaviour:
    NO injection, the qp loop builds its own analytic G. That fallback is the
    C = empty-set limit.

    Returns ``(source, iteration)`` with ``source = None`` meaning "no injection".
    """
    try:
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            if "embed" in ar.keys():
                return "embed", ar["embed/final_iter"]
    # RuntimeError is what TRIQS's h5 raises for an unopenable archive -- the C++ h5
    # layer's error, NOT a python OSError. It must be caught too, so that a
    # missing/unreadable checkpoint falls back to "no injection".
    except (OSError, RuntimeError, KeyError):
        pass
    return None, -1


def _qpgw_lattice_stage(h_int, proj_info, dmft_state, qpgw_params,
                        coqui_chkpt_h5=None, cycle=None, niter=None):
    """
    Run the qpGW+BSE lattice stage of the GW+EDMFT workflow.

    ``outer_loop = "option1"`` (default) calls this ONCE before the outer loop: the
    quasiparticle Hamiltonian, the qpGW+BSE screened interaction and the ``scf/iter{N}``
    checkpoint entry are produced here and never refreshed while the EDMFT cycles run.
    Passing ``coqui_chkpt_h5`` switches on the ``outer_loop = "option2"`` behaviour: the
    stage runs INSIDE every outer cycle and iteration 1 consumes the previous cycle's
    lattice G through ``greens_func_source`` (the C++ re-QP-ization step).

    The impurity correction enters the lattice polarization only through
    ``local_polarizabilities`` (``P_latt = P^RPA[G_latt] + P^lad +
    P_C[P_imp - P_dc]P_C^dag``); on the first, from-scratch cycle
    ``dmft_state.local_pi_w`` is ``None``, which is the C = empty-set limit.

    Parameters
    ----------
    h_int : ThcCoulomb
        Coulomb interaction object for the full system.
    proj_info : dict
        Projector metadata (``proj_mat``, ``band_window``, ``kpts_w90``).
    dmft_state : DMFTState
        Supplies ``local_pi_w`` (``None`` before any impurity solution exists).
    qpgw_params : dict
        Parameter block forwarded verbatim to :func:`coqui.run_qpgw`.
    coqui_chkpt_h5 : str, optional
        ``outer_loop = "option2"`` only: the CoQuí checkpoint from which the external G
        is taken.
    cycle, niter : int, optional
        ``outer_loop = "option2"`` only: outer-cycle counters, for the log header.
    """
    if qpgw_params is None:
        raise KeyError(
            "run_gw_edmft: lattice_solver=\"qpgw\" requires a qpGW parameter block. "
            "This is built by coqui.dmft.io.convert_gw_edmft_params."
        )

    coqui_mpi = h_int.mpi()
    option2 = coqui_chkpt_h5 is not None
    if option2:
        qpgw_params = dict(qpgw_params)
        gf_source, gf_iter = qpgw_stage_greens_func_source(coqui_chkpt_h5)
        # Absent => the C++ knob stays inert and the loop builds its own analytic QP G.
        qpgw_params.pop("greens_func_source", None)
        qpgw_params.pop("greens_func_iteration", None)
        if gf_source is not None:
            qpgw_params["greens_func_source"] = gf_source
            qpgw_params["greens_func_iteration"] = gf_iter
        coqui.app_log(1, f"Lattice stage [cycle {cycle}/{niter}]: qpGW+BSE, "
                         f"H_eff RE-DERIVED (outer_loop = option2)")
        coqui.app_log(1, "-------------------------------------------------------------------")
        coqui.app_log(1, f"  external G (iteration 1)   = "
                         f"{'none (first cycle: analytic QP G)' if gf_source is None else f'{gf_source}/iter{gf_iter}'}")
        coqui.app_log(1, f"  qp iterations this cycle   = {qpgw_params.get('niter')}")
        coqui.app_log(1, f"  H_eff damping (iter_alg)   = "
                         f"{qpgw_params.get('iter_alg', {}).get('mixing')}  (iter_alg mixing)")
    else:
        coqui.app_log(1, "Lattice stage: qpGW+BSE, run ONCE (frozen H_eff, outer_loop = option1)")
        coqui.app_log(1, "-------------------------------------------------------------------")
    coqui.app_log(1, f"  screen_type                = {qpgw_params.get('screen_type')}")
    coqui.app_log(1, f"  qp_map                     = {qpgw_params.get('qp_map', 'ac_pade')}")
    coqui.app_log(1, f"  pol_vertex                 = {qpgw_params.get('pol_vertex', 'none')}")
    coqui.app_log(1, f"  local polarizabilities     = "
                     f"{'attached' if dmft_state.local_pi_w is not None else 'absent (C = empty set)'}\n")

    coqui.run_qpgw(
        qpgw_params, h_int = h_int, projector_info = proj_info,
        local_polarizabilities = dmft_state.local_pi_w
    )
    coqui_mpi.barrier()


def _lqsgw_lattice_stage(h_int, proj_info, dmft_state, lqsgw_params, coqui_chkpt_h5):
    """
    The frozen lattice of qpGW+EDMFT Stage 1a (``lattice_solver="lqsgw"``).

    1. ``[lqsgw]`` to convergence (skipped with ``run_lattice=False``): G_qp, H_qp, mu_qp in ``scf/iterN``.
    2. One ``[gw]`` Dyson step restarted from ``scf/iterN``. It rebuilds G_qp from (MO_skia, E_ska, mu) and
       writes ``scf/iterN+1``: F_skij = h_HF[gamma_qp], Sigma_tskij = G_qp (W - v) with W = W[P[G_qp]], and the
       full lattice G without impurity with its own mu. ``dmft_embed`` builds the full G with the impurity on
       top of exactly these F and Sigma, so Sigma_imp = Sigma_DC reproduces ``scf/iterN+1``.
    3. The Stage-1 U from constrained RPA on G_qp (``screen_type="crpa_qp"`` by default), fixed for the run.

    Returns a dict: ``qp_iter`` (N), ``full_iter`` (N+1) and ``u_weiss_iw`` (per impurity, U(i nu) - V in
    the product basis on the impurity bosonic mesh, the object ``_compute_weiss_fields`` returns as u_weiss).
    """
    coqui_mpi = h_int.mpi()

    def _scf_state():
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            final = ar["scf/final_iter"]
            keys = list(ar[f"scf/iter{final}"].keys())
            prev_keys = list(ar[f"scf/iter{final-1}"].keys()) if final >= 1 else []
        if "MO_skia" in keys and "Sigma_tskij" not in keys:
            return final, False                  # a quasiparticle iteration, no full G yet
        if "Sigma_tskij" in keys and "MO_skia" in prev_keys and "Sigma_tskij" not in prev_keys:
            return final - 1, True               # the one-shot Dyson step already follows it
        raise RuntimeError(
            f"lattice_solver=\"lqsgw\": {coqui_chkpt_h5} scf/iter{final} is neither an LQSGW iteration nor the "
            f"one-shot Dyson step after one. Start from an LQSGW checkpoint.")

    coqui.app_log(1, "Lattice stage: qpGW+EDMFT Stage 1a (frozen LQSGW lattice)")
    coqui.app_log(1, "-------------------------------------------------------")
    if lqsgw_params['run_lattice']:
        qp_iter, has_full = _scf_state()
        if has_full:
            raise RuntimeError(
                f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} already holds the one-shot Dyson step of this stage, "
                f"so the LQSGW loop cannot restart from the end of the checkpoint. Set lqsgw.run_lattice = False.")
        coqui.run_lqsgw(params=lqsgw_params['lattice'], h_int=h_int)
        coqui_mpi.barrier()
    qp_iter, has_full = _scf_state()
    coqui.app_log(1, f"  LQSGW iteration (G_qp, H_qp)         = scf/iter{qp_iter}")

    if not has_full:
        full_g = dict(lqsgw_params['full_g'])
        full_g['greens_func_source'] = "scf"
        full_g['greens_func_iteration'] = qp_iter
        coqui.run_gw(full_g, h_int=h_int)
        coqui_mpi.barrier()
        qp_check, has_full = _scf_state()
        if qp_check != qp_iter or not has_full:
            raise RuntimeError("lattice_solver=\"lqsgw\": the one-shot Dyson step did not write scf/iter{}.".format(qp_iter + 1))
    coqui.app_log(1, f"  full lattice G, h_HF, Sigma_c^lat    = scf/iter{qp_iter+1}")

    # The bath. "full" (the plan): dmft_embed's Dyson step uses F = h_HF[gamma_qp] and Sigma = Sigma_c^lat(iw) of
    # scf/iterN+1. "qp" (LQSGW+DMFT form): scf/iterN+1 is rewritten with F = H_qp (Heff_skij of scf/iterN) and
    # Sigma = 0, so the bath is G_qp^-1 - P^dag (Sigma_imp - Sigma_DC) P and Sigma_imp = Sigma_DC returns G_qp.
    # The rewrite is marked in the group, so a restart cannot mix the two.
    bath = lqsgw_params.get('bath', 'full')
    if coqui_mpi.root():
        with HDFArchive(coqui_chkpt_h5, 'a') as ar:
            grp = ar['scf'][f'iter{qp_iter+1}']
            marked = 'qp_bath' in grp.keys() and bool(grp['qp_bath'])
            if bath == 'full' and marked:
                raise RuntimeError(f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} was rewritten for bath = \"qp\"; "
                                   f"it cannot serve bath = \"full\".")
            if bath == 'qp' and not marked:
                # Dyson solves X = (iw + mu) S - H0 - F - Sigma (simple_dyson.cpp) and Heff_skij includes H0
                # (chkpt_utils.cpp read_scf: F = Heff - H0), so the QP lattice is F = Heff - H0.
                heff = np.asarray(ar['scf'][f'iter{qp_iter}']['Heff_skij'], dtype=complex)
                h0 = np.asarray(ar['system']['H0_skij'], dtype=complex)
                sig_shape = np.asarray(grp['Sigma_tskij']).shape
                f_shape = np.asarray(grp['F_skij']).shape
                if heff.shape != f_shape or h0.shape != f_shape:
                    raise RuntimeError(f"lattice_solver=\"lqsgw\": Heff_skij {heff.shape}, H0_skij {h0.shape} and "
                                       f"F_skij {f_shape} differ.")
                del grp['F_skij']
                del grp['Sigma_tskij']
                grp['F_skij'] = heff - h0
                grp['Sigma_tskij'] = np.zeros(sig_shape, dtype=complex)
                grp['qp_bath'] = True
    coqui_mpi.barrier()
    coqui.app_log(1, f"  bath                                 = {bath}"
                     + (" (F = H_qp, Sigma = 0 in scf/iter{}: identity returns G_qp)".format(qp_iter + 1)
                        if bath == 'qp' else " (F = h_HF, Sigma = Sigma_c^lat(iw))"))

    import triqs.utility.mpi as triqs_mpi
    reference = lqsgw_params.get('reference', 'qp')
    marked_mott = None
    if coqui_mpi.root():
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            marked_mott = 'mott_ref_cycle' in ar['scf'][f'iter{qp_iter+1}'].keys()
    marked_mott = triqs_mpi.bcast(marked_mott)
    marked_ghost = None
    if coqui_mpi.root():
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            marked_ghost = 'ghost_cycle' in ar['scf'][f'iter{qp_iter+1}'].keys()
    marked_ghost = triqs_mpi.bcast(marked_ghost)
    if reference != 'ghost' and marked_ghost:
        raise RuntimeError(f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} holds a ghost-QSGW lattice (lqsgw.reference = "
                           f"\"ghost\"); it cannot serve reference = \"{reference}\".")
    marked_com = None
    if coqui_mpi.root():
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            marked_com = 'comdmft_lattice' in ar['scf'][f'iter{qp_iter+1}'].keys()
    marked_com = triqs_mpi.bcast(marked_com)
    if reference != 'comdmft' and marked_com:
        raise RuntimeError(f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} holds a ComDMFT lattice; it cannot serve "
                           f"reference = \"{reference}\".")
    if reference == 'comdmft' and (marked_mott or marked_ghost):
        raise RuntimeError(f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} holds a Mott/ghost lattice.")
    if reference == 'ghost' and marked_mott:
        raise RuntimeError(f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} holds a Mott-reference lattice.")
    if reference == 'qp' and marked_mott:
        raise RuntimeError(f"lattice_solver=\"lqsgw\": scf/iter{qp_iter+1} holds the lattice of a Mott-reference run "
                           f"(lqsgw.reference = \"mott\"); it cannot serve reference = \"qp\".")
    u_params = dict(lqsgw_params['u'])
    u_greens = lqsgw_params.get('u_greens', 'qp')
    u_scale = lqsgw_params.get('u_scale', 1.0)
    u_mode = lqsgw_params.get('u_mode', 'fixed')
    dc_g = lqsgw_params.get('dc_g', 'qp')
    base = {'qp_iter': qp_iter, 'full_iter': qp_iter + 1, 'bath': bath, 'u_mode': u_mode, 'dc_g': dc_g,
            'dc_dynamic': lqsgw_params.get('dc_dynamic', 'gw'), 'reference': reference, 'mott': dict(lqsgw_params.get('mott', {})),
            'full_g': dict(lqsgw_params['full_g']), 'u_params': dict(u_params), 'u_scale': u_scale,
            'dc_shift': float(lqsgw_params.get('dc_shift', 0.0)), 'dc_w': lqsgw_params.get('dc_w', 'lattice'),
            'dc_dd': bool(lqsgw_params.get('dc_dd', False)),
            'ghost': dict(lqsgw_params.get('ghost', {}))}
    if base['dc_dd']:
        coqui.app_log(1, "  dynamic GW double counting           = density-density elements of W_loc only "
                         "(lqsgw.dc_dd): Sigma_DC,ij = -G_ij W[i,i,j,j], the diagrams of a density-density solver\n")
    if base['dc_w'] == 'imp':
        coqui.app_log(1, "  double counting W                    = W_imp = U [I - Pi_imp U]^-1 of each solve "
                         "(lqsgw.dc_w = imp; the lattice W_loc in the first iteration only if Pi_imp is missing)\n")
    if base['dc_shift'] != 0.0:
        coqui.app_log(1, f"  static DC shift                      = {base['dc_shift']:+.4f} eV on every impurity orbital "
                         f"(lqsgw.dc_shift; positive lowers the correlated levels)  [diagnostic]\n")
    if reference == 'mott':
        coqui.app_log(1, "  reference propagator                 = Mott reference G_M = [iw + mu_M - H_qp - "
                         "P^dag Sigma_M(iw) P]^-1, Sigma_M updated every cycle (coqui.dmft.mott_ref): lattice, "
                         f"U ({u_mode}) and double counting are evaluated on G_M\n")
        coqui_mpi.barrier()
        base['u_weiss_iw'] = None
        return base
    if u_greens == 'embed':
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            if 'embed' not in ar.keys():
                raise RuntimeError("lattice_solver=\"lqsgw\": lqsgw.u_greens = \"embed\" needs an embed group in "
                                   f"{coqui_chkpt_h5} (restart from a Stage 1a run).")
            u_iter = ar['embed/final_iter']
        u_params['greens_func_source'] = "embed"
        u_params['greens_func_iteration'] = u_iter
    else:
        u_params['greens_func_source'] = "scf"
        u_params['greens_func_iteration'] = qp_iter
    coqui.app_log(1, f"  Stage-1 U                            = {u_params['screen_type']} on "
                     f"{'G_qp' if u_greens == 'qp' else 'the embedded G, embed/iter{}'.format(u_params['greens_func_iteration'])}, "
                     f"div_treatment {u_params['div_treatment']}"
                     + (f", QP bands [{u_params['crpa_qp_band_first']}, {u_params['crpa_qp_band_last']}]"
                        if 'crpa_qp_band_first' in u_params else
                        f", active states by weight in {u_params['crpa_qp_active_wannier']}"
                        if 'crpa_qp_active_wannier' in u_params else ", active states by projector weight") + "\n")
    u_weiss_iw = _lqsgw_u_weiss(h_int, u_params, proj_info, dmft_state, u_scale)
    coqui.app_log(1, f"  U mode                               = {u_mode}"
                     + (" (U = [W_emb^-1 + Pi_imp]^-1 once Pi_imp exists)" if u_mode == 'edmft' else "") + "\n")
    coqui.app_log(1, f"  double counting on                   = {'G_qp,loc' if dc_g == 'qp' else 'the bath G_loc'}"
                     + (" (static part; dynamic part = local projection of the lattice Sigma_c)"
                        if base['dc_dynamic'] == 'lattice' else "") + "\n")
    coqui_mpi.barrier()
    base['u_weiss_iw'] = u_weiss_iw
    return base


def _lattice_sigma_loc(mf, coqui_mpi, gloc_params, proj_info, dmft_state, lattice_iter):
    """
    Local projection sum_k P_k Sigma_c,k(tau) P_k^dag of the bath lattice's correlation self-energy (main
    scf/iter{lattice_iter}), in the impurity blocks: list per impurity of per-spin (nt, n, n) arrays, the layout of
    ``dmft_state.embedding['1e'].extract``. Used by ``lqsgw.dc_dynamic = "lattice"``.

    The downfold is linear, so it reuses CoQui's local-G downfold: Sigma_tskij is written as G_tskij of a scratch
    checkpoint <prefix>_sigloc.mbpt.h5 (system, mean_field and IAFT groups copied), and that file is projected.
    """
    import os
    import h5py
    outdir, prefix = gloc_params['outdir'], gloc_params['prefix']
    src = os.path.join(outdir, prefix + '.mbpt.h5')
    tmp_prefix = prefix + '_sigloc'
    dst = os.path.join(outdir, tmp_prefix + '.mbpt.h5')
    if coqui_mpi.root():
        with h5py.File(src, 'r') as fs, h5py.File(dst, 'w') as fd:
            for k in ('system', 'mean_field', 'imaginary_fourier_transform', 'run_parameters'):
                if k in fs:
                    fs.copy(k, fd)
            gi = fd.create_group('scf/iter1')
            fs.copy(f'scf/iter{lattice_iter}/Sigma_tskij', gi, name='G_tskij')
            fs.copy(f'scf/iter{lattice_iter}/mu', gi, name='mu')
            fd['scf/final_iter'] = np.int64(1)
    coqui_mpi.barrier()
    p = dict(gloc_params, prefix=tmp_prefix, greens_func_source='scf', greens_func_iteration=1)
    S_t = coqui.downfold_local_gf(mf, p, projector_info=proj_info)
    S_t = [S_t[:, s] for s in range(S_t.shape[1])]
    if mf.nspin() == 1:
        S_t = [S_t[0], S_t[0].copy()]
    coqui.app_log(1, f"qpGW+EDMFT: dynamic double counting = local projection of the lattice Sigma_c "
                     f"(scf/iter{lattice_iter}; lqsgw.dc_dynamic = lattice)\n")
    return dmft_state.embedding['1e'].extract(S_t)


def _lqsgw_u_weiss(h_int, u_params, proj_info, dmft_state, u_scale=1.0):
    """Constrained-RPA U(i nu) - V per impurity (product basis, impurity bosonic mesh), optionally screening-scaled."""
    Vloc_u, Uloc_t = coqui.downfold_coulomb(h_int, u_params, projector_info=proj_info)
    Uloc_C = dmft_state.embedding['2e'].extract([Uloc_t])
    u_weiss_iw = [dmft_state.iaft.tau_to_w_phsym(coqui_dmft.chemistry_to_product_basis(U_t[0]), stats='b')
                  for U_t in Uloc_C]
    if u_scale != 1.0:
        # u_weiss = U - V, so this is U = V + u_scale (U_crpa - V): screening scaled, bare V untouched
        u_weiss_iw = [u_scale * u for u in u_weiss_iw]
        coqui.app_log(1, f"  U screening scaled                   : U = V + {u_scale} (U_crpa - V)  [diagnostic]\n")
    return u_weiss_iw


def _impurity_w_tau(coqui_mpi, Input, Res, iaft, imp_index):
    """
    W_imp(tau) - V (product basis, (nt_half, n, n, n, n)) from this solve: W_imp = U [I - Pi_imp U]^-1 with U the
    impurity's bosonic Weiss field (Vloc + u_weiss_iw) and Pi_imp the (causally fitted) impurity polarization, the
    convention of compute_weiss_boson_w (U = W [I + Pi W]^-1). Used by lqsgw.dc_w = "imp".
    """
    # W_imp = U - U chi U is taken from the solver's own W_iw_data (ctseg_utils.post_process_pi_w: the exact impurity
    # screened interaction from the measured <nn> correlator chi, static h_int part removed), NOT re-derived as
    # U [I - Pi U]^-1: Pi_imp = chi [U chi - I]^-1 is ill-conditioned wherever U chi ~ 1 (La2CuO4 x2-y2: cond 1.9e3,
    # W_imp(0) = -0.8 eV from the re-inversion), while U - U chi U needs no inversion. ctseg's chi is density-density,
    # so (U chi U)_{ij,kl} vanishes unless ij and kl are density pairs (for the density-density h_int ctseg accepts):
    # the [a,a,b,b] elements of W_imp are V + W_iw_data, every other element of W_imp equals U.
    V = np.asarray(Input['Vloc'])
    n = V.shape[0]
    U = np.asarray(Input['u_weiss_iw']) + V[None]
    if Res.get('W_iw_data') is None:
        raise RuntimeError(f"lqsgw.dc_w = \"imp\", impurity {imp_index}: the solver returned no W_imp (W_iw_data).")
    Wdd = np.asarray(Res['W_iw_data'][0])
    if not (Wdd.ndim == 3 and Wdd.shape[1:] == (n, n)):
        raise RuntimeError(f"lqsgw.dc_w = \"imp\", impurity {imp_index}: W_iw_data has shape {Wdd.shape}, expected "
                           f"(nw, {n}, {n}) (density-density, static h_int part removed).")
    if Wdd.shape[0] != U.shape[0]:
        raise RuntimeError(f"lqsgw.dc_w = \"imp\", impurity {imp_index}: W_imp has {Wdd.shape[0]} bosonic frequencies, "
                           f"U has {U.shape[0]}.")
    W = U.copy()
    for a in range(n):
        for b in range(n):
            W[:, a, a, b, b] = V[a, a, b, b] + Wdd[:, a, b]
    w0 = np.array([W[0, a, a, a, a].real for a in range(n)]) * Hartree_eV
    if coqui_mpi.root():
        u0 = np.array([U[0, a, a, a, a].real for a in range(n)]) * Hartree_eV
        winf = np.array([(W[-1, a, a, a, a] - U[-1, a, a, a, a]).real for a in range(n)]) * Hartree_eV
        coqui.app_log(1, f"qpGW+EDMFT: double counting with W_imp = U - U chi_imp U (lqsgw.dc_w = imp), impurity "
                         f"{imp_index}: U(0)_aaaa {np.round(u0, 3)} eV, W_imp(0)_aaaa {np.round(w0, 3)} eV, "
                         f"[W_imp - U](i nu_max)_aaaa {np.round(winf, 4)} eV\n")
    if np.any(w0 <= 0.0):
        raise RuntimeError(f"lqsgw.dc_w = \"imp\", impurity {imp_index}: W_imp(0)_aaaa is not positive "
                           f"({np.round(w0, 3)} eV): chi_imp(0) overscreens U.")
    return iaft.w_to_tau_phsym(W - V[None], stats='b')


def _mott_reference_cycle(mf, h_int, proj_info, dmft_state, qp_backbone, coqui_chkpt_h5, gloc_params, cycle):
    """
    One outer cycle of the Mott reference (``lqsgw.reference = "mott"``, coqui.dmft.mott_ref):
      1. Sigma_M <- Sigma_M + alpha (G_M,loc^-1 - G_loc^-1) and its causal pole fit (skipped while no impurity solution
         exists: Sigma_M = 0, G_M = G_qp, i.e. Stage 1a);
      2. G_M (aux checkpoint embed/iter1);
      3. lattice: the one-shot GW Dyson step on G_M -> main scf/iter{N+1} (W with P^dag (Pi_imp - Pi_DC) P when
         mott.lattice_pi);
      4. U: crpa on G_M (u_mode fixed; the EDMFT U of u_mode edmft is built in the inner loop).
    Sets qp_backbone['ref'] (where G_M lives) and qp_backbone['u_weiss_iw'].
    """
    ref = qp_backbone['mott_ref']
    coqui_mpi = h_int.mpi()
    coqui.app_log(1, f"[GW+EDMFT cycle {cycle}] Mott reference update")
    coqui.app_log(1, "------------------------------------------")
    ref.ensure_aux()
    with HDFArchive(coqui_chkpt_h5, 'r') as ar:
        has_embed = 'embed' in ar.keys()
        g_src = "embed" if has_embed else "scf"
        g_it = ar[f"{g_src}/final_iter"]
    have_imp = has_embed or dmft_state.local_sigma_w is not None

    # 1. the reference local G of the current Sigma_M, and the lattice local G
    if ref.sig is None:
        gp = dict(gloc_params, greens_func_source="scf", greens_func_iteration=qp_backbone['qp_iter'])
        Gref_loc = ref.local_blocks(coqui.downfold_local_gf(mf, gp, projector_info=proj_info), mf)
        ref_name = "G_qp,loc (Sigma_M = 0)"
    else:
        if not ref.has_gm():
            ref.build_gm(mf, proj_info)
        Gref_loc = ref.gloc(mf, proj_info)
        ref_name = f"G_M,loc (cycle {ref.cycle})"
    diag = {}
    if have_imp:
        gp = dict(gloc_params, greens_func_source=g_src, greens_func_iteration=g_it)
        Gloc = ref.local_blocks(coqui.downfold_local_gf(mf, gp, projector_info=proj_info), mf)
        if coqui_mpi.root():
            ref.describe_g(Gref_loc, ref_name)
            ref.describe_g(Gloc, f"G_loc of the lattice ({g_src}/iter{g_it})")
            dmax = max(np.abs(a - b).max() for a, b in zip(Gref_loc, Gloc))
            coqui.app_log(1, f"  max |G_ref,loc - G_loc|(tau) = {dmax:.3e}  (zero at the Mott-reference fixed point)\n")
            diag['gref_minus_gloc'] = dmax
        n_update = int(qp_backbone['mott'].get('n_update', 1))
        for j in range(n_update):
            diag.update(ref.update(Gref_loc, Gloc))
            if j < n_update - 1:
                ref.build_gm(mf, proj_info)
                Gref_loc = ref.gloc(mf, proj_info)
                if coqui_mpi.root():
                    dmax = max(np.abs(a - b).max() for a, b in zip(Gref_loc, Gloc))
                    coqui.app_log(1, f"  refinement {j+1}/{n_update}: max |G_M,loc - G_loc|(tau) = {dmax:.3e}\n")
    else:
        coqui.app_log(1, "  no impurity solution yet: Sigma_M = 0, the reference is G_qp (Stage 1a limit)\n")

    # 2. G_M
    if ref.sig is not None:
        mu_m = ref.build_gm(mf, proj_info)
        G_m = ref.gloc(mf, proj_info)
        if coqui_mpi.root():
            coqui.app_log(1, f"  mu_M = {mu_m*Hartree_eV:.4f} eV")
            ref.describe_g(G_m, f"G_M,loc (cycle {ref.cycle})")
        qp_backbone['ref'] = {'prefix': ref.aux_prefix, 'outdir': ref.outdir, 'source': 'embed', 'iteration': 1}
        diag['mu_M'] = mu_m

        # 3. the lattice of this cycle
        local_pi = dmft_state.local_pi_w if qp_backbone['mott'].get('lattice_pi', False) else None
        dF, dS = ref.lattice_gw(h_int, qp_backbone['full_g'], proj_info, qp_backbone['full_iter'], local_pi=local_pi)
        diag['lattice_dF'], diag['lattice_dSigma'] = dF, dS
    else:
        qp_backbone['ref'] = None

    # 4. U on the reference G
    if qp_backbone['u_mode'] == 'fixed' or qp_backbone['u_weiss_iw'] is None:
        u_params = dict(qp_backbone['u_params'])
        if qp_backbone['ref'] is not None:
            u_params.update({'outdir': ref.outdir, 'prefix': ref.aux_prefix,
                             'greens_func_source': 'embed', 'greens_func_iteration': 1})
        else:
            u_params.update({'greens_func_source': 'scf', 'greens_func_iteration': qp_backbone['qp_iter']})
        coqui.app_log(1, f"  U = {u_params['screen_type']} on {'G_M' if qp_backbone['ref'] else 'G_qp'}"
                         + (f", QP bands [{u_params['crpa_qp_band_first']}, {u_params['crpa_qp_band_last']}]"
                            if 'crpa_qp_band_first' in u_params else
                        f", active states by weight in {u_params['crpa_qp_active_wannier']}"
                        if 'crpa_qp_active_wannier' in u_params else ", active states by projector weight")
                         + (" (initial U of u_mode edmft)" if qp_backbone['u_mode'] == 'edmft' else "") + "\n")
        qp_backbone['u_weiss_iw'] = _lqsgw_u_weiss(h_int, u_params, proj_info, dmft_state, qp_backbone['u_scale'])
        for i, u in enumerate(qp_backbone['u_weiss_iw']):
            Vloc = dmft_state.solver_inputs[i].get('Vloc')
            if Vloc is not None and coqui_mpi.root():
                U, Up, J, _ = coqui_dmft.hubbard_kanamori_coulomb(Vloc + u[0])
                coqui.app_log(1, f"  impurity {i}: U(0) Kanamori U {U*Hartree_eV:.4f}, U' {Up*Hartree_eV:.4f}, "
                                 f"J {J*Hartree_eV:.4f} eV")
                diag[f'imp{i}_U0'] = U * Hartree_eV
    if ref.sig is not None:
        ref.save(diag)
    coqui_mpi.barrier()


def _option2_cycle_diagnostics(mf, proj_info, dmft_state, coqui_chkpt_h5,
                               solver_params_list, prev, cycle, niter, verbose=True):
    """
    Assemble and log ONE Mott-feedback-chain block for this outer cycle, and
    return its fixed-layout trail row (:data:`coqui.dmft.outer_loop.MOTT_CHAIN_TRAIL_LABELS`).

    Where each field comes from:

    ============================  =========================================================
    ``gap_eV``                    ``scf/iter{N}/E_ska`` of the qpGW stage just run
    ``epsilon_inf``               ``scf/iter{N}/epsilon_inf`` (written by ``scr_coulomb_t``)
    ``lambda_nu0``                the ladder-kernel watchdog ``lambda_max(nu = 0)``,
                                  ``scf/iter{N}/lambda_nu0``, written by the C++ stage
                                  (``scr_coulomb_t.cpp``) whenever the ladder was injected
    ``*_imp_minus_dc``            ``dmft_state.local_{sigma,pi}_w`` on the tau axis
                                  (the ``dmft_state.py`` convergence metric)
    ``u_bar_0`` / ``z_b``         impurity 0's ``Vloc + u_weiss_iw``; ``z_b`` only in
                                  retardation mode (a) (``static_u_zb``)
    ``dc_*_staleness``            this cycle's DC against the previous cycle's
    ``band_reorder_count``        maximal-overlap continuation meter on ``MO_skia``
    ``o_c``                       C-window MO character retention
    ``r_nu0``/``r_mid``/``r_top`` the cancellation load
                                  ``||P_imp - P_dc||/||P_dc||`` per nu band, from the same
                                  ``dmft_state.local_pi_w`` that feeds ``pi_imp_minus_dc``
    ``lad_over_dc``               ``||P^lad_loc,orb||/||P_dc||`` from
                                  ``scf/iter{N}/pi_lad_loc_orb_wabcd``
    ============================  =========================================================

    Every step is guarded: a diagnostic must never take a production run down, and any
    field it cannot source stays at the finite ``MISSING`` sentinel.
    """
    ol = outer_loop_diag
    iaft = dmft_state.iaft
    fields = {}

    def _tau_f(d):
        return iaft.w_to_tau(d, stats='f')

    def _tau_b(d):
        return iaft.w_to_tau_phsym(d, stats='b')

    # ---- the lattice stage: gap(H_eff), eps_inf, and the MO set for the trackers -------
    e_ska = mo_skia = ovlp = pi_lad_orb = None
    try:
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            it = ar["scf/final_iter"]
            grp = ar[f"scf/iter{it}"]
            e_ska = np.asarray(grp["E_ska"])
            mo_skia = np.asarray(grp["MO_skia"])
            if "epsilon_inf" in grp.keys():
                fields['epsilon_inf'] = float(np.real(grp["epsilon_inf"]))
            # Ladder-injection meters written by the C++ stage. Absent whenever the
            # ladder was not injected -- the field then stays at MISSING.
            if "lambda_nu0" in grp.keys():
                fields['lambda_nu0'] = float(np.real(grp["lambda_nu0"]))
            if "pi_lad_loc_orb_wabcd" in grp.keys():
                pi_lad_orb = np.asarray(grp["pi_lad_loc_orb_wabcd"])
            ovlp = np.asarray(ar["system/S_skij"])
    # RuntimeError: TRIQS's h5 raises it (not OSError) when the archive or a dataset in it
    # cannot be read. A diagnostic must never take a production run down.
    except (OSError, RuntimeError, KeyError, ValueError, TypeError) as e:
        coqui.app_log(2, f"[DMFT outer loop] lattice-stage fields not available this cycle: {e}")
    fields['gap_eV'] = ol.heff_gap_eV(e_ska, mf.nelec())

    # ---- subspace tracking -------------------------------------------------------------
    proj_mo_c = None
    if mo_skia is not None:
        fields['band_reorder_count'] = ol.count_band_reorderings(
            mo_skia, prev.get('mo_skia'), ovlp)
        try:
            proj_mo_c = ol.project_mo_on_c(
                mo_skia, proj_info['proj_mat'], proj_info['band_window'])
            fields['o_c'] = ol.c_window_overlap(proj_mo_c, prev.get('proj_mo_c'))
        except (KeyError, ValueError, TypeError) as e:
            coqui.app_log(2, f"[DMFT outer loop] o_C not available this cycle: {e}")

    # ---- the impurity/DC channel -------------------------------------------------------
    fields['sigma_imp_minus_dc'] = ol.imp_minus_dc(dmft_state.local_sigma_w, transform=_tau_f)
    fields['pi_imp_minus_dc'] = ol.imp_minus_dc(dmft_state.local_pi_w, transform=_tau_b)

    sigma_dc = dmft_state.local_sigma_w["dc"] if dmft_state.local_sigma_w else None
    pi_dc = dmft_state.local_pi_w["dc"] if dmft_state.local_pi_w else None
    fields['dc_sigma_staleness'] = ol.dc_staleness(sigma_dc, prev.get('sigma_dc'),
                                                   transform=_tau_f)
    fields['dc_pi_staleness'] = ol.dc_staleness(pi_dc, prev.get('pi_dc'), transform=_tau_b)

    # ---- the R(inu) cancellation load --------------------------------------------------
    # Same object as pi_imp_minus_dc above, but NORMALISED by ||P_dc|| and resolved per nu
    # band -- that normalisation is what makes it a cancellation meter rather than a
    # magnitude. Measured on the nu axis the arrays already live on (no tau transform: the
    # ratio is taken node by node, and a tau image would mix the nodes it is separating).
    fields['r_nu0'], fields['r_mid'], fields['r_top'] = \
        ol.r_cancellation_load(dmft_state.local_pi_w)
    fields['lad_over_dc'] = ol.ladder_over_dc(pi_lad_orb, pi_dc)

    # ---- Ubar(0) and Z_B (impurity mode (a)) --------------------------------------------
    try:
        inp = dmft_state.solver_inputs[0]
        v_loc, u_weiss = inp['Vloc'], inp['u_weiss_iw']
        nu = _bosonic_nu_mesh(iaft)
        u_bar = coqui_dmft.total_density_channel(
            coqui_dmft.combine_static_and_retarded_u(v_loc, u_weiss))
        fields['u_bar_0'] = float(np.real(u_bar[0]))
        if solver_params_list[0].get('retardation', 'dynamic') == 'static_u_zb':
            fields['z_b'] = float(coqui_dmft.casula_werner_zb(u_bar, nu))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass

    trail = ol.mott_chain_trail(**fields)
    ol.log_mott_chain(cycle, niter, trail, verbose=verbose)

    prev['sigma_dc'] = None if sigma_dc is None else np.array(sigma_dc, copy=True)
    prev['pi_dc'] = None if pi_dc is None else np.array(pi_dc, copy=True)
    prev['mo_skia'] = mo_skia
    prev['proj_mo_c'] = proj_mo_c
    return trail


def _save_mott_chain_trail(solver_chkpt_h5, trail):
    """Store the Mott-chain trail (one row per outer cycle) in the impurity checkpoint."""
    if not trail:
        return
    try:
        with HDFArchive(solver_chkpt_h5, 'a') as ar:
            if "q5_outer_loop" not in ar.keys():
                ar.create_group("q5_outer_loop")
            grp = ar["q5_outer_loop"]
            grp["mott_chain_trail"] = np.asarray(trail, dtype=float)
            grp["mott_chain_labels"] = list(outer_loop_diag.MOTT_CHAIN_TRAIL_LABELS)
    # RuntimeError: TRIQS's h5 error class for an unwritable/unopenable archive.
    except (OSError, RuntimeError, KeyError) as e:
        coqui.app_log(1, f"[DMFT outer loop] could not store the Mott-chain trail: {e}")


def _gw_loop(mf, h_int, proj_info,
             dmft_state, coqui_chkpt_h5,
             gw_params, embed_params, gw_iter_per_loop):
    if gw_iter_per_loop < 1:
        return

    coqui_mpi = h_int.mpi()
    for gw_iteration in range(gw_iter_per_loop):
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            greens_func_source = "embed" if "embed" in ar.keys() else "scf"
            greens_func_iteration = ar[f"{greens_func_source}/final_iter"]
        coqui_mpi.barrier()

        # GW if gw_params presents
        gw_params["greens_func_source"] = greens_func_source
        gw_params["greens_func_iteration"] = greens_func_iteration
        coqui.run_gw(
            gw_params, h_int = h_int, projector_info = proj_info,
            local_polarizabilities = dmft_state.local_pi_w
        )
        coqui_mpi.barrier()

        # Don't upfold the results if gw_iter_per_loop==1. 
        # Not sure if this is the best choice, but it allows us to skip one upfolding in the common case of 
        # doing just one GW iteration per GW+EDMFT loop, which can save some disk space in the checkpoint h5.
        if gw_iter_per_loop > 1: 
            # Updates GW+EDMFT solution with the latest GW results while keeping the impurity solutions fixed.
            # Upfolding
            coqui.dmft_embed(
                mf, embed_params,
                projector_info = proj_info,
                local_hf_potentials = dmft_state.local_sigma_infty,
                local_sigma_dynamic = dmft_state.local_sigma_w
            )
            coqui_mpi.barrier()


def _edmft_loop(mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, 
               gloc_params, wloc_params, solver_params_list, embed_params,
               iterative_params, num_iter, qp_backbone=None, atomic_seed=False):
    """
    The EDMFT inner loop. With ``atomic_seed`` (one pass, before the first cycle; ``_atomic_seed_pass``) the impurity
    solver is replaced by the Hubbard-I atom (coqui.dmft.atomic_seed) on the levels h0 of the "dc" start: the seed and
    its double counting are stored as impurity iteration 0 and embedded, without damping.
    With ``qp_backbone`` (qpGW+EDMFT Stage 1a, from ``_lqsgw_lattice_stage``):
      - W_loc is the lattice RPA W of G_qp, with no impurity polarization (Stage 1 has no bosonic feedback);
      - the bosonic Weiss field is the fixed Stage-1 U, not [W_loc^-1 + Pi_imp]^-1;
      - the double counting is solve_gw_dc on G_qp,loc: Hartree at U(0) + V, exchange Sigma_x[gamma_qp,loc; V_loc]
        and correlation -G_qp,loc (W_loc - V), i.e. the local C-only part of what the lattice holds.
    The bath G_loc is the full G (``embed``, or ``scf/iterN+1`` before the first embedding) in both cases.
    """

    coqui_mpi = mf.mpi()

    for iteration in range(num_iter):
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            greens_func_source = "embed" if "embed" in ar.keys() else "scf"
            greens_func_iteration = ar[f"{greens_func_source}/final_iter"]
        if qp_backbone is not None and greens_func_source == "scf":
            if greens_func_iteration != qp_backbone['full_iter']:
                raise RuntimeError(f"qpGW+EDMFT: scf/final_iter = {greens_func_iteration}, expected the one-shot "
                                   f"Dyson step scf/iter{qp_backbone['full_iter']}.")
            if qp_backbone['bath'] == 'qp':
                # before the first embedding the QP bath is G_qp itself (Sigma_imp = Sigma_DC)
                greens_func_iteration = qp_backbone['qp_iter']

        # downfold for W_loc
        # greens_func_source and greens_func_iteration should be fixed during the inner loop
        u_mode = qp_backbone.get('u_mode', 'fixed') if qp_backbone is not None else None
        bosonic_edmft = (u_mode == 'edmft' and dmft_state.local_pi_w is not None)
        ghost_ref = qp_backbone.get('ghost_ref') if qp_backbone is not None else None
        local_pi_emb = dmft_state.local_pi_w if (qp_backbone is None or bosonic_edmft) else None
        if ghost_ref is not None:
            # ghost.imp_pi_neutral: W_emb holds the Pi_imp at fixed total shell charge (no-op without the option)
            local_pi_emb = ghost_ref.lattice_pi(local_pi_emb, "W_emb of the Weiss field")
        Vloc, Wloc_t = coqui.downfold_coulomb(
            h_int, wloc_params,
            projector_info=proj_info,
            local_polarizabilities=local_pi_emb
        )
        # qpGW+EDMFT with lqsgw.u_mode = "edmft": Wloc_t above is W_emb (P_qp + P^dag (Pi_imp - Pi_DC) P), used for
        # U = [W_emb^-1 + Pi_imp]^-1; the double counting keeps the lattice's own W_loc[G_qp] (no impurity Pi),
        # the W of the Sigma_c^lat that the DC removes.
        # With the Mott reference and mott.lattice_pi the lattice Sigma_c itself is built with W_emb, so the DC keeps
        # W_emb,loc (Wloc_t above) and no plain downfold is needed.
        lattice_pi = qp_backbone is not None and qp_backbone.get('mott', {}).get('lattice_pi', False) \
            and qp_backbone.get('ref') is not None
        Wqp_t = None
        if bosonic_edmft and not lattice_pi:
            # plain RPA W of the lattice G: no impurity polarization and no stored ladder (ghost.ladder)
            plain = {k: v for k, v in wloc_params.items()
                     if not (k.startswith('pol_vertex') or k.startswith('vertex_'))}
            _, Wqp_t = coqui.downfold_coulomb(h_int, plain, projector_info=proj_info,
                                              local_polarizabilities=None)

        # qpGW+EDMFT: G_qp,loc for the double counting (the LQSGW iteration, rebuilt from its QP spectrum), or G_M,loc
        # of the Mott reference (lqsgw.reference = "mott")
        Gqp_loc_C = None
        if qp_backbone is not None and qp_backbone.get('ghost_gm_loc') is not None:
            # ghost-QSGW reference: G_M,loc of this cycle (the local G the lattice GW step was evaluated on)
            Gqp_loc_C = qp_backbone['ghost_gm_loc']
        elif qp_backbone is not None:
            gqp_params = dict(gloc_params)
            gqp_params["greens_func_source"] = "scf"
            gqp_params["greens_func_iteration"] = qp_backbone['qp_iter']
            if qp_backbone.get('ref') is not None:
                gqp_params.update({'prefix': qp_backbone['ref']['prefix'],
                                   'greens_func_source': qp_backbone['ref']['source'],
                                   'greens_func_iteration': qp_backbone['ref']['iteration']})
            Gqp_t = coqui.downfold_local_gf(mf, gqp_params, projector_info=proj_info)
            Gqp_t = [Gqp_t[:, s] for s in range(Gqp_t.shape[1])]
            if mf.nspin() == 1:
                Gqp_t = [Gqp_t[0], Gqp_t[0].copy()]
            Gqp_loc_C = dmft_state.embedding['1e'].extract(Gqp_t)
        SigLat_loc_C = None
        if qp_backbone is not None and qp_backbone.get('dc_dynamic', 'gw') == 'lattice':
            SigLat_loc_C = _lattice_sigma_loc(mf, coqui_mpi, gloc_params, proj_info, dmft_state,
                                              qp_backbone['full_iter'])

        # downfold for G_loc
        gloc_params["greens_func_source"] = greens_func_source
        gloc_params["greens_func_iteration"] = greens_func_iteration
        Gloc_t = coqui.downfold_local_gf(mf, gloc_params, projector_info=proj_info)

        if coqui_mpi.root():
            dmft_state.iaft.check_leakage(Gloc_t, stats='f', name='Gloc in the full MLWF space')
            dmft_state.iaft.check_leakage_phsym(Wloc_t, stats='b', name='Wloc in the full MLWF space')

        # Convert spin axis → list of length nspin
        Vloc, Wloc_t = [Vloc], [Wloc_t]
        Gloc_t = [Gloc_t[:, s] for s in range(Gloc_t.shape[1])]
        if mf.nspin() == 1:
            Gloc_t = [Gloc_t[0], Gloc_t[0].copy()]
        
        # Extract local Green's function and screened interactions for each impurity
        Gloc_C    = dmft_state.embedding['1e'].extract(Gloc_t)   # block matrix
        Vloc_C    = dmft_state.embedding['2e'].extract(Vloc)
        Wloc_C    = dmft_state.embedding['2e'].extract(Wloc_t)
        Vloc_C    = [ V[0] for V in Vloc_C ]      # spinless
        Wloc_C    = [ W_t[0] for W_t in Wloc_C ]  # spinless
        Wqp_C     = None
        if Wqp_t is not None:
            Wqp_C = [ W_t[0] for W_t in dmft_state.embedding['2e'].extract([Wqp_t]) ]

        if iterative_params.get('af_seed') is not None and mf.nspin() != 2:
            raise RuntimeError("iter_alg.af_seed needs a two-spin mean field (the spin-averaged embedding of a "
                               "one-spin run removes a staggered field).")
        af_rows = []          # per impurity: local moment and static spin splitting (two-spin runs; _af_monitor)
        af_pair = bool(iterative_params.get('af_pair', False))
        af_pair_in = None     # (density matrix, h0) of impurity 0: asymmetry monitor of iter_alg.af_pair
        if af_pair:
            _gs = [[(str(n), int(d)) for n, d in dmft_state.solver_results[i]['gf_struct']]
                   for i in range(len(dmft_state.solver_results))]
            if mf.nspin() != 2 or len(Gloc_C) != 2 or _gs[0] != _gs[1]:
                raise RuntimeError("iter_alg.af_pair needs a two-spin mean field and exactly two impurities with the "
                                   f"same block structure (nspin {mf.nspin()}, {len(Gloc_C)} impurities).")
        for imp_index, (G_t, W_t, V) in enumerate(zip(Gloc_C, Wloc_C, Vloc_C)):
            coqui_dmft.print_title_box(f"IMPURITY {imp_index}")

            solver_params = solver_params_list[imp_index]
            Res, Input = dmft_state.solver_results[imp_index], dmft_state.solver_inputs[imp_index]
            if atomic_seed and Res['Sigma_iw_data'] is not None:
                coqui.app_log(1, f"atomic seed: impurity {imp_index} already has a solution (restart); kept.\n")
                continue
            Input['Gloc_t'] = G_t
            Input['Wloc_t'] = coqui_dmft.chemistry_to_product_basis(W_t)
            Input['Vloc'] = coqui_dmft.chemistry_to_product_basis(V)

            coqui_dmft.fit_local_results_boson(
                Input, dmft_state.iaft, solver_params.get("causal_projection")
            )

            # Save previous Weiss fields before updating (for convergence check)
            prev_g_weiss_iw = Input.get('g_weiss_iw')
            prev_u_weiss_iw = Input.get('u_weiss_iw')

            # Fermionic and bosonic Weiss fields
            Res_w = Res
            if ghost_ref is not None and bosonic_edmft and Res['Sigma_iw_data'] is not None and Res['Pi_iw_data']:
                # ghost.imp_pi_neutral_weiss: the Pi of U = [W_emb^-1 + Pi]^-1 (the solver's Pi_imp without the option)
                Res_w = dict(Res)
                Res_w['Pi_iw_data'] = [ghost_ref.weiss_pi(np.asarray(Res['Pi_iw_data'][0]))] \
                    + list(Res['Pi_iw_data'][1:])
            Input['g_weiss_iw'], Input['u_weiss_iw'] = _compute_weiss_fields(
                coqui_mpi, Res_w, Input, solver_params, dmft_state.iaft
            )
            if qp_backbone is None and iterative_params.get('u_scale', 1.0) != 1.0:
                # iter_alg.u_scale (diagnostic): U = V + u_scale (U - V) for the solver, the level tracking and the
                # static DC; the dynamic DC below keeps the lattice W_loc
                _us = iterative_params['u_scale']
                _u0 = np.asarray(Input['u_weiss_iw'])[0]
                _v = np.asarray(Input['Vloc'])
                _intra = lambda u: float(np.mean([(_v[a, a, a, a] + u[a, a, a, a]).real
                                                  for a in range(_v.shape[0])])) * Hartree_eV
                Input['u_weiss_iw'] = _us * np.asarray(Input['u_weiss_iw'])
                coqui.app_log(1, f"iter_alg.u_scale: impurity {imp_index}, U = V + {_us} (U - V) [diagnostic]: "
                                 f"intra-orbital U(0) {_intra(_u0):.4f} -> {_intra(_us * _u0):.4f} eV\n")
            if qp_backbone is not None and bosonic_edmft and Res['Sigma_iw_data'] is not None:
                # lqsgw.u_mode = "edmft": keep U = [W_emb^-1 + Pi_imp]^-1 from _compute_weiss_fields
                coqui.app_log(1, "qpGW+EDMFT: bosonic Weiss field U = [W_emb^-1 + Pi_imp]^-1 (lqsgw.u_mode = edmft)\n")
            elif qp_backbone is not None:
                # qpGW+EDMFT Stage 1: the bosonic Weiss field is the fixed U of the lattice stage
                Input['u_weiss_iw'] = qp_backbone['u_weiss_iw'][imp_index].copy()
                if Res['Sigma_iw_data'] is None and solver_params.get('init_imp_results', 'dc') in ('dc', 'atomic'):
                    # First iteration: Sigma_imp starts at Sigma_DC itself (G_qp,loc, fixed U), not at the local
                    # GW of the bath G with the [W^-1 + Pi_rpa]^-1 interaction of init_weiss_fields_w.
                    # init_imp_results = "atomic" (seed pass): the same Weiss field, whose h0 is the atom's h_loc.
                    gqp_t = coqui_dmft.blk_arr_to_arr(Gqp_loc_C[imp_index], Input['gf_struct'])
                    vhf_init = coqui_dmft.eval_hf_dc(
                        -dmft_state.iaft.tau_interpolate(gqp_t, dmft_state.iaft.beta, stats='f')[0],
                        Input['Vloc'], Input['u_weiss_iw'][0] + Input['Vloc'])
                    sigma_init = dmft_state.iaft.tau_to_w(coqui_dmft.eval_gw_dc_t(
                        gqp_t, coqui_dmft.dd_mask_w(Input['Wloc_t']) if qp_backbone.get('dc_dd', False)
                        else Input['Wloc_t']), stats='f')
                    if SigLat_loc_C is not None:
                        # the dynamic DC is the lattice's local Sigma_c: start Sigma_imp there
                        sigma_init = dmft_state.iaft.tau_to_w(
                            coqui_dmft.blk_arr_to_arr(SigLat_loc_C[imp_index], Input['gf_struct']), stats='f')
                    gloc_t_mat = coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input['gf_struct'])
                    Input['g_weiss_iw'] = coqui_dmft.compute_weiss_fermion_w(
                        dmft_state.iaft.tau_to_w(gloc_t_mat, stats='f'), vhf_init, sigma_init)
            Input['u_weiss_iw'] = coqui_dmft.fit_u_weiss(
                Input['u_weiss_iw'], dmft_state.iaft, solver_params.get("causal_projection")
            )

            # Causality monitor: meters U(inu) = Vloc + u_weiss_iw AFTER the causal
            # projection of fit_u_weiss (bath_fit.py), so it reports the object the
            # solver actually receives. Non-fatal.
            causality = coqui_dmft.monitor_u_causality(
                Input['Vloc'], Input['u_weiss_iw'], _bosonic_nu_mesh(dmft_state.iaft),
                imp_index=imp_index, verbose=coqui_mpi.root()
            )

            if iterative_params.get('u_tracking', False):
                # iter_alg.u_tracking: the impurity levels follow the Weiss interaction of this cycle
                Input['g_weiss_iw'] = _u_tracking_weiss(
                    dmft_state, Input, solver_chkpt_h5, imp_index, iterative_params.get('mixing', 0.7),
                    solver_params.get('screen_j', False))

            # h0: (nspin, norb, norb), delta_iw: (niw, nspin, norb, norb)
            Input['h0'], Input['delta_iw'] = _extract_h0_and_delta(
                Input['g_weiss_iw'], dmft_state.iaft, int(iterative_params.get('h0_tail_mult', 10))
            )

            # Impurity retardation policy. "dynamic" (default) is a pass-through.
            delta_iw_solver, Vloc_solver, u_weiss_iw_solver, z_b = \
                coqui_dmft.apply_impurity_retardation_mode(
                    Input['delta_iw'], Input['u_weiss_iw'], Input['Vloc'],
                    _bosonic_nu_mesh(dmft_state.iaft),
                    mode=solver_params.get('retardation', 'dynamic'),
                    static_u_source=solver_params.get('static_u_source', 'u0'),
                    name=f"impurity {imp_index}"
                )
            # static U(0): the solver's levels carry the polaron shift D0_aa(0)/2, added back to Sigma_infty below
            h0_solver, level_shift = _static_level_shift(Input['h0'], Input['u_weiss_iw'], solver_params,
                                                         f"impurity {imp_index}")

            Ub, Ubp, Jb_spin, Jb_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc'])
            U, Up, J_spin, J_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc']+Input['u_weiss_iw'][0])
            gloc_t_arr = coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"])
            dm = -dmft_state.iaft.tau_interpolate(gloc_t_arr, dmft_state.iaft.beta, 'f')[0]
            g_beta_half = -dmft_state.iaft.tau_interpolate(gloc_t_arr, dmft_state.iaft.beta/2, 'f')[0]
            Input['density'] = (np.diag(dm[0]).sum() + np.diag(dm[1]).sum()).real
            if qp_backbone is not None and coqui_mpi.root():
                gqp_arr = coqui_dmft.blk_arr_to_arr(Gqp_loc_C[imp_index], Input["gf_struct"])
                dm_qp = -dmft_state.iaft.tau_interpolate(gqp_arr, dmft_state.iaft.beta, 'f')[0]
                coqui.app_log(1, f"qpGW+EDMFT: local occupancy of the bath G {Input['density']:.4f}, of G_qp "
                                 f"{(np.diag(dm_qp[0]).sum() + np.diag(dm_qp[1]).sum()).real:.4f}\n")
            coqui.app_log(1, "Bare/static orbital-averaged interactions for the impurity")
            coqui.app_log(1, "----------------------------------------------------------")
            coqui.app_log(1, f"  intra-orbital                  = {Ub*Hartree_eV:.4f}, {U*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  inter-orbital                  = {Ubp*Hartree_eV:.4f}, {Up*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (spin-flip)    = {Jb_spin*Hartree_eV:.4f}, {J_spin*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (pair-hopping) = {Jb_pair*Hartree_eV:.4f}, {J_pair*Hartree_eV:.4f} eV\n")

            # For metals, beta * G(beta/2) saturates with increasing beta
            # For insulators, beta * G(beta/2) decays exponentially to zero with increasing beta
            coqui.app_log(1, "Spectral weight proxy at Fermi level (eV^-1): A(w) ~ -beta/pi * G_loc(tau=beta/2)")
            coqui.app_log(1, "--------------------------------------------------------------")
            coqui.app_log(1, f"  Spin up:   {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[0]).real / Hartree_eV}")
            coqui.app_log(1, f"  Spin down: {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[1]).real / Hartree_eV}\n")

            coqui.app_log(1, "Local densities ")
            coqui.app_log(1, "-------------------")
            coqui.app_log(1, f"  Total: {Input['density']:.4f}")
            coqui.app_log(1, f"  Spin up: {np.diag(dm[0]).real}")
            coqui.app_log(1, f"  Spin down: {np.diag(dm[1]).real}\n")

            dmft_state.save_impurity_inputs(solver_chkpt_h5, imp_index)

            if af_pair and imp_index == 0:
                af_pair_in = (np.array(dm), np.array(Input['h0']))
            if af_pair and imp_index == 1:
                # iter_alg.af_pair: impurity 1 is not solved. Its stored results (impurity and double counting,
                # after damping and seeds) are those of impurity 0 with the two spins exchanged; its inputs above
                # are its own (saved), and their distance from the spin-exchanged inputs of impurity 0 measures how
                # far the lattice is from the antiferromagnetic relation between the two sites.
                _d_dm = np.max(np.abs(np.einsum('saa->sa', dm).real
                                      - np.einsum('saa->sa', af_pair_in[0]).real[::-1]))
                _d_h0 = np.max(np.abs(np.einsum('saa->sa', np.asarray(Input['h0'])).real
                                      - np.einsum('saa->sa', af_pair_in[1]).real[::-1])) * Hartree_eV
                coqui.app_log(1, f"iter_alg.af_pair: impurity 1 = impurity 0 with the spins exchanged (not solved). "
                                 f"Inputs of impurity 1 vs spin-exchanged inputs of impurity 0: max |dn| "
                                 f"{_d_dm:.5f}, max |dh0| {_d_h0:.4f} eV\n")
                _af_pair_copy(dmft_state.solver_results[0], Res)
                if coqui_mpi.root():
                    af_rows.append((np.diag(dm[0]).real - np.diag(dm[1]).real, _static_spin_splitting(Res),
                                    (dmft_state.iaft.beta / np.pi) * np.array([np.diag(g_beta_half[s]).real
                                                                               for s in (0, 1)]) / Hartree_eV))
                dmft_state.save_impurity_results(solver_chkpt_h5, imp_index)
                continue

            if atomic_seed:
                # init_imp_results = "atomic": the Hubbard-I atom on h0 replaces the solver (coqui.dmft.atomic_seed)
                Res.update(_atomic_seed_results(coqui_mpi, dmft_state, Input, Res, solver_params, Vloc_solver,
                                                u_weiss_iw_solver, Gqp_loc_C[imp_index] if Gqp_loc_C is not None
                                                else None, imp_index, h0=h0_solver))
                _add_static_level_shift(Res, level_shift)
                if coqui_mpi.root():
                    A_w0 = float(np.mean((dmft_state.iaft.beta / np.pi)
                                         * np.diag(g_beta_half[0] + g_beta_half[1]).real)) * 0.5
                    w1_idx = np.where(dmft_state.iaft.wn_mesh(stats='fermion') == 1)[0][0]
                    sigma_w0 = float(np.mean(np.concatenate([np.diag(b[w1_idx]).imag for b in Res['Sigma_iw_data']])))
                    Res['convergence'] = np.array([U, A_w0, -1.0, -1.0, -1.0, -1.0, sigma_w0])
                    Res['causality'] = coqui_dmft.causality_trail(causality)
            else:
                # Convert CoQuí outputs to TRIQS containers
                _check_h0_offdiag(h0_solver, Res['gf_struct'], solver_params, f"impurity {imp_index}")
                h0, delta_iw, h_int, u_weiss_iw = coqui_dmft.to_triqs_containers(
                    h0_solver, delta_iw_solver, Vloc_solver, u_weiss_iw_solver,
                    dmft_state.iaft, gf_struct = Res['gf_struct'],
                    triqs_iw_mesh = {"fermion": Res['iw_mesh_f'], "boson": Res['iw_mesh_b']},
                    density_hamiltonian = True, real_hamiltonian = True,
                    screen_j_in_u_dd = solver_params.get('screen_j', False)
                )

                # Analyze block symmetry
                if solver_params.get('degenerate_blk') is None and solver_params.get('degenerate_blk_thresh'):
                    coqui.app_log(2, "Analyzing block symmetries via the hybridization function...\n")
                    # Cache the result so subsequent EDMFT iterations skip re-analysis
                    solver_params['degenerate_blk'] = modest.analyze_degenerate_blocks(
                        delta_iw, threshold=solver_params['degenerate_blk_thresh']
                    )
                degenerate_blk = solver_params.get('degenerate_blk')
                if degenerate_blk is not None:
                    coqui_dmft.print_degenerate_blks(degenerate_blk, Res['gf_struct'])
                    delta_iw   = modest.symmetrize(delta_iw, degenerate_blk)
                    h0         = coqui_dmft.symmetrize_h0_op(h0, degenerate_blk, Res['gf_struct'])
                    h_int      = coqui_dmft.symmetrize_h_int_op(h_int, degenerate_blk, Res['gf_struct'])
                    u_weiss_iw = coqui_dmft.symmetrize_blk2_gf(u_weiss_iw, degenerate_blk, Res['gf_struct'])

                # Call impurity solver, and store sigma_imp, vhf_imp, and pi_imp in "Res"
                Res.update(
                    _solver_inner_loop(coqui_mpi, h0, delta_iw, u_weiss_iw, h_int, Input['density'],
                                       c3l_inputs=_c3l_inputs(solver_params, Vloc_solver, u_weiss_iw_solver, dm,
                                                              imp_index),
                                       mu_start=_mu_imp_start(Res), **solver_params)
                )
                _add_static_level_shift(Res, level_shift)
                # convert from triqs Gf to numpy arrays and ir mesh
                Res.update(coqui_dmft.imp_results_to_raw_data(
                    Res['G_iw'], Res['Sigma_iw'], Res['W_iw'], Res['Pi_iw'], dmft_state.iaft)
                )
                # Causal projection
                coqui_dmft.fit_impurity_results_boson(
                    Res, dmft_state.iaft, solver_params.get("causal_projection"))
                coqui_dmft.fit_impurity_results_fermion(
                    Res, dmft_state.iaft, solver_params.get("causal_projection"))

                conv_metrics = _edmft_convergence_check(coqui_mpi, imp_index, Input, Res, dmft_state.iaft,
                                                        prev_g_weiss_iw, prev_u_weiss_iw)

                # Store convergence metrics array: [U_w0, A_w0, diff_g, diff_g_weiss, diff_u_weiss, diff_w, Sigma_w1]
                if coqui_mpi.root():
                    A_w0  = float(np.mean((dmft_state.iaft.beta / np.pi) * np.diag(g_beta_half[0]+g_beta_half[1]).real)) * 0.5

                    w1_idx = np.where(dmft_state.iaft.wn_mesh(stats='fermion') == 1)[0][0]
                    sigma_w0 = 0.0
                    norb_tot = 0
                    for sigma_blk in Res['Sigma_iw_data']:
                        sigma_w0 += np.sum(np.diag(sigma_blk[w1_idx]).imag)
                        norb_tot += sigma_blk.shape[1]  # number of orbitals in the block
                    sigma_w0 = sigma_w0 / norb_tot  # average over all orbitals

                    Sigma_imp_iw0 = Res['Sigma_iw_data']
                    Res['convergence'] = np.array([
                        U, A_w0,
                        conv_metrics['diff_g'], conv_metrics['diff_g_weiss'],
                        conv_metrics['diff_u_weiss'], conv_metrics['diff_w'],
                        sigma_w0
                    ])
                    # Causality trail: [hermiticity_max, dd_monotonicity_flips,
                    #              min eig(U(0)-U(inu_max)), max eig(U(0)-U(inu_max))]
                    Res['causality'] = coqui_dmft.causality_trail(causality)

            # GW double counting contributions (current implementation uses Gloc/Wloc inputs;
            # qpGW+EDMFT uses G_qp,loc, the propagator of the lattice diagrams it replaces)
            dc_on_gqp = qp_backbone is not None and qp_backbone.get('dc_g', 'qp') == 'qp'
            W_dc = (coqui_dmft.chemistry_to_product_basis(Wqp_C[imp_index]) if Wqp_C is not None
                    else Input['Wloc_t'])
            if qp_backbone is not None and qp_backbone.get('dc_w', 'lattice') == 'imp':
                # lqsgw.dc_w = "imp": the W of the GW double counting is the impurity's own screened interaction
                # W_imp = U [I - Pi_imp U]^-1 of this solve, so Sigma_imp - Sigma_DC is the beyond-GW (vertex) part of
                # the impurity self-energy (the GW+EDMFT DC functional at the impurity fixed point).
                W_dc = _impurity_w_tau(coqui_mpi, Input, Res, dmft_state.iaft, imp_index)
            if qp_backbone is not None and qp_backbone.get('reference') == 'ghost':
                # ghost-QSGW reference: the static DC is the local HF on G_M,loc (the G the lattice GW step used)
                dc_on_gqp = True
            Res.update(
                coqui_dmft.solve_gw_dc(
                    coqui_dmft.blk_arr_to_arr(
                        Gqp_loc_C[imp_index] if dc_on_gqp else Input['Gloc_t'], Res['gf_struct']),
                    Input['Vloc'], W_dc, Input['u_weiss_iw'],
                    dmft_state.iaft, density_only=True,
                    gf_struct=Res['gf_struct'],
                    dd_dynamic=bool(qp_backbone is not None and qp_backbone.get('dc_dd', False))
                )
            )
            if qp_backbone is not None and qp_backbone.get('reference') == 'comdmft':
                # ComDMFT lattice: the whole DC (static and dynamic) is inside H_nl(k)
                Res['Sigma_iw_dc_data'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_iw_dc_data']]
                Res['Sigma_infty_dc'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_infty_dc']]
            if qp_backbone is not None and qp_backbone.get('reference') == 'ghost':
                # ghost-QSGW reference: the local GW correlation was removed from the lattice before its QP map
                # (coqui.dmft.ghost_ref), so the embedded dynamic DC is zero and the bath lattice is
                # static H_x(k) + P^dag Sigma_imp(iw) P: causal by construction.
                Res['Sigma_iw_dc_data'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_iw_dc_data']]
                # ghost.ladder: Pi_DC = bubble + the frozen local static-rung ladder (no-op without the option)
                Res['Pi_iw_dc_data'] = qp_backbone['ghost_ref'].with_ladder_dc(imp_index, Res['Pi_iw_dc_data'])
            if SigLat_loc_C is not None:
                # lqsgw.dc_dynamic = "lattice": the dynamic DC is the lattice's own local Sigma_c, so the embedded
                # lattice's local self-energy is exactly Sigma_imp (static DC unchanged)
                Res['Sigma_iw_dc_data'] = coqui_dmft.arr_to_blk_arr(
                    dmft_state.iaft.tau_to_w(
                        coqui_dmft.blk_arr_to_arr(SigLat_loc_C[imp_index], Res['gf_struct']), stats='f'),
                    Res['gf_struct'])
            if qp_backbone is not None and qp_backbone.get('dc_shift', 0.0) != 0.0:
                # lqsgw.dc_shift (diagnostic): rigid shift of the static DC on every impurity orbital
                shift = qp_backbone['dc_shift'] / Hartree_eV
                Res['Sigma_infty_dc'] = [np.asarray(b) + shift * np.eye(np.asarray(b).shape[-1])
                                         for b in Res['Sigma_infty_dc']]
            if atomic_seed:
                # the seed is stored undamped as impurity iteration 0 (a restart's previous solution)
                _finish_atomic_seed(Res, embed_params.get('corr_only', False), imp_index)
                dmft_state.save_impurity_results(solver_chkpt_h5, imp_index)
                Res.pop('atomic_seed', None)
                continue

            # mixing impurity and dc solutions to facilitate convergence
            dmft_state.damp_impurity_results(
                solver_chkpt_h5, mixing=iterative_params.get('mixing', 0.7), impurity_indices=[imp_index],
                mix_in_first_iter=iterative_params.get('mix_in_first_iter', True)
            )
            if qp_backbone is not None and qp_backbone.get('reference') in ('ghost', 'comdmft'):
                # the damping mixes in the previous iteration's DC (a Stage 1a warm start carries a dynamic one):
                # the ghost / ComDMFT bath has no dynamic DC, exactly
                Res['Sigma_iw_dc_data'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_iw_dc_data']]
            if qp_backbone is not None and qp_backbone.get('reference') == 'comdmft':
                Res['Sigma_infty_dc'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_infty_dc']]
            if iterative_params.get('seed') is not None:
                # iter_alg.seed: Mott-pole floor on the stored Sigma_imp for the first cycles of this run
                _seed_mott_pole(dmft_state, Res, dm, iterative_params['seed'], imp_index)
            if iterative_params.get('af_seed') is not None:
                # iter_alg.af_seed: staggered floor on the static spin splitting for the first cycles of this run
                _seed_af(dmft_state, Res, iterative_params['af_seed'], imp_index)
            if mf.nspin() == 2 and coqui_mpi.root():
                af_rows.append((np.diag(dm[0]).real - np.diag(dm[1]).real, _static_spin_splitting(Res),
                                (dmft_state.iaft.beta / np.pi) * np.array([np.diag(g_beta_half[s]).real
                                                                           for s in (0, 1)]) / Hartree_eV))

            # save solver results for current impurity
            dmft_state.save_impurity_results(solver_chkpt_h5, imp_index)

        if af_rows:
            _af_monitor(dmft_state, af_rows)

        # Embed impurity results
        dmft_state.embed_impurity_results()

        # Upfolding
        coqui.dmft_embed(
            mf, embed_params,
            projector_info = proj_info,
            local_hf_potentials = dmft_state.local_sigma_infty,
            local_sigma_dynamic = dmft_state.local_sigma_w
        )
        dmft_state.iteration += 1
        coqui_mpi.barrier()


def _atomic_seed_needed(dmft_state, solver_params_list):
    """True if an impurity without a stored solution asks for init_imp_results = "atomic". All impurities without a
    solution must then ask for it (the seed pass embeds every impurity)."""
    fresh = [i for i, Res in enumerate(dmft_state.solver_results) if Res['Sigma_iw_data'] is None]
    inits = {i: str(solver_params_list[i].get('init_imp_results', 'dc')) for i in fresh}
    if 'atomic' not in inits.values():
        return False
    other = {i: v for i, v in inits.items() if v != 'atomic'}
    if other:
        raise ValueError(f"init_imp_results = \"atomic\": impurities {sorted(other)} have no solution and ask for "
                         f"{sorted(set(other.values()))}; the atomic seed pass embeds every impurity, so give all "
                         f"impurities without a stored solution init_imp_results = \"atomic\".")
    return True


def _atomic_seed_pass(mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, gloc_params, wloc_params,
                      solver_params_list, embed_params, iterative_params, lattice_solver, option2, qp_backbone):
    """
    init_imp_results = "atomic": one EDMFT pass before the first GW+EDMFT cycle in which the impurity solver is
    replaced by the Hubbard-I atom (``_edmft_loop(atomic_seed=True)``). Its inputs are those of the first iteration of
    a "dc" start (G_loc, W_loc, U, and the Weiss field G0^-1 = G_loc^-1 + Sigma_DC whose h0 is the atom's level), its
    double counting is the usual one, and the seed is stored as impurity iteration 0 and embedded (dmft_embed): the
    state a restart from a Mott-insulating impurity solution would be in. The first cycle then builds its bath from
    the embedded (gapped) lattice G and its Weiss field from the seed. With lqsgw.reference = "mott" the seed pass
    runs on the Stage 1a reference (Sigma_M = 0: U and the double counting on G_qp) and the first cycle's Sigma_M
    update fits the gapped G_loc, so the reference G_M, the lattice, U and the DC of cycle 1 carry the gap.
    """
    if option2:
        raise NotImplementedError("init_imp_results = \"atomic\" is not implemented for outer_loop = \"option2\".")
    if qp_backbone is not None and qp_backbone['reference'] not in ('qp', 'mott'):
        raise NotImplementedError(f"init_imp_results = \"atomic\" is implemented for lqsgw.reference = \"qp\" and "
                                  f"\"mott\" (got {qp_backbone['reference']!r}).")
    coqui.app_log(1, "Atomic (Hubbard-I) seed pass: init_imp_results = \"atomic\"")
    coqui.app_log(1, "--------------------------------------------------------")
    coqui.app_log(1, "  the impurity solution of this pass is the Hubbard-I atom on the levels of the \"dc\" start; it is "
                     "embedded before the first cycle (stored as impurity iteration 0)")
    if not embed_params.get('corr_only', False):
        coqui.app_log(1, "  corr_only = false: the static part of the seed (atomic Hartree-Fock, h_self, -mu_at) is "
                         "embedded with its double counting\n")
    else:
        coqui.app_log(1, "  WARNING: corr_only = true embeds the dynamic part of the seed only; its static part is set "
                         "to the static DC (levels of the \"dc\" start). corr_only = false is recommended for a Mott "
                         "start.\n")
    if qp_backbone is not None and qp_backbone['reference'] == 'mott':
        # Stage 1a reference for the seed pass: U on G_qp (Sigma_M = 0, no impurity solution yet)
        _mott_reference_cycle(mf, h_int, proj_info, dmft_state, qp_backbone, coqui_chkpt_h5, gloc_params, 0)
        coqui.app_log(1, "  lqsgw.reference = \"mott\": the seed pass uses Sigma_M = 0 (U and DC on G_qp); cycle 1 fits "
                         "Sigma_M to the seeded G_loc\n")
    _set_wloc_source(lattice_solver, qp_backbone, coqui_chkpt_h5, wloc_params, embed_params)
    mf.mpi().barrier()
    _edmft_loop(mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, gloc_params, wloc_params,
                solver_params_list, embed_params, iterative_params, 1, qp_backbone=qp_backbone, atomic_seed=True)


def _atomic_seed_results(coqui_mpi, dmft_state, Input, Res, solver_params, Vloc_solver, u_weiss_iw_solver, Gqp_loc,
                         imp_index, h0=None):
    """
    The Hubbard-I seed of one impurity in the solver-result layout (coqui.dmft.atomic_seed): h_loc = h0 of this
    iteration's Weiss field (block-projected), U(0) = Vloc_solver + u_weiss_iw_solver(i nu = 0) (what the solver
    receives), h_self from u_weiss_iw_solver(0), target filling ``init_atomic.filling`` or the rounded occupancy of
    G_qp,loc (qpGW+EDMFT) / G_loc. Sigma_iw_data and G_iw_data are the exact Lehmann values on the IR mesh (no DLR
    fit); Pi/W/Chi are zero here (``_finish_atomic_seed`` sets Pi_imp = Pi_DC).
    """
    from triqs.gfs import BlockGf, Gf
    from coqui.dmft.atomic_seed import AtomicSeed, default_interaction
    iaft = dmft_state.iaft
    gf_struct = [(str(n), int(d)) for n, d in Res['gf_struct']]
    opts = solver_params.get('init_atomic', {}) or {}
    if Gqp_loc is not None:
        g = coqui_dmft.blk_arr_to_arr(Gqp_loc, gf_struct)
        dm_ref = -iaft.tau_interpolate(g, iaft.beta, 'f')[0]
        density, src = float(np.einsum('saa->', dm_ref).real), "G_qp,loc"
    else:
        density, src = float(Input['density']), "G_loc"
    h0 = np.asarray(Input['h0'] if h0 is None else h0)    # the solver's h0 (static U: incl. the level shift)
    h0 = coqui_dmft.blk_arr_to_arr(coqui_dmft.arr_to_blk_arr(h0, gf_struct), gf_struct)
    u0 = np.asarray(u_weiss_iw_solver)[0]
    seed = AtomicSeed(h0, np.asarray(Vloc_solver) + u0, gf_struct, iaft.beta, filling=opts.get('filling'),
                      density=density, u0_pb=u0, interaction=default_interaction(solver_params),
                      spin_average=True, degeneracy_tol=float(opts.get('degeneracy_tol', 1e-6)))
    coqui.app_log(1, seed.summary(f"impurity {imp_index} (occupancy of {src} {density:.4f}"
                                  + (", filling given by init_atomic.filling)" if opts.get('filling') is not None
                                     else ")")))
    iw_ir = 1j * iaft.wn_mesh('f') * np.pi / iaft.beta
    G_ir, S_ir = seed.evaluate(iw_ir)
    w1 = int(np.where(iaft.wn_mesh('f') == 1)[0][0])
    coqui.app_log(1, f"  Im Sigma_seed(iw_0) diag (eV)    = {np.round(np.diag(S_ir[w1, 0]).imag * Hartree_eV, 4)}\n"
                     f"  -beta/pi G_at(beta/2) (1/eV)     = "
                     f"{np.round((iaft.beta / np.pi) * np.diag(-iaft.tau_interpolate(iaft.w_to_tau(G_ir, 'f'), iaft.beta / 2, 'f')[0][0]).real / Hartree_eV, 6)}\n")
    mesh_f = Res['iw_mesh_f']
    iw_dlr = np.array([complex(w.value) for w in mesh_f])
    G_dlr, S_dlr = seed.evaluate(iw_dlr)
    G_iw = BlockGf(mesh=mesh_f, gf_struct=gf_struct)
    Sigma_iw = BlockGf(mesh=mesh_f, gf_struct=gf_struct)
    for (name, _), gb, sb in zip(gf_struct, coqui_dmft.arr_to_blk_arr(G_dlr, gf_struct),
                                 coqui_dmft.arr_to_blk_arr(S_dlr, gf_struct)):
        G_iw[name].data[:] = gb
        Sigma_iw[name].data[:] = sb
    Pi_iw = Gf(mesh=Res['iw_mesh_b'], target_shape=(seed.norb, seed.norb))
    Pi_iw.zero()
    occ = {}
    for (name, i), (s, a) in zip(seed.fops, seed.so):
        occ.setdefault(name, []).append(seed.occupations[s, a])
    return {
        'G_iw': G_iw, 'Sigma_iw': Sigma_iw,
        'Sigma_infty': [np.ascontiguousarray(b.real) for b in coqui_dmft.arr_to_blk_arr(seed.sigma_infty, gf_struct)],
        'Pi_iw': Pi_iw, 'W_iw': Pi_iw.copy(), 'Chi_iw': Pi_iw.copy(),
        'orbital_occupations': {k: np.array(v) for k, v in occ.items()},
        # mu_imp = mu_at: the seed's level correction (Sigma_seed carries -mu_at), the start of the next ebimp mu search
        'average_order': 0.0, 'average_sign': 1.0, 'mu_imp': float(seed.mu_at), 'density': float(seed.occupations.sum()),
        'G_iw_data': coqui_dmft.arr_to_blk_arr(G_ir, gf_struct),
        'Sigma_iw_data': coqui_dmft.arr_to_blk_arr(S_ir, gf_struct),
        'atomic_seed': {'filling': seed.filling, 'mu_at': seed.mu_at, 'gap': seed.gap, 'degeneracy': seed.degeneracy,
                        'interaction': seed.interaction, 'beta': seed.beta},
    }


def _finish_atomic_seed(Res, corr_only, imp_index):
    """After the double counting of the seed pass: the bosonic part of the seed is the DC one (Pi_imp = Pi_DC, so the
    seed changes no screening), and with corr_only = true (static parts not embedded) the static part of the seed is
    the static DC, so the next Weiss field keeps the levels of the "dc" start."""
    Res['Pi_iw_data'] = [np.array(p, dtype=complex, copy=True) for p in Res['Pi_iw_dc_data']]
    Res['W_iw_data'] = [np.zeros_like(np.asarray(p, dtype=complex)) for p in Res['Pi_iw_dc_data']]
    if corr_only:
        Res['Sigma_infty'] = [np.array(b, copy=True) for b in Res['Sigma_infty_dc']]
    d = np.concatenate([np.diag(np.asarray(a) - np.asarray(b)).real
                        for a, b in zip(Res['Sigma_infty'], Res['Sigma_infty_dc'])])
    coqui.app_log(1, f"atomic seed, impurity {imp_index}: (Sigma_seed,infty - Sigma_DC,infty) diag = "
                     f"{np.round(d * Hartree_eV, 4)} eV (embedded static correction"
                     f"{', zero: corr_only = true' if corr_only else ''}); Pi_imp = Pi_DC\n")


def _u_tracking_weiss(dmft_state, Input, solver_chkpt_h5, imp_index, mixing, screen_j):
    """iter_alg.u_tracking = true: fermionic Weiss field whose levels follow the bosonic Weiss field of this cycle.

    The static part of G0^-1 = G_loc^-1 + Sigma_imp carries the stored Sigma_imp,infty, i.e. the Hartree term of the
    Weiss interactions of the *earlier* cycles, damped (U_mix of ghost_ref.hartree_u_mixture), while the solver
    receives the U of this cycle. With N electrons on the impurity a change dU of U(0) between two cycles moves every
    impurity level by about dU (N - 1/2) before the stored term follows: 1.4 eV x 8.8 = 12 eV for the five Cu d
    orbitals of La2CuO4 when a gap opens in the lattice, and the impurity loses 1.7 electrons in one cycle.
    Here the static mean-field shift of dU = U(0) - U_mix(0) at the local density n of G_loc,
        shift(c) = sum_{c' != c} dU(c, c') n(c') + dU(c, c) / 2,    c = (spin, orbital),
    is added to G0^-1 (the levels are lowered by it; the c' = c term is the n^2 = n piece of the retarded
    density-density interaction). At self-consistency U = U_mix and the shift vanishes: the fixed point is unchanged.
    """
    from coqui.dmft.ghost_ref import hartree_u_mixture
    import triqs.utility.mpi as mpi
    last = dmft_state.iteration - 1
    res = None
    if mpi.is_master_node() and last >= 0:
        try:
            res = hartree_u_mixture(solver_chkpt_h5, last, imp_index, mixing)
        except (RuntimeError, KeyError):
            res = None
    res = mpi.bcast(res)
    g0 = np.array(Input['g_weiss_iw'], dtype=complex)
    if res is None:
        coqui.app_log(1, f"iter_alg.u_tracking: impurity {imp_index}, no stored Weiss interaction before iteration "
                         f"{dmft_state.iteration}: no level shift\n")
        return g0
    u_mix, u_last, n_used = res
    u_now = np.asarray(Input['u_weiss_iw'])[0]
    # (s1, s2, a, b) density-density matrix of dU, as the solver builds it (triqs_utils.to_triqs_containers)
    du = coqui_dmft.dynamic_4idx_u_to_dd_basis((u_now - u_mix)[None], nspin=2, screen_j=screen_j)[0].real
    gloc_t = coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input['gf_struct'])
    dm = -dmft_state.iaft.tau_interpolate(gloc_t, dmft_state.iaft.beta, 'f')[0]
    occ = np.array([np.diag(dm[0]).real, np.diag(dm[-1]).real])
    ns, nb = g0.shape[1], g0.shape[2]
    shift = np.einsum('stab,tb->sa', du, occ)
    for s in range(2):
        for a in range(nb):
            shift[s, a] += du[s, s, a, a] * (0.5 - occ[s, a])
    for s in range(ns):
        for w in range(g0.shape[0]):
            g0[w, s] = np.linalg.inv(np.linalg.inv(g0[w, s]) + np.diag(shift[s]))
    v = np.asarray(Input['Vloc'])
    intra = lambda u: float(np.mean([(v[a, a, a, a] + u[a, a, a, a]).real for a in range(nb)])) * Hartree_eV
    coqui.app_log(1, f"iter_alg.u_tracking: impurity {imp_index}, intra-orbital U(0) {intra(u_now):.4f} eV now, "
                     f"{intra(u_mix):.4f} eV in the stored Sigma_imp,infty (iterations {last - n_used + 1}..{last}, "
                     f"mixing {mixing}); levels lowered by (eV, spin 0) "
                     f"{np.array2string(shift[0] * Hartree_eV, precision=3, floatmode='fixed')}\n")
    return g0


def _seed_mott_pole(dmft_state, Res, dm, seed, imp_index):
    """
    iter_alg.seed = { delta, eps = 0, hold = 1, orbitals = "auto", impurities = [0] }: start the GW+EDMFT loop from a
    lattice G with a Mott gap. For the first ``hold`` EDMFT iterations of this run the stored (damped) impurity
    self-energy of the seeded orbitals is given a pole delta^2 / (i w - eps), eps measured from the chemical potential,
    as a FLOOR: the weight read from Im Sigma(i w_0) is raised to delta^2 when it is below, and left alone when the
    solver already holds a larger pole. The embedding that follows then builds a lattice G with no weight of that
    orbital at eps (a gap around mu for eps = 0, whatever mu the particle number needs), so the next GW step, W and
    Weiss field are those of an insulator. After ``hold`` iterations nothing is added and the seed decays through the
    damping (factor 1 - mixing per iteration) unless the impurity solution sustains the pole itself.
    "auto" seeds the orbital of the bath G_loc closest to half filling.
    """
    if imp_index not in seed.get('impurities', [0]):
        return
    start = seed.setdefault('_start', dmft_state.iteration)
    n = dmft_state.iteration - start
    hold = int(seed.get('hold', 1))
    wn = dmft_state.iaft.wn_mesh('f')
    iw = 1j * wn * np.pi / dmft_state.iaft.beta
    i0 = np.where(wn == 1)[0][0]
    w0 = iw[i0].imag
    eps = float(seed.get('eps', 0.0)) / Hartree_eV
    delta2 = (float(seed['delta']) / Hartree_eV) ** 2
    sig = np.array(coqui_dmft.blk_arr_to_arr(Res['Sigma_iw_data'], Res['gf_struct']), dtype=complex)
    orbs = seed.setdefault('_orbs', {})
    if imp_index not in orbs:
        o = seed.get('orbitals', 'auto')
        if isinstance(o, str):
            occ = 0.5 * (np.diag(dm[0]).real + np.diag(dm[-1]).real)
            o = [int(np.argmax(occ * (1.0 - occ)))]
        orbs[imp_index] = [int(i) for i in o]
    ev2 = Hartree_eV ** 2
    for o in orbs[imp_index]:
        for s in range(sig.shape[1]):
            have = -sig[i0, s, o, o].imag * (w0 * w0 + eps * eps) / w0
            add = max(0.0, delta2 - have) if n < hold else 0.0
            sig[:, s, o, o] += add / (iw - eps)
            coqui.app_log(1, f"iter_alg.seed: impurity {imp_index} orbital {o} spin {s}, seeded iteration {n + 1} "
                             f"(hold {hold}): pole weight from Im Sigma(i w0) {have * ev2:.4f} eV^2, added "
                             f"{add * ev2:.4f} eV^2 (floor {delta2 * ev2:.4f} eV^2 at eps = {eps * Hartree_eV:.3f} eV)"
                             + ("" if n < hold else " -- released") + "\n")
    Res['Sigma_iw_data'] = coqui_dmft.arr_to_blk_arr(sig, Res['gf_struct'])


def _af_pair_copy(Res0, Res1):
    """
    iter_alg.af_pair: the stored results of impurity 1 become those of impurity 0 with the two spins exchanged
    (two-sublattice antiferromagnet: site 2 is site 1 under time reversal). Spin-resolved block lists and TRIQS block
    functions are exchanged between 'up_i' and 'down_i'; spin-summed quantities (polarization, screened interaction,
    density correlation) and scalars are copied. Res1 keeps its own block structure and meshes.
    """
    def other(name):
        name = str(name)
        if name.startswith('up'):
            return 'down' + name[2:]
        if name.startswith('down'):
            return 'up' + name[4:]
        raise RuntimeError(f"iter_alg.af_pair: block name {name!r} is neither up_* nor down_*.")

    def dup(v):
        if isinstance(v, (list, tuple)):
            return [dup(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.copy()
        return v.copy() if hasattr(v, 'copy') else v

    gs0, gs1 = Res0['gf_struct'], Res1['gf_struct']
    for key in ('Sigma_infty', 'Sigma_iw_data', 'G_iw_data', 'Sigma_infty_dc', 'Sigma_iw_dc_data'):
        if Res0.get(key) is not None:
            Res1[key] = coqui_dmft.spin_flip_blocks(Res0[key], gs0, gs1)
    for key in ('G_iw', 'Sigma_iw'):
        if Res0.get(key) is not None:
            g = Res0[key].copy()
            for name, blk in g:
                blk << Res0[key][other(name)]
            Res1[key] = g
    if Res0.get('orbital_occupations') is not None:
        occ = Res0['orbital_occupations']
        Res1['orbital_occupations'] = {name: np.array(occ[other(name)]) for name in occ.keys()}
    for key in ('Pi_iw_data', 'W_iw_data', 'Pi_iw_dc_data', 'Pi_iw', 'W_iw', 'Chi_iw', 'mu_imp', 'density',
                'convergence', 'causality', 'average_order', 'average_sign'):
        if Res0.get(key) is not None:
            Res1[key] = dup(Res0[key])


def _static_spin_splitting(Res):
    """Per orbital, [(Sigma_infty - Sigma_infty_dc)(spin 0) - (the same)(spin 1)] / 2 of the stored impurity results
    (Hartree): half the spin splitting of the static term that the embedding adds to the lattice."""
    s = np.asarray(coqui_dmft.blk_arr_to_arr(Res['Sigma_infty'], Res['gf_struct']))
    d = np.asarray(coqui_dmft.blk_arr_to_arr(Res['Sigma_infty_dc'], Res['gf_struct']))
    net = np.einsum('saa->sa', s - d).real
    return 0.5 * (net[0] - net[-1])


def _seed_af(dmft_state, Res, seed, imp_index):
    """
    iter_alg.af_seed = { h, hold = 1, orbitals = [0], signs = [1, -1] }: start the loop of a two-spin run from an
    antiferromagnetic lattice. For the first ``hold`` EDMFT iterations of this run the stored (damped) static impurity
    self-energy of the seeded orbitals of impurity I gets the spin splitting sign_I * h as a FLOOR: with
        d = sign_I * [(Sigma_infty - Sigma_infty_dc)(spin 0) - (the same)(spin 1)] / 2
    (the staggered field the embedding adds to the lattice, static part), max(0, h - d) is added to spin 0 and
    subtracted from spin 1, times sign_I. sign_I = +1 pushes spin 0 up on impurity I (its hole goes to spin 0), the
    convention of inputs/af/af_seed.py; sign 0 leaves an impurity alone; impurities beyond the list are not seeded.
    Nothing is added when the solution already holds a splitting of that sign >= h, and nothing after ``hold``
    iterations: the seed then decays through the damping (factor 1 - mixing per iteration) unless the impurity
    solution sustains the moment itself. The spin-summed static term is not changed.
    """
    signs = [int(x) for x in seed.get('signs', [1, -1])]
    sgn = signs[imp_index] if imp_index < len(signs) else 0
    if sgn == 0:
        return
    start = seed.setdefault('_start', dmft_state.iteration)
    n = dmft_state.iteration - start
    hold = int(seed.get('hold', 1))
    h = float(seed['h']) / Hartree_eV
    sinf = np.array(coqui_dmft.blk_arr_to_arr(Res['Sigma_infty'], Res['gf_struct']))
    if sinf.shape[0] != 2:
        raise RuntimeError(f"iter_alg.af_seed: impurity {imp_index} has {sinf.shape[0]} spin block(s), expected 2.")
    split = _static_spin_splitting(Res)
    for o in [int(i) for i in seed.get('orbitals', [0])]:
        have = sgn * split[o]
        add = max(0.0, h - have) if n < hold else 0.0
        sinf[0, o, o] += sgn * add
        sinf[1, o, o] -= sgn * add
        coqui.app_log(1, f"iter_alg.af_seed: impurity {imp_index} orbital {o} (sign {sgn:+d}), seeded iteration "
                         f"{n + 1} (hold {hold}): static staggered splitting held {have * Hartree_eV:+.4f} eV, added "
                         f"{add * Hartree_eV:.4f} eV (floor {h * Hartree_eV:.4f} eV)"
                         + ("" if n < hold else " -- released") + "\n")
    Res['Sigma_infty'] = coqui_dmft.arr_to_blk_arr(sinf, Res['gf_struct'])


def _af_monitor(dmft_state, rows):
    """Two-spin runs: local moments of the bath G_loc and static spin splitting of the stored impurity results, per
    impurity, and the staggered / uniform combinations for an impurity pair (one grep-able block per iteration).
    rows[I] = (n_up - n_dn per orbital, static splitting per orbital (Hartree), -beta/pi G(beta/2) per spin and
    orbital (1/eV))."""
    fmt = lambda v: np.array2string(np.asarray(v), precision=4, floatmode='fixed', suppress_small=True)
    msg = f"AF monitor, EDMFT iteration {dmft_state.iteration} (spin 0 minus spin 1; G_loc is the bath of this cycle):\n"
    for i, (m, split, a0) in enumerate(rows):
        msg += (f"  impurity {i}: moment {m.sum():+.4f}, per orbital {fmt(m)}; static splitting of Sigma_imp - DC "
                f"per orbital (eV, half the spin difference) {fmt(split * Hartree_eV)}\n"
                f"  impurity {i}: -beta/pi G(beta/2) spin 0 {fmt(a0[0])}, spin 1 {fmt(a0[1])} 1/eV\n")
    if len(rows) == 2 and rows[0][0].shape == rows[1][0].shape:
        m0, m1 = rows[0][0], rows[1][0]
        msg += (f"  pair: staggered moment (m0 - m1)/2 = {0.5 * (m0.sum() - m1.sum()):+.4f}, per orbital "
                f"{fmt(0.5 * (m0 - m1))}; uniform (m0 + m1)/2 = {0.5 * (m0.sum() + m1.sum()):+.4f}; "
                f"max |m0 + m1| per orbital {np.abs(m0 + m1).max():.4f} (0 for an exact antiferromagnet)\n")
    coqui.app_log(1, msg)


def _edmft_loop_fixed_gloc_and_wloc(
        mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5,
        gloc_params, wloc_params, solver_params_list, embed_params,
        iterative_params, num_iter):
    coqui_mpi = mf.mpi()
    with HDFArchive(coqui_chkpt_h5, 'r') as ar:
        greens_func_source = "embed" if "embed" in ar.keys() else "scf"
        greens_func_iteration = ar[f"{greens_func_source}/final_iter"]

    # downfold for W_loc
    # greens_func_source and greens_func_iteration should be fixed during the inner loop
    Vloc, Wloc_t = coqui.downfold_coulomb(
        h_int, wloc_params,
        projector_info=proj_info,
        local_polarizabilities=dmft_state.local_pi_w
    )

    # downfold for G_loc
    gloc_params["greens_func_source"] = greens_func_source
    gloc_params["greens_func_iteration"] = greens_func_iteration
    Gloc_t = coqui.downfold_local_gf(mf, gloc_params, projector_info=proj_info)

    if coqui_mpi.root():
        dmft_state.iaft.check_leakage(Gloc_t, stats='f', name='Gloc in the full MLWF space')
        dmft_state.iaft.check_leakage_phsym(Wloc_t, stats='b', name='Wloc in the full MLWF space')

    # Convert spin axis → list of length nspin
    Gloc_t = [Gloc_t[:, s] for s in range(Gloc_t.shape[1])]
    if mf.nspin() == 1:
        Gloc_t = [Gloc_t[0], Gloc_t[0].copy()]

    # Extract local Green's function and screened interactions for each impurity
    Gloc_C    = dmft_state.embedding['1e'].extract(Gloc_t)   # block matrix
    Vloc_C    = dmft_state.embedding['2e'].extract([Vloc])    # (norb, norb, norb, norb)
    Wloc_C    = dmft_state.embedding['2e'].extract([Wloc_t]) # (nts, norb, norb, norb, norb)
    Vloc_C    = [ V[0] for V in Vloc_C ]      # spinless
    Wloc_C    = [ W_t[0] for W_t in Wloc_C ]  # spinless

    for iteration in range(num_iter):
        for imp_index, (G_t, W_t, V) in enumerate(zip(Gloc_C, Wloc_C, Vloc_C)):
            coqui_dmft.print_title_box(f"IMPURITY {imp_index}")

            solver_params = solver_params_list[imp_index]
            Res, Input = dmft_state.solver_results[imp_index], dmft_state.solver_inputs[imp_index]
            Input['Gloc_t'] = G_t
            Input['Wloc_t'] = coqui_dmft.chemistry_to_product_basis(W_t)
            Input['Vloc'] = coqui_dmft.chemistry_to_product_basis(V)

            coqui_dmft.fit_local_results_boson(
                Input, dmft_state.iaft, solver_params.get("causal_projection"))

            # Save previous Weiss fields before updating (for convergence check)
            prev_g_weiss_iw = Input.get('g_weiss_iw')
            prev_u_weiss_iw = Input.get('u_weiss_iw')

            # Fermionic and bosonic Weiss fields
            Input['g_weiss_iw'], Input['u_weiss_iw'] = _compute_weiss_fields(
                coqui_mpi, Res, Input, solver_params, dmft_state.iaft
            )
            Input['u_weiss_iw'] = coqui_dmft.fit_u_weiss(
                Input['u_weiss_iw'], dmft_state.iaft, solver_params.get("causal_projection")
            )

            # Causality monitor (see _edmft_loop: metered after the causal projection). Non-fatal.
            causality = coqui_dmft.monitor_u_causality(
                Input['Vloc'], Input['u_weiss_iw'], _bosonic_nu_mesh(dmft_state.iaft),
                imp_index=imp_index, verbose=coqui_mpi.root()
            )

            # h0: (nspin, norb, norb), delta_iw: (niw, nspin, norb, norb)
            Input['h0'], Input['delta_iw'] = _extract_h0_and_delta(
                Input['g_weiss_iw'], dmft_state.iaft, int(iterative_params.get('h0_tail_mult', 10))
            )

            # Impurity retardation policy. "dynamic" (default) is a pass-through.
            delta_iw_solver, Vloc_solver, u_weiss_iw_solver, z_b = \
                coqui_dmft.apply_impurity_retardation_mode(
                    Input['delta_iw'], Input['u_weiss_iw'], Input['Vloc'],
                    _bosonic_nu_mesh(dmft_state.iaft),
                    mode=solver_params.get('retardation', 'dynamic'),
                    static_u_source=solver_params.get('static_u_source', 'u0'),
                    name=f"impurity {imp_index}"
                )
            # static U(0): the solver's levels carry the polaron shift D0_aa(0)/2, added back to Sigma_infty below
            h0_solver, level_shift = _static_level_shift(Input['h0'], Input['u_weiss_iw'], solver_params,
                                                         f"impurity {imp_index}")

            Ub, Ubp, Jb_spin, Jb_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc'])
            U, Up, J_spin, J_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc']+Input['u_weiss_iw'][0])
            dm = -dmft_state.iaft.tau_interpolate(
                coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"]),
                dmft_state.iaft.beta, 'f')[0]
            g_beta_half = -dmft_state.iaft.tau_interpolate(
                coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"]),
                dmft_state.iaft.beta/2, 'f')[0]
            Input['density'] = (np.diag(dm[0]).sum() + np.diag(dm[1]).sum()).real
            coqui.app_log(1, "Bare/static orbital-averaged interactions for the impurity")
            coqui.app_log(1, "----------------------------------------------------------")
            coqui.app_log(1, f"  intra-orbital                  = {Ub*Hartree_eV:.4f}, {U*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  inter-orbital                  = {Ubp*Hartree_eV:.4f}, {Up*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (spin-flip)    = {Jb_spin*Hartree_eV:.4f}, {J_spin*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (pair-hopping) = {Jb_pair*Hartree_eV:.4f}, {J_pair*Hartree_eV:.4f} eV\n")

            # For metals, beta * G(beta/2) saturates with increasing beta
            # For insulators, beta * G(beta/2) decays exponentially to zero with increasing beta
            coqui.app_log(1, "Spectral weight proxy at Fermi level: A(w) ~ -beta/pi * G_loc(tau=beta/2)")
            coqui.app_log(1, "---------------------------------------------------------")
            coqui.app_log(1, f"  Spin up:   {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[0]).real}")
            coqui.app_log(1, f"  Spin down: {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[1]).real}\n")

            coqui.app_log(1, "Local densities ")
            coqui.app_log(1, "-------------------")
            coqui.app_log(1, f"Total: {Input['density']:.4f}")
            coqui.app_log(1, f"Spin up: {np.diag(dm[0]).real}")
            coqui.app_log(1, f"Spin down: {np.diag(dm[1]).real}\n")

            dmft_state.save_impurity_inputs(solver_chkpt_h5, imp_index)

            # Convert CoQuí outputs to TRIQS containers
            _check_h0_offdiag(h0_solver, Res['gf_struct'], solver_params, f"impurity {imp_index}")
            h0, delta_iw, h_int, u_weiss_iw = coqui_dmft.to_triqs_containers(
                h0_solver, delta_iw_solver, Vloc_solver, u_weiss_iw_solver,
                dmft_state.iaft, gf_struct = Res['gf_struct'],
                triqs_iw_mesh = {"fermion": Res['iw_mesh_f'], "boson": Res['iw_mesh_b']},
                density_hamiltonian = True, real_hamiltonian = True,
                screen_j_in_u_dd = solver_params.get('screen_j', False)
            )

            # Analyze block symmetry
            if solver_params.get('degenerate_blk') is None and solver_params.get('degenerate_blk_thresh'):
                coqui.app_log(2, "Analyzing block symmetries via the hybridization function...\n")
                # Cache the result so subsequent EDMFT iterations skip re-analysis
                solver_params['degenerate_blk'] = modest.analyze_degenerate_blocks(
                    delta_iw, threshold=solver_params['degenerate_blk_thresh']
                )
            degenerate_blk = solver_params.get('degenerate_blk') 
            if degenerate_blk is not None:
                coqui_dmft.print_degenerate_blks(degenerate_blk, Res['gf_struct'])
                delta_iw   = modest.symmetrize(delta_iw, degenerate_blk)
                h0         = coqui_dmft.symmetrize_h0_op(h0, degenerate_blk, Res['gf_struct'])
                h_int      = coqui_dmft.symmetrize_h_int_op(h_int, degenerate_blk, Res['gf_struct'])
                u_weiss_iw = coqui_dmft.symmetrize_blk2_gf(u_weiss_iw, degenerate_blk, Res['gf_struct'])

            # Call impurity solver, and store sigma_imp, vhf_imp, and pi_imp in "Res"
            Res.update(
                _solver_inner_loop(coqui_mpi, h0, delta_iw, u_weiss_iw, h_int, Input['density'],
                                   c3l_inputs=_c3l_inputs(solver_params, Vloc_solver, u_weiss_iw_solver, dm,
                                                          imp_index),
                                   **solver_params)
            )
            _add_static_level_shift(Res, level_shift)
            # convert from triqs Gf to numpy arrays and ir mesh
            Res.update(coqui_dmft.imp_results_to_raw_data(
                Res['G_iw'], Res['Sigma_iw'], Res['W_iw'], Res['Pi_iw'], dmft_state.iaft)
            )
            # Causal projection
            coqui_dmft.fit_impurity_results_boson(
                Res, dmft_state.iaft, solver_params.get("causal_projection"))
            coqui_dmft.fit_impurity_results_fermion(
                Res, dmft_state.iaft, solver_params.get("causal_projection"))

            conv_metrics = _edmft_convergence_check(coqui_mpi, imp_index, Input, Res, dmft_state.iaft,
                                                      prev_g_weiss_iw, prev_u_weiss_iw)

            # Store convergence metrics array: [U_w0, A_w0, diff_g, diff_g_weiss, diff_u_weiss, diff_w]
            if coqui_mpi.root():
                A_w0  = float(np.mean((dmft_state.iaft.beta / np.pi) * np.diag(g_beta_half[0]+g_beta_half[1]).real)) * 0.5
                Res['convergence'] = np.array([
                    U, A_w0,
                    conv_metrics['diff_g'], conv_metrics['diff_g_weiss'],
                    conv_metrics['diff_u_weiss'], conv_metrics['diff_w']
                ])
                # Causality trail: [hermiticity_max, dd_monotonicity_flips,
                #              min eig(U(0)-U(inu_max)), max eig(U(0)-U(inu_max))]
                Res['causality'] = coqui_dmft.causality_trail(causality)

            # GW double counting contributions
            Res.update(
                coqui_dmft.solve_gw_dc(
                    coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Res['gf_struct']),
                    Input['Vloc'], Input['Wloc_t'], Input['u_weiss_iw'],
                    dmft_state.iaft, density_only=True,
                    gf_struct=Res['gf_struct']
                )
            )

            # mixing impurity and dc solutions to facilitate convergence
            dmft_state.damp_impurity_results(
                solver_chkpt_h5, mixing = iterative_params.get('mixing', 0.7), impurity_indices=[imp_index],
                mix_in_first_iter=iterative_params.get('mix_in_first_iter', True)
            )

            # save solver results for current impurity
            dmft_state.save_impurity_results(solver_chkpt_h5, imp_index)

        # Embed impurity results
        dmft_state.embed_impurity_results()

        dmft_state.iteration += 1
        coqui_mpi.barrier()

    # Upfolding
    coqui.dmft_embed(
        mf, embed_params,
        projector_info = proj_info,
        local_hf_potentials = dmft_state.local_sigma_infty,
        local_sigma_dynamic = dmft_state.local_sigma_w
    )
    coqui_mpi.barrier()


def _bosonic_nu_mesh(iaft):
    """
    Non-negative bosonic Matsubara frequencies nu_n = 2*pi*n/beta matching the
    ph-symmetric arrays produced by ``iaft.tau_to_w_phsym(..., stats='b')``.

    Same construction as ``bath_fit.causal_projection_boson``.
    """
    return iaft.wn_mesh('b', positive_only=True) * np.pi / iaft.beta


def _compute_weiss_fields(coqui_mpi, imp_results, imp_inputs, solver_params, iaft):

    gloc_t_mat = coqui_dmft.blk_arr_to_arr(imp_inputs['Gloc_t'], imp_inputs['gf_struct'])

    if imp_results['Sigma_iw_data'] is not None:
        if solver_params.get('set_sigma_infty_to_dc', False):
            vhf_imp =  imp_results['Sigma_infty_dc']
        else:
            vhf_imp =  imp_results['Sigma_infty']

        if imp_inputs['screen_type'] == 'rpa':
            coqui.app_log(2, "screen_type = \"rpa\" -> "
                             "Set impurity polarizability to RPA for bosonic Weiss field.\n")
            # eval Pi_dc using the current Gloc
            pi_imp = iaft.tau_to_w_phsym(
                coqui_dmft.eval_pi_rpa(gloc_t_mat, density_only=True), stats='b'
            )
        else:
            pi_imp = imp_results['Pi_iw_data'][0] if imp_results['Pi_iw_data'] else None

        return (
            coqui_dmft.compute_weiss_fields_w(
                iaft = iaft,
                local_gf = {
                    "Gloc_t": gloc_t_mat,
                    "Wloc_t": imp_inputs['Wloc_t'],
                    "Vloc": imp_inputs['Vloc']
                },
                impurity_selfenergies = {
                    "Vhf_imp": coqui_dmft.blk_arr_to_arr(vhf_imp, imp_results['gf_struct']),
                    "Sigma_imp_w": coqui_dmft.blk_arr_to_arr(imp_results['Sigma_iw_data'], imp_results['gf_struct']),
                    "Pi_imp_w": pi_imp
                },
                density_only=True
            )
        )
    else:
        return (
            coqui_dmft.init_weiss_fields_w(
                iaft = iaft,
                local_gf = {
                    "Gloc_t": gloc_t_mat,
                    "Wloc_t": imp_inputs['Wloc_t'],
                    "Vloc": imp_inputs['Vloc']
                },
                init_imp_results = solver_params.get('init_imp_results', 'dc'),
                density_only=True
            )
        )


def _extract_h0_and_delta(g_weiss_wsab, iaft, mult, npts=3):
    """h0 / Delta split of the fermionic Weiss field (iter_alg.h0_tail_mult).

    mult >= 1: weiss.extract_h0_and_delta with high_freq_multiplier = mult (10 = the stock behaviour). That routine
    evaluates G_weiss at mult x the last three grid frequencies THROUGH the IR basis (w_interpolate), also for mult = 1.
    mult == 0: no interpolation. h0 is the least-squares constant of Herm[i w - G_weiss^-1](i w) = t + c / w^2 over the
    npts highest positive frequencies of the Matsubara grid itself, Delta = i w - t - G_weiss^-1 with the same
    hermitization and leakage check as the stock routine. Reason (La2CuO4 P2z, beta = 1000, Lambda = 5000,
    2026-11-16): w_interpolate does not return the grid values at the top grid point there (0.03 eV off in
    Re[i w - 1/G]), which puts a constant into Delta(i w), i.e. Delta(tau = 0+) > 0; at beta = 408 the two agree.
    """
    if mult >= 1:
        return coqui_dmft.extract_h0_and_delta(g_weiss_wsab, iaft, high_freq_multiplier=mult)
    nw, nspin, nbnd = g_weiss_wsab.shape[0], g_weiss_wsab.shape[1], g_weiss_wsab.shape[-1]
    w = iaft.wn_mesh('f') * np.pi / iaft.beta
    idx = np.argsort(w)[-npts:]
    eye = np.eye(nbnd)
    ginv = np.array([[np.linalg.inv(g_weiss_wsab[n, s]) for s in range(nspin)] for n in range(nw)])
    design = np.stack([np.ones(npts), 1.0 / w[idx] ** 2], axis=1)
    t_sab = np.zeros((nspin, nbnd, nbnd), dtype=complex)
    for s in range(nspin):
        a = np.array([1j * w[n] * eye - ginv[n, s] for n in idx])
        a = 0.5 * (a + a.conj().transpose(0, 2, 1))
        t_sab[s] = np.linalg.lstsq(design, a.reshape(npts, -1), rcond=None)[0][0].reshape(nbnd, nbnd)
    delta = 1j * w[:, None, None, None] * eye - t_sab[None] - ginv
    for n_neg in range(nw // 2 + nw % 2):
        n_pos = nw - 1 - n_neg
        if n_pos == n_neg:
            continue
        for s in range(nspin):
            delta[n_pos, s] = 0.5 * (delta[n_pos, s] + delta[n_neg, s].conj().T)
            delta[n_neg, s] = delta[n_pos, s].conj().T
    iaft.check_leakage(delta, 'f', 'delta', w_input=True)
    return t_sab, delta


def _check_h0_offdiag(h0_sab, gf_struct, solver_params, name):
    """
    Off-diagonal elements of the impurity's local one-body term h0, in two classes.

    Inside a block of ``gf_struct``: CT-SEG reads only the diagonal of the local one-body term (work_data.cpp:
    ``mu(col) = -h_loc0(col, col)``), so such an element would be dropped by the solver without a message. Stop when
    the largest one exceeds ``h0_offdiag_max`` (impurity key, Hartree, default 1e-3).

    Between blocks: dropped by the block structure itself (``h0_operator`` keeps the blocks only; G_loc, Sigma_imp and
    the embedded double counting are block matrices too, so the cycle is consistent). It is printed, not fatal: it
    measures what the block structure leaves out. With 1x1 blocks the Weiss field of an orbital is built from its own
    G_loc element, so an element here comes from the static double counting of the first iteration (full-tensor HF),
    i.e. from interaction elements that the density-density solver does not have in this basis.
    """
    lim = float(solver_params.get('h0_offdiag_max', 1e-3))
    blks = coqui_dmft.arr_to_blk_arr(np.asarray(h0_sab), gf_struct)
    inside = max(float(np.abs(b - np.diag(np.diag(b))).max()) for b in blks)
    between = float(np.abs(np.asarray(h0_sab) - coqui_dmft.blk_arr_to_arr(blks, gf_struct)).max())
    solver = _impurity_solver_name(solver_params)
    if solver in ('c3l', 'ebimp'):
        kept_by = 'C3L' if solver == 'c3l' else 'ebimp'
        coqui.app_log(1, f"{name}: largest off-diagonal element of h0 inside a solver block {inside*Hartree_eV:.4f} eV "
                         f"(kept by {kept_by}), between blocks {between*Hartree_eV:.4f} eV (left out by the block structure)")
        return
    coqui.app_log(1, f"{name}: largest off-diagonal element of h0 inside a solver block {inside*Hartree_eV:.4f} eV "
                     f"(CT-SEG ignores it; limit h0_offdiag_max = {lim*Hartree_eV:.4f} eV), between blocks "
                     f"{between*Hartree_eV:.4f} eV (left out by the block structure)")
    if inside > lim:
        raise RuntimeError(f"{name}: h0 has an off-diagonal element of {inside*Hartree_eV:.4f} eV inside a solver "
                           f"block, which CT-SEG would drop silently (it uses only the diagonal of h_loc0). Rotate "
                           f"the projector to the basis that diagonalizes the local one-body term, or raise the "
                           f"impurity key h0_offdiag_max (Hartree; now {lim}) to accept the truncation.")


def _impurity_solver_name(solver_params):
    """Impurity solver of one [gw_edmft.edmft.impurity] block: "ctseg" (default), "c3l" or "ebimp" (validated in
    io.py)."""
    return str(solver_params.get('solver', 'ctseg')).lower()


def _static_level_shift(h0, u_weiss_iw, solver_params, name=""):
    """
    retardation = "static_u_zb" with static_u_source = "u0": the solver's h0 gets the polaron level shift
    D0_aa(0)/2 of the dropped retarded part (coqui.dmft.retardation.static_level_shift), the one-body half of
    U(i nu) -> U(0) that a retarded solver (CT-SEG, ebimp with bosons) applies itself. Off with
    ``static_level_shift = false`` (impurity block), and in "dynamic" mode or with static_u_source = "u_inf"
    (nothing integrated out). Returns (h0 for the solver, shift (norb,) or None).
    """
    if (solver_params.get('retardation', 'dynamic') != 'static_u_zb'
            or solver_params.get('static_u_source', 'u0') != 'u0'
            or not solver_params.get('static_level_shift', True)):
        return h0, None
    shift = coqui_dmft.static_level_shift(u_weiss_iw)
    h0 = np.array(h0, dtype=np.result_type(np.asarray(h0).dtype, np.float64))
    for s in range(h0.shape[0]):
        h0[s] += np.diag(shift)
    coqui.app_log(1, f"Static U(0) level shift D0_aa(0)/2 for {name} (eV): {np.round(shift * Hartree_eV, 4)}; "
                     f"orbital spread {np.ptp(shift) * Hartree_eV:.4f} eV (added to h0 for the solver and to "
                     f"Sigma_infty of its result)\n")
    return h0, shift


def _add_static_level_shift(Res, shift):
    """Sigma_infty of a solver that ran on h0 + shift -> Sigma_infty relative to the lattice h0 (no-op if None)."""
    if shift is None or Res.get('Sigma_infty') is None:
        return
    gs = Res['gf_struct']
    s_inf = np.array(coqui_dmft.blk_arr_to_arr(Res['Sigma_infty'], gs), dtype=complex)
    for s in range(s_inf.shape[0]):
        s_inf[s] += np.diag(shift)
    Res['Sigma_infty'] = coqui_dmft.arr_to_blk_arr(s_inf, gs)


def _c3l_inputs(solver_params, Vloc_solver, u_weiss_iw_solver, dm, imp_index):
    """What C3L needs beyond the TRIQS containers (None for CT-SEG): the 4-index static interaction handed to the
    solver (product basis), the local density matrix of the lattice G (HF start) and a name for its files."""
    if _impurity_solver_name(solver_params) != 'c3l':
        return None
    return {'Vloc': np.asarray(Vloc_solver), 'u_weiss_iw': np.asarray(u_weiss_iw_solver), 'dm': np.asarray(dm),
            'name': f"imp{imp_index}"}


def _mu_imp_start(Res):
    """
    Start of the T = 0 impurity mu search (solver = "ebimp", chemical_potential.warm_start): the stored mu_imp of
    this impurity's previous solution (also after a restart). For an atomic seed (init_imp_results = "atomic") that is
    the seed's mu_at (_atomic_seed_results), the level shift that puts the atomic gap at the lattice chemical
    potential; for a fresh "dc" start it is 0.
    """
    mu = Res.get('mu_imp')
    return None if mu is None else float(np.real(mu))


def _solver_inner_loop(coqui_mpi, h0, delta_iw, u_weiss_iw, h_int,
                       target_density, c3l_inputs=None, mu_start=None, **solver_params):

    solver_name = _impurity_solver_name(solver_params)
    solver_params.pop('solver', None)
    solver_params.pop('degenerate_blk_thresh', None)
    solver_params.pop('h0_offdiag_max', None)        # consumed by _check_h0_offdiag
    solver_params.pop('set_sigma_infty_to_dc', None)
    solver_params.pop('init_imp_results', None)
    solver_params.pop('init_atomic', None)
    solver_params.pop("causal_projection", None)
    solver_params.pop("screen_j", None)
    # Consumed by apply_impurity_retardation_mode before the solver call.
    solver_params.pop("retardation", None)
    solver_params.pop("static_u_source", None)
    solver_params.pop("static_level_shift", None)
    mu_params = solver_params.pop('chemical_potential', None)

    if solver_name == 'c3l':
        if mu_params is not None:
            raise ValueError("The impurity chemical-potential search (chemical_potential) is not implemented for "
                             "solver = \"c3l\".")
        solver_results = coqui_dmft.c3l.solve_c3l_imp(delta_iw, h0, u_weiss_iw, h_int, c3l_inputs=c3l_inputs,
                                                      **solver_params)
        solver_results['mu_imp'] = 0.0
        imp_density = sum(occ.sum() for occ in solver_results['orbital_occupations'].values())
        solver_results['density'] = imp_density
        coqui.app_log(1, f"Total impurity densities = {imp_density}")
        coqui.app_log(1, f"Convergence of impurity density: {imp_density - target_density}\n")
        return solver_results

    if solver_name == 'ebimp':
        return _ebimp_inner_loop(h0, delta_iw, u_weiss_iw, h_int, target_density, mu_params, solver_params,
                                 mu_start=mu_start)

    if mu_params is not None:
        dens_solver_params = solver_params.copy()
        dens_solver_params['verbosity'] = 0
        dens_solver_params['suppress_solver_output'] = mu_params.get('suppress_solver_output', True)
        if mu_params.get('solver_output_file'):
            dens_solver_params['solver_output_file'] = mu_params.get('solver_output_file')
        if mu_params.get('n_warmup_cycles'):
            dens_solver_params['n_warmup_cycles'] = int(mu_params.get('n_warmup_cycles'))
        if mu_params.get('length_cycle'):
            dens_solver_params['length_cycle'] = mu_params.get('length_cycle')
        dens_solver_params['n_cycles'] = mu_params.get('n_cycles', solver_params.get('n_cycles')*0.05)

        gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in delta_iw]
        h0_sab = coqui_dmft.h0_operator_to_array(h0, gf_struct)
        compute_nelec_fcn = partial(
            coqui_dmft.compute_nelec_from_solver,
            gf_struct=gf_struct, h0_sab=h0_sab,
            delta_iw=delta_iw, u_weiss_iw=u_weiss_iw, h_int=h_int,
            **dens_solver_params
        )
        mu_imp, imp_density = coqui_dmft.compute_mu_impurity(
            target_density, compute_nelec_fcn,
            tolerance=mu_params.get('tolerance', 0.1), 
            mu0=0.0, # always start from mu=0 s.t. mu_imp falls back to 0 at convergence
        )
        # update h0 = h0 - mu_imp
        h0_mat_shifted = np.array([ h0_mat - np.eye(h0_mat.shape[0])*mu_imp for h0_mat in h0_sab ])
        h0 = coqui_dmft.h0_operator(h0_mat_shifted, gf_struct, force_real=True)
    else:
        mu_imp = 0.0

    solver_results = coqui_dmft.ctseg.solve_dynamic_imp(delta_iw, h0, u_weiss_iw, h_int, **solver_params)
    solver_results['mu_imp'] = mu_imp
    # impurity total density
    imp_density = 0.0
    for blk_name, occ in solver_results['orbital_occupations'].items():
        imp_density += occ.sum()
    solver_results['density'] = imp_density

    coqui.app_log(1, f"Total impurity densities = {imp_density}")
    coqui.app_log(1, f"Convergence of impurity density: {imp_density - target_density}\n")

    return solver_results


def _ebimp_inner_loop(h0, delta_iw, u_weiss_iw, h_int, target_density, mu_params, solver_params, mu_start=None):
    """
    solver = "ebimp": optional impurity mu search (T = 0 bisection, coqui.dmft.ebimp_solver), then the solve. The
    search starts at chemical_potential.mu0 (Ha) if given, else (warm_start, default true) at ``mu_start`` (the previous
    mu_imp of this impurity, or the atomic seed's mu_at; see _mu_imp_start), else at 0.
    """
    ebimp = coqui_dmft.ebimp_solver
    if mu_params is not None:
        if mu_params.get('mu0') is not None:
            mu0, origin = float(mu_params['mu0']), "chemical_potential.mu0"
        elif mu_params.get('warm_start', True) and mu_start is not None:
            mu0, origin = float(mu_start), "warm start (previous mu_imp / atomic seed mu_at)"
        else:
            mu0, origin = 0.0, "default"
        coqui.app_log(1, f"ebimp mu search: start mu_imp = {mu0:.6f} Ha ({mu0*Hartree_eV:.4f} eV, {origin})")
        gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in delta_iw]
        h0_sab = coqui_dmft.h0_operator_to_array(h0, gf_struct)
        compute_nelec_fcn = partial(ebimp.compute_nelec_from_ebimp, gf_struct=gf_struct, h0_sab=h0_sab,
                                    delta_iw=delta_iw, u_weiss_iw=u_weiss_iw, h_int=h_int, **solver_params)
        mu_imp, _ = ebimp.compute_mu_impurity_t0(
            target_density, compute_nelec_fcn, tolerance=mu_params.get('tolerance', 0.1), mu0=mu0,
            step=mu_params.get('step', 0.2), mu_tol=mu_params.get('mu_tol', 1e-4),
            max_evals=int(mu_params.get('max_evals', 40)))
        h0_mat_shifted = np.array([h0_mat - np.eye(h0_mat.shape[0])*mu_imp for h0_mat in h0_sab])
        h0 = coqui_dmft.h0_operator(h0_mat_shifted, gf_struct, force_real=True)
    else:
        mu_imp = 0.0
    solver_results = ebimp.solve_ebimp_imp(delta_iw, h0, u_weiss_iw, h_int, **solver_params)
    solver_results['mu_imp'] = mu_imp
    imp_density = sum(occ.sum() for occ in solver_results['orbital_occupations'].values())
    solver_results['density'] = imp_density
    coqui.app_log(1, f"Total impurity densities = {imp_density}")
    coqui.app_log(1, f"Convergence of impurity density: {imp_density - target_density}\n")
    return solver_results


def _edmft_convergence_check(coqui_mpi, imp_index, Input, Res, iaft,
                              prev_g_weiss_iw=None, prev_u_weiss_iw=None):
    """Compute EDMFT self-consistency metrics and return them as a dict.

    Returns
    -------
    dict with keys:
        diff_g       : |Gloc_tau - Gimp_tau| (always computed)
        diff_g_weiss : |g_weiss_tau - g_weiss_prev_tau| (-1.0 if prev not available)
        diff_w       : |Wloc_tau - Wimp_tau| dd (-1.0 if W_iw_data is None)
        diff_u_weiss : |u_weiss_tau - u_weiss_prev_tau| dd (-1.0 if prev not available)
    """
    metrics = {'diff_g': -1.0, 'diff_g_weiss': -1.0, 'diff_w': -1.0, 'diff_u_weiss': -1.0}

    if not coqui_mpi.root():
        return metrics

    gf_struct = Res['gf_struct']

    # |Gloc - Gimp| on the imaginary-time axis
    gloc_t      = coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], gf_struct)
    gimp_iw_mat = coqui_dmft.blk_arr_to_arr(Res['G_iw_data'], gf_struct)
    gimp_t      = iaft.w_to_tau(gimp_iw_mat, stats='f')
    norm_grid   = np.linalg.norm(gloc_t - gimp_t, axis=tuple(range(2, gloc_t.ndim)))
    metrics['diff_g'] = float(np.max(np.abs(norm_grid)))

    coqui.app_log(1, f"EDMFT self-consistency check for impurity {imp_index}:")
    coqui.app_log(1, f"  |Gloc_tau - Gimp_tau|                   = {metrics['diff_g']}")

    if prev_g_weiss_iw is not None:
        g_weiss_t      = iaft.w_to_tau(Input['g_weiss_iw'], stats='f')
        g_weiss_prev_t = iaft.w_to_tau(prev_g_weiss_iw, stats='f')
        norm_grid_gw   = np.linalg.norm(g_weiss_t - g_weiss_prev_t,
                                        axis=tuple(range(2, g_weiss_t.ndim)))
        metrics['diff_g_weiss'] = float(np.max(np.abs(norm_grid_gw)))
        coqui.app_log(1, f"  |g_weiss_tau - g_weiss_prev_tau|        = {metrics['diff_g_weiss']}")

    if Res['W_iw_data'] is not None:
        # |Wloc - Wimp| restricted to density-density components (always computed)
        wloc_dd  = coqui_dmft.product_basis_to_density_density(Input['Wloc_t'])
        wimp_raw = iaft.w_to_tau_phsym(Res["W_iw_data"][0], stats='b')
        wimp_dd  = wimp_raw if wimp_raw.ndim == 3 else coqui_dmft.product_basis_to_density_density(wimp_raw)
        norm_grid_w = np.linalg.norm(wloc_dd - wimp_dd, axis=tuple(range(1, wloc_dd.ndim)))
        metrics['diff_w'] = float(np.max(np.abs(norm_grid_w)))
        # Only print when screen_type != 'rpa' since diff_w is not expected to converge there
        if Input['screen_type'] != 'rpa':
            coqui.app_log(1, f"  |Wloc_tau - Wimp_tau| (density-density) = {metrics['diff_w']}")

    if prev_u_weiss_iw is not None:
        u_weiss_t      = iaft.w_to_tau_phsym(Input['u_weiss_iw'], stats='b')
        u_weiss_prev_t = iaft.w_to_tau_phsym(prev_u_weiss_iw, stats='b')
        if u_weiss_t.ndim == 3:
            u_weiss_dd      = u_weiss_t
            u_weiss_prev_dd = u_weiss_prev_t
        else:
            u_weiss_dd      = coqui_dmft.product_basis_to_density_density(u_weiss_t)
            u_weiss_prev_dd = coqui_dmft.product_basis_to_density_density(u_weiss_prev_t)
        norm_grid_uw = np.linalg.norm(u_weiss_dd - u_weiss_prev_dd, axis=tuple(range(1, u_weiss_dd.ndim)))
        metrics['diff_u_weiss'] = float(np.max(np.abs(norm_grid_uw)))
        coqui.app_log(1, f"  |u_weiss_tau - u_weiss_prev_tau| (dd)   = {metrics['diff_u_weiss']}")

    coqui.app_log(1, "")
    return metrics


def solve_impurities_from_chkpt(coqui_mpi, *, dmft_iteration=-1, imp_indices=None, 
                                params: dict, save_results=False):
    """
    Re-solve EDMFT impurity problems from a saved checkpoint.

    This helper reads previously stored impurity inputs from ``chkpt_h5`` and
    reruns only the impurity-solver stage, without performing GW updates,
    downfolding, or embedding/upfolding. It accepts the same flat GW+EDMFT
    parameter layout as :func:`run_gw_edmft`, but only the EDMFT/impurity
    subsection is used.

    Parameters
    ----------
    coqui_mpi : coqui.MpiHandler
        MPI handler used for communicator size, barriers, and root-only output.
    dmft_iteration : int, optional
        DMFT iteration to read from the impurity checkpoint.

        - ``-1``: use the latest stored iteration.
        - ``>= 0``: read the specified iteration explicitly.

        Default is ``-1``.
    imp_indices : list[int], optional
        Subset of impurity indices to solve. If ``None``, all impurities stored
        in the checkpoint are processed.
    params : dict
        GW+EDMFT parameter dictionary in the same format as :func:`run_gw_edmft`.
        For the ``edmft`` subsection, including ``edmft.impurity`` solver
        options, refer directly to the docstring of :func:`run_gw_edmft`.

        In this helper, only the EDMFT/impurity part is used. In particular, 
        ``edmft.chkpt_h5`` selects the impurity checkpoint to read, ``edmft.iaft`` 
        may override the impurity DLR mesh, and ``edmft.impurity`` provides 
        the solver settings for the re-solve.

    Returns
    -------
    list[dict]
        List of impurity solver result dictionaries, one per processed impurity,
        containing TRIQS solver outputs together with raw-data conversions such
        as ``Sigma_iw_data``, ``Pi_iw_data``, and ``W_iw_data``.
    """

    params = convert_gw_edmft_params(params)
    
    imp_params = params.pop('impurity')
    imp_iaft_params = imp_params.pop('iaft', {})

    # Scale Monte-Carlo cycle counts by MPI communicator size.
    solver_params_list = _normalize_solver_params_list(
        imp_params['solver'], coqui_mpi.comm_size()
    )

    iaft = IAFT.from_coqui_chkpt(imp_params['chkpt_h5'], verbose=coqui_mpi.root())

    solver_inputs = coqui_dmft.read_impurity_chkpt(
        imp_params['chkpt_h5'], dmft_iteration, read="inputs", impurity_indices=imp_indices
    )
    solver_results = []
    for imp_index, inputs in enumerate(solver_inputs):
        coqui_dmft.print_title_box(f"IMPURITY {imp_index}")
        solver_params = solver_params_list[imp_index]
        Input = solver_inputs[imp_index]

        Input['u_weiss_iw'] = coqui_dmft.fit_u_weiss(
            Input['u_weiss_iw'], iaft, solver_params.get("causal_projection")
        )

        Ub, Ubp, Jb_spin, Jb_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc'])
        U, Up, J_spin, J_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc']+Input['u_weiss_iw'][0])
        dm = -iaft.tau_interpolate(
            coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"]),
            iaft.beta, 'f')[0]
        Input['density'] = (np.diag(dm[0]).sum() + np.diag(dm[1]).sum()).real
        coqui.app_log(1, "Bare/static orbital-averaged interactions for the impurity")
        coqui.app_log(1, "----------------------------------------------------------")
        coqui.app_log(1, f"  intra-orbital                  = {Ub*Hartree_eV:.4f}, {U*Hartree_eV:.4f} eV")
        coqui.app_log(1, f"  inter-orbital                  = {Ubp*Hartree_eV:.4f}, {Up*Hartree_eV:.4f} eV")
        coqui.app_log(1, f"  Hund's coupling (spin-flip)    = {Jb_spin*Hartree_eV:.4f}, {J_spin*Hartree_eV:.4f} eV")
        coqui.app_log(1, f"  Hund's coupling (pair-hopping) = {Jb_pair*Hartree_eV:.4f}, {J_pair*Hartree_eV:.4f} eV\n")

        coqui.app_log(1, "Local densities ")
        coqui.app_log(1, "-------------------")
        coqui.app_log(1, f"Total: {Input['density']:.4f}")
        coqui.app_log(1, f"Spin up: {np.diag(dm[0]).real}")
        coqui.app_log(1, f"Spin down: {np.diag(dm[1]).real}\n")

        if coqui_mpi.root():
            iaft.check_leakage(Input['delta_iw'], 'f', 'delta', w_input=True)
            iaft.check_leakage_phsym(Input['u_weiss_iw'], 'b', 'u_weiss', w_input=True)

        # Convert CoQuí outputs to TRIQS containers
        _check_h0_offdiag(Input['h0'], Input['gf_struct'], solver_params, f"impurity {imp_index}")
        h0, delta_iw, h_int, u_weiss_iw = coqui_dmft.to_triqs_containers(
            Input['h0'], Input['delta_iw'], Input['Vloc'], Input['u_weiss_iw'],
            iaft, gf_struct = Input['gf_struct'],
            triqs_iw_mesh = {
                "dlr_wmax": imp_iaft_params.get('wmax', iaft.wmax), 
                "dlr_eps": imp_iaft_params.get('eps', iaft.eps)
            },
            density_hamiltonian = True, real_hamiltonian = True,
            screen_j_in_u_dd = solver_params.get('screen_j', False)
        )

        # Analyze block symmetry
        if solver_params.get('degenerate_blk') is None and solver_params.get('degenerate_blk_thresh'):
            coqui.app_log(2, "Analyzing block symmetries via the hybridization function...\n")
            solver_params['degenerate_blk'] = modest.analyze_degenerate_blocks(
                delta_iw, threshold=solver_params['degenerate_blk_thresh']
            )
        degenerate_blk = solver_params.get('degenerate_blk')
        if degenerate_blk is not None:
            coqui_dmft.print_degenerate_blks(degenerate_blk, Input['gf_struct'])
            delta_iw   = modest.symmetrize(delta_iw, degenerate_blk)
            h0         = coqui_dmft.symmetrize_h0_op(h0, degenerate_blk, Input['gf_struct'])
            h_int      = coqui_dmft.symmetrize_h_int_op(h_int, degenerate_blk, Input['gf_struct'])
            u_weiss_iw = coqui_dmft.symmetrize_blk2_gf(u_weiss_iw, degenerate_blk, Input['gf_struct'])

        # Call impurity solver, and store sigma_imp, vhf_imp, and pi_imp in "Res"
        Res = _solver_inner_loop(coqui_mpi, h0, delta_iw, u_weiss_iw, h_int, Input['density'],
                                 c3l_inputs=_c3l_inputs(solver_params, Input['Vloc'], Input['u_weiss_iw'], dm,
                                                        imp_index),
                                 **solver_params)

        # convert from triqs Gf to numpy arrays and ir mesh
        Res.update(coqui_dmft.imp_results_to_raw_data(
            Res['G_iw'], Res['Sigma_iw'], Res['W_iw'], Res['Pi_iw'], iaft)
        )

        # Causal projection
        coqui_dmft.fit_impurity_results_boson(
            Res, iaft, solver_params.get("causal_projection"))
        coqui_dmft.fit_impurity_results_fermion(
            Res, iaft, solver_params.get("causal_projection"))

        solver_results.append(Res)

        if save_results:
            # FIXME This will write final_iter +1 if dmft_iteration=-1
            coqui_dmft.save_impurity_results(
                solver_results, imp_params['chkpt_h5'], iteration=dmft_iteration, impurity_index=imp_index
            ) 

    return solver_results
