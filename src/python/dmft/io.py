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
import os
from copy import deepcopy
import triqs.utility.mpi as mpi
from h5 import HDFArchive
import numpy as np
from coqui import app_log


def convert_gw_edmft_params(gw_edmft_params: dict):
    gw_edmft_group = deepcopy(gw_edmft_params)

    # Copy top-level gw_edmft settings
    gw_edmft_params = {}
    if 'niter' not in gw_edmft_group:
        raise KeyError("'niter' is required: specify the total number of GW+EDMFT cycles as a positive integer.")
    niter = gw_edmft_group.pop('niter')
    gw_iter_per_loop = gw_edmft_group.pop('gw_iter_per_loop', 1)
    edmft_iter_per_loop = gw_edmft_group.pop('edmft_iter_per_loop', 1)
    if 'wannier_file' in gw_edmft_group:
        gw_edmft_params['wannier_file'] = gw_edmft_group.pop('wannier_file')
    if not isinstance(niter, int) or niter <= 0:
        raise ValueError("'niter' must be a positive integer.")
    if not isinstance(gw_iter_per_loop, int) or gw_iter_per_loop < 0:
        raise ValueError("'gw_iter_per_loop' must be a non-negative integer.")
    if not isinstance(edmft_iter_per_loop, int) or edmft_iter_per_loop < 0:
        raise ValueError("'edmft_iter_per_loop' must be a non-negative integer.")

    # Lattice-stage selector. "gw": coqui.run_gw inside every GW+EDMFT cycle;
    # "qpgw": a qpGW+BSE lattice stage producing a quasiparticle H_eff;
    # "lqsgw": the quasiparticle backbone of qpGW+EDMFT (Stage 1: frozen LQSGW lattice, U from crpa_qp).
    lattice_solver = gw_edmft_group.get('lattice_solver', 'gw')
    if lattice_solver not in {'gw', 'qpgw', 'lqsgw'}:
        raise ValueError(
            f"'lattice_solver' must be one of \"gw\", \"qpgw\", \"lqsgw\" (got {lattice_solver!r})."
        )
    gw_edmft_params['lattice_solver'] = lattice_solver
    if lattice_solver == 'lqsgw' and edmft_iter_per_loop == 0:
        raise ValueError("lattice_solver=\"lqsgw\" needs 'edmft_iter_per_loop' >= 1.")
    if lattice_solver == 'qpgw' and edmft_iter_per_loop == 0:
        raise ValueError(
            "lattice_solver=\"qpgw\" runs the qpGW+BSE lattice stage ONCE before the "
            "outer loop (frozen H_eff, outer_loop=\"option1\"). With 'edmft_iter_per_loop' = 0 the "
            "workflow would do nothing afterwards; set 'edmft_iter_per_loop' >= 1."
        )

    # Outer-loop selector (lattice_solver="qpgw" only).
    # "option1": the qpGW stage runs once before the outer loop and H_eff stays frozen.
    # "option2": H_eff is re-derived from Sigma^GW[G_latt, W_corr] EVERY outer cycle.
    outer_loop = gw_edmft_group.get('outer_loop', 'option1')
    if outer_loop not in {'option1', 'option2'}:
        raise ValueError(
            f"'outer_loop' must be one of \"option1\", \"option2\" (got {outer_loop!r})."
        )
    if outer_loop == 'option2' and lattice_solver != 'qpgw':
        raise ValueError(
            "outer_loop=\"option2\" re-derives H_eff from the qpGW lattice stage every "
            f"cycle and therefore requires lattice_solver=\"qpgw\" (got {lattice_solver!r})."
        )
    gw_edmft_params['outer_loop'] = outer_loop
    # Number of qp iterations of the per-cycle "option2" lattice stage. 1 = a single
    # re-QP step per cycle; the outer loop supplies the outer iteration.
    outer_qpgw_niter = gw_edmft_group.get('outer_qpgw_niter', 1)
    if not isinstance(outer_qpgw_niter, int) or outer_qpgw_niter < 1:
        raise ValueError("'outer_qpgw_niter' must be a positive integer.")
    gw_edmft_params['outer_qpgw_niter'] = outer_qpgw_niter

    if lattice_solver == 'gw' and edmft_iter_per_loop == 0 and gw_iter_per_loop == 1:
        # Current GW+EDMFT SC logic does not upfold the GW solution and write new `embed` data 
        # if `gw_iter_per_loop` is 1 in order to save some memory in the checkpoint hdf5. 
        # Here, we swap `niter` and `gw_iter_per_loop` to make sure `embed` data is updated in the checkpoint.  
        gw_iter_per_loop = niter
        niter = 1
        if gw_iter_per_loop == 1:
            raise ValueError("Invalid combination of iteration parameters:\n" \
            "When fixing the EDMFT part of the workflow by setting `edmft_iter_per_loop` to 0, " \
            "`gw_iter_per_loop` or `niter` must be greater than 1.")
    
    gw_edmft_params['niter'] = niter
    gw_edmft_params['gw_iter_per_loop'] = gw_iter_per_loop
    gw_edmft_params['edmft_iter_per_loop'] = edmft_iter_per_loop
    
    screen_type = gw_edmft_group.pop('screen_type', 'gw_edmft')
    div_treatment = gw_edmft_group.pop('div_treatment', 'gygi')
    outdir = gw_edmft_group.pop('outdir', './')
    prefix = gw_edmft_group.pop('prefix', 'coqui')
    # mu_tolerance (electrons per cell; C++ default 1e-9) and mu_update_alg ("midpoint", the C++ default of these steps,
    # or "bisection"): the electron-count tolerance and algorithm of every LATTICE chemical-potential search of the
    # workflow -- the embedding Dyson steps (dmft_embed), the lattice GW / qpGW / LQSGW steps, and the auxiliary
    # lattices of the reference propagators (ghost_ref, mott_ref take them from the dmft_embed block). Absent = the C++
    # defaults, as before 2026-11-28. Why: these lattices mix self-energies that are not derived from one functional
    # (static quasiparticle H, dynamic impurity Sigma, static double counting), so the electron count inside a gap is
    # not the integer target but off by ~0.01-0.05 electrons. An exact-count search then has no solution in the gap
    # and puts mu on a band edge (two-spin AF runs a1_gh of 27 Nov: +0.66 eV in the first ghost cycle of Pr2CuO4, the
    # thermally doped carriers then collect on one Cu). "midpoint" returns the centre of the interval where
    # |N - N0| < mu_tolerance: with a tolerance above the count offset that is the middle of the gap; in a metal the
    # interval is 2 mu_tolerance / DOS wide and the result is the exact-count mu to that accuracy. The impurity
    # chemical_potential.tolerance is a different knob (mu_imp of the solver).
    mu_keys = {}
    if 'mu_tolerance' in gw_edmft_group:
        mu_keys['mu_tolerance'] = float(gw_edmft_group.pop('mu_tolerance'))
        if not mu_keys['mu_tolerance'] > 0.0:
            raise ValueError(f"'mu_tolerance' must be positive (got {mu_keys['mu_tolerance']}).")
    if 'mu_update_alg' in gw_edmft_group:
        mu_keys['mu_update_alg'] = str(gw_edmft_group.pop('mu_update_alg')).lower()
        if mu_keys['mu_update_alg'] not in {'midpoint', 'bisection'}:
            raise ValueError(f"'mu_update_alg' must be \"midpoint\" or \"bisection\" (got {mu_keys['mu_update_alg']!r}).")
    if mu_keys.get('mu_tolerance', 0.0) > 1e-6 and mu_keys.get('mu_update_alg', 'midpoint') != 'midpoint':
        raise ValueError("a finite 'mu_tolerance' needs mu_update_alg = \"midpoint\": \"bisection\" stops at the first mu "
                         "within the tolerance, which depends on the starting point, not at the centre of the interval.")
    # mu_hold (electrons per cell; absent = off; added 2026-12-13): the lattice steps that carry the impurity
    # self-energy -- the embedding Dyson steps of the main lattice (dmft_embed) and the lattice GW step on G_M
    # (lqsgw full_g) -- KEEP the chemical potential stored in the checkpoint while |N - N0| < mu_hold. No new C++: these
    # steps get mu_update_alg = "bisection" with mu_tolerance = mu_hold, and the bisection returns its starting value
    # when the count is already within the tolerance. The auxiliary lattices (static double counting only; metals)
    # and the plain lattice GW / qpGW / LQSGW steps keep the exact-count search.
    # Why: in a paramagnetic Mott state the gap of these lattices comes from the pole of the dynamic impurity
    # self-energy, which is referenced to mu. A search at fixed Sigma(i omega) therefore moves the gap with the trial
    # mu: N(mu) is a straight line with no plateau, the "midpoint" interval is symmetric about the exact-count root and
    # a finite mu_tolerance does not move mu (scoc / ccoc tests of 13 Dec 2026). The position of mu inside the gap is
    # then set by the self-consistency alone (exact count drifts it to a band edge). With mu_hold the position is an
    # input: set embed/iter{final}/mu of the checkpoint to the wanted value and the impurity relaxes to it (the count
    # deviation |N - N0| of the first cycles decays as Sigma_imp follows). Not compatible with mu_tolerance /
    # mu_update_alg, nor with ghost.fold_cut.
    hold_keys = dict(mu_keys)
    if 'mu_hold' in gw_edmft_group:
        mu_hold = float(gw_edmft_group.pop('mu_hold'))
        if not mu_hold > 0.0:
            raise ValueError(f"'mu_hold' must be positive (got {mu_hold}).")
        if mu_keys:
            raise ValueError("'mu_hold' cannot be combined with 'mu_tolerance' / 'mu_update_alg'.")
        hold_keys = {'mu_tolerance': mu_hold, 'mu_update_alg': 'bisection'}
    # restart = False implies the workflow will start from a fresh checkpoint where both GW and EDMFT parts start from scratch;
    # this is not available yet in the current implementation as the GW part is always assumed to restart from a previous checkpoint.
    restart = gw_edmft_group.pop('restart', True)
    if restart is False:
        raise NotImplementedError(
            "Starting the GW+EDMFT workflow from scratch (restart=False) is not implemented yet. " \
            "Set restart=True (i.e. current default) to start from a previous checkpoint."
        )
    coqui_chkpt_h5 = outdir + "/" + prefix + ".mbpt.h5"
    if not os.path.exists(coqui_chkpt_h5):
        raise FileNotFoundError(
            f"The GW checkpoint {coqui_chkpt_h5} is missing. A valid GW checkpoint file is necessary to initialize the GW+EDMFT workflow."
        )

    iter_params = gw_edmft_group.pop('iter_alg', {"alg": "damping", "mixing": 0.3})
    if iter_params['alg'] != 'damping':
        raise NotImplementedError(
            f"Iterative algorithm '{iter_params['alg']}' is not supported in the GW+EDMFT workflow at the moment. "
        )
    gw_mixing = iter_params.pop('gw_mixing', iter_params.get('mixing', 0.3))
    edmft_mixing = iter_params.pop('edmft_mixing', iter_params.get('mixing', 0.3))
    edmft_mix_in_first_iter = iter_params.pop('edmft_mix_in_first_iter', True)
    # iter_alg.seed = { delta (eV), eps (eV, 0), hold (cycles, 1), orbitals ("auto" | [i, ...]), impurities ([0]) }:
    # Mott-pole seed of the impurity self-energy (scf_driver._seed_mott_pole); python side only.
    seed = iter_params.pop('seed', None)
    if seed is not None:
        seed = dict(seed)
        unknown = set(seed) - {'delta', 'eps', 'hold', 'orbitals', 'impurities'}
        if unknown or 'delta' not in seed:
            raise ValueError(f"'iter_alg.seed': needs 'delta' (eV); unknown keys {sorted(unknown)} "
                             f"(valid: delta, eps, hold, orbitals, impurities).")
        if float(seed['delta']) <= 0.0 or int(seed.get('hold', 1)) < 1:
            raise ValueError("'iter_alg.seed': delta must be > 0 and hold >= 1.")
    # iter_alg.af_seed = { h (eV), hold (cycles, 1), orbitals ([0]), signs ([1, -1]) }: staggered (antiferromagnetic)
    # floor on the spin splitting of the stored static impurity self-energy (scf_driver._seed_af); two-spin mean field
    # only; python side only.
    af_seed = iter_params.pop('af_seed', None)
    if af_seed is not None:
        af_seed = dict(af_seed)
        unknown = set(af_seed) - {'h', 'hold', 'orbitals', 'signs'}
        if unknown or 'h' not in af_seed:
            raise ValueError(f"'iter_alg.af_seed': needs 'h' (eV); unknown keys {sorted(unknown)} "
                             f"(valid: h, hold, orbitals, signs).")
        if float(af_seed['h']) <= 0.0 or int(af_seed.get('hold', 1)) < 1:
            raise ValueError("'iter_alg.af_seed': h must be > 0 and hold >= 1.")
        if any(int(s) not in (-1, 0, 1) for s in af_seed.get('signs', [1, -1])):
            raise ValueError("'iter_alg.af_seed': signs must be +1, -1 or 0 (one per impurity).")
    # iter_alg.u_tracking (bool): impurity levels follow the Weiss interaction of the current cycle
    # (scf_driver._u_tracking_weiss); python side only.
    u_tracking = bool(iter_params.pop('u_tracking', False))
    # iter_alg.af_pair (bool, False; 2026-12-14): two-sublattice antiferromagnet with exactly two impurities.
    # Impurity 0 is solved; impurity 1 takes its results with the two spins exchanged (scf_driver._af_pair_copy,
    # ghost_ref: the double counting too). Two-spin mean field only; python side only.
    af_pair = iter_params.pop('af_pair', False)
    if not isinstance(af_pair, bool):
        raise ValueError(f"'iter_alg.af_pair' must be true or false (got {af_pair!r}).")
    # iter_alg.u_scale (float, 1.0; DIAGNOSTIC, lattice_solver "gw" only): the bosonic Weiss field of every cycle is
    # U(i nu) = V + u_scale (U(i nu) - V), i.e. its screening is scaled, bare V untouched (scf_driver._edmft_loop).
    # The dynamic GW double counting keeps the lattice W_loc, so the run is not a GW+EDMFT fixed point for
    # u_scale != 1: it answers "what would the loop do with a larger impurity interaction". python side only.
    imp_u_scale = float(iter_params.pop('u_scale', 1.0))
    if not imp_u_scale > 0.0:
        raise ValueError(f"'iter_alg.u_scale' must be positive (got {imp_u_scale}).")
    # iter_alg.h0_tail_mult (int, 10 = the behaviour before 2026-11-15): high_freq_multiplier of
    # weiss.extract_h0_and_delta, i.e. how far beyond the Matsubara grid the Weiss field is extrapolated to read the
    # static level h0. 1 = evaluate at the last grid frequencies (still through the IR basis). 0 = no interpolation:
    # least-squares t + c/w^2 on the raw values at the three highest grid frequencies
    # (scf_driver._extract_h0_and_delta, 2026-11-16). python side only.
    h0_tail_mult = int(iter_params.pop('h0_tail_mult', 10))
    if h0_tail_mult < 0:
        raise ValueError(f"'iter_alg.h0_tail_mult' must be >= 0 (got {h0_tail_mult}).")
    gw_iter_params = iter_params.copy()
    gw_iter_params['mixing'] = gw_mixing
    edmft_iter_params = iter_params.copy()
    edmft_iter_params['mixing'] = edmft_mixing
    edmft_iter_params['mix_in_first_iter'] = edmft_mix_in_first_iter
    if seed is not None:
        edmft_iter_params['seed'] = seed
    if af_seed is not None:
        edmft_iter_params['af_seed'] = af_seed
    edmft_iter_params['u_tracking'] = u_tracking
    edmft_iter_params['af_pair'] = af_pair
    edmft_iter_params['u_scale'] = imp_u_scale
    edmft_iter_params['h0_tail_mult'] = h0_tail_mult

    # GW parameters
    if lattice_solver == 'gw' and gw_iter_per_loop > 0:
        gw_edmft_params['gw'] = {
            'outdir': outdir,
            'prefix': prefix,
            'restart': True,
            'screen_type': screen_type,
            'niter': 1,
            'div_treatment': div_treatment,
            'iter_alg': gw_iter_params,
            **mu_keys
        }

    # qpGW lattice-stage parameters. The input's 'qpgw' section carries the qp/mode-A
    # and BSE (pol_vertex_*) knobs and wins over the defaults derived from the
    # top-level settings.
    if lattice_solver == 'qpgw':
        if screen_type not in {'rpa', 'gw_edmft'}:
            raise ValueError(
                f"lattice_solver=\"qpgw\" supports screen_type in {{\"rpa\", \"gw_edmft\"}} "
                f"(got {screen_type!r}); the qpGW lattice stage accepts no other "
                f"screening type."
            )
        qpgw_params = {
            'outdir': outdir,
            'prefix': prefix,
            'restart': True,
            'screen_type': screen_type,
            # Unlike the per-cycle 'gw' block (niter=1, repeated every cycle), the frozen
            # qpGW stage runs ONCE and must reach ITS OWN qp fixed point here -- a default
            # of 1 would freeze a single-iteration (G0W0-class) H_eff silently.
            'niter': 10,
            'div_treatment': div_treatment,
            'iter_alg': gw_iter_params,
            **mu_keys
        }
        if outer_loop == 'option2':
            # The stage runs INSIDE every outer cycle, so it takes `outer_qpgw_niter` qp
            # iterations per cycle (default 1 = a single re-QP step) instead of running
            # once to its own fixed point. The outer H_eff damping IS the qp loop's own
            # iter_alg mixing against the checkpointed H_eff. Near a metal-insulator
            # transition a conservative mixing is advisable; gw_iter_params carries the
            # workflow default mixing = 0.3, overridable through 'iter_alg' (gw_mixing)
            # or the 'qpgw' section below.
            qpgw_params['niter'] = outer_qpgw_niter
        qpgw_params.update(deepcopy(gw_edmft_group.get('qpgw', {})))
        gw_edmft_params['qpgw'] = qpgw_params

    # qpGW+EDMFT lattice-stage parameters (lattice_solver="lqsgw"); see notes on the scheme in scf_driver.py.
    #   lattice : the [lqsgw] run (skipped with run_lattice = False when the checkpoint already holds a converged one)
    #   full_g  : the one-shot [gw] Dyson step on G_qp -> h_HF[gamma_qp], Sigma_c^lat, the full lattice G
    #   u       : the downfold_2e block of the Stage-1 U (screen_type crpa_qp; crpa_qp_band_first/last where
    #             the window is entangled). A "_metal" div_treatment is wrong for constrained RPA, so u
    #             defaults to plain "gygi" and the input must say otherwise explicitly.
    if lattice_solver == 'lqsgw':
        if screen_type not in {'rpa', 'gw_edmft'}:
            raise ValueError(
                f"lattice_solver=\"lqsgw\" needs the lattice RPA W_loc for the double counting: screen_type in "
                f"{{\"rpa\", \"gw_edmft\"}} (got {screen_type!r})."
            )
        lq = deepcopy(gw_edmft_group.pop('lqsgw', {}))
        valid = {'run_lattice', 'lattice', 'full_g', 'u', 'bath', 'u_scale', 'u_greens', 'u_mode', 'dc_g',
                 'dc_dynamic', 'dc_shift', 'dc_w', 'dc_dd', 'reference', 'mott', 'ghost'}
        unknown = set(lq) - valid
        if unknown:
            raise ValueError(f"'lqsgw' section: unknown keys {sorted(unknown)} (valid: {', '.join(sorted(valid))}).")
        # Opt-in variants (defaults = the Stage 1a scheme):
        #   u_scale  (float, 1.0): U(i nu) = V + u_scale (U_crpa(i nu) - V), a screening-scaled U (diagnostic scan)
        #   u_greens ("qp"): "embed" computes the crpa U on the latest embedded G (embed/final_iter) instead of G_qp
        #   u_mode   ("fixed"): "edmft" updates U = [W_emb^-1 + Pi_imp]^-1 every iteration, W_emb the RPA W of G_qp
        #            with P_qp + P^dag (Pi_imp - Pi_DC) P (the GW+EDMFT bosonic condition on the frozen lattice);
        #            the double counting keeps the lattice's own W_loc[G_qp]
        #   dc_g     ("qp"): "bath" evaluates the GW double counting on the bath G_loc instead of G_qp,loc
        #   dc_dynamic ("gw"): "lattice" replaces the dynamic DC -G_loc W_loc by the local projection of the bath
        #            lattice's own Sigma_c (sum_k P Sigma_c,k P^dag; the GW+DMFT prescription of Biermann et al. 2003),
        #            so the embedded lattice's local self-energy is exactly Sigma_imp; the static DC is unchanged
        #   dc_shift (float, 0.0, eV): constant added to the diagonal of the static DC of every impurity orbital,
        #            a rigid shift of the correlated levels against the uncorrelated ones (positive lowers them);
        #            a sensitivity diagnostic for charge-transfer systems, not part of the ab initio scheme;
        #            needs corr_only = false (the static terms are not embedded otherwise)
        #   dc_w     ("lattice"): "imp" evaluates the GW double counting with the impurity's own screened interaction
        #            W_imp = U [I - Pi_imp U]^-1 of the current solve instead of the lattice W_loc, so that
        #            Sigma_imp - Sigma_DC is the beyond-GW (vertex) part of the impurity self-energy: the GW+EDMFT DC
        #            functional Phi_GW[G_loc, W_loc] at the impurity fixed point W_loc = W_imp
        u_scale = float(lq.get('u_scale', 1.0))
        if not u_scale > 0.0:
            raise ValueError(f"'lqsgw.u_scale' must be positive (got {u_scale}).")
        u_greens = lq.get('u_greens', 'qp')
        if u_greens not in {'qp', 'embed'}:
            raise ValueError(f"'lqsgw.u_greens' must be \"qp\" or \"embed\" (got {u_greens!r}).")
        u_mode = lq.get('u_mode', 'fixed')
        if u_mode not in {'fixed', 'edmft'}:
            raise ValueError(f"'lqsgw.u_mode' must be \"fixed\" or \"edmft\" (got {u_mode!r}).")
        if u_mode == 'edmft' and screen_type != 'gw_edmft':
            raise ValueError("'lqsgw.u_mode' = \"edmft\" needs screen_type = \"gw_edmft\" (the impurity Pi).")
        dc_g = lq.get('dc_g', 'qp')
        if dc_g not in {'qp', 'bath'}:
            raise ValueError(f"'lqsgw.dc_g' must be \"qp\" or \"bath\" (got {dc_g!r}).")
        dc_dynamic = lq.get('dc_dynamic', 'gw')
        if dc_dynamic not in {'gw', 'lattice'}:
            raise ValueError(f"'lqsgw.dc_dynamic' must be \"gw\" or \"lattice\" (got {dc_dynamic!r}).")
        dc_shift = float(lq.get('dc_shift', 0.0))
        # lqsgw.dc_dd (bool, False; 2026-12-14): the dynamic GW double counting uses the density-density elements
        # of W_loc only (weiss.dd_mask_w), the diagrams a density-density solver (CT-SEG, screen_j = false) holds.
        dc_dd = lq.get('dc_dd', False)
        if not isinstance(dc_dd, bool):
            raise ValueError(f"'lqsgw.dc_dd' must be true or false (got {dc_dd!r}).")
        dc_w = lq.get('dc_w', 'lattice')
        if dc_w not in {'lattice', 'imp'}:
            raise ValueError(f"'lqsgw.dc_w' must be \"lattice\" or \"imp\" (got {dc_w!r}).")
        bath = lq.get('bath', 'full')
        if bath not in {'full', 'qp'}:
            raise ValueError(f"'lqsgw.bath' must be \"full\" (h_HF + Sigma_c^lat(iw), the plan's form) or \"qp\" "
                             f"(H_qp, the LQSGW+DMFT form) (got {bath!r}).")
        lattice = {'outdir': outdir, 'prefix': prefix, 'restart': True, 'niter': 40,
                   'div_treatment': div_treatment, 'screen_type': 'rpa', 'iter_alg': gw_iter_params, **mu_keys}
        lattice.update(lq.get('lattice', {}))
        full_g = {'outdir': outdir, 'prefix': prefix, 'restart': True, 'niter': 1,
                  'div_treatment': div_treatment, 'iter_alg': {'alg': 'damping', 'mixing': 1.0}, **hold_keys}
        full_g.update(lq.get('full_g', {}))
        if full_g['niter'] != 1:
            raise ValueError("'lqsgw.full_g.niter' must be 1: the step is one Dyson solve on G_qp, not a GW loop.")
        u = {'outdir': outdir, 'prefix': prefix, 'screen_type': 'crpa_qp', 'div_treatment': 'gygi',
             'output_in_tau': True}
        u.update(lq.get('u', {}))
        if 'crpa' not in u['screen_type']:
            raise ValueError(f"'lqsgw.u.screen_type' must be a constrained RPA type (got {u['screen_type']!r}).")
        # reference ("qp"): the propagator every lattice diagram is evaluated on. "mott" replaces G_qp by
        #   G_M = [iw + mu_M - H_qp - P^dag Sigma_M(iw) P]^-1, Sigma_M a causal local pole self-energy fixed by
        #   G_M,loc = G_loc and updated every outer cycle (coqui.dmft.mott_ref). Per cycle: lattice = one-shot GW on
        #   G_M, DC = the same local diagrams on G_M,loc (W_loc of G_M), U = crpa on G_M (u_mode fixed) or the EDMFT U
        #   with the lattice W including P^dag (Pi_imp - Pi_DC) P (u_mode edmft).
        #   mott = { mixing (0.5), first_mixing (1.0), npole (200), pole_wmax (IR w_max), offdiag_tol (1e-2),
        #            lattice_pi (u_mode == "edmft"), n_update (1: Sigma_M updates per cycle against the same G_loc) }
        #   "ghost" (coqui.dmft.ghost_ref): ghost-QSGW+EDMFT. Every outer cycle the lattice is re-derived from GW on
        #   the embedded lattice G (= G_M, the physical block of the resolvent of the static H_x(k) extended by one
        #   ghost orbital per pole of the causally fitted Sigma_imp): Sigma_x(k) = h_HF[gamma_M] + Sigma_c[G_M, W]
        #   - P^dag Sigma_DC^c[G_M,loc, W_loc] P, mapped to a static hermitian H_x(k) (LQSGW linearization, or static),
        #   and the bath is H_x(k) + P^dag (Sigma_imp - Sigma_DC,inf) P with no dynamic DC: causal by construction.
        #   Needs a warm start from a Stage 1a run (embed group), corr_only = false.
        #   ghost = { qp_map ("lqsgw" | "static"), n_fit (4), fit_order (2), lattice_pi (u_mode == "edmft"),
        #             mixing (0.5: F <- F + mixing (F_map - F) from the second ghost cycle on),
        #             fold_cut (off; E in eV: the poles |eps| > E of the causal fit of Sigma_imp are folded into a
        #             static weight A(k) = 1 + P^dag a P, and the lattice step (Pi, W, Sigma_c, HF, DC, QP map) and
        #             the W of the Weiss field use the unit-weight G_F = A^1/2 G_M A^1/2; the bath keeps Sigma_imp),
        #             fold_npole (200), fold_pole_wmax (IR w_max),
        #             ladder (off; static-rung ladder = static BSE vertex in the lattice polarization, in a band
        #             window that may exceed the correlated subspace: { store = "<refresh>.pol_sc.h5", points =
        #             "<refresh>.secpts.h5", ref = "<refresh>.mbpt.h5" (G_M or G_F in embed/iter1), dc = "local" |
        #             "none", dc_pairs = "all" | "density", gw = { pol_vertex_* keys of the refresh [gw] run } };
        #             the stored vertex polarization of a one-shot [gw] ladder run is injected in the lattice GW step
        #             and in every W_loc downfold, Pi_DC gains the local ladder of G_ref,loc; see ghost_ref.
        #             mode = "refresh" (default "inject"): store, points and dc_file are OUTPUTS -- the first lattice
        #             GW step builds the store with the rung W(0) of its own EDMFT-corrected polarization and the
        #             matching local-ladder double counting, then the run stops; inject them afterwards with
        #             { store, points, dc_file, gw } (dc_file instead of ref)),
        #             imp_pi_neutral (false; the Pi_imp of every lattice polarization at fixed total shell charge,
        #             which removes its q -> 0 monopole; see ghost_ref),
        #             imp_pi_neutral_weiss ("neutral" | "full", no default, required with imp_pi_neutral outside
        #             ladder mode = "refresh": the Pi of the Weiss field U = [W_emb^-1 + Pi]^-1) }
        reference = lq.get('reference', 'qp')
        #   "comdmft": LQSGW+DMFT of Choi et al. (npj QM 1, 16001 (2016); ComDMFT, CPC 2019), built once on G_qp:
        #   Sigma_DC = HF[G_qp,loc] - G_qp,loc (W~ - V) with W~ = U [I - P~ U]^-1, P~ the local bubble of G_qp,loc (the
        #   impurity U, not the lattice W), linearized into H_nl(k) (ghost.qp_map, default "undo" = Z_DC^-1/2 form);
        #   the bath is H_nl + P^dag Sigma_imp P with no DC term. Needs corr_only = false.
        if reference not in {'qp', 'mott', 'ghost', 'comdmft'}:
            raise ValueError(f"'lqsgw.reference' must be \"qp\", \"mott\", \"ghost\" or \"comdmft\" (got {reference!r}).")
        ghost = dict(lq.get('ghost', {}))
        if ghost and reference not in {'ghost', 'comdmft'}:
            raise ValueError("'lqsgw.ghost' needs lqsgw.reference = \"ghost\" or \"comdmft\".")
        if reference == 'comdmft':
            unknown = set(ghost) - {'qp_map', 'n_fit', 'fit_order'}
            if unknown:
                raise ValueError(f"'lqsgw.ghost' (comdmft): unknown keys {sorted(unknown)}.")
            ghost.setdefault('qp_map', 'undo')
            ghost.setdefault('n_fit', 4)
            ghost.setdefault('fit_order', 2)
            if ghost['qp_map'] not in {'undo', 'static'}:
                raise ValueError(f"'lqsgw.ghost.qp_map' (comdmft) must be \"undo\" or \"static\" (got {ghost['qp_map']!r}).")
            if dc_g != 'qp' or dc_dynamic != 'gw' or dc_w != 'lattice' or u_mode != 'fixed':
                raise ValueError("'lqsgw.reference' = \"comdmft\" fixes the double counting itself and needs u_mode = "
                                 "\"fixed\": leave dc_g, dc_dynamic, dc_w at their defaults.")
            if dc_dd:
                raise ValueError("'lqsgw.dc_dd' is not implemented for lqsgw.reference = \"comdmft\".")
        if reference == 'ghost':
            unknown = set(ghost) - {'qp_map', 'n_fit', 'fit_order', 'lattice_pi', 'mixing',
                                    'fold_cut', 'fold_npole', 'fold_pole_wmax', 'ladder', 'imp_pi_neutral',
                                    'imp_pi_neutral_weiss'}
            if unknown:
                raise ValueError(f"'lqsgw.ghost': unknown keys {sorted(unknown)}.")
            if ghost.get('fold_cut') is not None and not float(ghost['fold_cut']) > 0.0:
                raise ValueError(f"'lqsgw.ghost.fold_cut' must be a positive energy in eV (got {ghost['fold_cut']}).")
            if ghost.get('fold_cut') is None and ({'fold_npole', 'fold_pole_wmax'} & set(ghost)):
                raise ValueError("'lqsgw.ghost.fold_npole' / 'fold_pole_wmax' need 'fold_cut'.")
            ghost.setdefault('mixing', 0.5)
            if not 0.0 < float(ghost['mixing']) <= 1.0:
                raise ValueError(f"'lqsgw.ghost.mixing' must be in (0, 1] (got {ghost['mixing']}).")
            ghost.setdefault('qp_map', 'lqsgw')
            ghost.setdefault('n_fit', 4)
            ghost.setdefault('fit_order', 2)
            ghost.setdefault('lattice_pi', u_mode == 'edmft')
            if ghost.get('ladder') is not None:
                from coqui.dmft.ghost_ref import check_ladder_opts
                ghost['ladder'] = check_ladder_opts(ghost['ladder'])
                if not ghost['lattice_pi'] or u_mode != 'edmft':
                    raise ValueError("'lqsgw.ghost.ladder' needs u_mode = \"edmft\" with ghost.lattice_pi: the ladder "
                                     "and its double counting enter through the EDMFT polarization embedding.")
                if not screen_type.startswith('gw_edmft'):
                    raise ValueError(f"'lqsgw.ghost.ladder' needs a gw_edmft screen_type (got {screen_type!r}).")
            if ghost['qp_map'] not in {'lqsgw', 'static'}:
                raise ValueError(f"'lqsgw.ghost.qp_map' must be \"lqsgw\" or \"static\" (got {ghost['qp_map']!r}).")
            if int(ghost['n_fit']) < 2 or not 1 <= int(ghost['fit_order']) < int(ghost['n_fit']):
                raise ValueError(f"'lqsgw.ghost': need n_fit >= 2 and 1 <= fit_order < n_fit (got {ghost}).")
            if ghost['lattice_pi'] and u_mode != 'edmft':
                raise ValueError("'lqsgw.ghost.lattice_pi' = true needs u_mode = \"edmft\" (the impurity Pi).")
            if dc_g != 'qp' or dc_dynamic != 'gw' or dc_w != 'lattice' or u_greens != 'qp':
                raise ValueError("'lqsgw.reference' = \"ghost\" fixes the double counting itself (static HF on G_M,loc, "
                                 "dynamic part removed in the lattice): leave dc_g, dc_dynamic, dc_w, u_greens at "
                                 "their defaults.")
        mott = dict(lq.get('mott', {}))
        if mott and reference != 'mott':
            raise ValueError("'lqsgw.mott' needs lqsgw.reference = \"mott\".")
        if reference == 'mott':
            unknown = set(mott) - {'mixing', 'first_mixing', 'npole', 'pole_wmax', 'offdiag_tol', 'lattice_pi',
                                     'n_update'}
            if unknown:
                raise ValueError(f"'lqsgw.mott': unknown keys {sorted(unknown)}.")
            if bath != 'full':
                raise ValueError("'lqsgw.reference' = \"mott\" needs bath = \"full\": the lattice is the GW step on "
                                 "G_M, whose local part the double counting removes.")
            if dc_g != 'qp' or u_greens != 'qp':
                raise ValueError("'lqsgw.reference' = \"mott\" evaluates the double counting and U on the reference "
                                 "G itself: leave dc_g and u_greens at their default \"qp\".")
            for k in ('mixing', 'first_mixing'):
                if k in mott and not 0.0 < float(mott[k]) <= 1.0:
                    raise ValueError(f"'lqsgw.mott.{k}' must be in (0, 1] (got {mott[k]}).")
            mott.setdefault('lattice_pi', u_mode == 'edmft')
            if int(mott.get('n_update', 1)) < 1:
                raise ValueError(f"'lqsgw.mott.n_update' must be >= 1 (got {mott['n_update']}).")
            if mott['lattice_pi'] and u_mode != 'edmft':
                raise ValueError("'lqsgw.mott.lattice_pi' = true needs u_mode = \"edmft\" (the impurity Pi).")
        gw_edmft_params['lqsgw'] = {'run_lattice': lq.get('run_lattice', True), 'bath': bath,
                                    'lattice': lattice, 'full_g': full_g, 'u': u, 'u_scale': u_scale,
                                    'u_greens': u_greens, 'u_mode': u_mode, 'dc_g': dc_g,
                                    'dc_dynamic': dc_dynamic, 'dc_shift': dc_shift, 'dc_w': dc_w, 'dc_dd': dc_dd,
                                    'reference': reference, 'mott': mott, 'ghost': ghost}
    elif 'lqsgw' in gw_edmft_group:
        raise ValueError("The 'lqsgw' section requires lattice_solver=\"lqsgw\".")

    # wloc parameters
    gw_edmft_params['wloc'] = {'outdir': outdir, 'prefix': prefix, 'screen_type': screen_type,
                               'div_treatment': div_treatment, 'output_in_tau': True}
    # gloc parameters
    gw_edmft_params['gloc'] = {'outdir': outdir, 'prefix': prefix}
    # embed parameters
    gw_edmft_params['dmft_embed'] = {
        'outdir': outdir, 'prefix': prefix, 
        'corr_only': gw_edmft_group.pop('corr_only', True),
        # disable iterative solver for the embedding step. The iterative solve happens somewhere else. 
        'iter_alg': {'enable': False},
        **hold_keys
    }
    if gw_edmft_params.get('lqsgw', {}).get('reference') in ('ghost', 'comdmft') and gw_edmft_params['dmft_embed']['corr_only']:
        raise ValueError("'lqsgw.reference' = \"ghost\": the bath lattice is H_x(k) + P^dag (Sigma_imp - Sigma_DC,inf) P, "
                         "whose static terms must be embedded: set corr_only = false in [gw_edmft].")
    if gw_edmft_params.get('lqsgw', {}).get('dc_shift', 0.0) != 0.0 and gw_edmft_params['dmft_embed']['corr_only']:
        raise ValueError("'lqsgw.dc_shift' acts on the static DC, which corr_only = true does not embed: "
                         "set corr_only = false in [gw_edmft].")

    # Convert 'edmft' section to 'impurity' (with nested 'impurity' -> 'solver')
    if 'edmft' not in gw_edmft_group:
        raise KeyError("Missing 'edmft' section in 'gw_edmft' parameters to specify the EDMFT part of the workflow.")
    edmft_section = gw_edmft_group.pop('edmft')
    
    gw_edmft_params['impurity'] = {
        'restart': restart, 
        'iter_alg': edmft_iter_params,
        'chkpt_h5': edmft_section.pop('chkpt_h5', outdir+"/"+prefix+".mbpt.h5")
    }

    if 'iaft' in gw_edmft_group:
        iaft_params = gw_edmft_group.pop('iaft')
        gw_edmft_params['impurity']['iaft'] = iaft_params
  
    # Convert 'impurity' (new) to 'solver' (old)
    if 'impurity' in edmft_section:
        solver_list = edmft_section.pop('impurity')
        if not isinstance(solver_list, list):
            solver_list = [solver_list]
    
        for solver_params in solver_list:
            if 'degenerate_blk' in solver_params:
                solver_params['degenerate_blk'] = [np.array(x) for x in solver_params['degenerate_blk']]
            _check_impurity_solver(solver_params, gw_edmft_params, screen_type)
        
        gw_edmft_params['impurity']['solver'] = solver_list

    # Copy any remaining keys in the edmft section
    for key, value in edmft_section.items():
        gw_edmft_params['impurity'][key] = value

    # Copy any remaining keys in the top-level gw_edmft section
    for key, value in gw_edmft_group.items():
        gw_edmft_params[key] = value

    return gw_edmft_params


IMPURITY_SOLVERS = ('ctseg', 'c3l', 'ebimp')


def _check_impurity_solver(solver_params, gw_edmft_params, screen_type):
    """
    The ``solver`` key of one ``[gw_edmft.edmft.impurity]`` block: "ctseg" (default), "c3l" or "ebimp".

    C3L (coqui.dmft.c3l) is deterministic and returns no impurity polarizability (Pi_iw = W_iw = Chi_iw = 0), so it
    needs neither the Monte-Carlo cycle keys nor the impurity chemical-potential search (not implemented for it), and
    it may only be used where the bosonic Weiss field does not consume Pi_imp: lattice_solver = "lqsgw" with
    lqsgw.u_mode = "fixed", unless c3l.allow_zero_pi = true is set explicitly.

    ebimp (coqui.dmft.ebimp_solver) is deterministic too (no cycle keys) but returns Chi/Pi/W from the CC density
    response, so it has no such restriction; its options must be a table (``[gw_edmft.edmft.impurity.ebimp]``), and
    ``chemical_potential``, if given, a table.
    """
    solver = str(solver_params.get('solver', 'ctseg')).lower()
    if solver not in IMPURITY_SOLVERS:
        raise ValueError(f"[gw_edmft.edmft.impurity] solver must be one of {IMPURITY_SOLVERS} (got {solver!r}).")
    _check_init_imp_results(solver_params, gw_edmft_params)
    if 'solver' in solver_params:
        solver_params['solver'] = solver
    if solver == 'ebimp':
        if not isinstance(solver_params.get('ebimp', {}) or {}, dict):
            raise ValueError("[gw_edmft.edmft.impurity.ebimp] must be a table of ebimp options.")
        if 'chemical_potential' in solver_params and not isinstance(solver_params['chemical_potential'], dict):
            raise ValueError("[gw_edmft.edmft.impurity.chemical_potential] must be a table.")
        return
    if solver != 'c3l':
        return
    c3l_params = solver_params.get('c3l', {}) or {}
    if not isinstance(c3l_params, dict):
        raise ValueError("[gw_edmft.edmft.impurity.c3l] must be a table of C3L options.")
    if 'chemical_potential' in solver_params:
        raise ValueError("solver = \"c3l\": the impurity chemical-potential search (chemical_potential) is not "
                         "implemented for C3L.")
    fixed_u = (gw_edmft_params.get('lattice_solver') == 'lqsgw'
               and gw_edmft_params.get('lqsgw', {}).get('u_mode', 'fixed') == 'fixed')
    if not fixed_u and not c3l_params.get('allow_zero_pi', False):
        raise ValueError("solver = \"c3l\" returns no impurity polarizability (Pi_imp = 0): use it with "
                         "lattice_solver = \"lqsgw\" and lqsgw.u_mode = \"fixed\", or set c3l.allow_zero_pi = true "
                         f"if the bosonic Weiss field does not use Pi_imp (lattice_solver = "
                         f"{gw_edmft_params.get('lattice_solver')!r}, screen_type = {screen_type!r}).")


INIT_IMP_RESULTS = ('dc', 'zero', 'atomic')


def _check_init_imp_results(solver_params, gw_edmft_params):
    """
    ``init_imp_results`` of one impurity block: "dc" (default), "zero" or "atomic" (Hubbard-I seed for a
    Mott-insulating start, coqui.dmft.atomic_seed; documented with ``init_imp_results`` in
    :func:`coqui.dmft.scf_driver.run_gw_edmft`). Its options, table ``[gw_edmft.edmft.impurity.init_atomic]``:

      - ``filling`` (int): target electron number of the atom; default = the occupancy of G_qp,loc (lattice_solver =
        "lqsgw") or of G_loc, rounded to the nearest integer;
      - ``interaction`` ("auto" (default) | "density_density" | "full"): form of U(0) in the atom; "auto" follows the
        solver (c3l.interaction / ebimp.interaction, density-density for CT-SEG);
      - ``degeneracy_tol`` (float, Hartree, default 1e-6): window of the reported ground multiplet.

    Recommended Mott start (qpGW+EDMFT): init_imp_results = "atomic" with lqsgw.reference = "mott" and corr_only =
    false; with reference = "qp" the frozen lattice (W, U, DC on G_qp) stays metallic and only Sigma_imp - Sigma_DC
    carries the gap.
    """
    init = str(solver_params.get('init_imp_results', 'dc')).lower()
    if init not in INIT_IMP_RESULTS:
        raise ValueError(f"[gw_edmft.edmft.impurity] init_imp_results must be one of {INIT_IMP_RESULTS} (got {init!r}).")
    if 'init_imp_results' in solver_params:
        solver_params['init_imp_results'] = init
    if init == 'atomic' and gw_edmft_params.get('outer_loop', 'option1') == 'option2':
        raise ValueError("init_imp_results = \"atomic\" is not implemented for outer_loop = \"option2\".")
    opts = solver_params.get('init_atomic')
    if opts is None:
        return
    if init != 'atomic':
        raise ValueError("[gw_edmft.edmft.impurity.init_atomic] needs init_imp_results = \"atomic\".")
    if not isinstance(opts, dict):
        raise ValueError("[gw_edmft.edmft.impurity.init_atomic] must be a table.")
    unknown = set(opts) - {'filling', 'interaction', 'degeneracy_tol'}
    if unknown:
        raise ValueError(f"[gw_edmft.edmft.impurity.init_atomic]: unknown keys {sorted(unknown)}.")
    if 'filling' in opts:
        f = opts['filling']
        if isinstance(f, bool) or not isinstance(f, (int, float)) or float(f) != int(f) or int(f) <= 0:
            raise ValueError(f"init_atomic.filling must be a positive integer (got {f!r}).")
        opts['filling'] = int(f)
    if str(opts.get('interaction', 'auto')).lower() not in ('auto', 'density_density', 'full'):
        raise ValueError(f"init_atomic.interaction must be \"auto\", \"density_density\" or \"full\" "
                         f"(got {opts['interaction']!r}).")
    if 'degeneracy_tol' in opts and not float(opts['degeneracy_tol']) > 0.0:
        raise ValueError(f"init_atomic.degeneracy_tol must be positive (got {opts['degeneracy_tol']!r}).")


# Need to be careful with non-ct-qmc solver
def _normalize_solver_params_list(solver_params_list, comm_size):
    """
    Scale Monte-Carlo cycle counts by MPI communicator size. Deterministic solvers (solver = "c3l", "ebimp") are
    copied unchanged: they have no cycle keys.
    """
    assert isinstance(solver_params_list, list), "solver_params_list must be a list of dictionaries."
    normalized_list = []
    for solver_params in solver_params_list:
        solver_params_norm = deepcopy(solver_params)
        if str(solver_params_norm.get('solver', 'ctseg')).lower() in ('c3l', 'ebimp'):
            normalized_list.append(solver_params_norm)
            continue

        mu_params = solver_params_norm.get('chemical_potential')
        if mu_params: 
            mu_params.setdefault('n_cycles', int(solver_params_norm['n_cycles']*0.05))
            mu_params['n_cycles'] = int(mu_params['n_cycles']/comm_size) 
            mu_params.setdefault('n_warmup_cycles', int(solver_params_norm['n_warmup_cycles']))
            mu_params.setdefault('length_cycle', int(solver_params_norm['length_cycle']))

        solver_params_norm['n_cycles'] = int(solver_params_norm['n_cycles']/comm_size)
        solver_params_norm['n_warmup_cycles'] = int(solver_params_norm['n_warmup_cycles'])
        solver_params_norm['length_cycle'] = int(solver_params_norm['length_cycle'])

        normalized_list.append(solver_params_norm)

    return normalized_list


def print_title_box(name, box_width=19):
    top_left = '╔'
    top_right = '╗'
    bottom_left = '╚'
    bottom_right = '╝'
    horizontal = '═'
    vertical = '║'

    title = f"{vertical}{name.center(box_width - 2)}{vertical}"
    top_border = f"{top_left}{horizontal * (box_width - 2)}{top_right}"
    bottom_border = f"{bottom_left}{horizontal * (box_width - 2)}{bottom_right}"

    app_log(1, "\n"+top_border)
    app_log(1, title)
    app_log(1, bottom_border+"\n")


def print_degenerate_blks(deg_blks, gf_struct):
    app_log(1, f"Degenerate blocks for impurity")
    app_log(1, "-------------------------------")
    for i, blks in enumerate(deg_blks):
        subset = [gf_struct[b] for b in blks]
        app_log(1, f"Shell {i}: {subset}\n")


def save_impurities(dmft_grp, *, solver_results=None, solver_inputs=None, impurity_index=-1, iteration=-1):
    """
    Save impurity solver results and/or inputs to an HDF5 group.

    Parameters
    ----------
    dmft_grp : h5py.Group
        The HDF5 group where the DMFT data will be stored.
    solver_results : list, optional
        A list of dictionaries containing solver results for each impurity.
    solver_inputs : list, optional
        A list of dictionaries containing solver inputs for each impurity.
    impurity_index : int, optional
        The index of the impurity to save. If -1, save all impurities. Default is -1.
    iteration : int, optional
        The DMFT iteration number. If -1, determine the iteration automatically. Default is -1.

    Raises
    ------
    ValueError
        If neither `solver_results` nor `solver_inputs` is provided.
        If `solver_results` and `solver_inputs` are provided but have different lengths.
        If `impurity_index` is out of range.

    Notes
    -----
    - If `iteration` is -1, the function attempts to determine the iteration number
      from the `dmft_grp` keys. If no iteration information is found, it defaults to 1.
    - The function creates a new group for the specified iteration and stores the
      impurity data under subgroups named `impurity_<index>`.
    - Backward compatibility is maintained for older keys like "final_iteration".
    """
    if solver_results is None and solver_inputs is None:
        raise ValueError("Either solver_results or solver_inputs must be provided.")

    if iteration == -1:
        if "final_iter" in dmft_grp.keys():
            iteration = dmft_grp["final_iter"] + 1
        elif "final_iteration" in dmft_grp.keys():
            # backward compatibility
            # TODO remove it
            iteration = dmft_grp["final_iteration"]
        else:
            iteration = 1

    if solver_results is not None and solver_inputs is not None:
        if len(solver_results) != len(solver_inputs):
            raise ValueError("solver_results and solver_inputs must have the same length.")
        num_impurities = len(solver_results)
    elif solver_results is not None:
        num_impurities = len(solver_results)
    else:
        num_impurities = len(solver_inputs)

    if impurity_index == -1:
        impurity_list = np.arange(num_impurities)
    else:
        if impurity_index < 0 or impurity_index >= num_impurities:
            raise ValueError(f"impurity_index {impurity_index} is out of range [-1, {num_impurities}).")
        impurity_list = [impurity_index]

    if f"iter{iteration}" not in dmft_grp.keys():
        dmft_grp.create_group(f"iter{iteration}")
    iter_grp = dmft_grp[f"iter{iteration}"]

    for imp_i in impurity_list:
        if f"impurity_{imp_i}" not in iter_grp.keys():
            iter_grp.create_group(f"impurity_{imp_i}")
        imp_grp = iter_grp[f"impurity_{imp_i}"]
        if solver_results is not None:
            _write_impurity_results(imp_grp, solver_results[imp_i])
        if solver_inputs is not None:
            _write_impurity_inputs(imp_grp, solver_inputs[imp_i])

    # FIXME this is beyond the save_impurities responsibility since this will affect the restart behavior of the DMFT SCF loop. 
    dmft_grp["final_iter"] = iteration


def _write_impurity_results(h5_grp, impurity_results):
    """
    Write impurity solver results to an HDF5 group.

    Parameters
    ----------
    h5_grp : h5py.Group
        The HDF5 group where the impurity results will be stored.
    impurity_results : dict
        A dictionary containing the impurity solver results. It should include
        both optional and mandatory keys.

    Notes
    -----
    - The function creates a subgroup named "results" within `h5_grp` if it does not exist.
    - Optional keys (e.g., raw numpy arrays on IR mesh) are stored if present in `impurity_results`.
    - Mandatory keys (e.g., TRIQS objects) are always expected to be present in `impurity_results`.
    """
    if "results" not in h5_grp.keys():
        h5_grp.create_group("results")
    res_grp = h5_grp["results"]

    # ----- optional keys (raw numpy arrays on IR mesh) -----
    # "_data" appendices imply raw numpy arrays on IR mesh
    optional_keys = [
        'gf_struct', 'mu_imp', 'convergence', 'causality', 'density',
        'G_iw_data', 'Sigma_iw_data',
        'Pi_iw_data', 'W_iw_data',
        'Sigma_infty_dc', 'Sigma_iw_dc_data', 'Pi_iw_dc_data',
        'atomic_seed'    # init_imp_results = "atomic": filling, mu_at, gap, degeneracy of the seed (iteration 0)
    ]
    for key in optional_keys:
        if key in impurity_results:
            res_grp[key] = impurity_results[key]

    # ----- mandatory TRIQS objects directly from the solver -----
    mandatory_keys = [
        'Sigma_infty', 'G_iw', 'Sigma_iw',
        'Pi_iw', 'W_iw', 'Chi_iw',
        'orbital_occupations', 'average_order', 'average_sign'
    ]
    for key in mandatory_keys:
        res_grp[key] = impurity_results[key]


def _write_impurity_inputs(h5_grp, impurity_inputs):
    if "inputs" not in h5_grp.keys():
        h5_grp.create_group("inputs")
    inp_grp = h5_grp["inputs"]
    inp_grp['gf_struct'] = impurity_inputs['gf_struct']
    inp_grp['Gloc_t'] = impurity_inputs['Gloc_t']
    inp_grp['Wloc_t'] = impurity_inputs['Wloc_t']
    inp_grp['Vloc'] = impurity_inputs['Vloc']
    inp_grp['u_weiss_iw'] = impurity_inputs['u_weiss_iw']
    inp_grp['g_weiss_iw'] = impurity_inputs['g_weiss_iw']
    inp_grp['delta_iw'] = impurity_inputs['delta_iw']
    inp_grp['h0'] = impurity_inputs['h0']


def read_impurity_chkpt(h5_filename, iteration=-1, *, read="both", impurity_indices=None):
    """
    Read impurity checkpoint file from a DMFT run.

    Parameters
    ----------
    h5_filename : str
        Path to the checkpoint file.
    iteration : int, optional
        Iteration index to read. If -1, read the final iteration.
    read : {"results", "inputs", "both"}, optional
        Which part of the checkpoint to read.
    impurity_indices : list of int, optional
        Specific impurity indices to read. If None, read all.

    Returns
    -------
    Depending on `read`:
        - "results" → list of solver_results
        - "inputs"  → list of solver_inputs
        - "both"    → (solver_results, solver_inputs)
    """
    app_log(2, f"Reading impurity checkpoint file: {h5_filename}")
    assert read in {"results", "inputs", "both"}, \
        "Argument 'read' must be one of {'results', 'inputs', 'both'}."
    solver_results, solver_inputs = [], []
    res_tmp, inp_tmp = {}, {}
    num_impurities = -1

    if mpi.is_master_node():
        with HDFArchive(h5_filename, 'r') as ar:
            if iteration == -1:
                if "final_iter" in ar["dmft"].keys():
                    iteration = ar["dmft"]["final_iter"]
                else:
                    # backward compatibility
                    # TODO remove it
                    iteration = ar["dmft"]["final_iteration"]

            iter_grp = ar[f"dmft/iter{iteration}"]
            num_impurities = len([k for k in iter_grp.keys() if k.startswith("impurity_")])
            mpi.bcast(num_impurities)

            # Determine which impurities to read
            if impurity_indices is None:
                impurity_indices = np.arange(num_impurities)
            else:
                assert isinstance(impurity_indices, list), "impurity_indices must be a list of integers."
            app_log(2, f"impurity list = {impurity_indices}\n")

            for i in impurity_indices:
                if read in {"results", "both"}:
                    res_grp = iter_grp[f"impurity_{i}/results"]
                    res_tmp = read_all_keys(res_grp)
                    mpi.bcast(res_tmp)
                    solver_results.append(res_tmp)

                if read in {"inputs", "both"}:
                    inp_grp = iter_grp[f"impurity_{i}/inputs"]
                    inp_tmp = read_all_keys(inp_grp)
                    mpi.bcast(inp_tmp)
                    solver_inputs.append(inp_tmp)
    else:
        num_impurities = mpi.bcast(num_impurities)

        # Determine which impurities to read
        if impurity_indices is None:
            impurity_indices = np.arange(num_impurities)
        else:
            assert isinstance(impurity_indices, list), "impurity_indices must be a list of integers."

        for _ in impurity_indices:
            if read in {"results", "both"}:
                res_tmp = mpi.bcast(res_tmp)
                solver_results.append(res_tmp)
            if read in {"inputs", "both"}:
                inp_tmp = mpi.bcast(inp_tmp)
                solver_inputs.append(inp_tmp)

    mpi.barrier()

    if read == "results":
        return solver_results
    elif read == "inputs":
        return solver_inputs
    else:
        return solver_results, solver_inputs


def update_impurity_results_from_chkpt(solver_results, h5_filename, iteration=-1):
    """
    Update impurity solver results from a checkpoint file.

    Parameters
    ----------
    solver_results : list of dict
        A list of dictionaries containing the current solver results for each impurity.
        This will be updated with the data read from the checkpoint file.
    h5_filename : str
        Path to the HDF5 checkpoint file.
    iteration : int, optional
        The DMFT iteration to read from the checkpoint file. If -1, the function
        attempts to determine the most recent iteration automatically. Default is -1.

    Returns
    -------
    int
        The iteration number from which the results were updated.

    Raises
    ------
    RuntimeError
        If no valid DMFT iteration is found in the checkpoint file.

    Notes
    -----
    - If the specified iteration does not exist, the function automatically falls back
      to the previous iteration.
    - The function ensures that the checkpoint file is complete and not corrupted.
    """
    res_tmp = {}
    if mpi.is_master_node():
        with HDFArchive(h5_filename, 'r') as ar:
            if iteration == -1:
                if "final_iter" in ar["dmft"].keys():
                    iteration = ar["dmft"]["final_iter"]
                else:
                    # backward compatibility
                    iteration = ar["dmft"]["final_iteration"]
            try:
                _ = ar[f'dmft/iter{iteration}/impurity_0/results']
            except KeyError:
                # automatically go to the previous iteration if the current one does not exist
                app_log(1, 
                    f"[Warning] Path 'dmft/iter{iteration}/impurity_0/results' "
                    f"not found in checkpoint file '{h5_filename}'.\n"
                    f"→ Falling back to the previous iteration: iter{iteration-1}.\n"
                )
                iteration -= 1
            if iteration < 0:
                raise RuntimeError(
                    f"[Error] No valid DMFT iteration found in '{h5_filename}'.\n"
                    f"Expected path 'dmft/iter*/impurity_0/results' but none exist.\n"
                    f"Ensure the checkpoint file is complete and not corrupted."
                )

            app_log(1, 
                f"Loading impurity results from checkpoint '{h5_filename}' "
                f"at DMFT iteration {iteration}.\n"
            )
            for imp_index, res in enumerate(solver_results):
                imp_grp = ar[f'dmft/iter{iteration}/impurity_{imp_index}/results']
                res_tmp.update(read_all_keys(imp_grp))
                res_tmp = mpi.bcast(res_tmp)
                res.update(res_tmp)
    else:
        for imp_index, res in enumerate(solver_results):
            res_tmp = mpi.bcast(res_tmp)
            res.update(res_tmp)

    iteration = mpi.bcast(iteration)

    return iteration


def read_all_keys(h5_grp):
    output = {}
    for key in h5_grp.keys():
        output[key] = h5_grp[key]
    return output

