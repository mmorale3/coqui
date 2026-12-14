"""
Ghost-QSGW reference for qpGW+EDMFT (``lattice_solver = "lqsgw"``, ``lqsgw.reference = "ghost"``).

An intermediate between qpGW+EDMFT (frozen LQSGW lattice of the metallic G_qp) and scGW+EDMFT (dynamic non-local
self-energy). The lattice stays a static hermitian Hamiltonian H_x(k), but it is re-derived every outer cycle from GW on
the embedded lattice propagator, and the local dynamics is the impurity self-energy:

    G_M(k, iw) = [iw + mu - H_x(k) - P_k^dag (Sigma_imp(iw) - Sigma_DC,inf) P_k]^-1 .

Sigma_imp is the causal pole fit of the impurity self-energy (bath_fit.fit_impurity_results_fermion: constant plus
non-negative poles), so G_M is exactly the physical block of the resolvent of a static Hamiltonian enlarged by one
ghost orbital per pole and impurity orbital: a ghost mean field whose ghost sector is fixed by EDMFT.

Per outer cycle (``GhostQSGW.cycle``):
  1. G_M = the current embedded lattice G (main ``embed/final_iter``), copied to the auxiliary checkpoint
     ``<prefix>_ghost.mbpt.h5`` as ``embed/iter1``.
  2. One GW Dyson step on G_M (``coqui.run_gw``; W with P^dag (Pi_imp - Pi_DC) P when ghost.lattice_pi):
     h_HF[gamma_M], Sigma_c[G_M, W](k, iw).
  3. The local GW part on the same propagators: Sigma_DC^c = -G_M,loc (W_loc - V), W_loc the RPA (or EDMFT) W of G_M,
     and the static DC Sigma_DC,inf = local HF on gamma_M,loc (Hartree at U(0) + V, exchange at V).
  4. Sigma_x(k, iw) = h_HF[gamma_M] + Sigma_c[G_M] - P^dag Sigma_DC^c P, read back from coqui.dmft_embed (no impurity,
     local "dc" = Sigma_DC^c), so the upfold uses CoQui's own projectors and symmetry handling.
  5. QP map to a static hermitian H_x(k) from the lowest n_fit Matsubara frequencies:
     even part -> Sigma_0 (polynomial in w_n^2 at w = 0), odd part -> Sigma_1 = dSigma/d(iw) (hermitian), and
       qp_map = "lqsgw":  H_x = A^-1/2 (H0 + Sigma_0 - mu) A^-1/2 + mu,  A = 1 - Sigma_1 = Z^-1  (the LQSGW map),
       qp_map = "static": H_x = H0 + Sigma_0.
  6. The main lattice scf/iter{N+1} becomes F = H_x - H0, Sigma = 0 (marked ``ghost_cycle``). The impurity results
     are re-embedded with the dynamic DC set to zero (the local GW correlation is already removed from H_x) and the
     static DC of step 3, and the bath is rebuilt (main embed) before the EDMFT inner loop.

What is consistent: the local GW diagram removed from the lattice and the one in the DC are evaluated on the same
G_M,loc and W_loc, so the local correlation of the bath lattice is exactly Sigma_imp; with ghost.lattice_pi and
u_mode = "edmft" the W of the lattice step and of the DC carries the impurity polarization (GW+EDMFT bosonic condition).
The approximation relative to scGW+EDMFT is the QP map of the non-local self-energy (static, or linear in iw).
Causality: H_x hermitian, Sigma_imp a non-negative pole sum and a static DC give a Herglotz G_loc and hybridization.

Pole fold (``ghost.fold_cut = E`` in eV, off by default). With a retarded impurity interaction Sigma_imp carries
high-energy (plasmon) poles that take weight 1 - Z off the low-energy d line of G_M. The bubble of G_M then loses a
factor Z per d line at every density vertex that is not local d-d (those are exact through Pi_imp): the lattice
polarization is underscreened in the d-p and non-local d-d channels. The Ward-identity vertex of the high-energy poles
restores the weight (Lambda = 1 - dSigma_hi/d(iw) = 1/Z for transfers well below the pole energies). The fold applies
that limit to the propagator instead of the diagram: per impurity orbital the poles |eps_j| > E of the causal fit are
expanded to first order in iw,
    Sigma_hi(iw) = s0 - a iw,   s0 = -sum_j b_j / eps_j,   a = sum_j b_j / eps_j^2   (Z_hi = 1 / (1 + a)),
and with A(k) = 1 + P_k^dag a P_k the lattice diagrams are evaluated on the unit-weight propagator
    G_F(k, iw) = [iw - A^-1/2 (H_x - mu + P^dag (Sigma_inf + s0 - Sigma_DC,inf + Sigma_lo(iw)) P) A^-1/2]^-1,
    G_M = A^-1/2 G_F A^-1/2 + O(w / eps_hi),
Sigma_lo = Sigma_imp - Sigma_hi (the Mott poles, kept as ghosts). G_F replaces G_M in steps 2-5 (polarization, W,
Sigma_c, HF, both double countings, QP map) and in the W of the EDMFT Weiss field; the bath of the impurity keeps the
full Sigma_imp. It is LQSGW's own treatment of Z applied to the plasmon part of the impurity self-energy; it is an
upper bound on the vertex effect, because the bubble of G_F has unit weight at all transfer frequencies.

Static-rung ladder (``ghost.ladder``, off by default): static BSE vertex correction of the lattice polarization in a
band window that may be larger than the correlated subspace,
    Pi_lat = Pi_GW[G] + Pi_lad^C[G_ref; W_RPA(0)] + P^dag (Pi_imp - Pi_DC) P,
    Pi_DC  = bubble[G_loc] + local ladder[G_ref,loc; W_RPA,loc(0)].
Pi_lad^C is the stored vertex polarization of a separate one-shot [gw] run (``pol_vertex = "ladder"``, static rung,
sublattice store ``<prefix>.pol_sc.h5``) on the propagator G_ref = G_M (or G_F with ghost.fold_cut) of a converged
ghost run; it is frozen between refreshes and injected in the lattice GW step, in W_loc of the double counting and in
the W of the EDMFT Weiss field (``pol_vertex_sc_restart_file`` in the [gw] and downfold_coulomb parameters). Its local
part on the impurity orbitals is already in Pi_imp, so the same diagram is removed locally (impurity-style double
counting, the analogue of Sigma_DC = -G_loc W_loc): the static-rung ladder of G_ref,loc with the RPA W_loc(i nu = 0)
of G_ref (``local_ladder_pi``), evaluated once per job on the propagator the store was built on, hence frozen with
it. The fermionic double counting keeps its GW form (the vertex is in the polarization only).

``ghost.ladder.mode = "refresh"`` builds the store inside the ghost lattice step instead, with the rung of the
framework's own screening: the gw_edmft GW step runs with the ladder keys, ``pol_vertex_sc_start = 1`` and the C++
switch ``vertex_debug rung_pi_corrected``, so the static rung is the W(i nu = 0) of the EDMFT-corrected polarization
Pi_RPA[G] + P^dag (Pi_imp - bubble[G_loc]) P (the bare bubble of G_M / G_F does not vanish at q -> 0 and its RPA W(0)
is metal-like, although the corrected dielectric function is that of an insulator). The matching double counting is the
local ladder of the same G_loc with the W_loc(i nu = 0) of that lattice step. The job writes ``store``, ``points`` and
``dc_file`` and stops after the lattice step; a following run injects them (``mode = "inject"`` with ``dc_file``
instead of ``ref``).
"""
import os
import numpy as np
import h5py
from h5 import HDFArchive
import triqs.utility.mpi as mpi

import coqui
from coqui import app_log
import coqui.dmft as coqui_dmft
from coqui.dmft.bath_fit import causal_pole_fit_fermion

Hartree_eV = 27.211386245988


def _cplx(d):
    return d[..., 0] + 1j * d[..., 1] if (d.dtype.kind == 'f' and d.shape[-1] == 2) else d


def qp_map_from_sigma(sig_n, wn, mu, H0, S, qp_map, fit_order):
    """
    Static hermitian H_x from Sigma(iw_n) at the positive Matsubara frequencies wn (a.u.), sig_n (nfit, nb, nb).
    Returns (H_x, diag) with diag = (min eig A, number of eig A < 1) for the lqsgw map.
    """
    sh = np.conj(np.swapaxes(sig_n, -1, -2))
    even = 0.5 * (sig_n + sh)
    odd = (sig_n - sh) / 2j
    x = wn ** 2
    order = min(fit_order, len(wn) - 1)
    V = np.vander(x, order + 1, increasing=True)              # (nfit, order+1): 1, x, x^2, ...
    pinv = np.linalg.pinv(V)
    s0 = np.einsum('n,nab->ab', pinv[0], even)
    s0 = 0.5 * (s0 + s0.conj().T)
    if qp_map == 'static':
        return H0 + s0, (np.nan, 0)
    if qp_map == 'undo':
        # ComDMFT form (Choi et al., CPC 2019): undo a subtracted local renormalization, H = B^1/2 (H0 + Sigma_0 - mu)
        # B^1/2 + mu with B = 1 + Sigma_1 (= Z_DC^-1 on the correlated subspace when Sigma = H_qp - P^dag Sigma_DC P)
        Vo = np.vander(x, max(order, 1), increasing=True)
        s1 = np.einsum('n,nab->ab', np.linalg.pinv(Vo)[0], odd / wn[:, None, None])
        s1 = 0.5 * (s1 + s1.conj().T)
        ev, U = np.linalg.eigh(S + s1)
        if ev.min() <= 0.05:
            raise RuntimeError(f"ComDMFT QP map: 1 + dSigma/d(iw) has an eigenvalue {ev.min():.3e} <= 0.05.")
        Bh = (U * ev ** 0.5) @ U.conj().T
        H = Bh @ (H0 + s0 - mu * S) @ Bh + mu * S
        return 0.5 * (H + H.conj().T), (ev.min(), int((ev < 1.0).sum()))
    # odd part / w_n = Sigma_1 + c3 w_n^2 + ...
    Vo = np.vander(x, max(order, 1), increasing=True)
    s1 = np.einsum('n,nab->ab', np.linalg.pinv(Vo)[0], odd / wn[:, None, None])
    s1 = 0.5 * (s1 + s1.conj().T)
    A = S - s1
    ev, U = np.linalg.eigh(A)
    if ev.min() <= 0.05:
        raise RuntimeError(f"ghost QP map: Z^-1 = 1 - dSigma/d(iw) has an eigenvalue {ev.min():.3e} <= 0.05.")
    Am12 = (U * ev ** -0.5) @ U.conj().T
    H = Am12 @ (H0 + s0 - mu * S) @ Am12 + mu * S
    return 0.5 * (H + H.conj().T), (ev.min(), int((ev < 1.0).sum()))


def local_ladder_pi(G_tsab, W0_pb, iaft, pairs='all'):
    """
    Static-rung particle-hole ladder (static BSE) of a local propagator, the vertex part only.

    Per spin, in the pair basis (ab) = (hole a, electron b) of the product-basis polarization
    (Pi[a,b,c,d] of weiss.eval_pi_rpa),
        X_s[(ab),(cd)](tau) = -G_s,bd(tau) G_s,ca(beta - tau)            (sum_s X_s = eval_pi_rpa),
        Kt[(ab),(cd)]       = W_pb[a,c,b,d]                              (screened e-h exchange, static),
        Pi_s = X_s - X_s Kt Pi_s   ->   Pi_lad = sum_s (Pi_s - X_s) = -sum_s (1 + X_s Kt)^-1 X_s Kt X_s
    on the bosonic Matsubara mesh (a static rung makes the ladder algebraic per frequency). X_s is not symmetric
    under tau <-> beta - tau element by element, so the full transform is used and the nu >= 0 half is kept.

    :param G_tsab: local G on the tau mesh, (nt, nspin, n, n)
    :param W0_pb:  static screened interaction W(i nu = 0) = V + W_dyn(0), product basis (n, n, n, n)
    :param pairs:  "all" (n^2 pair states) or "density" (pairs (aa) only: Kt[(aa),(bb)] = W_pb[a,b,a,b])
    :return: (Pi_lad[(aa),(bb)] on nu >= 0, shape (nw_half, n, n); info dict with
              'lam_max' = largest eigenvalue of -X(0) Kt over spins (the ladder diverges at 1),
              'bubble'  = sum_s X_s[(aa),(bb)] on the same mesh, the check against eval_pi_rpa)
    """
    G = np.asarray(G_tsab)
    nts, ns, n = G.shape[:3]
    tm_f, tm = np.asarray(iaft.tau_mesh('f'), dtype=float), np.asarray(iaft.tau_mesh('b'), dtype=float)
    if nts != iaft.nt_b or iaft.nt_f != iaft.nt_b or not np.allclose(tm_f, tm, rtol=0.0, atol=1e-10 * iaft.beta):
        raise RuntimeError(f"local_ladder_pi: G is on {nts} tau points; the fermionic ({iaft.nt_f}) and bosonic "
                           f"({iaft.nt_b}) tau meshes must coincide.")
    if not np.allclose(tm, (tm[0] + tm[-1]) - tm[::-1], rtol=0.0, atol=1e-10 * iaft.beta):
        raise RuntimeError("local_ladder_pi: the tau mesh is not symmetric under tau <-> beta - tau.")
    if pairs not in ('all', 'density'):
        raise ValueError(f"local_ladder_pi: pairs must be \"all\" or \"density\" (got {pairs!r}).")
    W0 = np.asarray(W0_pb)
    if W0.shape != (n, n, n, n):
        raise ValueError(f"local_ladder_pi: W0_pb has shape {W0.shape}, expected {(n, n, n, n)}.")
    i0 = iaft.nw_b // 2
    nw_half = iaft.nw_b - i0
    spin_weight = 2.0 if ns == 1 else 1.0
    if pairs == 'all':
        N = n * n
        Kt = W0.transpose(0, 2, 1, 3).reshape(N, N)
        dd = np.array([a * n + a for a in range(n)])
    else:
        N = n
        Kt = np.einsum('abab->ab', W0)
        dd = np.arange(n)
    pi_lad = np.zeros((nw_half, n, n), dtype=complex)
    bubble = np.zeros((nw_half, n, n), dtype=complex)
    lam_max = -np.inf
    eye = np.eye(N)
    for s in range(ns):
        if pairs == 'all':
            X_t = -np.einsum('tbd,tca->tabcd', G[:, s], G[::-1, s]).reshape(nts, N, N)
        else:
            X_t = -np.einsum('tab,tba->tab', G[:, s], G[::-1, s])
        X_w = np.asarray(iaft.tau_to_w(X_t, 'b'))[i0:]
        lam_max = max(lam_max, float(np.linalg.eigvals(-X_w[0] @ Kt).real.max()))
        for w in range(nw_half):
            XK = X_w[w] @ Kt
            L = -np.linalg.solve(eye + XK, XK @ X_w[w])
            pi_lad[w] += spin_weight * L[np.ix_(dd, dd)]
            bubble[w] += spin_weight * X_w[w][np.ix_(dd, dd)]
    return pi_lad, {'lam_max': lam_max, 'bubble': bubble}


_LADDER_FIXED = {'pol_vertex': 'ladder', 'pol_vertex_inject': 'ladder_n2', 'pol_vertex_rung': 'static'}
_LADDER_RESERVED = {'pol_vertex_sc_restart_file', 'pol_vertex_sc_start', 'pol_vertex_isdf_points_file',
                    'pol_vertex_isdf_points_dump'}


def check_ladder_opts(lad):
    """Validate ``ghost.ladder`` (shared by io.py and GhostQSGW); returns the normalized dict."""
    if not isinstance(lad, dict):
        raise ValueError("'lqsgw.ghost.ladder' must be a table.")
    unknown = set(lad) - {'mode', 'store', 'points', 'ref', 'dc_file', 'dc', 'dc_pairs', 'gw'}
    if unknown:
        raise ValueError(f"'lqsgw.ghost.ladder': unknown keys {sorted(unknown)}.")
    out = dict(lad)
    out.setdefault('mode', 'inject')
    if out['mode'] not in ('inject', 'refresh'):
        raise ValueError(f"'lqsgw.ghost.ladder.mode' must be \"inject\" or \"refresh\" (got {out['mode']!r}).")
    out.setdefault('dc', 'local')
    if out['dc'] not in ('local', 'none'):
        raise ValueError(f"'lqsgw.ghost.ladder.dc' must be \"local\" or \"none\" (got {out['dc']!r}).")
    out.setdefault('dc_pairs', 'all')
    if out['dc_pairs'] not in ('all', 'density'):
        raise ValueError(f"'lqsgw.ghost.ladder.dc_pairs' must be \"all\" or \"density\" (got {out['dc_pairs']!r}).")
    for k in ('store', 'points', 'ref', 'dc_file'):
        if k in out and (not isinstance(out[k], str) or not out[k]):
            raise ValueError(f"'lqsgw.ghost.ladder.{k}' must be a non-empty path.")
    for k in ('store', 'points'):
        if k not in out:
            raise ValueError(f"'lqsgw.ghost.ladder.{k}' is required: store = the vertex polarization "
                             f"(<prefix>.pol_sc.h5) and points = the secondary ISDF points (<prefix>.secpts.h5) of "
                             f"the refresh (read with mode = \"inject\", written with mode = \"refresh\").")
    if out['mode'] == 'refresh':
        if 'ref' in out:
            raise ValueError("'lqsgw.ghost.ladder.ref' belongs to mode = \"inject\" (the checkpoint of a separate [gw] "
                             "refresh); mode = \"refresh\" builds the store on the G of this run.")
        if out['dc'] != 'local' or 'dc_file' not in out:
            raise ValueError("'lqsgw.ghost.ladder' with mode = \"refresh\" needs dc = \"local\" and dc_file (the output "
                             "file of the local-ladder double counting).")
    else:
        n_src = ('ref' in out) + ('dc_file' in out)
        if n_src > 1 or (out['dc'] == 'local' and n_src != 1):
            raise ValueError("'lqsgw.ghost.ladder' with mode = \"inject\" and dc = \"local\" needs exactly one of ref "
                             "(checkpoint <prefix>.mbpt.h5 of a separate [gw] refresh, G in embed/iter1: the double "
                             "counting is built with its RPA W_loc(0)) or dc_file (the double counting written by a "
                             "mode = \"refresh\" run); with dc = \"none\" at most one.")
    if 'ref' in out and not out['ref'].endswith('.mbpt.h5'):
        raise ValueError(f"'lqsgw.ghost.ladder.ref' must be a checkpoint path ending in .mbpt.h5 (got {out['ref']!r}).")
    gw = dict(out.get('gw') or {})
    bad = [k for k in gw if not (k.startswith('pol_vertex') or k.startswith('vertex_'))]
    if bad:
        raise ValueError(f"'lqsgw.ghost.ladder.gw': only pol_vertex* / vertex_* keys of the refresh run are allowed "
                         f"(got {sorted(bad)}).")
    for k in ('pol_vertex_band_window', 'pol_vertex_sc_mesh'):
        if k not in gw:
            raise ValueError(f"'lqsgw.ghost.ladder.gw.{k}' is required (the value of the refresh run).")
    for k, v in _LADDER_FIXED.items():
        if gw.get(k, v) != v:
            raise ValueError(f"'lqsgw.ghost.ladder.gw.{k}' must be {v!r} (got {gw[k]!r}).")
    clash = sorted(set(gw) & _LADDER_RESERVED)
    if clash:
        raise ValueError(f"'lqsgw.ghost.ladder.gw': {clash} are set by the driver (store, points).")
    out['gw'] = gw
    return out


def neutral_charge_pi(pi_w, rtol=1e-12):
    """Local polarization at fixed total shell charge.

    pi_w: (nw, n, n, n, n), pair layout Pi[a,a',b,b'] with the charge sum sum_ab Pi[aa,bb], or the density-density
    block (nw, n, n), Pi[a,b] = Pi[aa,bb] (the layout of the solver's Pi_iw_data; same result as the embedded
    5-index array, whose other entries are zero). Per frequency, with the matrix M over the pairs (aa'), (bb') and
    the total-charge vertex e = delta_aa' (e = 1 in the density-density layout):

        M' = M - M|e)(e|M / (e|M|e),

    so that M'|e) = 0 and (e|M' = 0: the response of the open impurity to a uniform shift of the shell potential (its
    charge exchange with the bath) is removed and every charge-neutral channel keeps its response at fixed total
    charge. A frequency with |(e|M|e)| <= rtol max|M| is left unchanged. Returns (pi', charge sums (e|M|e) per
    frequency).
    """
    x = np.asarray(pi_w)
    if x.ndim not in (3, 5) or len(set(x.shape[1:])) != 1:
        raise ValueError(f"neutral_charge_pi: expected (nw, n, n, n, n) or (nw, n, n), got {x.shape}.")
    nw, n = x.shape[0], x.shape[1]
    if x.ndim == 5:
        M = x.reshape(nw, n * n, n * n)
        e = np.eye(n).reshape(n * n)
    else:
        M = x
        e = np.ones(n)
    Me = M @ e
    eM = np.einsum('i,wij->wj', e, M)
    s = Me @ e
    out = M.copy()
    for w in range(nw):
        if abs(s[w]) > rtol * np.max(np.abs(M[w])):
            out[w] -= np.outer(Me[w], eM[w]) / s[w]
    return out.reshape(x.shape), s


def hartree_u_mixture(solver_h5, last_iter, imp_index, mixing, read_u=None):
    """U(i nu = 0) (product basis, without the bare V) weighted as the stored static impurity self-energy.

    The driver damps the impurity results of iteration n with those of n - 1 (dmft_state.damp_impurity_results:
    X_n <- a X_n + (1 - a) X_{n-1}), so the stored Sigma_infty of iteration L is sum_k a (1 - a)^k Sigma_HF[U_{L-k}],
    and its Hartree term is linear in U. A static double counting that is rebuilt from scratch (the ghost lattice
    step) matches that Hartree term only if it is evaluated with the same weighted U,
        U_mix(L) = a U_L(0) + (1 - a) U_mix(L - 1),   U_mix(n0) = U_n0(0),
    n0 the first stored iteration with a Weiss interaction (iteration 0 mixes impurity and DC of the same U).
    With the latest U alone, a U that changes between cycles leaves (1 - a) (Sigma_HF[U_old] - Sigma_HF[U_new]) in
    Sigma_imp - Sigma_DC: a spurious shift of the correlated levels.

    read_u(n) -> array or None replaces the checkpoint read (tests). Returns (U_mix, U_L(0), number of iterations).
    """
    if not 0.0 < mixing <= 1.0:
        raise ValueError(f"hartree_u_mixture: mixing = {mixing}, expected 0 < mixing <= 1.")
    if read_u is None:
        def read_u(n):
            with HDFArchive(solver_h5, 'r') as ar:
                grp = ar[f'dmft/iter{n}/impurity_{imp_index}']
                if 'inputs' not in grp.keys() or 'u_weiss_iw' not in grp['inputs'].keys():
                    return None
                return np.asarray(grp['inputs']['u_weiss_iw'])[0]
    # iterations older than n_keep carry a weight below 1e-12
    n_keep = 1 if mixing >= 1.0 - 1e-12 else int(np.ceil(np.log(1e-12) / np.log(1.0 - mixing))) + 1
    u_mix, u_last, n_used = None, None, 0
    for n in range(max(0, last_iter - n_keep + 1), last_iter + 1):
        u = read_u(n)
        if u is None:
            # no Weiss interaction stored for this iteration: the recursion restarts after it
            u_mix, n_used = None, 0
            continue
        u = np.array(u, dtype=complex)
        u_mix = u if u_mix is None else mixing * u + (1.0 - mixing) * u_mix
        u_last = u
        n_used += 1
    if u_mix is None or n_used == 0:
        raise RuntimeError(f"hartree_u_mixture: no stored Weiss interaction for impurity {imp_index} at iteration "
                           f"{last_iter} of {solver_h5}.")
    return u_mix, u_last, n_used


def aux_mu_keys(embed_params):
    """Chemical-potential keys of the auxiliary lattices, from those of the main embedding block.
    mu_tolerance / mu_update_alg = "midpoint" (io.py) are passed on. A finite tolerance with "bisection" can only come
    from mu_hold (io.py refuses that pair as user input): it holds the chemical potential of the lattices that carry
    the impurity self-energy, and the auxiliary lattices then keep the exact-count search (C++ defaults)."""
    keys = {k: embed_params[k] for k in ('mu_tolerance', 'mu_update_alg') if k in embed_params}
    if keys.get('mu_update_alg') == 'bisection' and keys.get('mu_tolerance', 0.0) > 1e-6:
        return {}
    return keys


class GhostQSGW:
    """State and steps of the ghost-QSGW reference (see the module docstring)."""

    def __init__(self, *, coqui_chkpt_h5, solver_chkpt_h5, qp_iter, full_iter, opts, dmft_state, embed_params,
                 gloc_params, wloc_params, imp_mixing):
        self.main_h5 = coqui_chkpt_h5
        self.solver_h5 = solver_chkpt_h5
        # damping factor of the impurity results (gw_edmft.iter_alg.mixing), for the U history of the static DC
        self.imp_mixing = float(imp_mixing)
        self.qp_iter = qp_iter
        self.full_iter = full_iter
        self.ref_iter = qp_iter + 1
        self.opts = dict(opts)
        self.qp_map = self.opts.get('qp_map', 'lqsgw')
        self.n_fit = int(self.opts.get('n_fit', 4))
        self.fit_order = int(self.opts.get('fit_order', 2))
        self.mixing = float(self.opts.get('mixing', 0.5))
        self.dmft_state = dmft_state
        self.iaft = dmft_state.iaft
        self.outdir = embed_params['outdir']
        self.main_prefix = embed_params['prefix']
        self.aux_prefix = embed_params['prefix'] + "_ghost"
        self.aux_h5 = os.path.join(self.outdir, self.aux_prefix + ".mbpt.h5")
        self.embedding = dmft_state.embedding['1e']
        self.gf_structs = [Input['gf_struct'] for Input in dmft_state.solver_inputs]
        # the lattice chemical-potential keys of the main embedding block (io.py: mu_tolerance, mu_update_alg) act on
        # the auxiliary and the folded lattice too; the lattice GW step gets them through qp_backbone['full_g']
        # (mu_hold: only the main lattice and the GW step on G_M are held, see aux_mu_keys)
        mu_keys = aux_mu_keys(embed_params)
        self.mu_hold = (embed_params.get('mu_update_alg') == 'bisection'
                        and embed_params.get('mu_tolerance', 0.0) > 1e-6)
        if self.mu_hold:
            app_log(1, f"Ghost reference: mu_hold = {embed_params['mu_tolerance']} electrons -- the main lattice and "
                       f"the GW step on G_M keep the checkpoint's chemical potential; the auxiliary lattice is "
                       f"searched to exact count.")
        self.aux_embed_params = {'outdir': self.outdir, 'prefix': self.aux_prefix, 'corr_only': False,
                                 'iter_alg': {'enable': False}, **mu_keys}
        self.main_embed_params = dict(embed_params)
        self.gloc_params = dict(gloc_params, outdir=self.outdir, prefix=self.aux_prefix,
                                greens_func_source='embed', greens_func_iteration=1)
        self.wloc_params = dict(wloc_params, outdir=self.outdir, prefix=self.aux_prefix,
                                greens_func_source='embed', greens_func_iteration=1)
        self.cycle = 0
        # pole fold of the high-energy part of Sigma_imp (module docstring); off unless ghost.fold_cut is given
        self.fold_cut = self.opts.get('fold_cut')
        if self.fold_cut is not None and self.mu_hold:
            raise ValueError("mu_hold is not implemented for ghost.fold_cut (the folded lattice G_F has its own search).")
        if self.fold_cut is not None:
            self.fold_cut = float(self.fold_cut)
            if not self.fold_cut > 0.0:
                raise ValueError(f"ghost.fold_cut = {self.fold_cut}: expected a positive energy in eV.")
        self.fold_npole = int(self.opts.get('fold_npole', 200))
        self.fold_wmax = float(self.opts.get('fold_pole_wmax', self.iaft.wmax))
        self.fold_prefix = embed_params['prefix'] + "_fold"
        self.fold_h5 = os.path.join(self.outdir, self.fold_prefix + ".mbpt.h5")
        self.fold_embed_params = {'outdir': self.outdir, 'prefix': self.fold_prefix, 'corr_only': False,
                                  'iter_alg': {'enable': False}, **mu_keys}
        # ghost.imp_pi_neutral (off): the Pi_imp of every lattice polarization (the lattice GW step, its W_loc and the
        # W_emb of the Weiss field) at fixed total shell charge (neutral_charge_pi). The local P^dag (Pi_imp - Pi_DC) P
        # is q-independent, so the static charge sum of Pi_imp is a q -> 0 monopole of the lattice polarization
        # (eps_M(q) gains 4 pi |sum| / (Omega q^2)).
        # The Weiss field U = [W_emb^-1 + Pi]^-1 then has two readings and no default, ghost.imp_pi_neutral_weiss:
        #   "neutral": Pi = the same neutral Pi_imp -- U removes from W_emb exactly the impurity screening the lattice
        #              holds (the monopole fluctuation of the impurity is then screening beyond W_loc);
        #   "full":    Pi = the solver's Pi_imp -- the EDMFT condition W_imp = W_emb,loc in every channel.
        # With ghost.ladder mode = "refresh" (one lattice step, no Weiss field) the key is not used and must be absent.
        self.imp_pi_neutral = self.opts.get('imp_pi_neutral', False)
        if not isinstance(self.imp_pi_neutral, bool):
            raise ValueError(f"lqsgw.ghost.imp_pi_neutral must be true or false (got {self.imp_pi_neutral!r}).")
        self.imp_pi_weiss = self.opts.get('imp_pi_neutral_weiss')
        if self.imp_pi_weiss is not None and not self.imp_pi_neutral:
            raise ValueError("lqsgw.ghost.imp_pi_neutral_weiss needs ghost.imp_pi_neutral = true.")
        if self.imp_pi_neutral:
            if not self.opts.get('lattice_pi', False):
                raise ValueError("lqsgw.ghost.imp_pi_neutral needs ghost.lattice_pi (u_mode = \"edmft\").")
            if (self.opts.get('ladder') or {}).get('mode', 'inject') == 'refresh':
                if self.imp_pi_weiss is not None:
                    raise ValueError("lqsgw.ghost.imp_pi_neutral_weiss is not used with ghost.ladder mode = "
                                     "\"refresh\" (the run stops before the Weiss field): remove it.")
            elif self.imp_pi_weiss not in {'neutral', 'full'}:
                raise ValueError("lqsgw.ghost.imp_pi_neutral: set ghost.imp_pi_neutral_weiss = \"neutral\" or "
                                 f"\"full\" (the Pi of U = [W_emb^-1 + Pi]^-1; no default; got {self.imp_pi_weiss!r}).")
            if len(dmft_state.solver_inputs) != 1:
                raise NotImplementedError("lqsgw.ghost.imp_pi_neutral: one impurity only (the charge vertex of each "
                                          "shell would have to be projected separately).")
        # static-rung ladder in the lattice polarization (module docstring); off unless ghost.ladder is given
        self.ladder = None
        self.ladder_keys = {}          # inject: the store keys of the lattice GW step and of every W downfold
        self.ladder_refresh_keys = {}  # refresh: the keys of the one lattice GW step that builds the store
        self.ladder_refresh = False
        self.refresh_done = False      # set once a mode = "refresh" job wrote its files (the driver then stops)
        self.ladder_dc = None      # per impurity (nw_half, n, n); built at the first cycle of the job
        self.wloc_plain = dict(self.wloc_params)   # the RPA downfold of the ladder rung carries no vertex keys
        if self.opts.get('ladder') is not None:
            if not self.opts.get('lattice_pi', False):
                raise ValueError("lqsgw.ghost.ladder needs ghost.lattice_pi (u_mode = \"edmft\"): the ladder and its "
                                 "double counting enter through the EDMFT polarization embedding.")
            self.ladder = check_ladder_opts(self.opts['ladder'])
            self.ladder_refresh = self.ladder['mode'] == 'refresh'
            if self.ladder_refresh:
                for k in ('store', 'points', 'dc_file'):
                    f = os.path.abspath(self.ladder[k])
                    if mpi.is_master_node() and os.path.exists(f):
                        raise FileExistsError(f"lqsgw.ghost.ladder.{k}: {f} exists (mode = \"refresh\" never "
                                              f"overwrites a store).")
                    if mpi.is_master_node() and not os.path.isdir(os.path.dirname(f)):
                        raise FileNotFoundError(f"lqsgw.ghost.ladder.{k}: the directory of {f} does not exist.")
                dbg = [s.strip() for s in str(self.ladder['gw'].get('vertex_debug', '')).split(',') if s.strip()]
                if any(s.split('=')[0].strip().lower() == 'rung_pi_corrected' for s in dbg):
                    raise ValueError("lqsgw.ghost.ladder.gw.vertex_debug: rung_pi_corrected is set by mode = "
                                     "\"refresh\" itself.")
                self.ladder_refresh_keys = dict(_LADDER_FIXED)
                self.ladder_refresh_keys.update(self.ladder['gw'])
                # the store is built after the W of this GW step (start = 1), rung = W(0) of the corrected Pi
                self.ladder_refresh_keys.update({'pol_vertex_sc_start': 1, 'pol_vertex_isdf_points_dump': True,
                                                 'vertex_debug': ', '.join(dbg + ['rung_pi_corrected=1'])})
            else:
                for k in ('store', 'points', 'ref', 'dc_file'):
                    if k in self.ladder and mpi.is_master_node() and not os.path.exists(self.ladder[k]):
                        raise FileNotFoundError(f"lqsgw.ghost.ladder.{k}: {self.ladder[k]} does not exist.")
                self.ladder_keys = dict(_LADDER_FIXED)
                self.ladder_keys.update(self.ladder['gw'])
                # inject only: the store is read (restart file), never refreshed (start = 2 with one update per call)
                self.ladder_keys.update({'pol_vertex_sc_restart_file': self.ladder['store'], 'pol_vertex_sc_start': 2,
                                         'pol_vertex_isdf_points_file': self.ladder['points']})
                self.wloc_params.update(self.ladder_keys)

    # ------------------------------------------------------------------ auxiliary checkpoint
    def _ensure_aux(self):
        if mpi.is_master_node() and not os.path.exists(self.aux_h5):
            N, M = self.qp_iter, self.ref_iter
            with h5py.File(self.main_h5, 'r') as src, h5py.File(self.aux_h5, 'w') as dst:
                for name in ('imaginary_fourier_transform', 'mean_field', 'run_parameters', 'system'):
                    if name in src:
                        src.copy(src[name], dst, name=name)
                scf = dst.create_group('scf')
                g = scf.create_group(f'iter{N}')
                for k, v in src[f'scf/iter{N}'].items():
                    if isinstance(v, h5py.Dataset):
                        src.copy(v, g, name=k)
                gm = scf.create_group(f'iter{M}')
                for k in ('F_skij', 'Sigma_tskij', 'mu'):
                    src.copy(src[f'scf/iter{self.full_iter}/{k}'], gm, name=k)
                scf['final_iter'] = np.int64(M)
            app_log(1, f"Ghost reference: created {self.aux_h5} (scf/iter{N} = the LQSGW iteration, scf/iter{M} = "
                       f"the current lattice of main scf/iter{self.full_iter}).\n")
        mpi.barrier()

    def _copy_main_embed(self):
        """aux embed/iter1 <- main embed/iter{final}: G_M, the embedded lattice G of the current Sigma_imp."""
        L = None
        if mpi.is_master_node():
            with h5py.File(self.main_h5, 'r') as src, h5py.File(self.aux_h5, 'a') as dst:
                if 'embed' not in src:
                    raise RuntimeError("lqsgw.reference = \"ghost\" needs an embedded lattice G (main embed group): "
                                       "warm-start from a Stage 1a run.")
                L = int(src['embed/final_iter'][()])
                if 'embed' in dst:
                    del dst['embed']
                e = dst.create_group('embed')
                src.copy(src[f'embed/iter{L}'], e, name='iter1')
                e['final_iter'] = np.int64(1)
        return mpi.bcast(L)

    def _local_blocks(self, G_t, mf):
        G_t = [G_t[:, s] for s in range(G_t.shape[1])]
        if mf.nspin() == 1:
            G_t = [G_t[0], G_t[0].copy()]
        return self.embedding.extract(G_t)

    # ------------------------------------------------------------------ pole fold (ghost.fold_cut)
    def _embed_1e(self, dyn, inf):
        """Impurity block lists (dynamic, static) -> the arrays coqui.dmft_embed takes."""
        S_w = np.stack(self.embedding.embed(dyn), axis=1)[:, :, None]
        S_inf = np.stack(self.embedding.embed(inf), axis=0)[:, None]
        if self.dmft_state.spin_average:
            S_w = np.sum(S_w, axis=1)[:, None] * 0.5
            S_inf = np.sum(S_inf, axis=0)[None, :] * 0.5
        return S_w, S_inf

    def _fold_split(self):
        """
        Split the dynamic impurity self-energy at |eps| = fold_cut on the pole grid of the causal fit:
        returns per impurity the block lists 'lo' (Sigma - Sigma_hi on the Matsubara mesh), 's0' and 'a' (static,
        diagonal). The high-energy part is taken from a refit of the stored data; whatever the refit does not
        reproduce stays in 'lo', so Sigma_lo + Sigma_hi is the stored self-energy exactly.
        """
        cut = self.fold_cut / Hartree_eV
        out = None
        if mpi.is_master_node():
            wn = self.iaft.wn_mesh('f')
            iw = 1j * wn * np.pi / self.iaft.beta
            out = {'lo': [], 's0': [], 'a': [], 'zhi': []}
            for i, Res in enumerate(self.dmft_state.solver_results):
                lo_b, s0_b, a_b, rows = [], [], [], []
                for b, blk in enumerate(Res['Sigma_iw_data']):
                    blk = np.asarray(blk)
                    n = blk.shape[-1]
                    offd = np.abs(blk - blk * np.eye(n)[None]).max() if n > 1 else 0.0
                    if offd > 1e-10 * max(np.abs(blk).max(), 1e-300):
                        raise NotImplementedError(f"ghost.fold_cut: block {b} of Sigma_imp (impurity {i}) has "
                                                  f"off-diagonal elements (max {offd:.3e}).")
                    lo = np.array(blk, dtype=complex)
                    s0 = np.zeros((n, n), dtype=complex)
                    a = np.zeros((n, n), dtype=complex)
                    for o in range(n):
                        fit, eps, w = causal_pole_fit_fermion(blk[:, o, o], iw, self.fold_wmax, self.fold_npole)
                        hi = np.abs(eps) > cut
                        lo[:, o, o] = blk[:, o, o] - (1.0 / (iw[:, None] - eps[None, hi])) @ w[hi]
                        a[o, o] = np.sum(w[hi] / eps[hi] ** 2)
                        s0[o, o] = -np.sum(w[hi] / eps[hi])
                        rows.append((b, o, 1.0 / (1.0 + a[o, o].real), s0[o, o].real * Hartree_eV,
                                     w[hi].sum() * Hartree_eV ** 2, w[~hi].sum() * Hartree_eV ** 2,
                                     np.abs(fit - blk[:, o, o]).max() * Hartree_eV))
                    lo_b.append(lo); s0_b.append(s0); a_b.append(a)
                out['lo'].append(lo_b); out['s0'].append(s0_b); out['a'].append(a_b)
                out['zhi'].append(np.array([r[2] for r in rows]))
                msg = (f"Ghost fold, impurity {i}: poles of the Sigma_imp fit with |eps| > {self.fold_cut:.2f} eV "
                       f"folded ({self.fold_npole} poles in +-{self.fold_wmax * Hartree_eV:.1f} eV)\n"
                       f"  block orb   Z_hi     s0 (eV)   weight hi (eV^2)  weight lo (eV^2)  refit residual (eV)\n")
                for r in rows:
                    msg += f"  {r[0]:5d} {r[1]:3d}  {r[2]:.4f}  {r[3]:+9.4f}  {r[4]:15.3f}  {r[5]:15.3f}  {r[6]:.2e}\n"
                app_log(1, msg)
        return mpi.bcast(out)

    def _fold_reset(self, F=None, Sigma=None, mu=None):
        """(Re)create the fold checkpoint: system groups, the LQSGW iteration, and scf/iter{M} = the main lattice
        (scf/iter{full_iter}) or the given F, Sigma(tau), mu. Recreated from scratch so that it never grows."""
        if mpi.is_master_node():
            N, M = self.qp_iter, self.ref_iter
            if os.path.exists(self.fold_h5):
                os.remove(self.fold_h5)
            with h5py.File(self.main_h5, 'r') as src, h5py.File(self.fold_h5, 'w') as dst:
                for name in ('imaginary_fourier_transform', 'mean_field', 'run_parameters', 'system'):
                    if name in src:
                        src.copy(src[name], dst, name=name)
                scf = dst.create_group('scf')
                g = scf.create_group(f'iter{N}')
                for k, v in src[f'scf/iter{N}'].items():
                    if isinstance(v, h5py.Dataset):
                        src.copy(v, g, name=k)
                gm = scf.create_group(f'iter{M}')
                if F is None:
                    for k in ('F_skij', 'Sigma_tskij', 'mu'):
                        src.copy(src[f'scf/iter{self.full_iter}/{k}'], gm, name=k)
                scf['final_iter'] = np.int64(M)
            if F is not None:
                with HDFArchive(self.fold_h5, 'a') as ar:          # TRIQS complex layout, as CoQui reads it
                    g = ar['scf'][f'iter{M}']
                    g['F_skij'] = F
                    g['Sigma_tskij'] = Sigma
                    g['mu'] = float(mu)
                    del g
        mpi.barrier()

    def _build_fold(self, mf, proj_info, split, D=None, reuse_D=False):
        """
        G_F of the current main lattice (scf/iter{full_iter}: F = H_x - H0, Sigma = 0) and the current impurity results,
        left in the fold checkpoint as embed/iter1. coqui.dmft_embed is the upfold engine (CoQui's projectors and
        symmetry handling): (A) F1 = F + P^dag (Sigma_inf + s0 - Sigma_DC,inf) P and Sigma1(tau) = P^dag Sigma_lo P;
        (B) D = P^dag a P; then on the master F_F = A^-1/2 (H0 + F1 - mu) A^-1/2 + mu - H0, Sigma_F = A^-1/2 Sigma1
        A^-1/2 with A = 1 + D; (C) Dyson and chemical potential of (F_F, Sigma_F) with no local term.
        Returns D (held on the master only; the same for both builds of a cycle since it depends on Sigma_imp only:
        the second build passes it back with reuse_D = True, which every rank must see, D itself being None off the
        master) and diagnostics.
        """
        if reuse_D and mpi.is_master_node() and D is None:
            raise RuntimeError("Ghost fold: reuse_D = True without the D of the first build.")
        results = self.dmft_state.solver_results
        mu_m = None
        if mpi.is_master_node():
            with h5py.File(self.main_h5, 'r') as f:
                g = f[f'scf/iter{self.full_iter}']
                if 'ghost_cycle' not in g:
                    raise RuntimeError("ghost.fold_cut needs a ghost lattice (static H_x, Sigma = 0) in main "
                                       f"scf/iter{self.full_iter}: converge the ghost reference without the fold "
                                       "first and warm-start from it.")
                if np.abs(g['Sigma_tskij'][()]).max() > 1e-12:
                    raise RuntimeError(f"ghost.fold_cut: main scf/iter{self.full_iter} is marked ghost_cycle but its "
                                       "Sigma_tskij is not zero.")
                L = int(f['embed/final_iter'][()])
                mu_m = float(np.ravel(f[f'embed/iter{L}/mu'][()])[0])
        mu_m = mpi.bcast(mu_m)

        # (A) static and low-energy dynamic parts
        inf_lo = [[np.asarray(b) + s for b, s in zip(Res['Sigma_infty'], s0)]
                  for Res, s0 in zip(results, split['s0'])]
        S_lo, S_inf_lo = self._embed_1e(split['lo'], inf_lo)
        S_dc, S_inf_dc = self._embed_1e([Res['Sigma_iw_dc_data'] for Res in results],
                                        [Res['Sigma_infty_dc'] for Res in results])
        self._fold_reset()
        coqui.dmft_embed(mf, self.fold_embed_params, projector_info=proj_info,
                         local_hf_potentials={'imp': S_inf_lo, 'dc': S_inf_dc},
                         local_sigma_dynamic={'imp': S_lo, 'dc': S_dc})
        mpi.barrier()
        H0 = F0 = F1 = S1 = None
        if mpi.is_master_node():
            with h5py.File(self.fold_h5, 'r') as f:
                H0 = _cplx(f['system/H0_skij'][()])
                F0 = _cplx(f[f'scf/iter{self.ref_iter}/F_skij'][()])
                F1 = _cplx(f['embed/iter1/F_skij'][()])
                S1 = _cplx(f['embed/iter1/Sigma_tskij'][()])
            if F1.shape != H0.shape or S1.shape[1:] != H0.shape:
                raise RuntimeError(f"Ghost fold: F_skij {F1.shape}, Sigma_tskij {S1.shape}, H0_skij {H0.shape} do not "
                                   f"match.")

        # (B) D = P^dag a P
        if not reuse_D:
            zero_w = [[np.zeros_like(np.asarray(b)) for b in lo] for lo in split['lo']]
            S_zero, S_a = self._embed_1e(zero_w, split['a'])
            self._fold_reset()
            coqui.dmft_embed(mf, self.fold_embed_params, projector_info=proj_info,
                             local_hf_potentials={'imp': S_a, 'dc': np.zeros_like(S_a)},
                             local_sigma_dynamic={'imp': S_zero, 'dc': np.zeros_like(S_zero)})
            mpi.barrier()
            if mpi.is_master_node():
                with h5py.File(self.fold_h5, 'r') as f:
                    D = _cplx(f['embed/iter1/F_skij'][()]) - F0

        # transform on the master
        info = None
        if mpi.is_master_node():
            ns, nk, nb = H0.shape[:3]
            I = np.eye(nb)
            anti = np.abs(D - np.conj(np.swapaxes(D, -1, -2))).max()
            F_F = np.empty_like(F1)
            S_F = np.empty_like(S1)
            ev_min, ev_max, nfold = np.inf, 0.0, []
            for s in range(ns):
                for k in range(nk):
                    Dk = 0.5 * (D[s, k] + D[s, k].conj().T)
                    ev, U = np.linalg.eigh(I + Dk)
                    if ev.min() < 1.0 - 1e-6:
                        raise RuntimeError(f"Ghost fold: 1 + P^dag a P has an eigenvalue {ev.min():.6f} < 1 at "
                                           f"(s, k) = ({s}, {k}).")
                    ev_min, ev_max = min(ev_min, ev.min()), max(ev_max, ev.max())
                    nfold.append(int((ev > 1.0 + 1e-6).sum()))
                    Am = (U * ev ** -0.5) @ U.conj().T
                    Fk = Am @ (H0[s, k] + F1[s, k] - mu_m * I) @ Am + mu_m * I - H0[s, k]
                    F_F[s, k] = 0.5 * (Fk + Fk.conj().T)
                    S_F[:, s, k] = Am @ S1[:, s, k] @ Am
            info = {'anti': anti, 'ev_min': ev_min, 'ev_max': ev_max, 'nfold': (min(nfold), max(nfold)),
                    'dF': np.abs(F_F - F1).max()}
        else:
            F_F = S_F = None
        self._fold_reset(F_F, S_F, mu_m)
        del F_F, S_F, F1, S1

        # (C) Dyson and mu of the folded lattice
        coqui.dmft_embed(mf, self.fold_embed_params, projector_info=proj_info,
                         local_hf_potentials={'imp': np.zeros_like(S_inf_lo), 'dc': np.zeros_like(S_inf_lo)},
                         local_sigma_dynamic={'imp': np.zeros_like(S_lo), 'dc': np.zeros_like(S_lo)})
        mpi.barrier()
        if mpi.is_master_node():
            with h5py.File(self.fold_h5, 'r') as f:
                info['mu_m'] = mu_m
                info['mu_f'] = float(np.ravel(f['embed/iter1/mu'][()])[0])
            app_log(1, f"Ghost fold: G_F written to {self.fold_prefix} embed/iter1. A = 1 + P^dag a P: eigenvalues in "
                       f"[{info['ev_min']:.4f}, {info['ev_max']:.4f}] (min Z = {1.0 / info['ev_max']:.4f}), "
                       f"{info['nfold'][0]}-{info['nfold'][1]} folded directions per k, max |D - D^dag| "
                       f"{info['anti']:.2e}; max |F_F - F1| {info['dF'] * Hartree_eV:.4f} eV; "
                       f"mu_F - mu_M = {(info['mu_f'] - mu_m) * Hartree_eV:+.4f} eV")
        return D, mpi.bcast(info)

    def _copy_fold_embed(self):
        """aux embed/iter1 <- fold embed/iter1 (G_F in place of G_M for the lattice step)."""
        if mpi.is_master_node():
            with h5py.File(self.fold_h5, 'r') as src, h5py.File(self.aux_h5, 'a') as dst:
                if 'embed' in dst:
                    del dst['embed']
                e = dst.create_group('embed')
                src.copy(src['embed/iter1'], e, name='iter1')
                e['final_iter'] = np.int64(1)
        mpi.barrier()

    def _describe_loc(self, G_C, name):
        """Occupancy and -beta/pi G(beta/2) (states/eV) of local G blocks, per impurity."""
        occs = []
        for i, (G_b, gs) in enumerate(zip(G_C, self.gf_structs)):
            g = coqui_dmft.blk_arr_to_arr(G_b, gs)
            dm = -self.iaft.tau_interpolate(g, self.iaft.beta, 'f')[0]
            gb2 = -self.iaft.tau_interpolate(g, self.iaft.beta / 2, 'f')[0]
            occ = np.real(np.einsum('saa->sa', dm))
            a0 = (self.iaft.beta / np.pi) * np.real(np.einsum('saa->sa', gb2)) / Hartree_eV
            app_log(1, f"  {name}, impurity {i}: occupancy {occ.sum():.4f}, per orbital (spin 0) {np.round(occ[0], 4)}; "
                       f"-beta/pi G(beta/2) per orbital (spin 0) {np.round(a0[0], 4)} 1/eV")
            if occ.shape[0] == 2 and max(np.abs(occ[0] - occ[1]).max(), np.abs(a0[0] - a0[1]).max()) > 1e-6:
                # two-spin run with a moment: the other spin, and the moment of the shell
                app_log(1, f"  {name}, impurity {i}: per orbital (spin 1) {np.round(occ[1], 4)}; -beta/pi G(beta/2) "
                           f"per orbital (spin 1) {np.round(a0[1], 4)} 1/eV; moment {(occ[0] - occ[1]).sum():+.4f}")
            occs.append(occ)
        return occs

    # ------------------------------------------------------------------ one outer cycle
    def cycle_step(self, mf, h_int, proj_info, qp_backbone, local_pi):
        # A raise on one rank (e.g. the QP-map check on the master) leaves the other ranks waiting in a barrier and the
        # job holds its nodes until the time limit: abort the whole MPI job instead.
        try:
            return self._cycle_step(mf, h_int, proj_info, qp_backbone, local_pi)
        except Exception:
            import sys, traceback
            from mpi4py import MPI
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            MPI.COMM_WORLD.Abort(1)

    def _pi_bubble(self, G_C):
        """Density-density bubble of a local G (block format per impurity), embedded in the product basis: the
        Pi_DC that P^dag (Pi_imp - Pi_DC) P removes from the lattice RPA polarization of the SAME G."""
        per_imp = [[self.iaft.tau_to_w_phsym(
                        coqui_dmft.eval_pi_rpa(coqui_dmft.blk_arr_to_arr(G_b, gs), density_only=True), stats='b')]
                   for G_b, gs in zip(G_C, self.gf_structs)]
        # ghost.ladder: Pi_DC = bubble + the frozen local ladder of the refresh propagator
        per_imp = [self.with_ladder_dc(i, pb) for i, pb in enumerate(per_imp)]
        emb = coqui_dmft.density_density_to_product_basis(self.dmft_state.embedding['2e'].embed(per_imp)[0])
        return per_imp, emb

    def with_ladder_dc(self, imp_index, pi_dc):
        """Pi_DC list of one impurity ([density-density bubble on nu >= 0]) plus the frozen ladder double counting
        (ghost.ladder with dc = "local"); unchanged otherwise."""
        # mode = "refresh": the lattice step that builds the store has no ladder in its polarization yet
        if self.ladder is None or self.ladder_refresh or self.ladder['dc'] != 'local':
            return pi_dc
        if self.ladder_dc is None:
            raise RuntimeError("Ghost ladder: the ladder double counting is not built yet (it is built at the first "
                               "ghost cycle of the job).")
        bub = np.asarray(pi_dc[0])
        if bub.shape != self.ladder_dc[imp_index].shape:
            raise RuntimeError(f"Ghost ladder, impurity {imp_index}: the ladder double counting has shape "
                               f"{self.ladder_dc[imp_index].shape}, the bubble {bub.shape}.")
        return [bub + self.ladder_dc[imp_index]]

    def _build_ladder_dc(self, mf, h_int, proj_info):
        """
        Local static-rung ladder of the refresh propagator: G_ref,loc from embed/iter1 of the refresh checkpoint
        (ghost.ladder.ref) and the RPA W_loc(i nu = 0) of the same G (plain downfold: no impurity polarization, no
        vertex), the local counterpart of the rung of the stored lattice ladder.
        """
        ref_dir, ref_file = os.path.split(os.path.abspath(self.ladder['ref']))
        ref = {'outdir': ref_dir, 'prefix': ref_file[:-len('.mbpt.h5')],
               'greens_func_source': 'embed', 'greens_func_iteration': 1}
        app_log(1, f"Ghost ladder: double counting = local static-rung ladder of G_ref,loc with the RPA W_loc(0) of "
                   f"G_ref ({self.ladder['ref']} embed/iter1; pairs = {self.ladder['dc_pairs']})")
        G_C = self._local_blocks(coqui.downfold_local_gf(mf, dict(self.gloc_params, **ref),
                                                         projector_info=proj_info), mf)
        self._describe_loc(G_C, "G_ref,loc")
        Vloc, Wloc_t = coqui.downfold_coulomb(h_int, dict(self.wloc_plain, **ref), projector_info=proj_info,
                                              local_polarizabilities=None)
        Vloc_C = [V[0] for V in self.dmft_state.embedding['2e'].extract([Vloc])]
        Wloc_C = [W[0] for W in self.dmft_state.embedding['2e'].extract([Wloc_t])]
        self.ladder_dc, rec = self._local_ladder(G_C, Vloc_C, Wloc_C, "RPA W_loc(0)")
        self._record_ladder_dc(rec)

    def _local_ladder(self, G_C, Vloc_C, Wloc_C, w_label):
        """Local static-rung ladder per impurity from G_loc (block format) and the local V, W(tau) (chemistry
        layout); returns the list of Pi_lad (nw_half, n, n) and the record of the stored quantities."""
        dc, rec = [], {}
        for i, (G_b, gs, V, W_t) in enumerate(zip(G_C, self.gf_structs, Vloc_C, Wloc_C)):
            g = coqui_dmft.blk_arr_to_arr(G_b, gs)
            V_pb = np.asarray(coqui_dmft.chemistry_to_product_basis(V))
            W0 = V_pb + np.asarray(self.iaft.tau_to_w_phsym(coqui_dmft.chemistry_to_product_basis(W_t),
                                                             stats='b'))[0]
            pi_lad, info = local_ladder_pi(g, W0, self.iaft, pairs=self.ladder['dc_pairs'])
            bub = np.asarray(self.iaft.tau_to_w_phsym(coqui_dmft.eval_pi_rpa(g, density_only=True), stats='b'))
            err = float(np.max(np.abs(info['bubble'] - bub)))
            scale = float(np.max(np.abs(bub)))
            n = V_pb.shape[0]
            w_d = np.array([W0[a, a, a, a].real for a in range(n)]) * Hartree_eV
            b0, l0 = float(np.sum(bub[0]).real), float(np.sum(pi_lad[0]).real)
            app_log(1, f"Ghost ladder, impurity {i}: {w_label} intra-orbital mean {w_d.mean():.4f} eV; static charge "
                       f"sums (1/Ha): bubble {b0:.4f}, local ladder {l0:.4f} (ratio {l0 / b0:.4f}); largest "
                       f"eigenvalue of -X(0) W(0) = {info['lam_max']:.4f}; max |Im Pi_lad| "
                       f"{np.max(np.abs(pi_lad.imag)):.2e}; bubble check (pair algebra vs eval_pi_rpa) {err:.2e}")
            if not info['lam_max'] < 1.0:
                raise RuntimeError(f"Ghost ladder, impurity {i}: the local static ladder is unstable (largest "
                                   f"eigenvalue of -X(0) W(0) = {info['lam_max']:.4f} >= 1).")
            if err > 1e-3 * scale:
                raise RuntimeError(f"Ghost ladder, impurity {i}: the pair-basis bubble differs from eval_pi_rpa by "
                                   f"{err:.3e} (scale {scale:.3e}): index convention or tau-symmetry problem.")
            dc.append(pi_lad)
            rec[f'pi_lad_imp{i}'] = pi_lad
            rec[f'pi_bubble_ref_imp{i}'] = bub
            rec[f'lam_max_imp{i}'] = info['lam_max']
            rec[f'w0_imp{i}'] = W0
        return dc, rec

    def _record_ladder_dc(self, rec):
        """Keep the ladder double counting of this job in the solver checkpoint (ghost_ref/ladder_dc)."""
        if mpi.is_master_node():
            with HDFArchive(self.solver_h5, 'a') as ar:
                if 'ghost_ref' not in ar.keys():
                    ar.create_group('ghost_ref')
                if 'ladder_dc' in ar['ghost_ref'].keys():
                    del ar['ghost_ref']['ladder_dc']
                ar['ghost_ref'].create_group('ladder_dc')
                for k, v in rec.items():
                    ar['ghost_ref']['ladder_dc'][k] = v
                for k in ('store', 'points', 'ref', 'dc_file', 'dc_pairs'):
                    if k in self.ladder:
                        ar['ghost_ref']['ladder_dc'][k] = self.ladder[k]
        mpi.barrier()

    def _fold_tag(self):
        return -1.0 if self.fold_cut is None else float(self.fold_cut)

    def _load_ladder_dc(self):
        """Double counting written by a mode = "refresh" run (ghost.ladder.dc_file): the local ladder of the G_loc the
        store was built on, with the W_loc(0) of that run's gw_edmft lattice step."""
        rec = None
        if mpi.is_master_node():
            with h5py.File(self.ladder['dc_file'], 'r') as f:
                pairs = f.attrs['dc_pairs']
                pairs = pairs.decode() if isinstance(pairs, bytes) else str(pairs)
                fold = float(f.attrs['fold_cut'])
                n_imp = int(f.attrs['n_imp'])
                if pairs != self.ladder['dc_pairs']:
                    raise RuntimeError(f"Ghost ladder: {self.ladder['dc_file']} was built with dc_pairs = {pairs!r}, "
                                       f"this run asks for {self.ladder['dc_pairs']!r}.")
                if abs(fold - self._fold_tag()) > 1e-12:
                    raise RuntimeError(f"Ghost ladder: {self.ladder['dc_file']} was built with fold_cut = {fold} "
                                       f"(-1 = no fold), this run has {self._fold_tag()}: the store and its double "
                                       f"counting belong to another propagator.")
                if n_imp != len(self.gf_structs):
                    raise RuntimeError(f"Ghost ladder: {self.ladder['dc_file']} holds {n_imp} impurities, this run "
                                       f"has {len(self.gf_structs)}.")
                rec = {}
                for i in range(n_imp):
                    for k in ('pi_lad', 'pi_bubble_ref', 'w0'):
                        rec[f'{k}_imp{i}'] = f[f'{k}_imp{i}'][()]
                    rec[f'lam_max_imp{i}'] = float(f[f'lam_max_imp{i}'][()])
        rec = mpi.bcast(rec)
        self.ladder_dc = [np.asarray(rec[f'pi_lad_imp{i}']) for i in range(len(self.gf_structs))]
        for i, pi_lad in enumerate(self.ladder_dc):
            b0, l0 = float(np.sum(rec[f'pi_bubble_ref_imp{i}'][0]).real), float(np.sum(pi_lad[0]).real)
            n = rec[f'w0_imp{i}'].shape[0]
            w_d = np.array([rec[f'w0_imp{i}'][a, a, a, a].real for a in range(n)]) * Hartree_eV
            app_log(1, f"Ghost ladder, impurity {i}: double counting read from {self.ladder['dc_file']} (rung W_loc(0) "
                       f"intra-orbital mean {w_d.mean():.4f} eV; static charge sums (1/Ha): bubble {b0:.4f}, local "
                       f"ladder {l0:.4f} (ratio {l0 / b0:.4f}); largest eigenvalue of -X(0) W(0) = "
                       f"{rec[f'lam_max_imp{i}']:.4f})")
        self._record_ladder_dc(rec)

    def _write_refresh(self, G_C, Vloc_C, Wloc_C):
        """mode = "refresh": the lattice GW step wrote the store and the secondary points next to the auxiliary
        checkpoint; build the matching local-ladder double counting and move the three files to their names."""
        dc, rec = self._local_ladder(G_C, Vloc_C, Wloc_C, "W_loc(0) of the gw_edmft lattice step")
        if mpi.is_master_node():
            src = {k: os.path.join(self.outdir, self.aux_prefix + ext)
                   for k, ext in (('store', '.pol_sc.h5'), ('points', '.secpts.h5'))}
            for k, f in src.items():
                if not os.path.exists(f):
                    raise RuntimeError(f"Ghost ladder refresh: the lattice GW step did not write {f} ({k}).")
            with h5py.File(self.ladder['dc_file'], 'w') as f:
                for k, v in rec.items():
                    f[k] = v
                f.attrs['dc_pairs'] = self.ladder['dc_pairs']
                f.attrs['fold_cut'] = self._fold_tag()
                f.attrs['n_imp'] = len(dc)
                f.attrs['rung'] = "W(i nu = 0) of the gw_edmft lattice step (vertex_debug rung_pi_corrected)"
            import shutil
            for k, f in src.items():
                shutil.move(f, self.ladder[k])
            app_log(1, f"Ghost ladder refresh: store {self.ladder['store']}, points {self.ladder['points']}, double "
                       f"counting {self.ladder['dc_file']} written (G = {'G_F' if self.fold_cut is not None else 'G_M'}"
                       f" of this run).")
        mpi.barrier()
        self.refresh_done = True

    @staticmethod
    def _pi0(x):
        """Static (first bosonic frequency) charge sum, sum_ab Pi[aa,bb]."""
        return float(np.einsum('aabb->', np.asarray(x)[0]).real)

    def lattice_pi(self, local_pi, where):
        """The local polarizabilities {'imp', 'dc'} a lattice polarization receives: unchanged, or with the Pi_imp at
        fixed total shell charge (ghost.imp_pi_neutral). ``where`` names the lattice step in the log."""
        if local_pi is None or not self.imp_pi_neutral:
            return local_pi
        pi_n, s = neutral_charge_pi(local_pi['imp'])
        app_log(1, f"Ghost reference, ghost.imp_pi_neutral ({where}): Pi_imp at fixed total shell charge. Static "
                   f"charge sum {s[0].real:.4f} -> {self._pi0(pi_n):.2e} 1/Ha; static max |Pi_imp| "
                   f"{np.max(np.abs(np.asarray(local_pi['imp'])[0])):.4f} -> {np.max(np.abs(pi_n[0])):.4f}; max change "
                   f"over all frequencies {np.max(np.abs(pi_n - np.asarray(local_pi['imp']))):.4f}")
        return {'imp': pi_n, 'dc': local_pi['dc']}

    def weiss_pi(self, pi_dd):
        """The impurity polarization (density-density block, (nw, n, n)) of U = [W_emb^-1 + Pi]^-1: the solver's, or
        the one at fixed total shell charge (ghost.imp_pi_neutral_weiss = "neutral")."""
        if not self.imp_pi_neutral or self.imp_pi_weiss != 'neutral':
            if self.imp_pi_neutral:
                app_log(1, "Ghost reference, ghost.imp_pi_neutral_weiss = \"full\": the Weiss field keeps the solver's "
                           "Pi_imp (the lattice W_emb holds the neutral one).")
            return pi_dd
        pi_n, s = neutral_charge_pi(pi_dd)
        app_log(1, f"Ghost reference, ghost.imp_pi_neutral_weiss = \"neutral\": Weiss field with the Pi_imp at fixed "
                   f"total shell charge (static charge sum {s[0].real:.4f} -> {np.sum(pi_n[0]).real:.2e} 1/Ha).")
        return pi_n

    def _cycle_step(self, mf, h_int, proj_info, qp_backbone, local_pi):
        dmft_state = self.dmft_state
        for i, Res in enumerate(dmft_state.solver_results):
            if Res.get('Sigma_iw_data') is None:
                raise RuntimeError(f"lqsgw.reference = \"ghost\": impurity {i} has no solution yet; warm-start from a "
                                   f"Stage 1a run (dmft checkpoint with impurity results).")
        self._ensure_aux()
        L = self._copy_main_embed()
        app_log(1, f"Ghost reference, cycle {self.cycle + 1}: G_M = main embed/iter{L} (static lattice + ghost poles "
                   f"of the causal Sigma_imp fit)")
        if self.ladder is not None:
            if local_pi is None:
                raise RuntimeError("Ghost ladder: no local polarizabilities in the lattice step (ghost.lattice_pi).")
            if self.ladder_refresh:
                app_log(1, f"Ghost ladder, mode = \"refresh\": this lattice GW step builds the static-ladder vertex "
                           f"polarization with the rung W(0) of its own EDMFT-corrected polarization "
                           f"(vertex_debug = \"{self.ladder_refresh_keys['vertex_debug']}\"); the job stops after "
                           f"writing {self.ladder['store']}.")
            else:
                app_log(1, f"Ghost ladder: stored static-ladder vertex polarization {self.ladder['store']} injected "
                           f"in the lattice GW step, W_loc and the W of the Weiss field (double counting: "
                           f"{self.ladder['dc']}).")
                if self.ladder['dc'] == 'local' and self.ladder_dc is None:
                    if 'dc_file' in self.ladder:
                        self._load_ladder_dc()
                    else:
                        self._build_ladder_dc(mf, h_int, proj_info)

        # ghost.fold_cut: the lattice step runs on the pole-folded G_F instead of G_M (module docstring)
        fold_split = fold_D = None
        if self.fold_cut is not None:
            G0_C = self._local_blocks(coqui.downfold_local_gf(mf, self.gloc_params, projector_info=proj_info), mf)
            fold_split = self._fold_split()
            fold_D, _ = self._build_fold(mf, proj_info, fold_split)
            self._copy_fold_embed()

        # G_M,loc (block format per impurity, the layout of embedding['1e'].extract); G_F,loc with ghost.fold_cut
        Gm_t = coqui.downfold_local_gf(mf, self.gloc_params, projector_info=proj_info)
        Gm_C = self._local_blocks(Gm_t, mf)
        if self.fold_cut is not None:
            app_log(1, "Ghost fold: local propagators before (G_M) and after (G_F) the fold")
            n_m = self._describe_loc(G0_C, "G_M,loc")
            n_f = self._describe_loc(Gm_C, "G_F,loc")
            for i, (a, b) in enumerate(zip(n_m, n_f)):
                app_log(1, f"  impurity {i}: occupancy change G_F - G_M = {b.sum() - a.sum():+.4f}")
            del G0_C

        # Pi_DC of the lattice GW step is the bubble of THIS G_M,loc. The stored one belongs to another propagator (the
        # previous cycle's G_M, or the metallic G_qp of the warm-start run): on a gapped G_M it over-subtracts, the
        # corrected lattice polarization turns positive and W_emb / U go non-causal.
        if local_pi is not None:
            _, pi_dc_m = self._pi_bubble(Gm_C)
            app_log(1, f"Ghost reference: Pi_DC rebuilt on the current G_M,loc for the lattice GW step. Static charge "
                       f"sums (1/Ha): Pi_DC stored {self._pi0(local_pi['dc']):.4f}, Pi_DC[G_M] {self._pi0(pi_dc_m):.4f}, "
                       f"Pi_imp {self._pi0(local_pi['imp']):.4f}; max |Pi_DC[G_M] - Pi_DC stored| = "
                       f"{np.max(np.abs(pi_dc_m - np.asarray(local_pi['dc']))):.4f}")
            local_pi = self.lattice_pi({'imp': local_pi['imp'], 'dc': pi_dc_m}, "lattice GW step and its W_loc")

        # GW Dyson step on G_M
        p = dict(qp_backbone['full_g'])
        p.update({'outdir': self.outdir, 'prefix': self.aux_prefix, 'restart': True,
                  'greens_func_source': 'embed', 'greens_func_iteration': 1})
        p.update(self.ladder_refresh_keys if self.ladder_refresh else self.ladder_keys)
        if local_pi is not None:
            p['screen_type'] = 'gw_edmft'
            coqui.run_gw(p, h_int=h_int, projector_info=proj_info, local_polarizabilities=local_pi)
        else:
            coqui.run_gw(p, h_int=h_int)
        mpi.barrier()
        K = None
        if mpi.is_master_node():
            with h5py.File(self.aux_h5, 'r') as f:
                K = int(f['scf/final_iter'][()])
            if K != self.ref_iter + 1:
                raise RuntimeError(f"Ghost reference: the GW step on G_M wrote scf/iter{K}, expected "
                                   f"scf/iter{self.ref_iter + 1}.")
        K = mpi.bcast(K)

        # local GW part on the same propagators: W_loc of G_M (with the impurity Pi when lattice_pi)
        Vloc, Wloc_t = coqui.downfold_coulomb(h_int, self.wloc_params, projector_info=proj_info,
                                              local_polarizabilities=local_pi)
        Vloc_C = [V[0] for V in dmft_state.embedding['2e'].extract([Vloc])]
        Wloc_C = [W[0] for W in dmft_state.embedding['2e'].extract([Wloc_t])]
        for i, (V, W_t) in enumerate(zip(Vloc_C, Wloc_C)):
            V_pb = np.asarray(coqui_dmft.chemistry_to_product_basis(V))
            W0 = np.asarray(self.iaft.tau_to_w_phsym(coqui_dmft.chemistry_to_product_basis(W_t), stats='b'))[0]
            n = V_pb.shape[0]
            v_d = np.array([V_pb[a, a, a, a].real for a in range(n)]) * Hartree_eV
            w_d = v_d + np.array([W0[a, a, a, a].real for a in range(n)]) * Hartree_eV
            app_log(1, f"Ghost reference, impurity {i}: W_loc(i nu = 0) of the lattice step, intra-orbital mean "
                       f"{w_d.mean():.4f} eV (V {v_d.mean():.4f} eV, W/V {w_d.mean() / v_d.mean():.4f}); per orbital "
                       f"{np.round(w_d, 4)}")
        if self.ladder_refresh:
            # the W_loc above is that of the same corrected polarization as the rung (wloc_params has no ladder keys)
            self._write_refresh(Gm_C, Vloc_C, Wloc_C)
            # the job stops here: put the auxiliary checkpoint back to its state before the GW step (as the end of a
            # full cycle does), so that the inject run in the same directory starts from scf/iter{ref_iter}
            if mpi.is_master_node():
                with h5py.File(self.aux_h5, 'a') as f:
                    del f[f'scf/iter{K}']
                    del f['embed']
                    del f['scf/final_iter']
                    f['scf/final_iter'] = np.int64(self.ref_iter)
            mpi.barrier()
            return
        dc = []
        for i, (G_b, V, W_t) in enumerate(zip(Gm_C, Vloc_C, Wloc_C)):
            Input = dmft_state.solver_inputs[i]
            gs = Input['gf_struct']
            # Only U(i nu = 0) enters solve_gw_dc (Hartree term of the static DC): it has to be the U history that the
            # damped, stored Sigma_imp,infty carries (hartree_u_mixture), not the latest U alone.
            u_w = self._hartree_u(i, coqui_dmft.chemistry_to_product_basis(V))
            dc.append(coqui_dmft.solve_gw_dc(coqui_dmft.blk_arr_to_arr(G_b, gs),
                                             coqui_dmft.chemistry_to_product_basis(V),
                                             coqui_dmft.chemistry_to_product_basis(W_t), u_w,
                                             self.iaft, density_only=True, gf_struct=gs,
                                             dd_dynamic=bool(qp_backbone.get('dc_dd', False))))
        if bool(qp_backbone.get('dc_dd', False)):
            app_log(1, "Ghost reference: dynamic GW double counting with the density-density elements of W_loc only "
                       "(lqsgw.dc_dd).")
        if bool(qp_backbone.get('af_pair', False)):
            # iter_alg.af_pair: the double counting of impurity 1 is that of impurity 0 with the spins exchanged
            if len(dc) != 2:
                raise RuntimeError(f"iter_alg.af_pair needs exactly two impurities (got {len(dc)}).")
            gs0, gs1 = self.gf_structs[0], self.gf_structs[1]
            own = np.asarray(coqui_dmft.blk_arr_to_arr(dc[1]['Sigma_infty_dc'], gs1))
            dc[1] = {'Sigma_infty_dc': coqui_dmft.spin_flip_blocks(dc[0]['Sigma_infty_dc'], gs0, gs1),
                     'Sigma_iw_dc_data': coqui_dmft.spin_flip_blocks(dc[0]['Sigma_iw_dc_data'], gs0, gs1),
                     'Pi_iw_dc_data': [np.array(p, copy=True) for p in dc[0]['Pi_iw_dc_data']]}
            new = np.asarray(coqui_dmft.blk_arr_to_arr(dc[1]['Sigma_infty_dc'], gs1))
            app_log(1, f"iter_alg.af_pair: double counting of impurity 1 = impurity 0 with the spins exchanged; the "
                       f"static DC of its own site differed by at most {np.max(np.abs(own - new)) * Hartree_eV:.4f} eV.")

        # Sigma_x via dmft_embed on the GW step: no impurity, local "dc" = Sigma_DC^c
        if mpi.is_master_node():
            with h5py.File(self.aux_h5, 'a') as f:
                del f['embed']
        mpi.barrier()
        dyn_dc = [d['Sigma_iw_dc_data'] for d in dc]
        S_dc = np.stack(self.embedding.embed(dyn_dc), axis=1)[:, :, None]
        inf0 = [coqui_dmft.arr_to_blk_arr(np.zeros_like(coqui_dmft.blk_arr_to_arr(d['Sigma_infty_dc'], gs)), gs)
                for d, gs in zip(dc, self.gf_structs)]
        S_inf = np.stack(self.embedding.embed(inf0), axis=0)[:, None]
        if dmft_state.spin_average:
            S_dc = np.sum(S_dc, axis=1)[:, None] * 0.5
            S_inf = np.sum(S_inf, axis=0)[None, :] * 0.5
        coqui.dmft_embed(mf, self.aux_embed_params, projector_info=proj_info,
                         local_hf_potentials={'imp': S_inf, 'dc': np.zeros_like(S_inf)},
                         local_sigma_dynamic={'imp': np.zeros_like(S_dc), 'dc': S_dc})
        mpi.barrier()

        # QP map -> H_x(k); main lattice F = H_x - H0, Sigma = 0
        diag = self._qp_map_and_write(K)

        # impurity results: dynamic DC zero, static DC = local HF on G_M,loc; rebuild the bath (main embed)
        # lqsgw.dc_shift (diagnostic; a continuation path between branches): the driver adds it to the static DC after
        # every impurity solve, so the bath rebuilt here must carry the same shift.
        shift = float(qp_backbone.get('dc_shift', 0.0)) / Hartree_eV
        if shift != 0.0:
            app_log(1, f"Ghost reference: static DC shift {shift*Hartree_eV:+.4f} eV (lqsgw.dc_shift) added to the "
                       f"static DC of the rebuilt bath.")
        for i, (Res, d) in enumerate(zip(dmft_state.solver_results, dc)):
            Res['Sigma_iw_dc_data'] = [np.zeros_like(np.asarray(b)) for b in Res['Sigma_iw_dc_data']]
            Res['Sigma_infty_dc'] = (d['Sigma_infty_dc'] if shift == 0.0 else
                                     [np.asarray(b) + shift * np.eye(np.asarray(b).shape[-1])
                                      for b in d['Sigma_infty_dc']])
            Res['Pi_iw_dc_data'] = self.with_ladder_dc(i, d['Pi_iw_dc_data'])
        dmft_state.embed_impurity_results()
        coqui.dmft_embed(mf, self.main_embed_params, projector_info=proj_info,
                         local_hf_potentials=dmft_state.local_sigma_infty,
                         local_sigma_dynamic=dmft_state.local_sigma_w)
        mpi.barrier()

        # The EDMFT Weiss field U = [W_emb^-1 + Pi_imp]^-1 is built next from the RPA W of the NEW bath lattice (main
        # embed: H_x of this cycle + Sigma_imp), so its Pi_DC is the bubble of that lattice's local G, not of G_M.
        # ghost.fold_cut: that W is the W of G_F of the new bath lattice (same Sigma_imp, hence the same P^dag a P),
        # which the driver reads from the fold checkpoint (qp_backbone['ghost_w']).
        if self.fold_cut is not None:
            app_log(1, "Ghost fold: G_F of the new bath lattice, for the W of the EDMFT Weiss field")
            self._build_fold(mf, proj_info, fold_split, D=fold_D, reuse_D=True)
            qp_backbone['ghost_w'] = {'prefix': self.fold_prefix, 'source': 'embed', 'iteration': 1}
        if local_pi is not None:
            Lb = None
            if mpi.is_master_node():
                with h5py.File(self.main_h5, 'r') as f:
                    Lb = int(f['embed/final_iter'][()])
            Lb = mpi.bcast(Lb)
            if self.fold_cut is not None:
                src_name = f"{self.fold_prefix} embed/iter1, G_F"
                Gb_t = coqui.downfold_local_gf(mf, dict(self.gloc_params, prefix=self.fold_prefix,
                                                        greens_func_source='embed', greens_func_iteration=1),
                                               projector_info=proj_info)
            else:
                src_name = f"main embed/iter{Lb}"
                Gb_t = coqui.downfold_local_gf(mf, dict(self.gloc_params, prefix=self.main_prefix,
                                                        greens_func_source='embed', greens_func_iteration=Lb),
                                               projector_info=proj_info)
            pi_dc_b, pi_dc_b_emb = self._pi_bubble(self._local_blocks(Gb_t, mf))
            for Res, pb in zip(dmft_state.solver_results, pi_dc_b):
                Res['Pi_iw_dc_data'] = pb
            app_log(1, f"Ghost reference: Pi_DC for the Weiss field rebuilt on the new bath lattice ({src_name}); "
                       f"static charge sum {self._pi0(pi_dc_b_emb):.4f} 1/Ha (G_M: {self._pi0(local_pi['dc']):.4f}).")
            dmft_state.local_pi_w = {'imp': dmft_state.local_pi_w['imp'], 'dc': pi_dc_b_emb}
        self.cycle += 1
        if self.fold_cut is not None:
            diag = dict(diag, fold_cut=self.fold_cut, fold_zhi=np.concatenate(fold_split['zhi']))
        self._save(diag)
        qp_backbone['ghost_gm_loc'] = Gm_C
        qp_backbone['ref'] = None
        return diag

    def _hartree_u(self, imp_index, V_pb):
        """[U_mix(0)] of impurity imp_index for the Hartree term of the static DC (see hartree_u_mixture)."""
        last = self.dmft_state.iteration - 1
        if last < 0:
            raise RuntimeError("Ghost reference: no stored impurity iteration to take the Weiss interaction of the "
                               "static double counting from (the ghost reference needs a warm start).")
        res = None
        if mpi.is_master_node():
            res = hartree_u_mixture(self.solver_h5, last, imp_index, self.imp_mixing)
        u_mix, u_last, n_used = mpi.bcast(res)
        V_pb = np.asarray(V_pb)
        n = V_pb.shape[0]
        intra = lambda u: float(np.mean([(V_pb[a, a, a, a] + u[a, a, a, a]).real for a in range(n)])) * Hartree_eV
        app_log(1, f"Ghost reference, impurity {imp_index}: Hartree term of the static DC with the damped U history of "
                   f"the stored Sigma_imp,infty (iterations {last - n_used + 1}..{last}, mixing {self.imp_mixing}): "
                   f"intra-orbital U(0) {intra(u_mix):.4f} eV, latest U(0) {intra(u_last):.4f} eV, "
                   f"max |U_mix - U_latest| = {np.max(np.abs(u_mix - u_last)) * Hartree_eV:.4f} eV")
        return u_mix[None]

    def _qp_map_and_write(self, K):
        diag = None
        if mpi.is_master_node():
            with h5py.File(self.aux_h5, 'r') as f:
                H0 = _cplx(f['system/H0_skij'][()])
                S = _cplx(f['system/S_skij'][()]) if 'S_skij' in f['system'] else None
                Gt = _cplx(f['embed/iter1/G_tskij'][()])
                mu = float(np.ravel(f['embed/iter1/mu'][()])[0])
                F_old = _cplx(f[f'scf/iter{self.ref_iter}/F_skij'][()])
            ns, nk, nb = H0.shape[0], H0.shape[1], H0.shape[2]
            if Gt.shape[1:] != H0.shape or F_old.shape != H0.shape:
                raise RuntimeError(f"Ghost QP map: G_tskij {Gt.shape}, H0_skij {H0.shape}, F_skij {F_old.shape} do not "
                                   f"match.")
            if S is None:
                S = np.broadcast_to(np.eye(nb), H0.shape).copy()
            if np.abs(S - np.eye(nb)[None, None]).max() > 1e-6:
                raise NotImplementedError("Ghost QP map assumes an orthonormal primary basis (S = 1); "
                                          f"max |S - 1| = {np.abs(S - np.eye(nb)[None, None]).max():.2e}.")
            wn_int = self.iaft.wn_mesh('f')
            pos = np.where(wn_int > 0)[0]
            pos = pos[np.argsort(wn_int[pos])][:self.n_fit]
            if len(pos) < self.n_fit:
                raise RuntimeError(f"Ghost QP map: only {len(pos)} positive Matsubara frequencies on the IR mesh.")
            wn = wn_int[pos] * np.pi / self.iaft.beta
            Hx = np.empty_like(H0)
            amin, nlow = np.inf, 0
            for s in range(ns):
                for k in range(nk):
                    Gw = self.iaft.tau_to_w(Gt[:, s, k], stats='f')[pos]          # (nfit, nb, nb)
                    sig = np.array([(1j * w + mu) * S[s, k] - H0[s, k] - np.linalg.inv(g) for w, g in zip(wn, Gw)])
                    Hx[s, k], (am, nl) = qp_map_from_sigma(sig, wn, mu, H0[s, k], S[s, k], self.qp_map,
                                                           self.fit_order)
                    if self.qp_map == 'lqsgw':
                        amin, nlow = min(amin, am), nlow + nl
            F_map = Hx - H0
            # Linear mixing of the static lattice between ghost cycles. The first cycle replaces the Stage 1a lattice
            # (F[gamma_qp] with a dynamic Sigma_c) by a static one, a change of representation, so it is never mixed.
            with h5py.File(self.main_h5, 'r') as f:
                prev_ghost = 'ghost_cycle' in f[f'scf/iter{self.full_iter}']
            alpha = self.mixing if prev_ghost else 1.0
            F_new = F_old + alpha * (F_map - F_old)
            dF = np.abs(F_map - F_old).max()
            # QP-energy change near mu (|E - mu| < 3 eV), the part of the update that matters for the bath
            win = 3.0 / Hartree_eV
            de_win = 0.0
            for s in range(ns):
                for k in range(nk):
                    e_old = np.linalg.eigvalsh(H0[s, k] + F_old[s, k])
                    e_map = np.linalg.eigvalsh(Hx[s, k])
                    m = (np.abs(e_old - mu) < win) | (np.abs(e_map - mu) < win)
                    if m.any():
                        de_win = max(de_win, np.abs(e_map[m] - e_old[m]).max())
            with HDFArchive(self.main_h5, 'a') as ar:
                grp = ar['scf'][f'iter{self.full_iter}']
                sig_shape = np.asarray(grp['Sigma_tskij']).shape
                del grp['F_skij']
                del grp['Sigma_tskij']
                grp['F_skij'] = F_new
                grp['Sigma_tskij'] = np.zeros(sig_shape, dtype=complex)
                if 'ghost_cycle' in grp.keys():
                    del grp['ghost_cycle']
                grp['ghost_cycle'] = self.cycle + 1
                del grp
            with HDFArchive(self.aux_h5, 'a') as ar:          # TRIQS complex layout, as CoQui reads it
                g = ar['scf'][f'iter{self.ref_iter}']
                del g['F_skij']
                g['F_skij'] = F_new
                del g
            with h5py.File(self.aux_h5, 'a') as f:
                del f[f'scf/iter{K}']
                del f['embed']
                del f['scf/final_iter']
                f['scf/final_iter'] = np.int64(self.ref_iter)
            diag = {'dF_max': dF, 'dE_win3eV': de_win, 'mixing': alpha, 'mu_x': mu, 'zinv_min': amin,
                    'n_zinv_below_1': nlow, 'wn_fit': wn}
            app_log(1, f"Ghost reference: QP map ({self.qp_map}, {self.n_fit} Matsubara points, order "
                       f"{self.fit_order}) -> main scf/iter{self.full_iter}: F = F_old + {alpha} (H_x - H0 - F_old), "
                       f"Sigma = 0; max |H_x - H0 - F_old| {dF*Hartree_eV:.4f} eV, max QP-energy change within 3 eV "
                       f"of mu {de_win*Hartree_eV:.4f} eV"
                       + (f"; min eig Z^-1 {amin:.4f}, eigenvalues of Z^-1 below 1: {nlow}" if self.qp_map == 'lqsgw'
                          else "") + "\n")
        return mpi.bcast(diag)

    def _save(self, diag):
        if mpi.is_master_node():
            with HDFArchive(self.solver_h5, 'a') as ar:
                if 'ghost_ref' not in ar.keys():
                    ar.create_group('ghost_ref')
                g = ar['ghost_ref']
                name = f'cycle{self.cycle}'
                if name in g.keys():
                    del g[name]
                g.create_group(name)
                for k, v in diag.items():
                    g[name][k] = v
                g['final_cycle'] = self.cycle
        mpi.barrier()


def local_u_rpa_w_tau(G_t, V_pb, u_weiss_iw, iaft):
    """
    W~ - V on the impurity orbitals (product basis, tau): W~ = U [I - P~ U]^-1 with P~ the local bubble of G_t and U the
    impurity interaction V + u_weiss (Haule, PRL 115, 196403 (2015); Choi et al., CPC 2019). Convention of
    compute_weiss_boson_w (U = W [I + Pi W]^-1).
    """
    n = V_pb.shape[0]
    n2 = n * n
    P = iaft.tau_to_w_phsym(coqui_dmft.eval_pi_rpa(G_t, density_only=False), stats='b').reshape(-1, n2, n2)
    U = (np.asarray(u_weiss_iw) + V_pb[None]).reshape(-1, n2, n2)
    if P.shape[0] != U.shape[0]:
        raise RuntimeError(f"local U-RPA W: bubble on {P.shape[0]} bosonic frequencies, U on {U.shape[0]}.")
    W = np.array([U[i] @ np.linalg.inv(np.eye(n2) - P[i] @ U[i]) for i in range(U.shape[0])]).reshape(-1, n, n, n, n)
    return iaft.w_to_tau_phsym(W - V_pb[None], stats='b'), W


def comdmft_lattice(*, mf, h_int, proj_info, dmft_state, qp_backbone, coqui_chkpt_h5, embed_params, gloc_params,
                    wloc_params, qp_map='undo', n_fit=4, fit_order=2):
    """
    LQSGW+DMFT lattice of Choi et al. (npj QM 1, 16001 (2016); ComDMFT, CPC 2019), built once from the frozen G_qp:
      Sigma_DC = HF[G_qp,loc] - G_qp,loc (W~ - V),  W~ = U [I - P~ U]^-1,  P~ = G_qp,loc G_qp,loc  (impurity U, local
      bubble; not the lattice W), and the lattice H_nl(k) = QP map of H_qp - P^dag Sigma_DC P (static + linear in iw,
      'undo': B^1/2 (.) B^1/2 with B = Z_DC^-1). The bath is H_nl(k) + P^dag Sigma_imp P with no DC term at all:
      causal by construction. Writes main scf/iter{full}: F = H_nl - H0, Sigma = 0 (marked comdmft_lattice).
    """
    qp_iter, full_iter = qp_backbone['qp_iter'], qp_backbone['full_iter']
    marked = None
    if mpi.is_master_node():
        with h5py.File(coqui_chkpt_h5, 'r') as f:
            marked = 'comdmft_lattice' in f[f'scf/iter{full_iter}']
    if mpi.bcast(marked):
        app_log(1, f"ComDMFT lattice: main scf/iter{full_iter} already holds H_nl (restart).\n")
        return
    outdir, prefix = embed_params['outdir'], embed_params['prefix'] + "_comdmft"
    aux = os.path.join(outdir, prefix + ".mbpt.h5")
    if mpi.is_master_node():
        with h5py.File(coqui_chkpt_h5, 'r') as src, h5py.File(aux, 'w') as dst:
            for name in ('imaginary_fourier_transform', 'mean_field', 'run_parameters', 'system'):
                if name in src:
                    src.copy(src[name], dst, name=name)
            scf = dst.create_group('scf')
            g = scf.create_group(f'iter{qp_iter}')
            for k, v in src[f'scf/iter{qp_iter}'].items():
                if isinstance(v, h5py.Dataset):
                    src.copy(v, g, name=k)
            scf.create_group(f'iter{qp_iter + 1}')
            scf['final_iter'] = np.int64(qp_iter + 1)
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            heff = np.asarray(ar['scf'][f'iter{qp_iter}']['Heff_skij'], dtype=complex)
            h0 = np.asarray(ar['system']['H0_skij'], dtype=complex)
            mu = float(ar['scf'][f'iter{qp_iter}']['mu'])
            nts = np.asarray(ar['imaginary_fourier_transform']['tau_mesh']['fermion']).shape[0]
        with HDFArchive(aux, 'a') as ar:
            g = ar['scf'][f'iter{qp_iter + 1}']
            g['F_skij'] = heff - h0
            g['Sigma_tskij'] = np.zeros((nts,) + heff.shape, dtype=complex)
            g['mu'] = mu
    mpi.barrier()
    # G_qp,loc in the impurity blocks
    gp = dict(gloc_params, greens_func_source="scf", greens_func_iteration=qp_iter)
    Gq_t = coqui.downfold_local_gf(mf, gp, projector_info=proj_info)
    Gq_t = [Gq_t[:, s] for s in range(Gq_t.shape[1])]
    if mf.nspin() == 1:
        Gq_t = [Gq_t[0], Gq_t[0].copy()]
    Gq_C = dmft_state.embedding['1e'].extract(Gq_t)
    # V on the impurity (bare Coulomb, any G source)
    wp = dict(wloc_params, greens_func_source="scf", greens_func_iteration=qp_iter)
    Vloc, _ = coqui.downfold_coulomb(h_int, wp, projector_info=proj_info)
    Vloc_C = [V[0] for V in dmft_state.embedding['2e'].extract([Vloc])]
    dc, gfs = [], []
    for i, (G_b, V) in enumerate(zip(Gq_C, Vloc_C)):
        gs = dmft_state.solver_inputs[i]['gf_struct']
        gfs.append(gs)
        G_arr = coqui_dmft.blk_arr_to_arr(G_b, gs)
        V_pb = coqui_dmft.chemistry_to_product_basis(V)
        u_w = qp_backbone['u_weiss_iw'][i]
        Wt_t, W_w = local_u_rpa_w_tau(G_arr, V_pb, u_w, dmft_state.iaft)
        d = coqui_dmft.solve_gw_dc(G_arr, V_pb, Wt_t, u_w, dmft_state.iaft, density_only=True, gf_struct=gs)
        dc.append(d)
        n = V_pb.shape[0]
        app_log(1, f"ComDMFT lattice, impurity {i}: W~(0)_aaaa {np.round([W_w[0, a, a, a, a].real * Hartree_eV for a in range(n)], 3)} eV, "
                   f"U(0)_aaaa {np.round([(u_w[0] + V_pb)[a, a, a, a].real * Hartree_eV for a in range(n)], 3)} eV")
    dyn = [d['Sigma_iw_dc_data'] for d in dc]
    inf = [d['Sigma_infty_dc'] for d in dc]
    emb = dmft_state.embedding['1e']
    S_w = np.stack(emb.embed(dyn), axis=1)[:, :, None]
    S_inf = np.stack(emb.embed(inf), axis=0)[:, None]
    if dmft_state.spin_average:
        S_w = np.sum(S_w, axis=1)[:, None] * 0.5
        S_inf = np.sum(S_inf, axis=0)[None, :] * 0.5
    coqui.dmft_embed(mf, {'outdir': outdir, 'prefix': prefix, 'corr_only': False, 'iter_alg': {'enable': False},
                          **aux_mu_keys(embed_params)},
                     projector_info=proj_info,
                     local_hf_potentials={'imp': np.zeros_like(S_inf), 'dc': S_inf},
                     local_sigma_dynamic={'imp': np.zeros_like(S_w), 'dc': S_w})
    mpi.barrier()
    if mpi.is_master_node():
        with h5py.File(aux, 'r') as f:
            H0 = _cplx(f['system/H0_skij'][()])
            Gt = _cplx(f['embed/iter1/G_tskij'][()])
            mux = float(np.ravel(f['embed/iter1/mu'][()])[0])
        iaft = dmft_state.iaft
        wn_int = iaft.wn_mesh('f')
        pos = np.where(wn_int > 0)[0]
        pos = pos[np.argsort(wn_int[pos])][:n_fit]
        wn = wn_int[pos] * np.pi / iaft.beta
        ns, nk, nb = H0.shape[:3]
        Hx = np.empty_like(H0)
        bmin = np.inf
        for s in range(ns):
            for k in range(nk):
                Gw = iaft.tau_to_w(Gt[:, s, k], stats='f')[pos]
                sig = np.array([(1j * w + mux) * np.eye(nb) - H0[s, k] - np.linalg.inv(g) for w, g in zip(wn, Gw)])
                Hx[s, k], (bm, _) = qp_map_from_sigma(sig, wn, mux, H0[s, k], np.eye(nb), qp_map, fit_order)
                if qp_map != 'static':
                    bmin = min(bmin, bm)
        with HDFArchive(coqui_chkpt_h5, 'a') as ar:
            grp = ar['scf'][f'iter{full_iter}']
            sig_shape = np.asarray(grp['Sigma_tskij']).shape
            del grp['F_skij']
            del grp['Sigma_tskij']
            grp['F_skij'] = Hx - H0
            grp['Sigma_tskij'] = np.zeros(sig_shape, dtype=complex)
            grp['comdmft_lattice'] = True
            del grp
        app_log(1, f"ComDMFT lattice: main scf/iter{full_iter} <- F = H_nl - H0, Sigma = 0 (QP map {qp_map}, min eig "
                   f"of the map metric {bmin:.4f}); the bath carries Sigma_imp with no DC.\n")
    mpi.barrier()
