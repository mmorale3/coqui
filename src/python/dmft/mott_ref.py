"""
Mott reference propagator for qpGW+EDMFT (``lattice_solver = "lqsgw"``, ``lqsgw.reference = "mott"``).

In paramagnetic Stage 1a, every lattice diagram (h_HF, Sigma_c^lat, W, crpa U, the double counting) is evaluated
on G_qp. For a Mott insulator with an odd number of electrons per cell (SrMnO3: 21 in the d+p manifold), no static,
spin-degenerate, cell-periodic H_qp can be gapped, so G_qp is a metal and the lattice screens, broadens and double
counts like one. This module replaces G_qp by a reference propagator that carries the Mott pole:

    G_M(k, iw) = [iw + mu_M - H_qp(k) - P_k^dag Sigma_M(iw) P_k]^-1,
    Sigma_M(iw) = Sigma_M^inf + sum_l B_l / (iw - eps_l),   B_l >= 0  (causal; diagonal in the impurity orbitals).

The pole part is a static Hamiltonian in an enlarged space (one auxiliary "ghost" orbital per pole and impurity
orbital, coupled by V_l = B_l^1/2): G_M is the physical block of the resolvent of
    H_ext(k) = [[H_qp(k) + P^dag Sigma_M^inf P, P^dag V], [V^dag, diag(eps_l)]],
which can be gapped although H_qp cannot. Sigma_M is fixed by the condition

    G_M,loc = G_loc   (the local G of the embedded lattice, = G_imp at DMFT convergence),

iterated once per outer cycle: Sigma_M <- Sigma_M + alpha (G_M,loc^-1 - G_loc^-1), then a non-negative pole fit with a
free static term. The lattice of the cycle is the one-shot GW Dyson step on G_M (h_HF[gamma_M], Sigma_c[G_M, W]) and
the double counting is the local part of the same diagrams, -G_M,loc W_loc plus the static terms on gamma_M,loc. That
cancellation is exact for any G_M; at the fixed point G_M,loc = G_imp it is the Phi-derivable GW+(E)DMFT double
counting, with all non-local diagrams evaluated on G_M. Sigma_M = 0 is Stage 1a.

All reference objects live in an auxiliary checkpoint ``<prefix>_mref.mbpt.h5`` next to the main one, so the main
checkpoint keeps its own iteration logic. Per cycle:
  - aux ``scf/iter{N+1}``: F = H_qp - H0, Sigma = 0, mu_qp (N = the LQSGW iteration); fixed;
  - aux ``embed/iter1``: G_M, from ``coqui.dmft_embed`` with Sigma_M as the local self-energy (no double counting);
  - aux ``scf/iter{N+2}``: ``coqui.run_gw`` restarted on G_M (removed again once its F and Sigma are copied to the
    main ``scf/iter{N+1}``, the lattice the bath is built on).
Sigma_M per cycle is stored in the solver checkpoint under ``mott_ref``.
"""
import os
import numpy as np
import h5py
from h5 import HDFArchive
import triqs.utility.mpi as mpi

import coqui
from coqui import app_log
import coqui.dmft as coqui_dmft

Hartree_eV = 27.211386245988


def pole_fit_with_constant(y_iw, iw_mesh, wmax, npole):
    """
    Fit y(iw) ~ c + sum_p w_p / (iw - eps_p), w_p >= 0, c real, on the fixed log-spaced symmetric pole grid of
    ``bath_fit.causal_pole_fit_fermion``. Returns (fit, c, eps, w).
    """
    from scipy.optimize import nnls
    x = np.geomspace(1e-4, wmax, npole // 2)
    eps = np.concatenate([-x[::-1], x])
    K = 1.0 / (iw_mesh[:, None] - eps[None, :])
    nw = len(iw_mesh)
    one = np.ones((nw, 1))
    A = np.vstack([np.hstack([one, -one, K.real]),
                   np.hstack([0 * one, 0 * one, K.imag])])
    b = np.concatenate([y_iw.real, y_iw.imag])
    sol, _ = nnls(A, b, maxiter=50 * A.shape[1])
    c, w = sol[0] - sol[1], sol[2:]
    return c + K @ w, c, eps, w


class MottReference:
    """State and steps of the Mott reference propagator (see the module docstring)."""

    def __init__(self, *, coqui_chkpt_h5, solver_chkpt_h5, qp_iter, opts, dmft_state, embed_params, gloc_params):
        self.main_h5 = coqui_chkpt_h5
        self.solver_h5 = solver_chkpt_h5
        self.qp_iter = qp_iter
        self.ref_iter = qp_iter + 1                      # aux scf iteration that holds F = H_qp - H0, Sigma = 0
        self.outdir = embed_params['outdir']
        self.aux_prefix = embed_params['prefix'] + "_mref"
        self.aux_h5 = os.path.join(self.outdir, self.aux_prefix + ".mbpt.h5")
        self.mixing = float(opts.get('mixing', 0.5))
        self.first_mixing = float(opts.get('first_mixing', 1.0))
        self.npole = int(opts.get('npole', 200))
        self.offdiag_tol = float(opts.get('offdiag_tol', 1e-2))
        self.dmft_state = dmft_state
        self.iaft = dmft_state.iaft
        self.wmax = float(opts.get('pole_wmax', self.iaft.wmax))
        self.embedding = dmft_state.embedding['1e']
        self.gf_structs = [Input['gf_struct'] for Input in dmft_state.solver_inputs]
        self.spin_average = dmft_state.spin_average
        self.embed_params = {'outdir': self.outdir, 'prefix': self.aux_prefix, 'corr_only': False,
                             'iter_alg': {'enable': False},
                             **{k: embed_params[k] for k in ('mu_tolerance', 'mu_update_alg') if k in embed_params}}
        self.gloc_params = dict(gloc_params)
        self.gloc_params.update({'outdir': self.outdir, 'prefix': self.aux_prefix,
                                 'greens_func_source': 'embed', 'greens_func_iteration': 1})
        self.cycle = 0
        self.sig = None          # per impurity: {'inf': (ns, n, n), 'dyn': (nw, ns, n, n)}, complex, a.u.
        self.poles = None        # per impurity: {'eps': (np,), 'w': (n, np)} (orbital-diagonal ghost couplings)
        wn = self.iaft.wn_mesh('f')
        self.iw = 1j * wn * np.pi / self.iaft.beta
        self.w0 = int(np.where(wn == 1)[0][0])

    # ------------------------------------------------------------------ persistence
    def load(self):
        """Last Sigma_M from the solver checkpoint (``mott_ref``), if any. Returns True if found."""
        data = None
        if mpi.is_master_node() and os.path.exists(self.solver_h5):
            with HDFArchive(self.solver_h5, 'r') as ar:
                if 'mott_ref' in ar.keys():
                    g = ar['mott_ref']
                    c = int(g['final_cycle'])
                    cg = g[f'cycle{c}']
                    nimp = int(cg['n_impurities'])
                    data = (c, [{'inf': np.asarray(cg[f'imp{i}']['sigma_inf']),
                                 'dyn': np.asarray(cg[f'imp{i}']['sigma_dyn'])} for i in range(nimp)],
                            [{'eps': np.asarray(cg[f'imp{i}']['pole_eps']),
                              'w': np.asarray(cg[f'imp{i}']['pole_w'])} for i in range(nimp)])
        data = mpi.bcast(data)
        if data is None:
            return False
        self.cycle, self.sig, self.poles = data
        app_log(1, f"Mott reference: Sigma_M of cycle {self.cycle} loaded from {self.solver_h5} (mott_ref).\n")
        return True

    def save(self, diag):
        if mpi.is_master_node():
            with HDFArchive(self.solver_h5, 'a') as ar:
                if 'mott_ref' not in ar.keys():
                    ar.create_group('mott_ref')
                g = ar['mott_ref']
                name = f'cycle{self.cycle}'
                if name in g.keys():
                    del g[name]
                g.create_group(name)
                cg = g[name]
                cg['n_impurities'] = len(self.sig)
                for i, (s, p) in enumerate(zip(self.sig, self.poles)):
                    cg.create_group(f'imp{i}')
                    cg[f'imp{i}']['sigma_inf'] = s['inf']
                    cg[f'imp{i}']['sigma_dyn'] = s['dyn']
                    cg[f'imp{i}']['pole_eps'] = p['eps']
                    cg[f'imp{i}']['pole_w'] = p['w']
                for k, v in diag.items():
                    cg[k] = v
                g['final_cycle'] = self.cycle
        mpi.barrier()

    # ------------------------------------------------------------------ auxiliary checkpoint
    def ensure_aux(self):
        """Create ``<prefix>_mref.mbpt.h5`` (metadata, the LQSGW iteration and the F = H_qp - H0 lattice) once."""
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
                scf.create_group(f'iter{M}')
            with HDFArchive(self.main_h5, 'r') as ar:
                heff = np.asarray(ar['scf'][f'iter{N}']['Heff_skij'], dtype=complex)
                h0 = np.asarray(ar['system']['H0_skij'], dtype=complex)
                mu = float(ar['scf'][f'iter{N}']['mu'])
                nts = np.asarray(ar['imaginary_fourier_transform']['tau_mesh']['fermion']).shape[0]
            with HDFArchive(self.aux_h5, 'a') as ar:
                g = ar['scf'][f'iter{M}']
                g['F_skij'] = heff - h0
                g['Sigma_tskij'] = np.zeros((nts,) + heff.shape, dtype=complex)
                g['mu'] = mu
                ar['scf']['final_iter'] = M
            app_log(1, f"Mott reference: created {self.aux_h5} (scf/iter{N} = the LQSGW iteration, scf/iter{M}: "
                       f"F = H_qp - H0, Sigma = 0, mu_qp = {mu*Hartree_eV:.4f} eV).\n")
        mpi.barrier()

    def has_gm(self):
        ok = None
        if mpi.is_master_node():
            with h5py.File(self.aux_h5, 'r') as f:
                ok = 'embed' in f and 'iter1' in f['embed'] and 'G_tskij' in f['embed/iter1']
        return mpi.bcast(ok)

    # ------------------------------------------------------------------ G_M
    def _upfold(self):
        """Sigma_M in the dmft_embed format (local_hf_potentials, local_sigma_dynamic), no double counting."""
        dyn = [coqui_dmft.arr_to_blk_arr(s['dyn'], gs) for s, gs in zip(self.sig, self.gf_structs)]
        inf = [coqui_dmft.arr_to_blk_arr(s['inf'], gs) for s, gs in zip(self.sig, self.gf_structs)]
        S_w = np.stack(self.embedding.embed(dyn), axis=1)[:, :, None]
        S_inf = np.stack(self.embedding.embed(inf), axis=0)[:, None]
        if self.spin_average:
            S_w = np.sum(S_w, axis=1)[:, None] * 0.5
            S_inf = np.sum(S_inf, axis=0)[None, :] * 0.5
        return ({'imp': S_inf, 'dc': np.zeros_like(S_inf)},
                {'imp': S_w, 'dc': np.zeros_like(S_w)})

    def build_gm(self, mf, proj_info):
        """aux embed/iter1 <- G_M of the current Sigma_M (the aux embed group is rebuilt from scratch)."""
        if mpi.is_master_node():
            with h5py.File(self.aux_h5, 'a') as f:
                if 'embed' in f:
                    del f['embed']
        mpi.barrier()
        hf, sw = self._upfold()
        coqui.dmft_embed(mf, self.embed_params, projector_info=proj_info,
                         local_hf_potentials=hf, local_sigma_dynamic=sw)
        mpi.barrier()
        mu = None
        if mpi.is_master_node():
            with HDFArchive(self.aux_h5, 'r') as ar:
                assert int(ar['embed']['final_iter']) == 1, "Mott reference: aux embed/final_iter != 1"
                mu = float(ar['embed']['iter1']['mu'])
        return mpi.bcast(mu)

    def gloc(self, mf, proj_info):
        """G_M,loc in the impurity blocks: list per impurity of (nt, ns, n, n) arrays."""
        return self.local_blocks(coqui.downfold_local_gf(mf, self.gloc_params, projector_info=proj_info), mf)

    def local_blocks(self, G_t, mf):
        G_t = [G_t[:, s] for s in range(G_t.shape[1])]
        if mf.nspin() == 1:
            G_t = [G_t[0], G_t[0].copy()]
        return [coqui_dmft.blk_arr_to_arr(b, gs) for b, gs in zip(self.embedding.extract(G_t), self.gf_structs)]

    # ------------------------------------------------------------------ lattice on G_M
    def lattice_gw(self, h_int, full_g_params, proj_info, full_iter, local_pi=None):
        """
        One-shot GW Dyson step on G_M (aux), then copy its F_skij and Sigma_tskij into the main scf/iter{full_iter}:
        the lattice h_HF[gamma_M] + Sigma_c[G_M, W] that dmft_embed builds the bath on. With ``local_pi`` the W of
        the step includes P^dag (Pi_imp - Pi_DC) P (screen_type gw_edmft).
        """
        p = dict(full_g_params)
        p.update({'outdir': self.outdir, 'prefix': self.aux_prefix, 'restart': True,
                  'greens_func_source': 'embed', 'greens_func_iteration': 1})
        if local_pi is not None:
            p['screen_type'] = 'gw_edmft'
            coqui.run_gw(p, h_int=h_int, projector_info=proj_info, local_polarizabilities=local_pi)
        else:
            coqui.run_gw(p, h_int=h_int)
        mpi.barrier()
        info = None
        if mpi.is_master_node():
            # Read the aux file with h5py (closed deterministically on exit): a TRIQS HDFArchive bound to a local
            # name keeps the file open read-only until the function returns, and the h5py 'a' open below then fails.
            cplx = lambda d: d[..., 0] + 1j * d[..., 1]
            with h5py.File(self.aux_h5, 'r') as f:
                K = int(f['scf/final_iter'][()])
                if K != self.ref_iter + 1:
                    raise RuntimeError(f"Mott reference: the GW step on G_M wrote scf/iter{K}, expected "
                                       f"scf/iter{self.ref_iter + 1} in {self.aux_h5}.")
                gk = f[f'scf/iter{K}']
                F = cplx(gk['F_skij'][()])
                S = cplx(gk['Sigma_tskij'][()])
                extra = {k: cplx(gk[k][()]) for k in ('G_tskij', 'Dm_skij') if k in gk}
                extra_mu = float(np.ravel(gk['mu'][()])[0])
            ar = HDFArchive(self.main_h5, 'a')
            with ar:
                grp = ar['scf'][f'iter{full_iter}']
                F0 = np.asarray(grp['F_skij'], dtype=complex)
                S0 = np.asarray(grp['Sigma_tskij'], dtype=complex)
                if F0.shape != F.shape or S0.shape != S.shape:
                    raise RuntimeError(f"Mott reference: shape mismatch F {F.shape}/{F0.shape}, "
                                       f"Sigma {S.shape}/{S0.shape}.")
                del grp['F_skij']
                del grp['Sigma_tskij']
                grp['F_skij'] = F
                grp['Sigma_tskij'] = S
                for k, v in extra.items():          # the lattice G without impurity and its density, for consistency
                    if k in grp.keys():
                        del grp[k]
                    grp[k] = v
                del grp['mu']
                grp['mu'] = extra_mu
                if 'mott_ref_cycle' in grp.keys():
                    del grp['mott_ref_cycle']
                grp['mott_ref_cycle'] = self.cycle
                del grp
            del ar
            with h5py.File(self.aux_h5, 'a') as f:
                del f[f'scf/iter{K}']
                del f['scf/final_iter']
                f['scf/final_iter'] = np.int64(self.ref_iter)
            info = (np.abs(F - F0).max(), np.abs(S - S0).max())
            app_log(1, f"Mott reference: lattice of main scf/iter{full_iter} replaced by the GW step on G_M "
                       f"(max |dF| {info[0]*Hartree_eV:.4f} eV, max |dSigma(tau)| {info[1]*Hartree_eV:.4f} eV"
                       f"{', W with P^dag (Pi_imp - Pi_DC) P' if local_pi is not None else ''}).\n")
        mpi.barrier()
        return mpi.bcast(info)

    # ------------------------------------------------------------------ Sigma_M update
    def update(self, Gref_loc, Gloc):
        """
        Sigma_M <- Sigma_M + alpha (G_M,loc^-1 - G_loc^-1) in every impurity block, then the causal fit. ``Gref_loc``
        is G_M,loc of the current Sigma_M (G_qp,loc when Sigma_M = 0), ``Gloc`` the local G of the embedded lattice;
        both lists of (nt, ns, n, n). Returns the diagnostics dict.
        """
        first = self.sig is None
        alpha = self.first_mixing if first else self.mixing
        new_sig, new_poles, diag = [], [], {}
        res = None
        if mpi.is_master_node():
            res = []
            for i, (gr_t, gl_t) in enumerate(zip(Gref_loc, Gloc)):
                gr = self.iaft.tau_to_w(gr_t, stats='f')
                gl = self.iaft.tau_to_w(gl_t, stats='f')
                nw, ns, n, _ = gr.shape
                dS = np.linalg.inv(gr) - np.linalg.inv(gl)
                prev = (np.zeros_like(gr) if first else
                        self.sig[i]['dyn'] + self.sig[i]['inf'][None])
                target = prev + alpha * dS
                offd = np.abs(target - target * np.eye(n)[None, None]).max()
                scale = np.abs(np.einsum('wsaa->wsa', target)).max()
                if offd > self.offdiag_tol * scale:
                    raise NotImplementedError(
                        f"Mott reference, impurity {i}: Sigma_M has off-diagonal elements up to "
                        f"{offd*Hartree_eV:.4f} eV ({offd/scale:.2e} of the diagonal); the pole fit is orbital-"
                        f"diagonal (offdiag_tol = {self.offdiag_tol}).")
                inf = np.zeros((ns, n, n), dtype=complex)
                dyn = np.zeros_like(target)
                eps, w = None, np.zeros((ns, n, 2 * (self.npole // 2)))
                dev = 0.0
                for s in range(ns):
                    for a in range(n):
                        fit, c, eps, ww = pole_fit_with_constant(target[:, s, a, a], self.iw, self.wmax, self.npole)
                        inf[s, a, a] = c
                        dyn[:, s, a, a] = fit - c
                        w[s, a] = ww
                        dev = max(dev, np.abs(fit - target[:, s, a, a]).max())
                if self.spin_average:
                    inf[:] = inf.mean(0)[None]
                    dyn[:] = dyn.mean(1)[:, None]
                    w[:] = w.mean(0)[None]
                res.append(({'inf': inf, 'dyn': dyn}, {'eps': eps, 'w': w},
                            dict(max_dS=np.abs(dS).max(), offdiag=offd, fit_dev=dev)))
        res = mpi.bcast(res)
        for i, (s, p, d) in enumerate(res):
            new_sig.append(s)
            new_poles.append(p)
            sinf = np.real(np.diag(s['inf'][0])) * Hartree_eV
            im0 = np.imag(np.diag(s['dyn'][self.w0, 0])) * Hartree_eV
            delta2 = -im0 * (np.pi / self.iaft.beta) * Hartree_eV          # eV^2, Im Sigma(iw_0) ~ -Delta^2 / w_0
            wtot = p['w'][0].sum(-1) * Hartree_eV**2
            app_log(1, f"Mott reference, impurity {i}, cycle {self.cycle + 1} ({'first update' if first else 'update'}"
                       f", mixing {alpha}):\n"
                       f"  max |G_M,loc^-1 - G_loc^-1|    = {d['max_dS']*Hartree_eV:.4f} eV\n"
                       f"  pole fit: max deviation        = {d['fit_dev']*Hartree_eV:.2e} eV, off-diagonal dropped "
                       f"{d['offdiag']*Hartree_eV:.2e} eV\n"
                       f"  Sigma_M^inf (eV)               = {np.round(sinf, 4)}\n"
                       f"  Im Sigma_M(iw_0) (eV)          = {np.round(im0, 4)}\n"
                       f"  -w_0 Im Sigma_M(iw_0) (eV^2)   = {np.round(delta2, 4)}  (Mott pole: Delta^2)\n"
                       f"  total pole weight (eV^2)       = {np.round(wtot, 3)}\n")
            for k, v in d.items():
                diag[f'imp{i}_{k}'] = v
        self.sig, self.poles = new_sig, new_poles
        self.cycle += 1
        return diag

    # ------------------------------------------------------------------ diagnostics
    def describe_g(self, G_list, name):
        """Occupancy and -beta/pi G(beta/2) (states/eV) of local G blocks."""
        for i, g in enumerate(G_list):
            dm = -self.iaft.tau_interpolate(g, self.iaft.beta, 'f')[0]
            gb2 = -self.iaft.tau_interpolate(g, self.iaft.beta / 2, 'f')[0]
            occ = np.real(np.einsum('saa->sa', dm))
            a0 = (self.iaft.beta / np.pi) * np.real(np.einsum('saa->sa', gb2)) / Hartree_eV
            app_log(1, f"  {name}, impurity {i}: occupancy {occ.sum():.4f}, per orbital (spin 0) {np.round(occ[0], 4)};"
                       f" A(0) ~ -beta/pi G(beta/2) = {np.round(a0[0], 4)} /eV")
