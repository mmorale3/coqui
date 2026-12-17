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
Atomic (Hubbard-I) seed of the impurity self-energy: ``init_imp_results = "atomic"`` (a Mott-insulating start).

The isolated impurity atom

    H_at = sum_s c^dag_s (h_loc + h_self) c_s + H_int[U(0)] - mu_at N

is diagonalized with ``triqs.atom_diag`` and its Green's function G_at(iw) is evaluated from the Lehmann
representation at the run's beta (thermal average: at beta = 2000 Ha^-1 the degenerate ground multiplet, i.e. a
paramagnetic seed; the two spins are averaged on top of that). Here

  - ``h_loc`` is the impurity level of the Weiss field the driver builds without an impurity solution (the level of the
    ``"dc"`` start: G0^-1 = G_loc^-1 + Sigma_DC), i.e. exactly the h0 the impurity solver would receive;
  - ``U(0) = V + D(i nu = 0)`` is the static interaction the solver sees, density-density or full (Kanamori) 4-index,
    in the CoQui product basis H_int = 1/2 sum W[i,j,k,l] c^dag_j c^dag_k c_l c_i;
  - ``h_self = 1/2 D(0)`` (same colour, density-density; ``1/2 sum_i D(0)[i,j,i,l]`` for the full tensor) is the one-body
    term of the non-normal-ordered retarded interaction, as in CT-SEG / C3L / ebimp (``coqui.dmft.c3l``);
  - ``mu_at = [E(N+1) - E(N-1)] / 2`` puts the chemical potential in the middle of the atomic charge gap
    ``E(N+1) + E(N-1) - 2 E(N)`` of the target filling N (E(N) = lowest energy with N electrons, without mu_at).

The Hubbard-I self-energy in the convention of the request is Sigma_at(iw) = iw + mu_at - h_loc - G_at(iw)^-1. The
seed that is embedded is ``Sigma_seed = Sigma_at - mu_at = iw - h_loc - G_at^-1``: on top of the impurity level h_loc of
the lattice it reproduces G_at with its gap centred at the lattice chemical potential (iw = 0), whatever the position of
h_loc. The static shift -mu_at is the level correction that the impurity chemical-potential search (``mu_imp``) of the
solvers provides later; it is stored in the static part. The split follows the solver convention:

    Sigma_seed(iw) = Sigma_infty + Sigma_dyn(iw),   Sigma_infty = M1 - h_loc = Sigma_HF[rho_at] + h_self - mu_at,

with M1 the first moment of G_at (exact from the Lehmann poles; no tail fit) and Sigma_dyn(iw) = iw - M1 - G_at^-1
-> 0. One orbital at half filling: Sigma_at = U/2 + U^2 / (4 iw), Sigma_seed = U^2 / (4 iw) at h_loc = -U/2 + ...
(see the tests).

The driver part (where the seed enters, the double counting, corr_only) is documented in
:func:`coqui.dmft.scf_driver.run_gw_edmft` (``init_imp_results``).
"""

import numpy as np

Hartree_eV = 27.211386245988


def _spin_orbital_map(gf_struct):
    """fops list [(block, inner)] in gf_struct order, and the (spin, orbital) of each entry in the layout of
    ``blk_arr_to_arr`` (spin = block-name prefix before '_', orbitals contiguous per spin in block order)."""
    spins, offsets, fops, so = [], {}, [], []
    for name, dim in gf_struct:
        s = name.split('_', 1)[0]
        if s not in spins:
            spins.append(s)
            offsets[s] = 0
        for i in range(dim):
            fops.append((name, i))
            so.append((spins.index(s), offsets[s] + i))
        offsets[s] += dim
    nspin = len(spins)
    counts = {s: 0 for s in spins}
    for name, dim in gf_struct:
        counts[name.split('_', 1)[0]] += dim
    if len(set(counts.values())) != 1:
        raise ValueError(f"atomic seed: the spins have different orbital counts in gf_struct {gf_struct}.")
    return fops, so, nspin, counts[spins[0]]


def self_term(u0_pb, interaction):
    """One-body term of the non-normal-ordered retarded interaction D(0) = u0 (product basis), (n, n)."""
    u = np.asarray(u0_pb).real
    n = u.shape[0]
    if interaction == 'full':
        h = 0.5 * np.einsum('ijil->jl', u)
        return 0.5 * (h + h.T)
    return np.diag([0.5 * u[a, a, a, a] for a in range(n)])


def build_operators(h0_sab, U_pb, gf_struct, interaction='density_density', tol=1e-12):
    """
    TRIQS operators of the atom: H0 = sum_s c^dag_s h0[s] c_s (within the spin of each block; elements between two
    blocks of one spin are dropped, as the solvers' block structure does) and
    H_int = 1/2 sum_{ijkl, s s'} W[i,j,k,l] c^dag_{j s} c^dag_{k s'} c_{l s'} c_{i s} (CoQui product basis), with
    ``interaction = "density_density"`` keeping the density terms only (i = j and k = l, and the same-spin exchange
    terms i = k, j = l), i.e. U, U - 2J, U - 3J of a Kanamori tensor. Returns (H0, H_int, N, fops, so).
    """
    from triqs.operators import c, c_dag, Operator
    if interaction not in ('density_density', 'full'):
        raise ValueError(f"atomic seed: interaction must be \"density_density\" or \"full\" (got {interaction!r}).")
    fops, so, nspin, n = _spin_orbital_map(gf_struct)
    if nspin != 2:
        raise ValueError(f"atomic seed: needs two spin blocks (gf_struct {gf_struct}).")
    h0 = np.asarray(h0_sab)
    W = np.asarray(U_pb).real
    W = 0.5 * (W + W.transpose(1, 0, 3, 2))
    if h0.shape != (2, n, n) or W.shape != (n, n, n, n):
        raise ValueError(f"atomic seed: h0 {h0.shape} / U {W.shape} do not match gf_struct {gf_struct} ({n} orbitals).")
    block_of = {}
    for (name, i), (s, a) in zip(fops, so):
        block_of[(s, a)] = name
    op = {(s, a): (name, i) for (name, i), (s, a) in zip(fops, so)}
    H0 = Operator()
    N = Operator()
    for s in range(2):
        for a in range(n):
            N += c_dag(*op[(s, a)]) * c(*op[(s, a)])
            for b in range(n):
                if block_of[(s, a)] != block_of[(s, b)]:
                    continue
                v = float(h0[s, a, b].real)
                if abs(v) > tol:
                    H0 += v * c_dag(*op[(s, a)]) * c(*op[(s, b)])
    Hint = Operator()
    for i, j, k, l in zip(*[x.tolist() for x in np.nonzero(np.abs(W) > tol)]):
        for s in range(2):
            for sp in range(2):
                dens = (i == j and k == l) or (s == sp and i == k and j == l)
                if interaction == 'density_density' and not dens:
                    continue
                if (j, s) == (k, sp) or (i, s) == (l, sp):
                    continue
                Hint += 0.5 * float(W[i, j, k, l]) * c_dag(*op[(s, j)]) * c_dag(*op[(sp, k)]) * \
                    c(*op[(sp, l)]) * c(*op[(s, i)])
    return H0, Hint, N, fops, so


class AtomicSeed:
    """
    Hubbard-I seed of one impurity (see the module docstring).

    Parameters
    ----------
    h0_sab : (2, n, n) impurity level h_loc (Hartree; the driver's h0, the lattice chemical potential included).
    U_pb : (n, n, n, n) static interaction U(0) in the product basis (Hartree).
    gf_struct : impurity block structure.
    beta : inverse temperature (Hartree^-1).
    filling : target electron number N (integer). ``None``: ``round(density)``.
    density : impurity occupancy used when ``filling`` is None (the G_qp,loc / G_loc density).
    u0_pb : (n, n, n, n) retarded part D(0) = U(0) - V of the solver input (for h_self); ``None`` = no self term.
    interaction : "density_density" or "full".
    spin_average : average the two spins (paramagnetic seed).
    degeneracy_tol : energy window (Hartree) of the reported ground multiplet.
    """

    def __init__(self, h0_sab, U_pb, gf_struct, beta, *, filling=None, density=None, u0_pb=None,
                 interaction='density_density', spin_average=True, degeneracy_tol=1e-6, weight_tol=1e-14):
        from triqs.atom_diag import AtomDiag, quantum_number_eigenvalues
        self.gf_struct = [(str(nm), int(d)) for nm, d in gf_struct]
        self.beta = float(beta)
        self.interaction = interaction
        h0 = np.asarray(h0_sab, dtype=complex)
        h0 = 0.5 * (h0 + h0.conj().transpose(0, 2, 1))
        n = h0.shape[-1]
        self.norb = n
        self.h_self = np.zeros((n, n)) if u0_pb is None else self_term(u0_pb, interaction)
        self.h0 = h0.real.copy()
        H0, Hint, Nop, fops, so = build_operators(self.h0 + self.h_self[None], U_pb, self.gf_struct, interaction)
        self.fops, self.so = fops, so
        ad = AtomDiag(H0 + Hint, fops)
        nsub = ad.n_subspaces
        n_sub = [np.real(np.asarray(x)) for x in quantum_number_eigenvalues(Nop, ad)]
        N_sub = []
        for b, x in enumerate(n_sub):
            if x.size and np.abs(x - x[0]).max() > 1e-8:
                raise RuntimeError("atomic seed: an AtomDiag subspace mixes particle numbers.")
            N_sub.append(int(round(x[0])) if x.size else -1)
        E_abs = [np.asarray(ad.energies[b], dtype=float) + float(ad.gs_energy) for b in range(nsub)]
        nmax = 2 * n
        E_N = np.full(nmax + 1, np.inf)
        for b in range(nsub):
            if N_sub[b] >= 0 and E_abs[b].size:
                E_N[N_sub[b]] = min(E_N[N_sub[b]], E_abs[b].min())
        self.E_N = E_N

        if filling is None:
            if density is None:
                raise ValueError("atomic seed: give the target filling or the impurity density.")
            filling = int(round(float(density)))
        if abs(float(filling) - round(float(filling))) > 1e-8:
            raise ValueError(f"atomic seed: the filling must be an integer (got {filling}).")
        N0 = int(round(float(filling)))
        if not 0 < N0 < nmax:
            raise ValueError(f"atomic seed: filling N = {N0} has no charge gap in a shell of {nmax} spin-orbitals "
                             f"(need 0 < N < {nmax}).")
        self.filling = N0
        self.density = None if density is None else float(density)
        self.gap = float(E_N[N0 + 1] + E_N[N0 - 1] - 2 * E_N[N0])
        if not self.gap > 0.0:
            raise ValueError(f"atomic seed: no atomic charge gap at N = {N0} (E(N+1) + E(N-1) - 2 E(N) = "
                             f"{self.gap * Hartree_eV:.4f} eV).")
        self.mu_at = float(0.5 * (E_N[N0 + 1] - E_N[N0 - 1]))
        Ep = [e - self.mu_at * Nb for e, Nb in zip(E_abs, N_sub)]
        e_min = min(e.min() for e in Ep if e.size)
        Ep = [e - e_min for e in Ep]
        ground_N = {N_sub[b] for b in range(nsub) if Ep[b].size and Ep[b].min() < degeneracy_tol}
        if ground_N != {N0}:
            raise ValueError(f"atomic seed: at mu_at = {self.mu_at * Hartree_eV:.4f} eV the ground state has N = "
                             f"{sorted(ground_N)}, not {N0} (E(N) is not convex around N).")
        self.degeneracy = int(sum(int(np.sum(e < degeneracy_tol)) for e in Ep))
        w = [np.exp(-self.beta * e) for e in Ep]
        Z = float(sum(x.sum() for x in w))
        self.Z = Z

        # Lehmann poles of G_ij(iw) = 1/Z sum_{m,n} <m|c_i|n><n|c_j^dag|m> (w_m + w_n) / (iw - (E_n - E_m))
        poles = {}
        nf = len(fops)
        for B in range(nsub):
            for j in range(nf):
                C = ad.cdag_connection(j, B)
                if C < 0:
                    continue
                cdag_j = np.asarray(ad.cdag_matrix(j, B))            # (dim C, dim B): <n|c_j^dag|m>
                wt = w[B][None, :] + w[C][:, None]                     # (n, m)
                keep = wt > weight_tol * Z
                if not keep.any():
                    continue
                s_j, b_j = so[j]
                for i in range(nf):
                    s_i, a_i = so[i]
                    if s_i != s_j or ad.c_connection(i, C) != B:
                        continue
                    c_i = np.asarray(ad.c_matrix(i, C))               # (dim B, dim C): <m|c_i|n>
                    r = c_i.T * cdag_j * wt / Z                        # (n, m)
                    eps = Ep[C][:, None] - Ep[B][None, :]
                    for nn, mm in zip(*np.nonzero(keep & (np.abs(r) > weight_tol))):
                        key = round(float(eps[nn, mm]), 10)
                        A = poles.setdefault(key, np.zeros((2, n, n), dtype=complex))
                        A[s_i, a_i, b_j] += r[nn, mm]
        self.pole_eps = np.array(sorted(poles))
        self.pole_A = np.array([poles[k] for k in sorted(poles)])
        if spin_average:
            self.pole_A[:] = self.pole_A.mean(axis=1, keepdims=True)
        norm = self.pole_A.sum(axis=0)
        dev = float(np.abs(norm - np.eye(n)[None]).max())
        if dev > 1e-8:
            raise RuntimeError(f"atomic seed: the Lehmann weights do not sum to one (max deviation {dev:.2e}).")
        self.M1 = np.einsum('p,psab->sab', self.pole_eps, self.pole_A)
        self.sigma_infty = self.M1 - self.h0                   # Sigma_HF[rho_at] + h_self - mu_at
        from scipy.special import expit
        self.occupations = np.real(np.einsum('p,psaa->sa', expit(-self.beta * self.pole_eps), self.pole_A))
        self.n_poles = len(self.pole_eps)

    def g_iw(self, iw):
        """G_at on the (complex) frequencies ``iw``: (nw, 2, n, n)."""
        iw = np.asarray(iw)
        return np.einsum('wp,psab->wsab', 1.0 / (iw[:, None] - self.pole_eps[None, :]), self.pole_A)

    def evaluate(self, iw):
        """(G_at, Sigma_dyn) on ``iw``: Sigma_dyn = iw - M1 - G_at^-1, the dynamic part of the seed."""
        G = self.g_iw(iw)
        n = self.norb
        Ginv = np.linalg.inv(G)
        S = np.asarray(iw)[:, None, None, None] * np.eye(n)[None, None] - self.M1[None] - Ginv
        return G, S

    def sigma_at(self, iw):
        """Sigma_at(iw) = iw + mu_at - h_loc - G_at^-1 (the Hubbard-I self-energy at the atomic chemical potential)."""
        _, S = self.evaluate(iw)
        return S + self.sigma_infty[None] + self.mu_at * np.eye(self.norb)[None, None]

    def summary(self, name="impurity"):
        """Log lines (str) of the seed."""
        E = self.E_N * Hartree_eV
        N0 = self.filling
        occ = self.occupations
        lines = [
            f"atomic (Hubbard-I) seed, {name}:",
            f"  target filling N                 = {N0}"
            + (f" (from occupancy {self.density:.4f})" if self.density is not None else ""),
            f"  interaction                      = {self.interaction}, U(0) static"
            + (", h_self = 1/2 D(0) included" if np.abs(self.h_self).max() > 0 else ""),
            f"  E(N-1), E(N), E(N+1) (eV)        = {E[N0-1]:.4f}, {E[N0]:.4f}, {E[N0+1]:.4f}",
            f"  atomic charge gap                = {self.gap * Hartree_eV:.4f} eV",
            f"  mu_at (gap centre, from h_loc)   = {self.mu_at * Hartree_eV:.4f} eV",
            f"  ground multiplet degeneracy      = {self.degeneracy} (beta = {self.beta:g}, Z = {self.Z:.4f}, "
            f"{self.n_poles} Lehmann poles)",
            f"  occupations (spin 0)             = {np.round(occ[0], 4)}, total {occ.sum():.4f}",
            f"  Sigma_seed,infty diag (eV)       = {np.round(np.diag(self.sigma_infty[0]) * Hartree_eV, 4)} "
            f"(= Sigma_HF[rho_at] + h_self - mu_at)",
        ]
        if abs(self.mu_at) > 0.5 * self.gap:
            lines.append(f"  WARNING: |mu_at| > gap / 2: at the impurity levels of the \"dc\" start the atom would not "
                         f"hold N = {N0} electrons; the seed shifts them by -mu_at, but a solver without a "
                         f"chemical-potential search starts from the unshifted levels.")
        return "\n".join(lines) + "\n"


def default_interaction(solver_params):
    """The interaction form of the solver: "auto" -> c3l.interaction / ebimp.interaction / density-density (ctseg)."""
    opts = solver_params.get('init_atomic', {}) or {}
    form = str(opts.get('interaction', 'auto')).lower()
    if form != 'auto':
        return form
    solver = str(solver_params.get('solver', 'ctseg')).lower()
    if solver in ('c3l', 'ebimp'):
        return str((solver_params.get(solver, {}) or {}).get('interaction', 'density_density')).lower()
    return 'density_density'
