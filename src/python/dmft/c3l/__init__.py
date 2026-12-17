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

C3L impurity solver for the EDMFT driver
========================================

C3L (C3LindBlad) solves the impurity with coupled-cluster (CCSD) for the steady state of a Lindblad pseudomode bath
and an EOM response (S13 or S135) evaluated directly at the Matsubara points of the impurity mesh. It is a T = 0
solver with a static interaction. Select it per impurity::

    [gw_edmft.edmft.impurity]
    solver = "c3l"                      # default "ctseg"; no n_cycles / n_warmup_cycles / length_cycle needed

    [gw_edmft.edmft.impurity.c3l]       # all keys optional; energies in Hartree
    python = "/path/to/c3l/venv/bin/python"
    platform = "cpu"
    bath_modes_per_branch = 4
    bath_gamma_min = 1e-3

What the driver does with it (``scf_driver._solver_inner_loop``): the TRIQS containers built for CT-SEG (h0, Delta,
h_int, U_weiss) go to :func:`solve_c3l_imp` instead of CT-SEG, together with the 4-index ``Vloc`` / ``u_weiss_iw``
and the local density matrix. ``_check_h0_offdiag`` does not stop a C3L run (C3L keeps the full h0 of every block).
The returned containers are those of CT-SEG; ``Pi_iw``, ``W_iw`` and ``Chi_iw`` are zero, so the bosonic Weiss
field must not use the impurity polarizability: ``lattice_solver = "lqsgw"`` with ``lqsgw.u_mode = "fixed"``
(Part A of the qpGW+EDMFT plan), or set ``c3l.allow_zero_pi = true`` knowingly. The impurity chemical-potential
search (``chemical_potential``) is not available with C3L.

How C3L is run
--------------
C3L needs python >= 3.11 with JAX; on rusty it lives in its own venv (python 3.12), next to the TRIQS stack
(python 3.11). The adapter therefore splits into three files:

- ``c3l_core.py``   numpy/scipy only: parameters, bath fit, interaction terms, model assembly, post-processing;
- ``c3l_runner.py`` numpy + jax + c3l only: HF, CCSD, EOM; importable, or run as ``python c3l_runner.py in out``;
- ``c3l_solver.py`` the TRIQS side (containers, launch, MPI broadcast).

``launcher = "auto"`` runs C3L in-process when ``import c3l`` works in the driver's interpreter, otherwise it writes
the problem to ``<workdir>/<imp>_<n>.problem.npz``, runs ``<command_prefix> <python> c3l_runner.py`` in the C3L
interpreter (``PYTHONPATH`` / ``PYTHONHOME`` removed from its environment, ``env`` added) and reads
``<imp>_<n>.result.npz``. Only MPI rank 0 solves; the other ranks sleep-wait and receive the result by broadcast.
Every solve leaves ``<imp>_<n>.diagnostics.json`` (bath fit, HF/CCSD/Arnoldi record, consistency checks).

Model
-----
- Bath: every gf_struct block's Delta(i w_n) (positive DLR nodes) is fitted by
  ``Delta(z) = sum_l v_l v_l^dag / (z - e_l + i gamma_l)`` with ``n`` occupied (e_l < 0) and ``n`` empty (e_l > 0)
  modes, ``gamma_l >= bath_gamma_min``, matrix couplings v_l (real, or complex when Delta(i w) is not symmetric).
  Weighted relative least squares, started from per-orbital causal NNLS pole fits. Each mode is one bath site.
  In spin mode only the spin-up blocks are fitted (C3L replicates them); in charge mode (spin-polarized input) all
  blocks. How the bath is occupied (``bath_occupation``):
  ``"ground_state"`` (default): real poles (a discrete bath, gamma = 0 in the fit); gain and loss act on the bath
  sites only and are built from the eigenvectors of the T = 0 HF one-body matrix of the hermitian impurity + bath
  model (``c3l_core.ground_state_dissipators``, scale ``bath_gamma``). Its HF ground state is then the mean-field
  steady state (at U = 0 the exact T = 0 density of the fitted bath). The HF reference (``hf_reference``):
  ``"restricted"`` = closed shell, spin mode; ``"unrestricted"`` = spin-polarized (collinear) UHF in charge mode,
  seeded with a moment ``uhf_moment`` = n_up - n_down per impurity orbital; for a spin-symmetric input the spin-up
  bath is copied to spin down, so the model stays exactly symmetric and only the reference breaks the symmetry;
  ``"auto"`` (default) = restricted, and unrestricted when the restricted aufbau has no solution (an impurity level
  pinned at the Fermi level: a local moment, e.g. the half-filled La2CuO4 x2-y2 orbital). If that unrestricted
  moment is below ``uhf_min_moment`` (0.5), the level at the Fermi level is not a local moment but a degeneracy of
  the metallic discrete bath (with n + n poles and one orbital, a particle-hole symmetric bath always has a zero
  mode); its HF gap is tiny and CCSD does not converge on it, so "auto" falls back to ``"mode"`` for that solve
  (logged, ``bath_fallback`` in the diagnostics). An explicitly unrestricted solution that loses its moment falls back
  to the restricted reference. The gain / loss of the unrestricted reference are
  spin diagonal, and the up / down normal modes C3L builds are no longer degenerate (C3L's charge mode fails on
  exactly degenerate ones); the smallest relative splitting is logged (``spin_mode_splitting`` in the diagnostics).
  A broken-symmetry reference represents one member of the local-moment doublet: with ``spin_average`` ("auto" =
  for an unrestricted reference of a spin-symmetric input) the results are its paramagnetic projection,
  G = (G_up + G_down) / 2, Sigma from Dyson's equation with that G, Sigma_infty / occupations / density matrix
  averaged; ``spin_average_moment`` in the diagnostics is the moment before averaging.
  ``"mode"``: damped pseudomodes; occupied modes are damped by gain, empty ones by loss (the T = 0 Fermi function of
  each mode). The steady state gives every eigenstate of the impurity + bath the damping-weighted fraction of its
  occupied-bath character, not f(energy). This is wrong for impurity-like states below (above) the Fermi level that
  hybridize with empty (occupied) bath states, e.g. a gapped bath: LiH Part A gives n = 0.378 instead of 0.819 per
  spin at U = 0, for any damping floor and mode count. The reference is C3L's own HF (restricted in spin mode).
- Interaction (``interaction``):
  ``"density_density"`` = exactly what CT-SEG receives: the h_int operator plus the retarded D0(i nu) of the
  Block2Gf at nu = 0, used as an instantaneous density-density interaction including its same-color self term
  1/2 D0_cc(0) n_c (a one-body term). ``"full"`` = the 4-index static tensor ``Vloc + u_weiss_iw(nu = 0)``
  (normal ordered) plus the self term 1/2 sum_i u0[i,j,i,l] of the retarded part. ``static_u = "vloc"`` drops the
  retarded part in both. With ``retardation = "static_u_zb"`` the retarded part is already zero.
- Output: G = [i w - h0 - Delta - Sigma]^-1 with the input (not the fitted) Delta; Sigma = Sigma_C3L + self term;
  Sigma_infty = Hartree-Fock with the CCSD density matrix (``sigma_infty = "hf"``; it equals the high-frequency
  limit of C3L's Sigma to ~1e-12 in the tests) or a tail fit; occupations from the CCSD density matrix.

Parameters (``c3l`` table; defaults in ``c3l_core.DEFAULTS``)
-------------------------------------------------------------
launcher ("auto")            "auto" | "inprocess" | "subprocess"
python (None)                python of the C3L environment; default env ``COQUI_C3L_PYTHON``
command_prefix ("")          prepended to the subprocess command, e.g. "srun -n1 -c8 --gpus=1 --exact"
env ({})                     extra environment of the subprocess, e.g. {JAX_PLATFORMS = "cpu", OMP_NUM_THREADS = 8}
workdir ("c3l_work")         problem / result / log / diagnostics files
bath_modes_per_branch (2 d)  occupied modes (= empty modes) per block of size d
bath_max_modes_per_branch    with bath_fit_tol: increase the modes up to this number
bath_fit_tol (None)          target max |Delta_fit - Delta| (Ha) of the adaptive mode count
bath_occupation ("ground_state")  "ground_state" | "mode" (see Model)
bath_gamma (1e-3)            "ground_state": damping scale of the bath dissipators (Ha)
hf_reference ("auto")        "ground_state": "auto" | "restricted" | "unrestricted" (see Model)
uhf_moment (1.0)             n_up - n_down per impurity orbital of the unrestricted HF seed (number or norb list;
                             the sign picks the doublet member)
uhf_min_moment (0.5)         "auto": smallest unrestricted moment accepted as a local moment (else "mode")
spin_average ("auto")        paramagnetic projection of the results: "auto" (unrestricted reference and spin-symmetric
                             input, i.e. a paramagnetic loop) | true | false
bath_gamma_min (1e-3)        "mode": damping floor (Ha). Small floors fit gapped baths better but make CCSD harder.
bath_e_max (mesh w_max)      bound on |e_l| (Ha)
bath_n_starts (8), bath_seed (0), bath_max_nfev (4000), bath_weight_floor (1e-3)   least-squares controls
bath_low_freq (0.2)          |w_n| (Ha) below which the low-frequency fit error is reported
bath_complex ("auto")        complex couplings: "auto" | true | false
interaction ("density_density")  "density_density" | "full"
static_u ("u0")              "u0" | "vloc"
platform ("cpu")             "cpu" | "gpu" (JAX solvers) | "numpy" (C3L reference kernels)
rank ("S13")                 response space "S13" | "S135"
spin_mode ("auto")           "auto" (spin if h0, Delta are spin symmetric within spin_tol and the reference is
                             restricted) | "spin" | "charge". Spin mode solves spin up and symmetrizes the input;
                             charge mode (spin-polarized input or unrestricted reference) fails in C3L for an exactly
                             spin-degenerate problem with a restricted reference (degenerate normal modes)
spin_tol (1e-8)
hf_guess ("auto")            start of the HF: "auto"/"lattice" (local occupations of the lattice G),
                             "noninteracting", "half", or 2 norb occupations (order 2 o + s); the runner falls back
                             to the noninteracting and half-filled starts
hf_damping (0.3), hf_max_iter (4000), hf_tol (1e-9)
newton_tol (1e-10), newton_max (60), gmres_restart (320), gmres_cycles (8)    CCSD Newton-Krylov
homotopy ([1.0])             frozen-reference interaction ramp, e.g. [0.2, 0.4, 0.6, 0.8, 1.0] (spin mode)
krylov_max (20000)           Arnoldi dimension = min(response dimension, krylov_max)
arnoldi_tol (1e-10), arnoldi_accept (1e-6)   fail when the largest Arnoldi residual exceeds arnoldi_accept
sigma_infty ("hf")           "hf" | "tail"
warm_start (false)           start CCSD from the previous solve's amplitudes of the same impurity
allow_zero_pi (false)        accept a bosonic self-consistency that would consume the (zero) impurity Pi
"""

from .c3l_solver import solve_c3l_imp
from . import c3l_core

__all__ = ["solve_c3l_imp", "c3l_core"]
