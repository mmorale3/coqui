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
Tests of the atomic (Hubbard-I) seed, ``init_imp_results = "atomic"`` (coqui.dmft.atomic_seed, scf_driver).

Two tiers:

  * **atom tier** (``triqs.atom_diag`` + numpy): ``atomic_seed.py`` is loaded by file path, no coqui import.
    One orbital at half filling: Sigma_at = U/2 + U^2 / (4 iw) for any level, gap U, mu_at at the gap centre, the
    one-body self term of the retarded interaction; two-orbital Kanamori: ground-multiplet degeneracy, gap and mu_at
    of the full and the density-density interaction at N = 2 and N = 1.
  * **driver tier** (coqui.dmft + IAFT): the seed built by the driver's ``_atomic_seed_results`` on the h0 of a
    "dc" Weiss field, finished by ``_finish_atomic_seed``, embedded with ``embed_impurities`` in a model lattice (Dyson
    k-sum with a chemical-potential search, the operation dmft_embed performs): the first G_loc and the Delta of the
    next Weiss field are gapped with the seed and metallic with the "dc" start.

RUN (TRIQS host, from the install tree; MPI-initialising environments need mpirun -np 1):

    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python3 -m pytest -v src/python/dmft/tests/test_mott_seed.py
"""

import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("triqs.atom_diag", reason="the atomic seed needs triqs.atom_diag")


def _load_atomic_seed():
    path = pathlib.Path(__file__).resolve().parents[1] / "atomic_seed.py"
    spec = importlib.util.spec_from_file_location("_atomic_seed_standalone", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


aseed = _load_atomic_seed()

GF1 = [('up', 1), ('down', 1)]


def _iw(beta, n_max=200):
    n = np.arange(-n_max, n_max)
    return 1j * (2 * n + 1) * np.pi / beta


def _kanamori(n, U, J):
    """Kanamori tensor in the CoQui product basis W[i,j,k,l] (H = 1/2 sum W c^dag_j c^dag_k c_l c_i):
    W[a,a,a,a] = U, W[a,a,b,b] = U - 2J, W[a,b,a,b] = W[a,b,b,a] = J (a != b)."""
    W = np.zeros((n,) * 4)
    for a in range(n):
        W[a, a, a, a] = U
        for b in range(n):
            if a != b:
                W[a, a, b, b] = U - 2 * J
                W[a, b, a, b] = J
                W[a, b, b, a] = J
    return W


# --------------------------------------------------------------------------------------------------- atom tier

@pytest.mark.parametrize("eps", [0.0, -0.15, 0.07])
def test_one_orbital_half_filling_hubbard_i(eps):
    """Sigma_at(iw) = iw + mu_at - eps - G_at^-1 = U/2 + U^2 / (4 iw), whatever the level eps; mu_at = eps + U/2."""
    U, beta = 0.3, 2000.0
    W = _kanamori(1, U, 0.0)
    h0 = eps * np.ones((2, 1, 1))
    seed = aseed.AtomicSeed(h0, W, GF1, beta, filling=1)
    iw = _iw(beta)
    assert seed.filling == 1
    assert seed.degeneracy == 2
    assert abs(seed.gap - U) < 1e-12
    assert abs(seed.mu_at - (eps + U / 2)) < 1e-12
    assert np.allclose(seed.occupations, 0.5, atol=1e-12)
    ref = U / 2 + U ** 2 / (4 * iw)
    assert np.allclose(seed.sigma_at(iw)[:, 0, 0, 0], ref, atol=1e-10)
    assert np.allclose(seed.sigma_at(iw)[:, 1, 0, 0], ref, atol=1e-10)
    # embedded seed = Sigma_at - mu_at: static part U/2 - mu_at = -eps, dynamic part U^2 / (4 iw)
    G, S = seed.evaluate(iw)
    assert np.allclose(seed.sigma_infty[:, 0, 0], -eps, atol=1e-12)
    assert np.allclose(S[:, 0, 0, 0], U ** 2 / (4 * iw), atol=1e-10)
    # the seed on top of the level eps gives back G_at (gap centred at iw = 0)
    G_back = 1.0 / (iw - eps - seed.sigma_infty[0, 0, 0] - S[:, 0, 0, 0])
    assert np.allclose(G_back, iw / (iw ** 2 - U ** 2 / 4), atol=1e-10)
    assert np.allclose(G[:, 0, 0, 0], G_back, atol=1e-10)


def test_one_orbital_filling_from_density_and_self_term():
    """filling = round(density); the retarded part D(0) adds h_self = D(0)/2 to the level (static Sigma_at)."""
    U, beta, D0 = 0.3, 2000.0, -0.05
    W = _kanamori(1, U, 0.0)                     # U(0) = V + D(0) = U
    u0 = _kanamori(1, D0, 0.0)
    seed = aseed.AtomicSeed(np.zeros((2, 1, 1)), W, GF1, beta, density=1.3, u0_pb=u0)
    iw = _iw(beta)
    assert seed.filling == 1
    assert abs(seed.mu_at - (U / 2 + D0 / 2)) < 1e-12
    assert np.allclose(seed.sigma_at(iw)[:, 0, 0, 0], U / 2 + D0 / 2 + U ** 2 / (4 * iw), atol=1e-10)
    with pytest.raises(ValueError):
        aseed.AtomicSeed(np.zeros((2, 1, 1)), W, GF1, beta, filling=2)       # no charge gap at a full shell


def test_seed_is_causal_and_hermitian():
    U, J, beta = 0.25, 0.03, 500.0
    W = _kanamori(3, U, J)
    h0 = np.zeros((2, 3, 3))
    h0[:] = np.diag([-0.02, 0.0, 0.01])
    seed = aseed.AtomicSeed(h0, W, [('up', 3), ('down', 3)], beta, filling=1, interaction='full')
    iw = _iw(beta)
    _, S = seed.evaluate(iw)
    nw = len(iw)
    assert np.allclose(S[nw // 2:][::-1], np.conj(np.swapaxes(S[:nw // 2], -1, -2)), atol=1e-10)
    assert np.all(np.einsum('wsaa->wsa', S[nw // 2:]).imag <= 1e-12)
    assert np.allclose(seed.sigma_infty, seed.sigma_infty.transpose(0, 2, 1), atol=1e-12)


@pytest.mark.parametrize("interaction, deg2", [("full", 3), ("density_density", 2)])
def test_two_orbital_kanamori_degeneracy_gap_filling(interaction, deg2):
    """N = 2 in two orbitals: Kanamori triplet (3, full) or the two same-spin states (2, density-density) at U - 3J;
    E(3) = 3U - 5J, E(1) = 0 -> gap U + J, mu_at = (3U - 5J)/2. N = 1: four states, gap U - 3J."""
    U, J, beta = 0.2, 0.03, 2000.0
    W = _kanamori(2, U, J)
    gf = [('up_0', 1), ('up_1', 1), ('down_0', 1), ('down_1', 1)]
    seed = aseed.AtomicSeed(np.zeros((2, 2, 2)), W, gf, beta, filling=2, interaction=interaction)
    assert abs(seed.E_N[2] - (U - 3 * J)) < 1e-12
    assert abs(seed.E_N[3] - (3 * U - 5 * J)) < 1e-12
    assert seed.degeneracy == deg2
    assert abs(seed.gap - (U + J)) < 1e-12
    assert abs(seed.mu_at - (3 * U - 5 * J) / 2) < 1e-12
    assert np.allclose(seed.occupations, 0.5, atol=1e-10)
    s1 = aseed.AtomicSeed(np.zeros((2, 2, 2)), W, gf, beta, filling=1, interaction=interaction)
    assert s1.degeneracy == 4
    assert abs(s1.gap - (U - 3 * J)) < 1e-12
    assert np.allclose(s1.occupations, 0.25, atol=1e-10)
    # crystal field at N = 1: the electron sits in the lower orbital, spin doublet
    h_cf = np.zeros((2, 2, 2))
    h_cf[:, 0, 0], h_cf[:, 1, 1] = -0.05, 0.05
    s3 = aseed.AtomicSeed(h_cf, W, gf, beta, filling=1, interaction=interaction)
    assert s3.degeneracy == 2
    assert np.allclose(s3.occupations, [[0.5, 0.0], [0.5, 0.0]], atol=1e-10)
    # E(1) = -0.05; E(2) = min(doubly occupied lower orbital, same-spin pair at U - 3J), pair hopping J mixes the two
    # doubly occupied states (full only)
    e_dbl = U - 0.1 if interaction == "density_density" else U - np.sqrt(0.1 ** 2 + J ** 2)
    assert abs(s3.gap - (min(e_dbl, U - 3 * J) + 0.1)) < 1e-12
    # gf_struct with one block per spin: same atom
    s2 = aseed.AtomicSeed(np.zeros((2, 2, 2)), W, [('up', 2), ('down', 2)], beta, filling=2, interaction=interaction)
    iw = _iw(beta, 20)
    assert np.allclose(s2.evaluate(iw)[1], seed.evaluate(iw)[1], atol=1e-10)


def test_kanamori_tensor_matches_the_coqui_convention():
    """The test tensor is the one CoQui's hubbard_kanamori_coulomb reads as (U, U', J, J)."""
    weiss = pytest.importorskip("coqui.dmft.weiss")
    U, J = 0.2, 0.03
    Ub, Up, Js, Jp = weiss.hubbard_kanamori_coulomb(_kanamori(3, U, J))
    assert np.allclose([Ub, Up, Js, Jp], [U, U - 2 * J, J, J])


# ------------------------------------------------------------------------------------------------- driver tier

class _Identity1e:
    """Stand-in for the modest embedding of one impurity covering the whole (model) orbital space."""

    def __init__(self, gf_struct):
        self.imp_block_structure = [gf_struct]
        self.n_impurities = 1

    def embed(self, per_impurity):
        from coqui.dmft.triqs_utils import blk_arr_to_arr
        a = blk_arr_to_arr(per_impurity[0], self.imp_block_structure[0])
        return [a[..., s, :, :] for s in range(a.shape[-3])]


class _Identity2e(_Identity1e):
    def embed(self, per_impurity):
        return [np.asarray(per_impurity[0][0])]


class _State:
    def __init__(self, iaft):
        self.iaft = iaft


def _lattice(norb, nk=24):
    """Degenerate orbitals on a 2D square lattice, hopping t = 0.01 Ha (bandwidth 8t = 0.08 Ha)."""
    k = 2 * np.pi * np.arange(nk) / nk
    e = -2 * 0.01 * (np.cos(k)[:, None] + np.cos(k)[None, :])
    return np.repeat(e.reshape(-1, 1), norb, axis=1)          # (nk^2, norb), orbital-diagonal


def _dyson_loc(iaft, eps_k, sig_w, n_target):
    """Local G (nw, 2, n, n) of [iw + mu - eps_k - Sigma(iw)]^-1 (Sigma local, (nw, 2, n, n)), mu by bisection on
    the electron count per site; returns (G_w, mu)."""
    iw = 1j * iaft.wn_mesh('f') * np.pi / iaft.beta
    n = eps_k.shape[1]

    def gloc(mu):
        g = np.zeros(sig_w.shape, dtype=complex)
        for s in range(2):
            for a in range(n):        # orbital-diagonal model and seed
                z = iw + mu - sig_w[:, s, a, a]
                g[:, s, a, a] = np.mean(1.0 / (z[:, None] - eps_k[None, :, a]), axis=1)
        return g

    def count(mu):
        g = gloc(mu)
        dm = -iaft.tau_interpolate(iaft.w_to_tau(g, 'f'), iaft.beta, 'f')[0]
        return float(np.einsum('saa->', dm).real)

    lo, hi = -1.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if count(mid) > n_target:
            hi = mid
        else:
            lo = mid
    mu = 0.5 * (lo + hi)
    return gloc(mu), mu


def _a0(iaft, g_w):
    """-beta/pi G(beta/2), orbital average (spectral weight at the Fermi level)."""
    gb2 = -iaft.tau_interpolate(iaft.w_to_tau(g_w, 'f'), iaft.beta / 2, 'f')[0]
    return float(np.mean((iaft.beta / np.pi) * np.einsum('saa->sa', gb2).real))


@pytest.mark.parametrize("norb, n_target, U, J", [(1, 1, 0.12, 0.0), (2, 1, 0.2, 0.02)])
def test_first_gloc_and_delta_gapped_with_atomic_metallic_with_dc(norb, n_target, U, J):
    pytest.importorskip("coqui")
    pytest.importorskip("triqs_modest")
    import coqui.dmft as coqui_dmft
    from coqui.dmft import scf_driver
    from coqui.dmft.weiss import (eval_hf_dc, compute_weiss_fermion_w, extract_h0_and_delta, embed_impurities)
    from coqui.utils.imag_axes_ft import IAFT
    from triqs.gfs import MeshDLRImFreq

    beta = 2000.0
    iaft = IAFT(beta=beta, wmax=2.0, prec="high", basis="ir", verbose=False)
    gf = [('up', norb), ('down', norb)]
    eps_k = _lattice(norb)
    W = _kanamori(norb, U, J)
    nw = len(iaft.wn_mesh('f'))
    zero = np.zeros((nw, 2, norb, norb), dtype=complex)

    # "dc" start: the metallic lattice (no impurity correction), static DC = Hartree-Fock of its local density
    G0loc, mu0 = _dyson_loc(iaft, eps_k, zero, n_target)
    dm = -iaft.tau_interpolate(iaft.w_to_tau(G0loc, 'f'), beta, 'f')[0]
    vhf_dc = eval_hf_dc(dm, W, W)
    g_weiss = compute_weiss_fermion_w(G0loc, vhf_dc, zero)
    h0, delta_dc = extract_h0_and_delta(g_weiss, iaft)

    # the driver's seed on that h0
    mesh_f = MeshDLRImFreq(beta=beta, statistic='Fermion', w_max=2.0, eps=1e-10, symmetrize=True)
    mesh_b = MeshDLRImFreq(beta=beta, statistic='Boson', w_max=2.0, eps=1e-10, symmetrize=True)
    Res = {'gf_struct': gf, 'iw_mesh_f': mesh_f, 'iw_mesh_b': mesh_b}
    Input = {'h0': h0, 'density': float(np.einsum('saa->', dm).real)}
    u0 = np.zeros((1, norb, norb, norb, norb))
    Res.update(scf_driver._atomic_seed_results(None, _State(iaft), Input, Res,
                                               {'solver': 'ctseg', 'init_imp_results': 'atomic'}, W, u0, None, 0))
    assert Res['atomic_seed']['filling'] == n_target
    # mu_imp of the seed = mu_at (start of the next ebimp mu search, scf_driver._mu_imp_start)
    assert Res['mu_imp'] == Res['atomic_seed']['mu_at'] and scf_driver._mu_imp_start(Res) == Res['mu_imp']
    # the static DC of the seed pass (dynamic DC zero in this static model)
    Res['Sigma_infty_dc'] = coqui_dmft.arr_to_blk_arr(vhf_dc, gf)
    Res['Sigma_iw_dc_data'] = coqui_dmft.arr_to_blk_arr(zero, gf)
    Res['Pi_iw_dc_data'] = [np.zeros((5, norb, norb), dtype=complex)]
    scf_driver._finish_atomic_seed(Res, False, 0)
    assert np.allclose(Res['Pi_iw_data'][0], Res['Pi_iw_dc_data'][0])

    # embedding (what dmft_embed adds to the lattice): (Sigma_infty - Sigma_infty_dc) + (Sigma_iw - Sigma_iw_dc)
    sig_w, hf, _ = embed_impurities(_Identity1e(gf), _Identity2e(gf), [Res], False)
    sig_loc = (sig_w['imp'] - sig_w['dc'])[:, :, 0] + (hf['imp'] - hf['dc'])[:, 0][None]
    Gseed, mu_seed = _dyson_loc(iaft, eps_k, sig_loc, n_target)

    a0_dc, a0_seed = _a0(iaft, G0loc), _a0(iaft, Gseed)
    # the next Weiss field: G0^-1 = G_loc^-1 + Sigma_imp (the seed), and its hybridization
    sig_imp = coqui_dmft.blk_arr_to_arr(Res['Sigma_iw_data'], gf)
    vhf_imp = coqui_dmft.blk_arr_to_arr(Res['Sigma_infty'], gf)
    _, delta_seed = extract_h0_and_delta(compute_weiss_fermion_w(Gseed, vhf_imp, sig_imp), iaft)
    w0 = int(np.where(iaft.wn_mesh('f') == 1)[0][0])          # odd integers n: w = n pi / beta
    im_d_dc = float(-np.mean(np.einsum('saa->sa', delta_dc[w0]).imag))
    im_d_seed = float(-np.mean(np.einsum('saa->sa', delta_seed[w0]).imag))
    print(f"    norb {norb}: A(0) dc {a0_dc:.4f} seed {a0_seed:.2e}; -Im Delta(iw_0) dc {im_d_dc:.4e} seed "
          f"{im_d_seed:.2e}; mu_at {Res['atomic_seed']['mu_at']:.4f}, gap {Res['atomic_seed']['gap']:.4f}")
    dens = -iaft.tau_interpolate(iaft.w_to_tau(Gseed, 'f'), beta, 'f')[0]
    assert abs(float(np.einsum('saa->', dens).real) - n_target) < 1e-3
    assert a0_dc > 1.0                       # metal (states / Hartree at the Fermi level)
    assert a0_seed < 1e-3 * a0_dc            # gapped first G_loc
    assert im_d_dc > 1e-3
    assert im_d_seed < 0.1 * im_d_dc         # gapped first Delta (-Im Delta(iw_0) ~ w_0 in a gap)


def test_init_imp_results_options_are_validated():
    pytest.importorskip("coqui")
    from coqui.dmft.io import _check_init_imp_results
    ok = {'init_imp_results': 'Atomic', 'init_atomic': {'filling': 1.0, 'interaction': 'full'}}
    _check_init_imp_results(ok, {'outer_loop': 'option1'})
    assert ok['init_imp_results'] == 'atomic' and ok['init_atomic']['filling'] == 1
    for bad in ({'init_imp_results': 'hubbard1'},
                {'init_imp_results': 'dc', 'init_atomic': {'filling': 1}},
                {'init_imp_results': 'atomic', 'init_atomic': {'filling': 1.5}},
                {'init_imp_results': 'atomic', 'init_atomic': {'interaction': 'slater'}},
                {'init_imp_results': 'atomic', 'init_atomic': {'fill': 1}}):
        with pytest.raises(ValueError):
            _check_init_imp_results(bad, {'outer_loop': 'option1'})
    with pytest.raises(ValueError, match="option2"):
        _check_init_imp_results({'init_imp_results': 'atomic'}, {'outer_loop': 'option2'})
