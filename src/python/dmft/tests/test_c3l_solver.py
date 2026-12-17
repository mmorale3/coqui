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
Tests of the C3L impurity-solver adapter (coqui.dmft.c3l) and of its dispatch in the EDMFT driver.

Three tiers:

  * **numpy-only tier**: loads ``dmft/c3l/c3l_core.py`` by file path (bath fit, interaction terms, mean field,
    model assembly, post-processing). Runs anywhere numpy + scipy exist.
  * **coqui tier**: needs ``coqui`` + ``triqs``, but not C3L: parameter parsing, the ``_solver_inner_loop``
    dispatch and the CT-SEG pass-through with mocked solvers, ``_check_h0_offdiag``, and the TRIQS packaging of
    ``solve_c3l_imp`` with a mocked C3L run.
  * **C3L tier**: needs coqui + triqs and C3L, either importable or as an interpreter given by the environment
    variable ``COQUI_C3L_PYTHON``: U = 0 (Sigma = 0, G = G0) and a half-filled single-orbital Anderson model.

RUN COMMANDS
------------
    # everything (TRIQS host; C3L tier only with C3L available)
    COQUI_C3L_PYTHON=/path/to/c3l/venv/bin/python OMP_NUM_THREADS=1 \\
      python3 -m pytest -v src/python/dmft/tests/test_c3l_solver.py

    # numpy-only tier, anywhere
    python3 -m pytest -v src/python/dmft/tests/test_c3l_solver.py -k core
"""

import importlib.util
import os
import pathlib
import types

import numpy as np
import pytest


def _load_core():
    path = pathlib.Path(__file__).resolve().parents[1] / "c3l" / "c3l_core.py"
    spec = importlib.util.spec_from_file_location("_c3l_core_standalone", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = _load_core()


def _canonical(idx, coef):
    """Canonical antisymmetric form {(p<q, r<s): c} of sum c a+_P a+_Q a_S a_R (as C3L's SparseTwoBodyInteraction)."""
    out = {}
    for (P, Q, R, S), c in zip(idx, coef):
        if P == Q or R == S:
            continue
        sign = 1.0
        if P > Q:
            P, Q, sign = Q, P, -sign
        if R > S:
            R, S, sign = S, R, -sign
        out[(P, Q, R, S)] = out.get((P, Q, R, S), 0.0) + sign * c
    return {k: v for k, v in out.items() if abs(v) > 1e-13}


def _wick_energy(idx, coef, gamma):
    """<H2> of a Gaussian state: <a+_P a+_Q a_S a_R> = g[R,P] g[S,Q] - g[S,P] g[R,Q]."""
    g = gamma
    return sum(c * (g[R, P] * g[S, Q] - g[S, P] * g[R, Q]) for (P, Q, R, S), c in zip(idx, coef))


def _semicircle_delta(wn, weight=0.25, half_width=1.0, npts=201):
    eps = np.linspace(-half_width, half_width, npts)
    w = np.sqrt(1.0 - (eps / half_width) ** 2)
    w *= weight / w.sum()
    return (w[None, :] / (1j * wn[:, None] - eps[None, :])).sum(1)


def _grid(beta=100.0):
    n = np.unique(np.r_[np.arange(0, 20), np.geomspace(20, 3000, 25).astype(int)])
    n = np.r_[-n[::-1] - 1, n]
    return (2 * n + 1) * np.pi / beta


# ==========================================================================
# numpy-only tier
# ==========================================================================

def test_core_params_defaults_and_validation():
    p = core.resolve_params({})
    assert p["interaction"] == "density_density" and p["platform"] == "cpu" and p["homotopy"] == [1.0]
    with pytest.raises(ValueError, match="unknown parameter"):
        core.resolve_params({"n_cycles": 10})
    with pytest.raises(ValueError, match="platform"):
        core.resolve_params({"platform": "tpu"})
    with pytest.raises(ValueError, match="homotopy"):
        core.resolve_params({"homotopy": [0.5, 0.2, 1.0]})
    with pytest.raises(ValueError, match="gamma_min"):
        core.resolve_params({"bath_gamma_min": 0.0})
    assert p["bath_occupation"] == "mode"
    with pytest.raises(ValueError, match="bath_occupation"):
        core.resolve_params({"bath_occupation": "thermal"})
    with pytest.raises(ValueError, match="bath_gamma"):
        core.resolve_params({"bath_gamma": -1.0})


def test_core_block_layout_follows_gf_struct_offsets():
    norb, blocks = core.block_layout([("up_0", 2), ("up_1", 1), ("down_0", 2), ("down_1", 1)])
    assert norb == 3
    assert blocks == [(0, (0, 1)), (0, (2,)), (1, (0, 1)), (1, (2,))]
    with pytest.raises(ValueError):
        core.block_layout([("up_0", 2), ("down_0", 1)])


def test_core_hf_potential_is_the_derivative_of_the_wick_energy():
    rng = np.random.default_rng(3)
    norb = 2
    W = rng.normal(size=(norb,) * 4)
    W = W + W.transpose(1, 0, 3, 2) + W.transpose(3, 2, 1, 0) + W.transpose(2, 3, 0, 1)   # pb symmetries
    idx, coef = core.full_terms(W)
    A = rng.normal(size=(2 * norb, 2 * norb)) + 1j * rng.normal(size=(2 * norb, 2 * norb))
    gamma = 0.1 * (A + A.conj().T)
    F = core.hf_potential(idx, coef, gamma)
    h = 1e-6
    for x in range(2 * norb):
        for y in range(2 * norb):
            for phase in (1.0, 1j):
                dg = np.zeros_like(gamma)
                dg[y, x] += h * phase
                num = (_wick_energy(idx, coef, gamma + dg) - _wick_energy(idx, coef, gamma - dg)) / (2 * h)
                # dE = sum F[x,y] dgamma[y,x]
                assert abs(num - F[x, y] * phase) < 1e-6


def test_core_full_tensor_of_a_density_density_interaction_equals_dd_terms():
    rng = np.random.default_rng(5)
    norb = 3
    U = rng.uniform(0.2, 1.0, (norb, norb))
    U = U + U.T
    W = np.zeros((norb,) * 4)
    for a in range(norb):
        for b in range(norb):
            W[a, a, b, b] = U[a, b]                      # pb[a,a,b,b] <-> n_a n_b, no exchange
    Uc = np.zeros((2 * norb, 2 * norb))
    for s1 in (0, 1):
        for s2 in (0, 1):
            Uc[s1 * norb:(s1 + 1) * norb, s2 * norb:(s2 + 1) * norb] = U
    full = _canonical(*core.full_terms(W))
    dd = _canonical(*core.dd_terms(Uc, norb))
    assert full.keys() == dd.keys()
    assert max(abs(full[k] - dd[k]) for k in full) < 1e-12


def test_core_dd_terms_single_orbital_hubbard():
    idx, coef = core.dd_terms(np.array([[0.0, 2.0], [2.0, 0.0]]), 1)
    assert idx.tolist() == [[0, 1, 0, 1]] and np.allclose(coef, [2.0])
    F = core.hf_potential(idx, coef, np.diag([0.3, 0.7]).astype(complex))
    assert np.allclose(np.diag(F), [2.0 * 0.7, 2.0 * 0.3])


def test_core_self_term_reduces_to_half_u_aaaa():
    norb = 2
    u0 = np.zeros((norb,) * 4)
    u0[0, 0, 0, 0], u0[1, 1, 1, 1], u0[0, 0, 1, 1] = -0.4, -0.2, -0.1
    h = core.self_term_full(u0)
    assert np.allclose(h[0], np.diag([-0.2, -0.1])) and np.allclose(h[1], h[0])


def test_core_bath_fit_recovers_a_discrete_bath():
    wn = _grid()
    w = wn[wn > 0]
    V = np.array([[0.4, 0.1], [0.2, -0.3], [0.1, 0.5], [0.3, 0.3]])
    E = np.array([-0.5, -0.1, 0.3, 0.8])
    D = sum(np.outer(V[l], V[l])[None] / (1j * w[:, None, None] - E[l] + 1j * 0.02) for l in range(4))
    res = core.fit_block(w, D, 2, 2, gamma_min=0.01, e_max=10.0, n_starts=4)
    fit = core.pole_delta(1j * w, res["e"], res["gamma"], res["v"])
    assert np.abs(fit - D).max() < 1e-4
    assert np.all(res["e"][res["branch"] < 0] <= 0) and np.all(res["e"][res["branch"] > 0] >= 0)
    assert res["gamma"].min() >= 0.01 - 1e-12


def test_core_bath_fit_semicircle_improves_with_modes():
    wn = _grid()
    D = _semicircle_delta(wn)
    delta = np.zeros((len(wn), 2, 1, 1), complex)
    delta[:, 0, 0, 0] = delta[:, 1, 0, 0] = D
    errs = []
    for m in (2, 4):
        fits = core.fit_bath(wn, delta, [(0, (0,)), (1, (0,))], spin_list=(0,), gamma_min=1e-3, e_max=10.0,
                             modes_per_branch=m, n_starts=4)
        assert len(fits) == 1 and fits[0]["n_occ"] == m
        errs.append(fits[0]["err_max"])
        assert fits[0]["input_hermiticity"] < 1e-14
    assert errs[1] < errs[0] < 1e-2
    # adaptive mode count stops at the first count below the tolerance
    fits = core.fit_bath(wn, delta, [(0, (0,))], spin_list=(0,), gamma_min=1e-3, e_max=10.0, modes_per_branch=1,
                         max_modes_per_branch=6, fit_tol=errs[1] * 1.5, n_starts=4)
    assert fits[0]["err_max"] <= errs[1] * 1.5 and fits[0]["n_occ"] <= 4


@pytest.mark.parametrize("spin_mode", ["spin", "charge"])
def test_core_model_hybridization_is_the_fitted_bath(spin_mode):
    wn = _grid()
    norb = 2
    rng = np.random.default_rng(1)
    fits = []
    for s in ((0,) if spin_mode == "spin" else (0, 1)):
        M = 3
        fits.append({"spin": s, "orbitals": (0, 1), "e": np.array([-0.4, 0.2, 0.7]),
                     "gamma": np.array([0.01, 0.02, 0.03]), "branch": np.array([-1.0, 1.0, 1.0]),
                     "v": rng.normal(size=(M, norb)) * (1.0 + 0.5 * s)})
    h0 = np.array([[[0.1, 0.05], [0.05, -0.2]]] * 2, dtype=complex)
    if spin_mode == "charge":
        h0[1] += 0.03
    E, loss, gain = core.assemble_model(h0, np.zeros_like(h0), fits, norb, spin_mode)
    n_imp = norb if spin_mode == "spin" else 2 * norb
    z = 1j * wn[wn > 0]
    G0 = np.linalg.inv(z[:, None, None] * np.eye(E.shape[0]) - E + 1j * (loss + gain))[:, :n_imp, :n_imp]
    dpm = z[:, None, None] * np.eye(n_imp) - E[:n_imp, :n_imp] - np.linalg.inv(G0)
    for f in fits:
        ref = core.pole_delta(z, f["e"], f["gamma"], f["v"])
        if spin_mode == "spin":
            got = dpm
        else:
            s = f["spin"]
            got = dpm[:, s::2, s::2]
        assert np.abs(got - ref).max() < 1e-12
    # occupied modes carry gain, empty modes loss
    assert np.all(np.diag(gain).real[n_imp:][np.concatenate([f["branch"] for f in fits]) < 0] > 0)


def _quadratic_ness(E, loss, gain):
    """Steady covariance gamma[p, q] = <a+_q a_p> of a quadratic Lindbladian (as c3l.quadratic_ness)."""
    import scipy.linalg
    A = -1j * E - loss - gain
    return scipy.linalg.solve_sylvester(A, A.conj().T, -2.0 * gain)


def _ground_state_density(E, n_imp):
    lam, U = np.linalg.eigh(E)
    Uo = U[:n_imp, lam < 0]
    return Uo @ Uo.conj().T


#: LiH-like gapped impurity problem (Ha): impurity level, discrete bath poles and weights. The impurity-like state
#: (about -0.46 Ha) has half of its bath character on empty poles.
_GAPPED = dict(h=-0.2512, e=np.array([-0.8155, -0.1957, 0.2078, 0.4883, 1.8619, 4.5966]),
               w=np.array([0.01114, 0.00398, 0.05684, 0.05627, 0.08541, 0.08922]))


def _gapped_problem():
    n = np.unique(np.r_[np.arange(0, 30), np.geomspace(30, 2.0e5, 40).astype(int)])
    n = np.r_[-n[::-1] - 1, n]
    beta = 2000.0
    wn = (2 * n + 1) * np.pi / beta
    D = (_GAPPED["w"][None, :] / (1j * wn[:, None] - _GAPPED["e"][None, :])).sum(1)
    delta = np.zeros((len(wn), 2, 1, 1), complex)
    delta[:, 0, 0, 0] = delta[:, 1, 0, 0] = D
    h0 = np.full((2, 1, 1), _GAPPED["h"] + 0j)
    E = np.diag(np.r_[_GAPPED["h"], _GAPPED["e"]]).astype(complex)
    E[0, 1:] = E[1:, 0] = np.sqrt(_GAPPED["w"])
    return beta, wn, h0, delta, E


def test_core_ground_state_dissipators_make_the_ground_state_stationary():
    rng = np.random.default_rng(3)
    for n_imp, nb in ((1, 6), (2, 7)):
        n = n_imp + nb
        X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        E = 0.5 * (X + X.conj().T)
        lam, U = np.linalg.eigh(E)
        P_occ = U[:, lam < 0] @ U[:, lam < 0].conj().T
        for gamma in (1e-3, 0.3):
            loss, gain, info = core.ground_state_dissipators(E, n_imp, gamma, mix=0.0)
            assert np.abs(loss[:n_imp]).max() == 0.0 and np.abs(gain[:, :n_imp]).max() == 0.0   # bath only
            assert np.linalg.eigvalsh(loss).min() > -1e-12 and np.linalg.eigvalsh(gain).min() > -1e-12
            assert info["min_relative_damping"] > 1e-6
            assert np.abs(_quadratic_ness(E, loss, gain) - P_occ).max() < 1e-9
            # default: slightly mixed steady state, occupations strictly inside [0, 1]
            loss, gain, info = core.ground_state_dissipators(E, n_imp, gamma)
            ness = _quadratic_ness(E, loss, gain)
            occ = np.linalg.eigvalsh(ness)
            assert np.abs(ness - P_occ).max() < 1e-4 and occ.min() > 0.0 and occ.max() < 1.0


def test_core_hermitian_fit_recovers_a_discrete_bath():
    beta, wn, h0, delta, E = _gapped_problem()
    fits = core.fit_bath(wn, delta, [(0, (0,)), (1, (0,))], spin_list=(0,), gamma_min=1e-3, e_max=10.0,
                         modes_per_branch=4, n_starts=4, hermitian=True)
    assert fits[0]["err_max"] < 1e-5 and np.all(fits[0]["gamma"] == 0.0)


@pytest.mark.parametrize("modes", [3, 4])
def test_core_gapped_bath_u0_density_is_exact_with_ground_state_occupation(modes):
    """Regression (LiH Part A): U = 0, gapped bath. The "ground_state" bath reproduces the T = 0 density of the
    exact bath; the "mode" construction (gain on e < 0 modes, loss on e > 0 modes) does not, whatever the damping."""
    beta, wn, h0, delta, E = _gapped_problem()
    n_exact = _ground_state_density(E, 1)[0, 0].real
    no_terms = (np.zeros((0, 4), np.int64), np.zeros(0, complex))
    for occupation, gmin in (("ground_state", 1e-3), ("mode", 1e-3), ("mode", 1e-5)):
        params = core.resolve_params({"bath_occupation": occupation, "bath_modes_per_branch": modes,
                                      "bath_gamma_min": gmin, "bath_n_starts": 4})
        prob = core.build_problem(beta=beta, wn=wn, h0=h0, delta=delta, blocks=[(0, (0,)), (1, (0,))],
                                  terms=no_terms, h_self=np.zeros((2, 1, 1)), params=params, e_max=10.0,
                                  log=lambda *a: None)
        n_ness = _quadratic_ness(prob["E"], prob["gamma_loss"], prob["gamma_gain"])[0, 0].real
        if occupation == "ground_state":
            assert abs(n_ness - n_exact) < 1e-4
            assert prob["bath_reference"]["occupations"] == pytest.approx([n_ness, n_ness], abs=1e-5)
        else:
            assert abs(n_ness - n_exact) > 0.2      # the failure this option fixes (0.38 vs 0.82)


def test_core_ground_state_bath_with_hartree_shift():
    """Static U: the discrete-bath HF is self-consistent and its density is the mean-field steady state."""
    beta, wn, h0, delta, E = _gapped_problem()
    U = 0.41
    terms = core.dd_terms(np.array([[0.0, U], [U, 0.0]]), 1)
    params = core.resolve_params({"bath_occupation": "ground_state", "bath_modes_per_branch": 3, "bath_n_starts": 4})
    prob = core.build_problem(beta=beta, wn=wn, h0=h0, delta=delta, blocks=[(0, (0,)), (1, (0,))], terms=terms,
                              h_self=np.zeros((2, 1, 1)), params=params, e_max=10.0, log=lambda *a: None)
    n_hf = prob["bath_reference"]["occupations"][0]
    E_hf = prob["E"].copy()
    E_hf[0, 0] += U * n_hf
    n_ness = _quadratic_ness(E_hf, prob["gamma_loss"], prob["gamma_gain"])[0, 0].real
    assert abs(n_ness - n_hf) < 1e-5
    assert abs(_ground_state_density(E_hf, 1)[0, 0].real - n_hf) < 1e-8
    assert 0.3 < n_hf < 0.8


def test_core_postprocess_without_self_energy_returns_g0():
    wn = _grid()
    norb = 1
    D = _semicircle_delta(wn)
    delta = np.zeros((len(wn), 2, 1, 1), complex)
    delta[:, 0, 0, 0] = delta[:, 1, 0, 0] = D
    prob = {"norb": 1, "wn": wn, "h0": np.full((2, 1, 1), 0.1 + 0j), "h_self": np.zeros((2, 1, 1), complex),
            "delta": delta, "spin_mode": "spin", "terms_idx": np.zeros((0, 4), int), "terms_coef": np.zeros(0, complex)}
    G0 = 1.0 / (1j * wn - 0.1 - D)
    raw = {"self_energy": np.zeros((len(wn), 1, 1), complex), "green": G0[:, None, None],
           "hybridization": D[:, None, None], "cov_imp": np.diag([0.4, 0.4]).astype(complex)}
    res = core.postprocess(prob, raw)
    assert np.abs(res["G"][:, 0, 0, 0] - G0).max() < 1e-14
    assert np.abs(res["Sigma_dyn"]).max() == 0.0 and np.abs(res["Sigma_infty"]).max() == 0.0
    assert np.allclose(res["occupations"], 0.4)


def test_core_tail_constant():
    wn = _grid()
    X = (0.3 + 0.2 / (1j * wn) + 0.05 / (1j * wn) ** 2)[:, None, None]
    assert abs(core.tail_constant(wn, X)[0, 0] - 0.3) < 1e-8


# ==========================================================================
# coqui tier (coqui + triqs, C3L mocked)
# ==========================================================================

def _need_coqui():
    pytest.importorskip("triqs", reason="coqui.dmft needs triqs")
    pytest.importorskip("coqui", reason="needs the coqui python package")
    import coqui.dmft  # noqa: F401
    if not getattr(coqui.dmft, "_TRIQS_AVAILABLE", False):
        pytest.skip("coqui.dmft not importable")


def _triqs_problem(beta=100.0, wmax=5.0, eps_dlr=1e-10, h0_val=0.1, U=0.0, norb=1):
    """TRIQS containers of a single-orbital (or norb identical orbitals) impurity: the CT-SEG inputs."""
    from triqs.gfs import MeshDLRImFreq, BlockGf, Block2Gf, Gf
    from coqui.dmft.triqs_utils import h0_operator, h_int_density_density
    gf_struct = [("up_0", norb), ("down_0", norb)]
    mesh_f = MeshDLRImFreq(beta=beta, statistic="Fermion", w_max=wmax, eps=eps_dlr, symmetrize=True)
    mesh_b = MeshDLRImFreq(beta=beta, statistic="Boson", w_max=wmax, eps=eps_dlr, symmetrize=True)
    wn = np.array([(2 * iw.index + 1) * np.pi / beta for iw in mesh_f])
    D = _semicircle_delta(wn)
    delta = BlockGf(mesh=mesh_f, gf_struct=gf_struct)
    for name, _ in gf_struct:
        delta[name].data[:] = D[:, None, None] * np.eye(norb)[None]
    h0_sab = np.array([np.eye(norb) * h0_val] * 2)
    h0 = h0_operator(h0_sab, gf_struct)
    V = np.zeros((norb,) * 4)
    for a in range(norb):
        V[a, a, a, a] = U
    h_int = h_int_density_density(V, gf_struct)
    names = [n for n, _ in gf_struct]
    blocks = [[Gf(mesh=mesh_b, target_shape=(norb, norb)) for _ in names] for _ in names]
    for row in blocks:
        for g in row:
            g.zero()
    u_weiss = Block2Gf(names, names, blocks)
    return dict(delta=delta, h0=h0, h_int=h_int, u_weiss=u_weiss, wn=wn, D=D, gf_struct=gf_struct,
                h0_sab=h0_sab, V=V, beta=beta)


def test_coqui_normalize_solver_params_needs_no_cycle_keys_for_c3l():
    _need_coqui()
    from coqui.dmft.io import _normalize_solver_params_list
    c3l_block = {"solver": "c3l", "c3l": {"platform": "cpu"}, "retardation": "static_u_zb"}
    ctseg_block = {"n_cycles": 4000, "n_warmup_cycles": 100, "length_cycle": 10}
    out = _normalize_solver_params_list([c3l_block, ctseg_block], 4)
    assert out[0] == c3l_block and out[0] is not c3l_block
    assert out[1] == {"n_cycles": 1000, "n_warmup_cycles": 100, "length_cycle": 10}


def test_coqui_impurity_solver_key_is_validated():
    _need_coqui()
    from coqui.dmft.io import _check_impurity_solver
    lq = {"lattice_solver": "lqsgw", "lqsgw": {"u_mode": "fixed"}}
    _check_impurity_solver({"solver": "c3l"}, lq, "gw_edmft")
    p = {"solver": "CTSEG"}
    _check_impurity_solver(p, {"lattice_solver": "gw"}, "gw_edmft")
    assert p["solver"] == "ctseg"
    with pytest.raises(ValueError, match="solver must be one of"):
        _check_impurity_solver({"solver": "cthyb"}, lq, "gw_edmft")
    with pytest.raises(ValueError, match="Pi_imp = 0"):
        _check_impurity_solver({"solver": "c3l"}, {"lattice_solver": "gw"}, "gw_edmft")
    with pytest.raises(ValueError, match="Pi_imp = 0"):
        _check_impurity_solver({"solver": "c3l"}, {"lattice_solver": "lqsgw", "lqsgw": {"u_mode": "edmft"}},
                               "gw_edmft")
    _check_impurity_solver({"solver": "c3l", "c3l": {"allow_zero_pi": True}}, {"lattice_solver": "gw"}, "rpa")
    with pytest.raises(ValueError, match="chemical_potential"):
        _check_impurity_solver({"solver": "c3l", "chemical_potential": {}}, lq, "gw_edmft")


def test_coqui_convert_params_accepts_a_c3l_block_without_cycle_keys(tmp_path):
    _need_coqui()
    from coqui.dmft.io import convert_gw_edmft_params
    (tmp_path / "c3lprobe.mbpt.h5").touch()
    params = {"niter": 2, "prefix": "c3lprobe", "outdir": str(tmp_path), "screen_type": "rpa",
              "edmft": {"impurity": {"solver": "c3l", "c3l": {"allow_zero_pi": True, "bath_modes_per_branch": 3}}}}
    out = convert_gw_edmft_params(params)
    assert out["impurity"]["solver"] == [{"solver": "c3l", "c3l": {"allow_zero_pi": True,
                                                                   "bath_modes_per_branch": 3}}]


def _fake_results(norb=1):
    return {"orbital_occupations": {"up_0": np.full(norb, 0.4), "down_0": np.full(norb, 0.4)},
            "G_iw": None, "Sigma_iw": None, "Pi_iw": None, "W_iw": None, "Chi_iw": None,
            "Sigma_infty": [np.zeros((norb, norb))] * 2, "average_order": 0.0, "average_sign": 1.0}


def test_coqui_solver_inner_loop_dispatches_to_c3l(monkeypatch):
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    calls = {}

    def fake_c3l(delta_iw, h0, u_weiss_iw, h_int, *, c3l_inputs=None, **params):
        calls["c3l"] = (delta_iw, c3l_inputs, params)
        return _fake_results()

    def fake_ctseg(*args, **kwargs):
        raise AssertionError("CT-SEG must not be called for solver = c3l")

    monkeypatch.setattr(sd.coqui_dmft, "c3l", types.SimpleNamespace(solve_c3l_imp=fake_c3l))
    monkeypatch.setattr(sd.coqui_dmft, "ctseg", types.SimpleNamespace(solve_dynamic_imp=fake_ctseg))
    params = {"solver": "c3l", "c3l": {"platform": "cpu"}, "h0_offdiag_max": 1e-3, "degenerate_blk_thresh": 1e-4,
              "retardation": "static_u_zb", "static_u_source": "u0", "causal_projection": None}
    inputs = {"name": "imp0"}
    res = sd._solver_inner_loop(None, "h0", "delta", "u", "hint", 0.8, c3l_inputs=inputs, **params)
    delta, got_inputs, got = calls["c3l"]
    assert delta == "delta" and got_inputs is inputs
    assert got == {"c3l": {"platform": "cpu"}}
    assert res["mu_imp"] == 0.0 and abs(res["density"] - 0.8) < 1e-14
    with pytest.raises(ValueError, match="chemical-potential"):
        sd._solver_inner_loop(None, "h0", "delta", "u", "hint", 0.8, solver="c3l", chemical_potential={})


@pytest.mark.parametrize("explicit", [False, True])
def test_coqui_solver_inner_loop_ctseg_path_is_unchanged(monkeypatch, explicit):
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    calls = {}

    def fake_ctseg(delta_iw, h0, u_weiss_iw, h_int, **params):
        calls["ctseg"] = params
        return _fake_results()

    monkeypatch.setattr(sd.coqui_dmft, "ctseg", types.SimpleNamespace(solve_dynamic_imp=fake_ctseg))
    monkeypatch.setattr(sd.coqui_dmft, "c3l", types.SimpleNamespace(
        solve_c3l_imp=lambda *a, **k: (_ for _ in ()).throw(AssertionError("C3L called"))))
    params = {"n_cycles": 1000, "n_warmup_cycles": 10, "length_cycle": 5, "n_tau": 1001, "h0_offdiag_max": 1e-3}
    if explicit:
        params["solver"] = "ctseg"
    sd._solver_inner_loop(None, "h0", "delta", "u", "hint", 0.8, **params)
    assert calls["ctseg"] == {"n_cycles": 1000, "n_warmup_cycles": 10, "length_cycle": 5, "n_tau": 1001}
    assert sd._c3l_inputs(params, 1, 2, 3, 0) is None


def test_coqui_check_h0_offdiag_does_not_stop_c3l():
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    gf_struct = [("up_0", 2), ("down_0", 2)]
    h0 = np.array([[[0.0, 0.1], [0.1, 0.2]]] * 2)
    with pytest.raises(RuntimeError, match="off-diagonal"):
        sd._check_h0_offdiag(h0, gf_struct, {}, "imp")
    assert sd._check_h0_offdiag(h0, gf_struct, {"solver": "c3l"}, "imp") is None


def test_coqui_solve_c3l_imp_packs_ctseg_containers(monkeypatch, tmp_path):
    """TRIQS side of solve_c3l_imp with a mocked C3L run that returns the PM noninteracting answer."""
    _need_coqui()
    from triqs.gfs import BlockGf, Gf
    import coqui.dmft.c3l.c3l_solver as cs
    P = _triqs_problem(U=0.0)

    def fake_run(prob, params, tag, workdir, amplitudes):
        n_imp = int(prob["norb"])
        E, loss, gain = prob["E"], prob["gamma_loss"], prob["gamma_gain"]
        z = 1j * np.abs(prob["wn"])
        G0 = np.linalg.inv(z[:, None, None] * np.eye(E.shape[0]) - E + 1j * (loss + gain))[:, :n_imp, :n_imp]
        neg = prob["wn"] < 0
        G0[neg] = G0[neg].conj().transpose(0, 2, 1)
        hyb = 1j * prob["wn"][:, None, None] * np.eye(n_imp) - E[:n_imp, :n_imp] - np.linalg.inv(G0)
        raw = {"green": G0, "self_energy": np.zeros_like(G0), "noninteracting": G0, "hybridization": hyb,
               "one_body": E[:n_imp, :n_imp], "cov_imp": np.diag([0.45] * (2 * n_imp)).astype(complex)}
        return raw, {"launcher": "mock"}

    monkeypatch.setattr(cs, "_run", fake_run)
    res = cs.solve_c3l_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], c3l_inputs={"name": "mock"},
                           c3l={"workdir": str(tmp_path), "bath_modes_per_branch": 3, "bath_n_starts": 2},
                           degenerate_blk=None)
    for key in ("Sigma_infty", "G_iw", "Sigma_iw", "Pi_iw", "W_iw", "Chi_iw", "orbital_occupations",
                "average_order", "average_sign"):
        assert key in res
    assert isinstance(res["G_iw"], BlockGf) and isinstance(res["Sigma_iw"], BlockGf) and isinstance(res["Pi_iw"], Gf)
    assert [iw.index for iw in res["G_iw"].mesh] == [iw.index for iw in P["delta"].mesh]
    assert [iw.index for iw in res["Pi_iw"].mesh] == [iw.index for iw in next(iter(P["u_weiss"]))[1].mesh]
    assert res["Pi_iw"].target_shape == (1, 1) and np.abs(res["Pi_iw"].data).max() == 0.0
    assert res["average_sign"] == 1.0 and res["average_order"] == 0.0
    G0 = 1.0 / (1j * P["wn"] - 0.1 - P["D"])
    for name, _ in P["gf_struct"]:
        assert np.abs(res["G_iw"][name].data[:, 0, 0] - G0).max() < 1e-13
        assert np.abs(res["Sigma_iw"][name].data).max() < 1e-14
        assert np.allclose(res["orbital_occupations"][name], 0.45)
    assert (tmp_path / "mock_000.diagnostics.json").exists()


def test_coqui_c3l_dd_interaction_matches_the_ctseg_h_int():
    """The density-density interaction read back from the TRIQS h_int / D0 containers."""
    _need_coqui()
    import coqui.dmft.c3l.c3l_solver as cs
    from triqs.gfs import Block2Gf
    norb = 2
    P = _triqs_problem(U=0.0, norb=norb)
    from coqui.dmft.triqs_utils import h_int_density_density
    V = np.zeros((norb,) * 4)
    V[0, 0, 0, 0], V[1, 1, 1, 1], V[0, 0, 1, 1], V[1, 1, 0, 0] = 0.5, 0.4, 0.3, 0.3
    V[0, 1, 1, 0] = V[1, 0, 0, 1] = V[0, 1, 0, 1] = V[1, 0, 1, 0] = 0.05   # exchange = pair hopping (real orbitals)
    h_int = h_int_density_density(V, P["gf_struct"])
    u = P["u_weiss"]
    for _, g in u:
        g.data[:] = 0.0
        i0 = [iw.index for iw in g.mesh].index(0)
        g.data[i0] = -0.1 * np.ones((norb, norb))
    norb_, blocks = core.block_layout(P["gf_struct"])
    (idx, coef), h_self, diag, d_ret = cs._dd_interaction(h_int, u, P["gf_struct"], norb, blocks, "u0")
    terms = _canonical(idx, coef)
    up = lambda o: 2 * o
    dn = lambda o: 2 * o + 1
    assert abs(terms[(up(0), dn(0), up(0), dn(0))] - (0.5 - 0.1)) < 1e-12
    assert abs(terms[(up(0), dn(1), up(0), dn(1))] - (0.3 - 0.1)) < 1e-12
    assert abs(terms[(up(0), up(1), up(0), up(1))] - (0.3 - 0.05 - 0.1)) < 1e-12
    assert np.allclose(h_self[:, 0, 0], -0.05) and np.allclose(h_self[:, 1, 1], -0.05)
    (idx2, coef2), h_self2, _, _ = cs._dd_interaction(h_int, u, P["gf_struct"], norb, blocks, "vloc")
    assert abs(_canonical(idx2, coef2)[(up(0), dn(0), up(0), dn(0))] - 0.5) < 1e-12
    assert np.abs(h_self2).max() == 0.0


# ==========================================================================
# C3L tier (coqui + triqs + C3L)
# ==========================================================================

def _c3l_params(tmp_path, **extra):
    if importlib.util.find_spec("c3l") is None and not os.environ.get("COQUI_C3L_PYTHON"):
        pytest.skip("C3L is neither importable nor given by COQUI_C3L_PYTHON")
    p = {"workdir": str(tmp_path), "env": {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "4"}, "platform": "cpu",
         "bath_modes_per_branch": 3, "bath_gamma_min": 1e-2}
    p.update(extra)
    return p


def test_c3l_u0_single_orbital_gives_g0(tmp_path):
    _need_coqui()
    import json
    P = _triqs_problem(U=0.0)
    from coqui.dmft.c3l import solve_c3l_imp
    res = solve_c3l_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], c3l_inputs={"name": "u0"},
                        c3l=_c3l_params(tmp_path))
    G0 = 1.0 / (1j * P["wn"] - 0.1 - P["D"])
    diag = json.loads(res["c3l_diagnostics"])
    print("\n[C3L U=0] diagnostics:", {k: diag[k] for k in ("sigma_max_abs", "delta_pm_err_max",
                                                              "g_pm_minus_g_max", "density")})
    for name, _ in P["gf_struct"]:
        assert np.abs(res["Sigma_iw"][name].data).max() < 1e-8
        assert np.abs(res["Sigma_infty"][0]).max() < 1e-8
        assert np.abs(res["G_iw"][name].data[:, 0, 0] - G0).max() < 1e-8
    # the PM Green function itself equals G0 to the accuracy of the bath fit
    fit_err = diag["bath"][0]["err_max"]
    assert diag["delta_pm_err_max"] < 1.01 * fit_err + 1e-12
    assert diag["g_pm_minus_g_max"] < 20.0 * fit_err


def test_c3l_half_filled_anderson_model(tmp_path):
    """U = 1 Ha, h0 = -U/2, semicircle bath: particle-hole symmetry (n = 1/2, Re G = 0, Sigma_inf = U/2)."""
    _need_coqui()
    import json
    U = 1.0
    P = _triqs_problem(U=U, h0_val=-U / 2)
    from coqui.dmft.c3l import solve_c3l_imp
    res = solve_c3l_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], c3l_inputs={"name": "and"},
                        c3l=_c3l_params(tmp_path))
    diag = json.loads(res["c3l_diagnostics"])
    i0 = int(np.argmin(np.abs(P["wn"] - np.pi / P["beta"])))
    sig0 = res["Sigma_iw"]["up_0"].data[i0, 0, 0]
    print(f"\n[C3L Anderson U=1] n = {res['orbital_occupations']['up_0']}, Sigma_inf = {res['Sigma_infty'][0]}, "
          f"Sigma(iw0) = {sig0}, |Sigma_inf(hf) - tail| = {diag['sigma_infty_hf_minus_tail']:.2e}")
    assert abs(res["orbital_occupations"]["up_0"][0] - 0.5) < 1e-3
    assert abs(res["Sigma_infty"][0][0, 0] - U * res["orbital_occupations"]["down_0"][0]) < 1e-10
    assert diag["sigma_infty_hf_minus_tail"] < 1e-6
    assert sig0.imag < 0.0
    assert np.abs(res["G_iw"]["up_0"].data.real).max() < 5e-3 * np.abs(res["G_iw"]["up_0"].data).max()
