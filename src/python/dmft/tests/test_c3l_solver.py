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
    assert p["bath_occupation"] == "ground_state"            # default since the UHF variant (local moments)
    assert p["hf_reference"] == "auto" and p["spin_average"] == "auto" and p["uhf_moment"] == 1.0
    with pytest.raises(ValueError, match="hf_reference"):
        core.resolve_params({"bath_occupation": "mode", "hf_reference": "unrestricted"})
    with pytest.raises(ValueError, match="hf_reference"):
        core.resolve_params({"hf_reference": "ghf"})
    with pytest.raises(ValueError, match="uhf_moment"):
        core.resolve_params({"uhf_moment": 1.5})
    assert p["uhf_min_moment"] == 0.5
    with pytest.raises(ValueError, match="uhf_min_moment"):
        core.resolve_params({"uhf_min_moment": -0.1})
    with pytest.raises(ValueError, match="spin_average"):
        core.resolve_params({"spin_average": "yes"})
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


#: One-orbital Anderson model in the local-moment regime: half filling (eps = -U/2), U = 2 Ha against a discrete
#: particle-hole symmetric bath (2 + 2 poles, Gamma ~ 0.1 Ha). The restricted HF has its impurity level exactly at the
#: Fermi level; the unrestricted HF carries a moment ~ 0.95.
_MOMENT = dict(U=2.0, e=np.array([-1.5, -0.4, 0.4, 1.5]), w=np.array([0.05, 0.03, 0.03, 0.05]))


def _moment_problem(eps=None, poles=None):
    U = _MOMENT["U"]
    e, w = (_MOMENT["e"], _MOMENT["w"]) if poles is None else poles
    eps = -U / 2 if eps is None else eps
    beta = 200.0
    n = np.unique(np.r_[np.arange(0, 30), np.geomspace(30, 2.0e4, 40).astype(int)])
    n = np.r_[-n[::-1] - 1, n]
    wn = (2 * n + 1) * np.pi / beta
    D = (w[None, :] / (1j * wn[:, None] - e[None, :])).sum(1)
    delta = np.zeros((len(wn), 2, 1, 1), complex)
    delta[:, 0, 0, 0] = delta[:, 1, 0, 0] = D
    h0 = np.full((2, 1, 1), eps + 0j)
    terms = core.dd_terms(np.array([[0.0, U], [U, 0.0]]), 1)
    return dict(beta=beta, wn=wn, h0=h0, delta=delta, blocks=[(0, (0,)), (1, (0,))], terms=terms,
                h_self=np.zeros((2, 1, 1)), e_max=10.0, D=D, eps=eps, U=U, e=e, w=w)


def _build(P, **params):
    p = core.resolve_params(dict({"bath_modes_per_branch": P["e"].size // 2, "bath_n_starts": 4}, **params))
    return core.build_problem(beta=P["beta"], wn=P["wn"], h0=P["h0"], delta=P["delta"], blocks=P["blocks"],
                              terms=P["terms"], h_self=P["h_self"], params=p, e_max=P["e_max"], log=lambda *a: None)


def _hf_matrix(prob):
    """E + V_HF[reference density matrix] on the impurity sites (charge or spin mode)."""
    E = prob["E"].copy()
    dm = prob["dm_guess"]
    F = core.hf_potential(prob["terms_idx"], prob["terms_coef"], dm)
    if prob["spin_mode"] == "spin":
        n = int(prob["norb"])
        E[:n, :n] += 0.5 * (F[0::2, 0::2] + F[1::2, 1::2])
    else:
        E[:F.shape[0], :F.shape[0]] += F
    return E


def test_core_unrestricted_hf_finds_the_local_moment_where_the_restricted_one_fails():
    P = _moment_problem()
    with pytest.raises(RuntimeError, match="no self-consistent aufbau solution"):
        _build(P, hf_reference="restricted")
    for href in ("auto", "unrestricted"):
        prob = _build(P, hf_reference=href)
        ref = prob["bath_reference"]
        assert prob["spin_mode"] == "charge" and ref["kind"] == "unrestricted" and prob["spin_average"] is True
        assert (ref["restricted_failure"] is not None) == (href == "auto")
        occ = np.array(ref["occupations"])
        assert abs(occ.sum() - 1.0) < 1e-8 and ref["moment"] > 0.9          # half filling, polarized
        assert ref["spin_mode_splitting"] > 1e-3
        # the spin-1 bath is a copy of the spin-0 bath (a spin-symmetric problem stays exactly symmetric)
        assert prob["bath"][1]["replica_of_block"] == prob["bath"][0]["block"]
        sites = core.charge_mode_spin_sites([{"spin": b["spin"], "e": np.array(m["e"])}
                                             for b, m in zip(prob["bath"], prob["bath_modes"])], 1)
        E = prob["E"]
        assert np.allclose(E[np.ix_(sites[0], sites[0])], E[np.ix_(sites[1], sites[1])], atol=1e-14)
        # the HF density is the aufbau ground state of its own HF matrix
        E_hf = _hf_matrix(prob)
        assert np.abs(_ground_state_density(E_hf, 2) - prob["dm_guess"]).max() < 1e-8
    # the seed sign picks the member of the doublet
    prob = _build(P, uhf_moment=-1.0)
    occ = np.array(prob["bath_reference"]["occupations"])
    assert occ[1] - occ[0] > 0.9


def test_core_unrestricted_dissipators_make_the_uhf_ground_state_stationary():
    for eps in (None, -0.7):
        P = _moment_problem(eps=eps)
        prob = _build(P)
        E_hf = _hf_matrix(prob)
        loss, gain = prob["gamma_loss"], prob["gamma_gain"]
        n_imp = 2
        assert np.abs(loss[:n_imp]).max() == 0.0 and np.abs(gain[:, :n_imp]).max() == 0.0      # bath only
        sites = core.charge_mode_spin_sites([{"spin": b["spin"], "e": np.array(m["e"])}
                                             for b, m in zip(prob["bath"], prob["bath_modes"])], 1)
        for X in (loss, gain, E_hf):
            assert np.abs(X[np.ix_(sites[0], sites[1])]).max() == 0.0                         # spin diagonal
        P_occ = _ground_state_density(E_hf, E_hf.shape[0])
        ness = _quadratic_ness(E_hf, loss, gain)
        assert np.abs(ness - P_occ).max() < 1e-4
        assert np.abs(ness[:n_imp, :n_imp] - prob["dm_guess"]).max() < 1e-4
        # and exactly so without the 1e-6 admixture
        l0, g0, _ = core.collinear_ground_state_dissipators(E_hf, sites, 1, 1e-3, mix=0.0)
        assert np.abs(_quadratic_ness(E_hf, l0, g0) - P_occ).max() < 1e-9


def test_core_unrestricted_reference_without_a_moment_falls_back_to_restricted():
    """A closed-shell problem (gapped bath, moderate U): the unrestricted HF loses its seed moment, and the restricted
    reference (spin mode) is used, since C3L's charge mode cannot take exactly degenerate up / down modes."""
    beta, wn, h0, delta, E = _gapped_problem()
    U = 0.41
    terms = core.dd_terms(np.array([[0.0, U], [U, 0.0]]), 1)
    params = core.resolve_params({"bath_modes_per_branch": 3, "bath_n_starts": 4, "hf_reference": "unrestricted"})
    prob = core.build_problem(beta=beta, wn=wn, h0=h0, delta=delta, blocks=[(0, (0,)), (1, (0,))], terms=terms,
                              h_self=np.zeros((2, 1, 1)), params=params, e_max=10.0, log=lambda *a: None)
    assert prob["spin_mode"] == "spin" and prob["bath_reference"]["kind"] == "restricted"
    assert prob["spin_average"] is False
    # "auto" on the same problem: restricted directly
    params = core.resolve_params({"bath_modes_per_branch": 3, "bath_n_starts": 4})
    prob2 = core.build_problem(beta=beta, wn=wn, h0=h0, delta=delta, blocks=[(0, (0,)), (1, (0,))], terms=terms,
                               h_self=np.zeros((2, 1, 1)), params=params, e_max=10.0, log=lambda *a: None)
    assert prob2["spin_mode"] == "spin"
    assert prob2["bath_reference"]["occupations"] == pytest.approx(prob["bath_reference"]["occupations"], abs=1e-8)


def test_core_weak_moment_of_a_metallic_bath_falls_back_to_mode():
    """Half-filled impurity in a metallic (semicircle) bath: the particle-hole symmetric discrete fit (3 + 3 poles)
    has a level exactly at the Fermi level, so the restricted HF fails, and the unrestricted HF only finds a weak
    moment (~0.18, HF gap ~ 1e-3 Ha) on which CCSD does not converge: "auto" falls back to "mode" (the old default).
    An explicit "unrestricted" keeps the weak-moment reference."""
    wn = _grid()
    D = _semicircle_delta(wn)
    delta = np.zeros((len(wn), 2, 1, 1), complex)
    delta[:, 0, 0, 0] = delta[:, 1, 0, 0] = D
    U = 1.0
    kw = dict(beta=100.0, wn=wn, h0=np.full((2, 1, 1), -U / 2 + 0j), delta=delta, blocks=[(0, (0,)), (1, (0,))],
              terms=core.dd_terms(np.array([[0.0, U], [U, 0.0]]), 1), h_self=np.zeros((2, 1, 1)), e_max=5.0,
              log=lambda *a: None)
    base = {"bath_modes_per_branch": 3, "bath_gamma_min": 1e-2, "bath_n_starts": 4}
    prob = core.build_problem(params=core.resolve_params(base), **kw)
    assert prob["bath_occupation"] == "mode" and prob["spin_mode"] == "spin" and prob["bath_reference"] is None
    assert "uhf_min_moment" in prob["bath_fallback"] and prob["spin_average"] is False
    prob = core.build_problem(params=core.resolve_params(dict(base, hf_reference="unrestricted")), **kw)
    assert prob["bath_occupation"] == "ground_state" and prob["spin_mode"] == "charge"
    assert 1e-3 < prob["bath_reference"]["moment"] < 0.5 and prob["bath_fallback"] is None
    # a smaller threshold accepts the weak moment in "auto" as well
    prob = core.build_problem(params=core.resolve_params(dict(base, uhf_min_moment=0.1)), **kw)
    assert prob["bath_reference"]["kind"] == "unrestricted" and prob["spin_average"] is True


def _fake_raw(prob, sigma_up, sigma_dn, occ_up, occ_dn):
    """raw C3L output of a charge-mode one-orbital problem with given (frequency-independent) self-energies."""
    wn = prob["wn"]
    nw = len(wn)
    sig = np.zeros((nw, 2, 2), complex)
    sig[:, 0, 0], sig[:, 1, 1] = sigma_up, sigma_dn
    D = prob["delta"][:, 0, 0, 0]
    G = np.zeros_like(sig)
    G[:, 0, 0] = 1.0 / (1j * wn - prob["h0"][0, 0, 0] - D - sigma_up)
    G[:, 1, 1] = 1.0 / (1j * wn - prob["h0"][1, 0, 0] - D - sigma_dn)
    hyb = np.zeros_like(sig)
    hyb[:, 0, 0] = hyb[:, 1, 1] = D
    return {"self_energy": sig, "green": G, "hybridization": hyb, "cov_imp": np.diag([occ_up, occ_dn]).astype(complex)}


def test_core_spin_average_is_a_no_op_on_a_paramagnetic_solution_and_obeys_dyson():
    P = _moment_problem()
    prob = _build(P)
    assert prob["spin_average"] and prob["spin_mode"] == "charge"
    wn = prob["wn"]
    U = P["U"]
    # paramagnetic input: nothing changes except the bookkeeping
    s_pm = U * 0.5 + 0.3 / (1j * wn)
    raw = _fake_raw(prob, s_pm, s_pm, 0.5, 0.5)
    ref = core.postprocess(dict(prob, spin_average=False), raw)
    avg = core.postprocess(prob, raw)
    for key in ("G", "G0", "G_pm", "Sigma_dyn", "Sigma_infty", "occupations", "density_matrix"):
        assert np.abs(np.asarray(avg[key]) - np.asarray(ref[key])).max() < 1e-12, key
    assert avg["diagnostics"]["spin_average_moment"] == 0.0
    # polarized input: the averaged G is the mean of G_up and G_down, and Sigma follows from Dyson's equation
    raw = _fake_raw(prob, U * 0.05 + 0j * wn, U * 0.95 + 0j * wn, 0.95, 0.05)
    pol = core.postprocess(dict(prob, spin_average=False), raw)
    avg = core.postprocess(prob, raw)
    G_mean = 0.5 * (pol["G"][:, 0] + pol["G"][:, 1])
    for s in (0, 1):
        assert np.abs(avg["G"][:, s] - G_mean).max() < 1e-14
        sig_tot = avg["Sigma_dyn"][:, s] + avg["Sigma_infty"][s][None]
        G_dyson = np.linalg.inv(1j * wn[:, None, None] - prob["h0"][s][None] - prob["delta"][:, s] - sig_tot)
        assert np.abs(G_dyson - avg["G"][:, s]).max() < 1e-12
    assert np.allclose(avg["occupations"], 0.5) and avg["diagnostics"]["spin_average_moment"] == pytest.approx(0.9)
    assert np.allclose(avg["Sigma_infty"][0], 0.5 * U) and np.allclose(avg["density_matrix"], 0.5 * np.eye(2))
    assert avg["diagnostics"]["occupations_up_polarized"] == pytest.approx([0.95])
    # the averaged self-energy is dynamical (a local moment's 1 / i w pole), not a static split
    assert np.abs(avg["Sigma_dyn"][:, 0, 0, 0]).max() > 0.1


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
# C3L runner tier (numpy + C3L, no coqui / triqs): C3L importable here or given by COQUI_C3L_PYTHON
# ==========================================================================

def _run_c3l_direct(prob, tmp_path):
    """Raw C3L output of a problem dict: in-process if ``import c3l`` works, else c3l_runner.py in COQUI_C3L_PYTHON."""
    import subprocess
    import sys
    runner_path = pathlib.Path(__file__).resolve().parents[1] / "c3l" / "c3l_runner.py"
    if importlib.util.find_spec("c3l") is not None:
        spec = importlib.util.spec_from_file_location("_c3l_runner_standalone", runner_path)
        runner = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(runner_path.parent))
        try:
            spec.loader.exec_module(runner)
        finally:
            sys.path.remove(str(runner_path.parent))
        return runner.run_c3l(prob, log=lambda *a: None)
    python = os.environ.get("COQUI_C3L_PYTHON")
    if not python:
        pytest.skip("C3L is neither importable nor given by COQUI_C3L_PYTHON")
    import json
    pin, pout = tmp_path / "p.npz", tmp_path / "r.npz"
    core.save_problem(str(pin), prob)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONNOUSERSITE="1", JAX_PLATFORMS="cpu")
    rc = subprocess.call([python, str(runner_path), str(pin), str(pout)], env=env, cwd=str(tmp_path),
                         stdout=open(tmp_path / "runner.log", "w"), stderr=subprocess.STDOUT)
    assert rc == 0, (tmp_path / "runner.log").read_text()[-3000:]
    with np.load(pout, allow_pickle=False) as z:
        rec = json.loads(str(z["__record__"]))
        raw = {k: z[k] for k in z.files if k != "__record__"}
    return raw, rec


def _ed_green(h1, U, wn, imp=(0, 1), tol=1e-8):
    """T = 0 exact diagonalization of H = sum h1[p, q] c+_p c_q + U n_imp0 n_imp1 (grand canonical, mu = 0 inside h1).
    Returns G(i w_n) of the impurity spin-orbitals ``imp`` averaged over the (degenerate) ground manifold, the
    occupations and the degeneracy."""
    n = h1.shape[0]
    states = np.arange(1 << n)
    c = []
    for p in range(n):
        op = np.zeros((1 << n, 1 << n))
        occ = ((states >> p) & 1) == 1
        sign = np.array([(-1.0) ** bin(int(x) & ((1 << p) - 1)).count("1") for x in states])
        op[states[occ] ^ (1 << p), states[occ]] = sign[occ]
        c.append(op)
    H = sum(h1[p, q] * c[p].T @ c[q] for p in range(n) for q in range(n) if h1[p, q] != 0.0)
    H = H + U * (c[imp[0]].T @ c[imp[0]]) @ (c[imp[1]].T @ c[imp[1]])
    E, V = np.linalg.eigh(H)
    ground = np.flatnonzero(E < E[0] + tol)
    G = np.zeros((len(wn), len(imp)), complex)
    occ = np.zeros(len(imp))
    for g in ground:
        for i, p in enumerate(imp):
            a = V.T @ (c[p].T @ V[:, g])
            b = V.T @ (c[p] @ V[:, g])
            G[:, i] += ((np.abs(a) ** 2)[None] / (1j * wn[:, None] - (E - E[0])[None])).sum(1)
            G[:, i] += ((np.abs(b) ** 2)[None] / (1j * wn[:, None] + (E - E[0])[None])).sum(1)
            occ[i] += np.sum(np.abs(b) ** 2)
    return G / len(ground), occ / len(ground), len(ground)


def test_c3l_local_moment_unrestricted_spin_average_matches_ed(tmp_path):
    """One-orbital Anderson model in the local-moment regime (U = 2 Ha, Gamma ~ 0.1 Ha, half filling, 2 + 2 discrete
    poles that the hermitian fit reproduces exactly). The restricted HF has no aufbau solution; "auto" builds the
    unrestricted reference, C3L solves the polarized doublet member in charge mode and the spin average is compared
    with the T = 0 ED average over the doublet. (numpy kernels: ~1.5 min; JAX: seconds.)"""
    P = _moment_problem()
    platform = "cpu" if importlib.util.find_spec("jax") is not None or os.environ.get("COQUI_C3L_PYTHON") else "numpy"
    prob = _build(P, platform=platform)
    assert prob["spin_mode"] == "charge" and prob["spin_average"]
    raw, rec = _run_c3l_direct(prob, tmp_path)
    res = core.postprocess(prob, raw)
    e, w, eps, U, wn = P["e"], P["w"], P["eps"], P["U"], P["wn"]
    h1 = np.zeros((2 + 2 * e.size,) * 2)
    h1[0, 0] = h1[1, 1] = eps
    for l in range(e.size):
        for s in (0, 1):
            k = 2 + 2 * l + s
            h1[k, k], h1[s, k], h1[k, s] = e[l], np.sqrt(w[l]), np.sqrt(w[l])
    G_ed, occ_ed, degeneracy = _ed_green(h1, U, wn)
    assert degeneracy == 2 and np.allclose(occ_ed, 0.5)
    G_ed = G_ed.mean(1)
    pos = wn > 0
    i0 = int(np.argmin(np.where(pos, wn, np.inf)))
    G = res["G"][:, 0, 0, 0]
    sig = res["Sigma_dyn"][:, 0, 0, 0] + res["Sigma_infty"][0, 0, 0]
    sig_ed = 1j * wn - eps - P["D"] - 1.0 / G_ed
    dG = float(np.abs(G - G_ed)[pos].max() / np.abs(G_ed[pos]).max())
    print(f"\n[C3L local moment] moment {res['diagnostics']['spin_average_moment']:.4f}, occ {res['occupations'][0]}, "
          f"dG {dG:.2e}, Sigma(iw0) {sig[i0]:.4f} vs ED {sig_ed[i0]:.4f}, HF occupations {rec['hf_occupations']}")
    assert rec["hf_occupations"][0] - rec["hf_occupations"][1] > 0.9          # C3L kept the broken-symmetry reference
    assert res["diagnostics"]["spin_average_moment"] > 0.8
    assert np.allclose(res["occupations"], 0.5, atol=1e-6)
    assert np.abs(res["G"][:, 0] - res["G"][:, 1]).max() == 0.0
    assert dG < 2e-2
    assert abs(sig[i0] - sig_ed[i0]) < 0.05 * abs(sig_ed[i0])
    assert abs(G[i0].real) < 1e-6 * abs(G[i0])                                 # particle-hole symmetry survives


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


@pytest.mark.parametrize("occupation", ["ground_state", "mode"])
def test_c3l_u0_single_orbital_gives_g0(tmp_path, occupation):
    _need_coqui()
    import json
    P = _triqs_problem(U=0.0)
    from coqui.dmft.c3l import solve_c3l_imp
    res = solve_c3l_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], c3l_inputs={"name": "u0"},
                        c3l=_c3l_params(tmp_path, bath_occupation=occupation))
    G0 = 1.0 / (1j * P["wn"] - 0.1 - P["D"])
    diag = json.loads(res["c3l_diagnostics"])
    print("\n[C3L U=0] diagnostics:", {k: diag[k] for k in ("sigma_max_abs", "delta_pm_err_max",
                                                              "g_pm_minus_g_max", "density")})
    for name, _ in P["gf_struct"]:
        assert np.abs(res["Sigma_iw"][name].data).max() < 1e-8
        assert np.abs(res["Sigma_infty"][0]).max() < 1e-8
        assert np.abs(res["G_iw"][name].data[:, 0, 0] - G0).max() < 1e-8
    # the PM Green function itself equals G0 to the accuracy of the bath fit ("ground_state": plus the O(bath_gamma)
    # dissipators added to the discrete fit)
    fit_err = diag["bath"][0]["err_max"]
    if occupation == "mode":
        assert diag["delta_pm_err_max"] < 1.01 * fit_err + 1e-12
        assert diag["g_pm_minus_g_max"] < 20.0 * fit_err
    else:
        assert diag["delta_pm_err_max"] < fit_err + 0.02 * diag["bath"][0]["delta_max"]
        assert diag["g_pm_minus_g_max"] < 20.0 * diag["delta_pm_err_max"]


@pytest.mark.parametrize("occupation", ["ground_state", "mode"])
def test_c3l_half_filled_anderson_model(tmp_path, occupation):
    """U = 1 Ha, h0 = -U/2, semicircle bath: particle-hole symmetry (n = 1/2, Re G = 0, Sigma_inf = U/2).
    "ground_state": the particle-hole symmetric discrete bath has a level at the Fermi level and the unrestricted HF
    only a weak moment, so "auto" falls back to "mode" (see test_core_weak_moment_of_a_metallic_bath_falls_back_to_mode;
    CCSD on the weak-moment UHF reference does not converge)."""
    _need_coqui()
    import json
    U = 1.0
    P = _triqs_problem(U=U, h0_val=-U / 2)
    from coqui.dmft.c3l import solve_c3l_imp
    res = solve_c3l_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], c3l_inputs={"name": "and"},
                        c3l=_c3l_params(tmp_path, bath_occupation=occupation))
    diag = json.loads(res["c3l_diagnostics"])
    i0 = int(np.argmin(np.abs(P["wn"] - np.pi / P["beta"])))
    sig0 = res["Sigma_iw"]["up_0"].data[i0, 0, 0]
    print(f"\n[C3L Anderson U=1] n = {res['orbital_occupations']['up_0']}, Sigma_inf = {res['Sigma_infty'][0]}, "
          f"Sigma(iw0) = {sig0}, |Sigma_inf(hf) - tail| = {diag['sigma_infty_hf_minus_tail']:.2e}")
    if occupation == "ground_state":
        assert diag["bath_occupation"] == "mode" and diag["bath_fallback"] is not None
    assert abs(res["orbital_occupations"]["up_0"][0] - 0.5) < 1e-3
    assert abs(res["Sigma_infty"][0][0, 0] - U * res["orbital_occupations"]["down_0"][0]) < 1e-10
    assert diag["sigma_infty_hf_minus_tail"] < 1e-6
    assert sig0.imag < 0.0
    assert np.abs(res["G_iw"]["up_0"].data.real).max() < 5e-3 * np.abs(res["G_iw"]["up_0"].data).max()
