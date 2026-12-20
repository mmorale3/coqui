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
Tests of the ebimp impurity-solver adapter (coqui.dmft.ebimp_solver) and of its dispatch in the EDMFT driver.

Two tiers:

  * **coqui tier**: needs ``coqui`` + ``triqs``, not ebimp: parameter parsing, the ``_solver_inner_loop`` dispatch
    with mocked solvers (CT-SEG and C3L untouched), the T = 0 impurity mu search, ``_check_h0_offdiag``, and the
    TRIQS packaging of ``solve_ebimp_imp`` with a mocked ebimp adapter.
  * **ebimp tier**: needs coqui + triqs and ebimp importable (github mmorale3/CC_EDMFT on PYTHONPATH): U = 0
    (Sigma = 0, G = G0, Pi = -Chi), an Anderson-Holstein impurity with a discrete bath through the driver's
    ``_solver_inner_loop`` (CC versus ebimp's ED on the same fitted Hamiltonian, coqui sign conventions of Chi/Pi/W)
    and the impurity mu search.

RUN COMMANDS
------------
    # PYTHONPATH must contain the CC_EDMFT clone for the ebimp tier
    OMP_NUM_THREADS=4 python3 -m pytest -v src/python/dmft/tests/test_ebimp_solver.py
"""

import importlib.util
import json
import types
import warnings

import numpy as np
import pytest


def _need_coqui():
    pytest.importorskip("triqs", reason="coqui.dmft needs triqs")
    pytest.importorskip("coqui", reason="needs the coqui python package")
    import coqui.dmft  # noqa: F401
    if not getattr(coqui.dmft, "_TRIQS_AVAILABLE", False):
        pytest.skip("coqui.dmft not importable")


def _need_ebimp():
    _need_coqui()
    if importlib.util.find_spec("ebimp") is None:
        pytest.skip("ebimp (CC_EDMFT) is not importable")


# Discrete three-level bath and one boson mode (the inputs of ebimp's own adapter test, test_phase10_edmft.py)
BATH_EPS = np.array([-0.5, 0.2, 1.0])
BATH_V = np.array([0.3, 0.35, 0.25])


def _delta(iw, eps=BATH_EPS, V=BATH_V):
    return np.sum(np.asarray(V)[None] ** 2 / (iw[:, None] - np.asarray(eps)[None]), axis=1)


def _d0(inu, lam, w0):
    """D0(i nu) of one mode with coupling lam n (b + b^+): -2 lam^2 w0 / (w0^2 + nu^2) (CONVENTIONS.md section 12)."""
    nu = np.imag(inu)
    return -2.0 * lam ** 2 * w0 / (w0 ** 2 + nu ** 2)


def _problem(eps_d=-0.6, U=1.5, lam=0.0, w0=0.9, beta=50.0, wmax=10.0, eps_dlr=1e-10, bath=(BATH_EPS, BATH_V)):
    """TRIQS containers of a single-orbital impurity, as the driver passes them to CT-SEG (DLR meshes, 1x1 blocks)."""
    from triqs.gfs import MeshDLRImFreq, BlockGf, Block2Gf, Gf
    from coqui.dmft.triqs_utils import h0_operator, h_int_density_density
    gf_struct = [("up_0", 1), ("down_0", 1)]
    mesh_f = MeshDLRImFreq(beta=beta, statistic="Fermion", w_max=wmax, eps=eps_dlr, symmetrize=True)
    mesh_b = MeshDLRImFreq(beta=beta, statistic="Boson", w_max=wmax, eps=eps_dlr, symmetrize=True)
    iw = np.array([complex(z.value) for z in mesh_f])
    inu = np.array([complex(z.value) for z in mesh_b])
    delta = BlockGf(mesh=mesh_f, gf_struct=gf_struct)
    for name, _ in gf_struct:
        delta[name].data[:, 0, 0] = _delta(iw, *bath)
    h0_sab = np.array([[[eps_d]]] * 2)
    h0 = h0_operator(h0_sab, gf_struct)
    V = np.zeros((1, 1, 1, 1))
    V[0, 0, 0, 0] = U
    h_int = h_int_density_density(V, gf_struct)
    names = [n for n, _ in gf_struct]
    blocks = [[Gf(mesh=mesh_b, target_shape=(1, 1)) for _ in names] for _ in names]
    for row in blocks:
        for g in row:
            g.data[:, 0, 0] = _d0(inu, lam, w0)
    u_weiss = Block2Gf(names, names, blocks)
    return dict(delta=delta, h0=h0, h_int=h_int, u_weiss=u_weiss, iw=iw, inu=inu, gf_struct=gf_struct,
                h0_sab=h0_sab, eps_d=eps_d, U=U, lam=lam, w0=w0)


def _fake_results(norb=1):
    return {"orbital_occupations": {"up_0": np.full(norb, 0.4), "down_0": np.full(norb, 0.4)},
            "G_iw": None, "Sigma_iw": None, "Pi_iw": None, "W_iw": None, "Chi_iw": None,
            "Sigma_infty": [np.zeros((norb, norb))] * 2, "average_order": 0.0, "average_sign": 1.0}


def _raise(name):
    def f(*args, **kwargs):
        raise AssertionError(f"{name} must not be called")
    return f


# ==========================================================================
# coqui tier (no ebimp needed)
# ==========================================================================

def test_coqui_normalize_solver_params_copies_an_ebimp_block():
    _need_coqui()
    from coqui.dmft.io import _normalize_solver_params_list
    eb = {"solver": "ebimp", "ebimp": {"n_bath": 4}, "chemical_potential": {"tolerance": 0.05}}
    ctseg_block = {"n_cycles": 4000, "n_warmup_cycles": 100, "length_cycle": 10}
    out = _normalize_solver_params_list([eb, ctseg_block], 4)
    assert out[0] == eb and out[0] is not eb
    assert out[1] == {"n_cycles": 1000, "n_warmup_cycles": 100, "length_cycle": 10}


def test_coqui_impurity_solver_key_accepts_ebimp_without_the_zero_pi_restriction():
    _need_coqui()
    from coqui.dmft.io import _check_impurity_solver
    p = {"solver": "EBIMP", "ebimp": {"n_bath": 3}}
    _check_impurity_solver(p, {"lattice_solver": "gw"}, "gw_edmft")          # bosonic Weiss field from Pi_imp
    assert p["solver"] == "ebimp"
    _check_impurity_solver({"solver": "ebimp"}, {"lattice_solver": "lqsgw", "lqsgw": {"u_mode": "edmft"}}, "rpa")
    _check_impurity_solver({"solver": "ebimp", "chemical_potential": {"tolerance": 0.1}}, {"lattice_solver": "gw"},
                           "gw_edmft")
    with pytest.raises(ValueError, match="table of ebimp options"):
        _check_impurity_solver({"solver": "ebimp", "ebimp": 3}, {"lattice_solver": "gw"}, "gw_edmft")
    with pytest.raises(ValueError, match="chemical_potential"):
        _check_impurity_solver({"solver": "ebimp", "chemical_potential": 0.1}, {"lattice_solver": "gw"}, "gw_edmft")
    # C3L keeps its restriction
    with pytest.raises(ValueError, match="Pi_imp = 0"):
        _check_impurity_solver({"solver": "c3l"}, {"lattice_solver": "gw"}, "gw_edmft")


def test_coqui_convert_params_accepts_an_ebimp_block_without_cycle_keys(tmp_path):
    _need_coqui()
    from coqui.dmft.io import convert_gw_edmft_params
    (tmp_path / "ebprobe.mbpt.h5").touch()
    params = {"niter": 2, "prefix": "ebprobe", "outdir": str(tmp_path), "screen_type": "rpa",
              "edmft": {"impurity": {"solver": "ebimp", "ebimp": {"n_bath": 4, "lang_firsov": "mf"}}}}
    out = convert_gw_edmft_params(params)
    assert out["impurity"]["solver"] == [{"solver": "ebimp", "ebimp": {"n_bath": 4, "lang_firsov": "mf"}}]


def test_coqui_split_params_forwards_the_ebimp_table_and_refuses_unknown_keys():
    _need_coqui()
    from coqui.dmft import ebimp_solver as es
    sp = {"ebimp": {"n_bath": 4, "ansatz": "ccsd_s2u12", "backend": "numpy", "workdir": "/tmp/x"},
          "degenerate_blk": [[0, 1]], "n_cycles": 10}
    adapter, coqui_side = es.split_params(sp)
    assert adapter == {"n_bath": 4, "ansatz": "ccsd_s2u12"}
    assert coqui_side == {"backend": "numpy", "workdir": "/tmp/x"}
    with pytest.raises(ValueError, match="unknown keys"):
        es.split_params({"ebimp": {"nbath": 4}})
    with pytest.raises(ValueError, match="backend"):
        es.split_params({"ebimp": {"backend": "jax"}})
    assert es.split_params({}) == ({}, {})


def test_coqui_solver_inner_loop_dispatches_to_ebimp(monkeypatch):
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    calls = {}

    def fake_ebimp(delta_iw, h0, u_weiss_iw, h_int, **params):
        calls["ebimp"] = (delta_iw, h0, u_weiss_iw, h_int, params)
        return _fake_results()

    monkeypatch.setattr(sd.coqui_dmft, "ebimp_solver", types.SimpleNamespace(solve_ebimp_imp=fake_ebimp))
    monkeypatch.setattr(sd.coqui_dmft, "ctseg", types.SimpleNamespace(solve_dynamic_imp=_raise("CT-SEG")))
    monkeypatch.setattr(sd.coqui_dmft, "c3l", types.SimpleNamespace(solve_c3l_imp=_raise("C3L")))
    params = {"solver": "ebimp", "ebimp": {"n_bath": 4}, "h0_offdiag_max": 1e-3, "degenerate_blk_thresh": 1e-4,
              "retardation": "static_u_zb", "static_u_source": "u0", "causal_projection": None,
              "degenerate_blk": [[0, 1]]}
    res = sd._solver_inner_loop(None, "h0", "delta", "u", "hint", 0.8, c3l_inputs=None, **params)
    delta, h0, u, hint, got = calls["ebimp"]
    assert (delta, h0, u, hint) == ("delta", "h0", "u", "hint")
    assert got == {"ebimp": {"n_bath": 4}, "degenerate_blk": [[0, 1]]}
    assert res["mu_imp"] == 0.0 and abs(res["density"] - 0.8) < 1e-14


@pytest.mark.parametrize("explicit", [False, True])
def test_coqui_solver_inner_loop_ctseg_path_is_unchanged(monkeypatch, explicit):
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    calls = {}

    def fake_ctseg(delta_iw, h0, u_weiss_iw, h_int, **params):
        calls["ctseg"] = params
        return _fake_results()

    monkeypatch.setattr(sd.coqui_dmft, "ctseg", types.SimpleNamespace(solve_dynamic_imp=fake_ctseg))
    monkeypatch.setattr(sd.coqui_dmft, "ebimp_solver", types.SimpleNamespace(solve_ebimp_imp=_raise("ebimp")))
    params = {"n_cycles": 1000, "n_warmup_cycles": 10, "length_cycle": 5, "n_tau": 1001, "h0_offdiag_max": 1e-3}
    if explicit:
        params["solver"] = "ctseg"
    sd._solver_inner_loop(None, "h0", "delta", "u", "hint", 0.8, **params)
    assert calls["ctseg"] == {"n_cycles": 1000, "n_warmup_cycles": 10, "length_cycle": 5, "n_tau": 1001}


def test_coqui_static_level_shift_only_for_static_u0():
    """retardation = "static_u_zb" + static_u_source = "u0": h0 -> h0 + D0_aa(0)/2 for both spins; nothing in
    "dynamic" mode, with "u_inf", or with static_level_shift = false."""
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    from coqui.dmft.retardation import static_level_shift
    u = np.zeros((4, 2, 2, 2, 2))
    u[0, 0, 0, 0, 0], u[0, 1, 1, 1, 1], u[0, 0, 0, 1, 1] = -1.0, -0.6, -0.8     # D0(0): aa diag -1.0 / -0.6
    u[1:] = 0.5 * u[0]
    assert np.allclose(static_level_shift(u), [-0.5, -0.3])
    h0 = np.array([np.diag([0.1, 0.2])] * 2)
    for params in ({}, {"retardation": "dynamic"}, {"retardation": "static_u_zb", "static_u_source": "u_inf"},
                   {"retardation": "static_u_zb", "static_level_shift": False}):
        h, shift = sd._static_level_shift(h0, u, params)
        assert shift is None and h is h0
    h, shift = sd._static_level_shift(h0, u, {"retardation": "static_u_zb"})
    assert np.allclose(shift, [-0.5, -0.3]) and np.allclose(h, np.array([np.diag([-0.4, -0.1])] * 2))
    assert np.allclose(h0, np.array([np.diag([0.1, 0.2])] * 2))          # input untouched
    # Sigma_infty of the solver (relative to h0 + shift) -> relative to h0, in any block layout
    for gs, blocks in (([("up_0", 2), ("down_0", 2)], [np.eye(2), 2 * np.eye(2)]),
                       ([("up_0", 1), ("up_1", 1), ("down_0", 1), ("down_1", 1)],
                        [np.array([[1.0]]), np.array([[1.0]]), np.array([[2.0]]), np.array([[2.0]])])):
        res = {"gf_struct": gs, "Sigma_infty": blocks}
        sd._add_static_level_shift(res, shift)
        full = np.asarray(sd.coqui_dmft.blk_arr_to_arr(res["Sigma_infty"], gs))
        assert np.allclose(full, [np.diag([0.5, 0.7]), np.diag([1.5, 1.7])])
    res = {"gf_struct": [("up_0", 1)], "Sigma_infty": [np.zeros((1, 1))]}
    sd._add_static_level_shift(res, None)
    assert np.all(res["Sigma_infty"][0] == 0)


def test_coqui_check_h0_offdiag_does_not_stop_ebimp():
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    gf_struct = [("up_0", 2), ("down_0", 2)]
    h0 = np.array([[[0.0, 0.1], [0.1, 0.2]]] * 2)
    with pytest.raises(RuntimeError, match="off-diagonal"):
        sd._check_h0_offdiag(h0, gf_struct, {}, "imp")
    assert sd._check_h0_offdiag(h0, gf_struct, {"solver": "ebimp"}, "imp") is None


def test_coqui_mu_search_t0_continuous_and_step():
    _need_coqui()
    from coqui.dmft.ebimp_solver import compute_mu_impurity_t0
    # continuous n(mu): converges to the target
    mu, n = compute_mu_impurity_t0(1.3, lambda mu: 1.0 + mu, tolerance=1e-3)
    assert abs(n - 1.3) < 1e-3 and abs(mu - 0.3) < 1e-3
    mu, n = compute_mu_impurity_t0(0.6, lambda mu: 1.0 + mu, tolerance=1e-3)
    assert abs(n - 0.6) < 1e-3 and abs(mu + 0.4) < 1e-3
    # T = 0 step: n jumps from 0.8 to 1.6 at mu = 0.13; the target 1.2 is inside the jump
    step = lambda mu: 0.8 + 0.01 * mu + (0.8 if mu > 0.13 else 0.0)
    mu, n = compute_mu_impurity_t0(1.2, step, tolerance=0.05, mu_tol=1e-5)
    assert abs(mu - 0.13) < 2e-5 and n == step(mu)
    with pytest.raises(RuntimeError, match="density evaluations"):
        compute_mu_impurity_t0(1.2, step, tolerance=0.05, mu_tol=1e-12, max_evals=10)


def test_coqui_mu_search_t0_retries_next_to_a_failed_sector():
    """A density evaluation without a converged CC sector is redone at mu +- mu_tol; that mu is returned."""
    _need_coqui()
    from coqui.dmft.ebimp_solver import compute_mu_impurity_t0, _NO_SECTOR
    calls = []

    def nelec(mu):
        calls.append(mu)
        if abs(mu - 0.2) < 1e-12 or abs(mu - 0.21) < 1e-12:
            raise RuntimeError(f"ebimp impurity solver: RuntimeError: {_NO_SECTOR} around N = 4")
        return 1.0 + mu

    mu, n = compute_mu_impurity_t0(1.19, nelec, tolerance=1e-3, mu0=0.0, step=0.2, mu_tol=0.01)
    assert calls[:4] == pytest.approx([0.0, 0.2, 0.21, 0.19])       # 0.2 fails, +mu_tol fails, -mu_tol converges
    assert abs(mu - 0.19) < 1e-12 and abs(n - 1.19) < 1e-12        # the solved mu, not the nominal 0.2
    with pytest.raises(RuntimeError, match="sector converged"):
        compute_mu_impurity_t0(1.5, lambda mu: (_ for _ in ()).throw(RuntimeError(_NO_SECTOR)), mu_tol=0.01)
    with pytest.raises(RuntimeError, match="other"):                 # other failures are not retried
        compute_mu_impurity_t0(1.5, lambda mu: (_ for _ in ()).throw(RuntimeError("other")), mu_tol=0.01)



def test_coqui_mu_search_t0_accepts_a_point_within_tolerance_while_bracketing():
    """VO2 M2 cycle 8: n = 1.528 for target 1.5306 (tolerance 0.05) on the way up must end the search there."""
    _need_coqui()
    from coqui.dmft.ebimp_solver import compute_mu_impurity_t0, _NO_SECTOR
    table = {0: 1.07275, 1: 1.317231, 2: 1.528176}

    def nelec(mu):
        k = round((mu + 0.008372) / 0.02)
        if k not in table:
            raise RuntimeError(f"ebimp impurity solver: RuntimeError: {_NO_SECTOR} around N = 20")
        return table[k]

    mu, n = compute_mu_impurity_t0(1.530649, nelec, tolerance=0.05, mu0=-0.008372, step=0.02, mu_tol=1e-3)
    assert abs(mu - 0.031628) < 1e-9 and n == table[2]


def test_coqui_mu_search_t0_narrows_the_step_around_a_window_without_sectors():
    """No sector converges for 0.15 < mu < 0.45: the step is halved, then the closest solved point is returned."""
    _need_coqui()
    from coqui.dmft.ebimp_solver import compute_mu_impurity_t0, _NO_SECTOR
    calls = []

    def nelec(mu):
        calls.append(mu)
        if 0.15 < mu < 0.45:
            raise RuntimeError(f"ebimp impurity solver: RuntimeError: {_NO_SECTOR} around N = 4")
        return 1.0 + mu

    mu, n = compute_mu_impurity_t0(1.3, nelec, tolerance=1e-3, mu0=0.0, step=0.2, mu_tol=0.01)
    assert 0.1 <= mu <= 0.15 and abs(n - (1.0 + mu)) < 1e-12      # the solved point closest to the target
    assert len(calls) == len(set(calls)) and len(calls) < 40           # a failed mu is not solved twice
    # a midpoint without a sector during bisection: closest end of the bracket
    mu, n = compute_mu_impurity_t0(1.3, nelec, tolerance=1e-3, mu0=0.0, step=0.5, mu_tol=0.01)
    assert mu == 0.5 and n == 1.5

def test_coqui_real_symmetrize_keeps_dyson_with_the_fitted_bath():
    """real_symmetrize: G, Sigma_infty, Chi -> (a, b)-symmetric part; Sigma = Sym[G0_fit^-1] - Sym[G]^-1 - Sigma_inf."""
    _need_coqui()
    from coqui.dmft.ebimp_solver import real_symmetrize
    rng = np.random.default_rng(7)
    iw = 1j * (2 * np.arange(-6, 6) + 1) * np.pi / 10.0
    h = np.array([[0.1, 0.03], [0.03, -0.2]])
    g0inv = iw[:, None, None] * np.eye(2) - h                      # symmetric fitted G0^-1
    sinf = np.array([[0.5, 0.02], [0.01, 0.4]])                   # slightly non-symmetric, as from CC
    dyn = 0.05 / (iw[:, None, None] - 0.3) * (np.eye(2) + np.array([[0, 0.3], [0.1, 0]]))
    G = np.linalg.inv(g0inv - sinf - dyn)
    chi = rng.normal(size=(5, 2, 2))
    payload = {"G": {"up_0": G.copy()}, "Sigma": {"up_0": dyn.copy()}, "Sigma_infty": [sinf.copy()],
               "Chi_iw": chi.copy()}
    asym = real_symmetrize(payload, [("up_0", 2)])
    T = lambda x: np.swapaxes(x, -1, -2)
    assert asym["G"] == pytest.approx(np.abs(G - T(G)).max())
    assert asym["Sigma"] == pytest.approx(0.05 * 0.2 * np.abs(1.0 / (iw - 0.3)).max())
    Gs, Ss, Is = payload["G"]["up_0"], payload["Sigma"]["up_0"], payload["Sigma_infty"][0]
    assert np.abs(Gs - 0.5 * (G + T(G))).max() < 1e-14 and np.abs(Is - 0.5 * (sinf + sinf.T)).max() < 1e-15
    assert np.abs(Ss - T(Ss)).max() < 1e-12
    assert np.abs(np.linalg.inv(g0inv - Is - Ss) - Gs).max() < 1e-12
    assert np.abs(payload["Chi_iw"] - 0.5 * (chi + T(chi))).max() < 1e-15


def test_coqui_solver_inner_loop_ebimp_mu_search_shifts_h0(monkeypatch):
    """chemical_potential with ebimp: densities from compute_nelec_from_ebimp (mocked, n = 2 (0.4 + mu)), the final
    solve sees h0 - mu_imp."""
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    from coqui.dmft import ebimp_solver as es
    P = _problem(eps_d=0.1)
    seen = {}

    def fake_nelec(gf_struct, h0_sab, delta_iw, u_weiss_iw, h_int, mu, **params):
        assert params == {"ebimp": {"n_bath": 3}}
        return 2 * (0.4 + mu)

    def fake_solve(delta_iw, h0, u_weiss_iw, h_int, **params):
        from coqui.dmft.triqs_utils import h0_operator_to_array
        seen["h0"] = h0_operator_to_array(h0, P["gf_struct"])
        return _fake_results()

    monkeypatch.setattr(es, "compute_nelec_from_ebimp", fake_nelec)
    monkeypatch.setattr(es, "solve_ebimp_imp", fake_solve)
    res = sd._solver_inner_loop(None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], 1.0, solver="ebimp",
                                ebimp={"n_bath": 3}, chemical_potential={"tolerance": 1e-4})
    assert abs(res["mu_imp"] - 0.1) < 1e-4
    assert np.allclose(np.asarray(seen["h0"]).reshape(-1), 0.1 - res["mu_imp"])


def test_coqui_solver_inner_loop_ebimp_mu_search_warm_start(monkeypatch):
    """The ebimp mu search starts at mu_start (previous mu_imp / atomic seed mu_at) unless warm_start = false or an
    explicit chemical_potential.mu0 is given; _mu_imp_start reads the stored mu_imp."""
    _need_coqui()
    import coqui.dmft.scf_driver as sd
    from coqui.dmft import ebimp_solver as es
    P = _problem(eps_d=0.1)
    evals = []

    def fake_nelec(gf_struct, h0_sab, delta_iw, u_weiss_iw, h_int, mu, **params):
        evals.append(mu)
        return 2 * (0.4 + mu)

    monkeypatch.setattr(es, "compute_nelec_from_ebimp", fake_nelec)
    monkeypatch.setattr(es, "solve_ebimp_imp", lambda *a, **k: _fake_results())
    run = lambda mu_start, **cp: sd._solver_inner_loop(
        None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], 1.0, solver="ebimp", ebimp={"n_bath": 3},
        chemical_potential={"tolerance": 1e-4, "step": 0.02, **cp}, mu_start=mu_start)
    res = run(0.1)                                   # warm start on the answer: one density evaluation
    assert evals == [0.1] and abs(res["mu_imp"] - 0.1) < 1e-12
    evals.clear()
    res = run(0.1, warm_start=False)                 # from 0 with step 0.02: several evaluations
    assert evals[0] == 0.0 and len(evals) > 3 and abs(res["mu_imp"] - 0.1) < 1e-4
    evals.clear()
    res = run(0.5, mu0=0.1)                          # explicit start wins over the warm start
    assert evals == [0.1]
    evals.clear()
    run(None)                                        # nothing stored: from 0
    assert evals[0] == 0.0
    assert sd._mu_imp_start({'mu_imp': 0.182}) == 0.182 and sd._mu_imp_start({}) is None


def test_coqui_solve_ebimp_imp_packs_ctseg_containers(monkeypatch, tmp_path):
    """TRIQS side of solve_ebimp_imp with a mocked adapter (U = 0 answer); Chi/Pi/W are zero-filled when the adapter
    returns none (compute_chi = false)."""
    _need_coqui()
    from triqs.gfs import BlockGf, Gf
    from coqui.dmft import ebimp_solver as es
    P = _problem(U=0.0)
    got = {}

    def solve_dynamic_imp(Delta_iw, h_loc0, U_iw, h_int, **params):
        got.update(params)
        G = Delta_iw.copy()
        for name, g in G:
            g.data[:, 0, 0] = 1.0 / (P["iw"] - P["eps_d"] - _delta(P["iw"]))
        S = Delta_iw.copy()
        S.zero()
        out = {"G_iw": G, "Sigma_iw": S, "Sigma_infty": [np.zeros((1, 1))] * 2,
               "orbital_occupations": {"up_0": np.array([0.45]), "down_0": np.array([0.45])},
               "average_order": 0.0, "average_sign": 1.0,
               "ebimp": {"nelec": 3, "energy": -1.0, "model": None, "fermion_fit_error": 1e-9,
                         "boson_fit_error": 0.0, "energies": {3: -1.0, 2: -0.5, 4: np.inf}}}
        if params.get("compute_chi", True):
            bmesh = next(iter(U_iw))[1].mesh
            for key, val in (("Chi_iw", 0.3), ("Pi_iw", -0.3), ("W_iw", 0.0)):
                g = Gf(mesh=bmesh, target_shape=[1, 1])
                g.data[:] = val
                out[key] = g
        return out

    monkeypatch.setattr(es, "_adapter", lambda: types.SimpleNamespace(solve_dynamic_imp=solve_dynamic_imp))
    res = es.solve_ebimp_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"],
                             ebimp={"n_bath": 3, "workdir": str(tmp_path)}, degenerate_blk=None)
    assert got == {"n_bath": 3}
    for key in ("Sigma_infty", "G_iw", "Sigma_iw", "Pi_iw", "W_iw", "Chi_iw", "orbital_occupations",
                "average_order", "average_sign", "ebimp_diagnostics"):
        assert key in res
    assert isinstance(res["G_iw"], BlockGf) and isinstance(res["Pi_iw"], Gf)
    assert [iw.index for iw in res["G_iw"].mesh] == [iw.index for iw in P["delta"].mesh]
    assert [iw.index for iw in res["Pi_iw"].mesh] == [iw.index for iw in next(iter(P["u_weiss"]))[1].mesh]
    assert np.allclose(res["Chi_iw"].data, 0.3) and np.allclose(res["Pi_iw"].data, -0.3)
    G0 = 1.0 / (P["iw"] - P["eps_d"] - _delta(P["iw"]))
    for name, _ in P["gf_struct"]:
        assert np.abs(res["G_iw"][name].data[:, 0, 0] - G0).max() < 1e-14
    diag = json.loads(res["ebimp_diagnostics"])
    assert diag["nelec"] == 3 and diag["energies"]["3"] == -1.0
    assert any(tmp_path.glob("ebimp_*.diagnostics.json"))
    res = es.solve_ebimp_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], ebimp={"compute_chi": False})
    assert res["Pi_iw"].target_shape == (1, 1) and np.abs(res["Pi_iw"].data).max() == 0.0


def test_coqui_spin_average_of_a_polarized_solution(monkeypatch):
    """spin_average: G averaged, Sigma from <G0_fit^-1> - <G>^-1 (Dyson with the fitted bath kept exact)."""
    _need_coqui()
    from coqui.dmft import ebimp_solver as es
    P = _problem(U=1.0, eps_d=-0.5)
    iw = P["iw"]
    sinf = {"up_0": 0.9, "down_0": 0.1}            # U n_-sigma of a moment n_up = 0.9, n_dn = 0.1
    dyn = {"up_0": 0.02 / (iw - 0.3), "down_0": 0.05 / (iw + 0.4)}
    g0inv = iw - P["eps_d"] - _delta(iw)

    def solve_dynamic_imp(Delta_iw, h_loc0, U_iw, h_int, **params):
        G, S = Delta_iw.copy(), Delta_iw.copy()
        for name, _ in P["gf_struct"]:
            G[name].data[:, 0, 0] = 1.0 / (g0inv - sinf[name] - dyn[name])
            S[name].data[:, 0, 0] = dyn[name]
        return {"G_iw": G, "Sigma_iw": S, "Sigma_infty": [np.array([[sinf["up_0"]]]), np.array([[sinf["down_0"]]])],
                "orbital_occupations": {"up_0": np.array([0.1]), "down_0": np.array([0.9])},
                "average_order": 0.0, "average_sign": 1.0, "ebimp": {"nelec": 5, "energy": -1.0}}

    monkeypatch.setattr(es, "_adapter", lambda: types.SimpleNamespace(solve_dynamic_imp=solve_dynamic_imp))
    res = es.solve_ebimp_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"], ebimp={"spin_average": True})
    g_avg = 0.5 * sum(1.0 / (g0inv - sinf[n] - dyn[n]) for n in sinf)
    for name, _ in P["gf_struct"]:
        assert np.abs(res["G_iw"][name].data[:, 0, 0] - g_avg).max() < 1e-14
        stot = res["Sigma_iw"][name].data[:, 0, 0] + res["Sigma_infty"][0][0, 0]
        assert np.abs(1.0 / (g0inv - stot) - g_avg).max() < 1e-12
        assert abs(res["orbital_occupations"][name][0] - 0.5) < 1e-14
    assert all(abs(s[0, 0] - 0.5) < 1e-14 for s in res["Sigma_infty"])
    assert abs(json.loads(res["ebimp_diagnostics"])["spin_average_moment"] - 0.8) < 1e-14
    with pytest.raises(ValueError, match="pairing"):
        es._spin_pairs([("up_0", 1), ("up_1", 1)])


# ==========================================================================
# ebimp tier (coqui + triqs + ebimp)
# ==========================================================================

def test_ebimp_u0_gives_g0_and_bare_polarizability():
    _need_ebimp()
    from coqui.dmft.ebimp_solver import solve_ebimp_imp
    P = _problem(U=0.0, eps_d=0.1)
    # restricted (closed-shell, even N): at U = 0 the general reference of an odd-N neighbour sector is exactly
    # degenerate and ebimp stops with "vanishing zeroth-order denominator" instead of skipping that sector
    res = solve_ebimp_imp(P["delta"], P["h0"], P["u_weiss"], P["h_int"],
                          ebimp={"n_bath": 4, "backend": "numpy", "symmetry": "restricted"})
    diag = json.loads(res["ebimp_diagnostics"])
    G0 = 1.0 / (P["iw"] - 0.1 - _delta(P["iw"]))
    dg = np.abs(res["G_iw"]["up_0"].data[:, 0, 0] - G0).max()
    ds = max(np.abs(res["Sigma_iw"]["up_0"].data).max(), np.abs(res["Sigma_infty"][0]).max())
    dpi = np.abs(res["Pi_iw"].data + res["Chi_iw"].data).max()
    print(f"\n[ebimp U=0] fit error {diag['fermion_fit_error']:.2e}, |G - G0| {dg:.2e}, |Sigma| {ds:.2e}, "
          f"|Pi + Chi| {dpi:.2e}, N = {diag['nelec']}, bath spin-orbitals {diag['model']['n_bath_spin_orbitals']}")
    assert diag["fermion_fit_error"] < 1e-8
    assert dg < 1e-7 and ds < 1e-7
    assert dpi < 1e-10                                 # V = D0 = 0: Pi = -chi (1 - U chi)^-1 = -chi
    i0 = int(np.argmin(np.abs(P["inu"])))
    assert res["Chi_iw"].data[i0, 0, 0].real > 0       # coqui sign: chi >= 0


def test_ebimp_static_u0_needs_the_polaron_level_shift():
    """Antiadiabatic Anderson-Holstein impurity (w0 = 8, D0(0) = -1): ED with the explicit boson against the static
    U(0) problem of retardation = "static_u_zb" (Z_B Delta), with and without the level shift D0(0)/2 of
    scf_driver._static_level_shift. Only the shifted static problem reproduces the occupation."""
    _need_ebimp()
    import coqui.dmft.scf_driver as sd
    lam, w0, U, eps = 2.0, 8.0, 1.5, -0.6
    d00 = -2.0 * lam ** 2 / w0
    zb = np.exp(-(lam / w0) ** 2)
    u_pb = np.zeros((3, 1, 1, 1, 1))
    u_pb[0, 0, 0, 0, 0] = d00
    h0s, shift = sd._static_level_shift(np.array([[[eps]]] * 2), u_pb, {"retardation": "static_u_zb"})
    assert abs(shift[0] - d00 / 2) < 1e-14
    cases = {"dynamic": _problem(eps_d=eps, U=U, lam=lam, w0=w0),
             "static, shift": _problem(eps_d=float(h0s[0, 0, 0].real), U=U + d00, bath=(BATH_EPS, BATH_V * zb ** 0.5)),
             "static, no shift": _problem(eps_d=eps, U=U + d00, bath=(BATH_EPS, BATH_V * zb ** 0.5))}
    n = {}
    for key, P in cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sd._solver_inner_loop(None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], 1.0, solver="ebimp",
                                        ebimp={"n_bath": 3, "n_poles": 1, "backend": "numpy", "solver": "ed",
                                               "nb_max": 12, "compute_chi": False})
        n[key] = res["density"]
    print(f"\n[static level shift] n dynamic {n['dynamic']:.5f}, static+shift {n['static, shift']:.5f}, "
          f"static no shift {n['static, no shift']:.5f}")
    assert abs(n["static, shift"] - n["dynamic"]) < 0.03
    assert abs(n["static, no shift"] - n["dynamic"]) > 0.15


@pytest.fixture(scope="module")
def holstein():
    """Anderson-Holstein impurity (U = 1.5, lam = 0.35, w0 = 0.9, discrete bath) through _solver_inner_loop, CC and
    ED on the same fitted Hamiltonian."""
    _need_ebimp()
    import coqui.dmft.scf_driver as sd
    P = _problem(lam=0.35)
    common = {"n_bath": 3, "n_poles": 1, "backend": "numpy"}
    out = {}
    for solver, extra in (("cc", {}), ("ed", {"nb_max": 16})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[solver] = sd._solver_inner_loop(None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], 1.0,
                                                solver="ebimp", ebimp=dict(common, solver=solver, **extra))
    return P, out


def test_ebimp_holstein_cc_matches_ed_and_coqui_conventions(holstein):
    P, out = holstein
    iw, inu = P["iw"], P["inu"]
    i0 = int(np.argmin(np.abs(inu)))
    for solver, res in out.items():
        diag = json.loads(res["ebimp_diagnostics"])
        assert diag["fermion_fit_error"] < 1e-6 and diag["boson_fit_error"] < 1e-6, diag
        chi, pi, w = (res[k].data[:, 0, 0] for k in ("Chi_iw", "Pi_iw", "W_iw"))
        assert chi[i0].real >= 0 and pi[i0].real <= 0
        # Pi = -chi (1 - U chi)^-1 and W - V = U - U chi U - V with U = V + D0 (single orbital)
        U = P["U"] + _d0(inu, P["lam"], P["w0"])
        assert np.abs(pi + chi / (1 - U * chi)).max() < 1e-10
        assert np.abs(w - (U - U * chi * U - P["U"])).max() < 1e-10
        # Dyson with the input Delta: G = [iw - eps_d - Delta - Sigma - Sigma_inf]^-1 (exact bath fit)
        s = res["Sigma_iw"]["up_0"].data[:, 0, 0] + res["Sigma_infty"][0][0, 0]
        g = res["G_iw"]["up_0"].data[:, 0, 0]
        assert np.abs(1.0 / (iw - P["eps_d"] - _delta(iw) - s) - g).max() < 1e-5
        assert abs(res["density"] - 2 * res["orbital_occupations"]["up_0"][0]) < 1e-12
    cc, ed = out["cc"], out["ed"]
    dg = np.abs(cc["G_iw"]["up_0"].data - ed["G_iw"]["up_0"].data).max()
    dchi = np.abs(cc["Chi_iw"].data - ed["Chi_iw"].data).max()
    docc = abs(cc["orbital_occupations"]["up_0"][0] - ed["orbital_occupations"]["up_0"][0])
    print(f"\n[ebimp Holstein] CC vs ED: |dG| {dg:.2e}, |dChi| {dchi:.2e}, |dn| {docc:.2e}; "
          f"n_cc = {cc['orbital_occupations']['up_0'][0]:.6f}")
    assert json.loads(cc["ebimp_diagnostics"])["nelec"] == json.loads(ed["ebimp_diagnostics"])["nelec"]
    assert dg < 5e-3 and dchi < 2e-3 and docc < 1e-3     # ebimp's own bounds for this problem (test_phase10)


def test_ebimp_mu_search_through_the_driver():
    """chemical_potential with ebimp (ED solver, static problem): the final density is the searched one and h0 moves
    the right way (target above the mu = 0 density -> mu_imp > 0)."""
    _need_ebimp()
    import coqui.dmft.scf_driver as sd
    P = _problem(eps_d=-0.2, U=1.0)
    eb = {"n_bath": 3, "solver": "ed", "backend": "numpy", "compute_chi": False}
    n0 = sd._solver_inner_loop(None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], 0.0, solver="ebimp",
                               ebimp=dict(eb))["density"]
    target = n0 + 0.15
    res = sd._solver_inner_loop(None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], target, solver="ebimp",
                                ebimp=dict(eb), chemical_potential={"tolerance": 0.02, "step": 0.1})
    print(f"\n[ebimp mu search] n(mu=0) = {n0:.6f}, target {target:.6f}: mu_imp = {res['mu_imp']:.6f}, "
          f"n = {res['density']:.6f}")
    assert res["mu_imp"] > 0
    assert res["density"] > n0   # reached within 0.02, or the closest side of a T = 0 jump


def test_ebimp_local_moment_spin_average_cc_matches_ed():
    """Half-filled Anderson impurity (U = 2, eps_d = -1) with a weakly coupled, strongly gapped particle-hole
    symmetric bath (levels +-2): 3 sites at half filling, the exact ground state is a local-moment doublet (odd N).
    symmetry = "general" + spin_average (paramagnetic projection) for CC and for ED. CC breaks the symmetry
    (moment > 0.5) and spin_average restores it; ED already averages the degenerate doublet (CC_EDMFT >= 02073c2,
    whose sector walk skips degenerate references), so its pre-average moment is 0."""
    _need_ebimp()
    import coqui.dmft.scf_driver as sd
    bath = (np.array([-2.0, 2.0]), np.array([0.25, 0.25]))
    P = _problem(U=2.0, eps_d=-1.0, bath=bath)
    out = {}
    for solver in ("cc", "ed"):
        out[solver] = sd._solver_inner_loop(None, P["h0"], P["delta"], P["u_weiss"], P["h_int"], 1.0, solver="ebimp",
                                            ebimp={"n_bath": 4, "solver": solver, "symmetry": "general",
                                                   "spin_average": True, "backend": "numpy", "compute_chi": False})
    cc, ed = out["cc"], out["ed"]
    dcc, ded = (json.loads(r["ebimp_diagnostics"]) for r in (cc, ed))
    g_cc, g_ed = cc["G_iw"]["up_0"].data[:, 0, 0], ed["G_iw"]["up_0"].data[:, 0, 0]
    dg = np.abs(g_cc - g_ed).max() / np.abs(g_ed).max()
    print(f"\n[ebimp local moment] N cc/ed {dcc['nelec']}/{ded['nelec']}, moment cc {dcc['spin_average_moment']:.4f} "
          f"ed {ded['spin_average_moment']:.4f}, n cc {cc['orbital_occupations']['up_0'][0]:.6f} "
          f"ed {ed['orbital_occupations']['up_0'][0]:.6f}, max|dG|/max|G| {dg:.2e}, "
          f"bath spin-orbitals {dcc['model']['n_bath_spin_orbitals']}")
    assert ded["nelec"] % 2 == 1 and dcc["nelec"] == ded["nelec"]
    assert dcc["spin_average_moment"] > 0.5
    assert ded["spin_average_moment"] < 1e-8 or ded["spin_average_moment"] > 0.5
    assert np.abs(cc["G_iw"]["up_0"].data - cc["G_iw"]["down_0"].data).max() == 0.0
    assert abs(cc["orbital_occupations"]["up_0"][0] - 0.5) < 1e-6      # particle-hole symmetric
    assert dg < 1e-4   # 2.7e-7 with CC_EDMFT b43c0b4 (job 7724056)
