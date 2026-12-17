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

Unit tests for the causal pole fits of utils.pole_fit (adapol >= 0.2).
"""

import sys
import types

import numpy as np
import pytest

from coqui.utils import pole_fit

adapol = pytest.importorskip("adapol")
needs_adapol_02 = pytest.mark.skipif(not hasattr(adapol, "approx_freq_aaa"), reason="adapol >= 0.2 required")

BETA = 100.0


def _mesh(stats, positive_only):
  k = np.unique(np.concatenate([np.arange(12), np.round(np.geomspace(1, 2000, 50)).astype(int)]))
  n = 2 * k + (1 if stats == "f" else 0)
  if not positive_only:
    n = np.concatenate([-n[::-1], n]) if stats == "f" else np.concatenate([-n[:0:-1], n])
  return 1j * np.pi * n / BETA


def _psd(rng, n, rank, scale):
  v = rng.normal(size=(n, rank)) + 0.3j * rng.normal(size=(n, rank))
  return scale * v @ v.conj().T / rank


def _min_eig(x):
  return np.linalg.eigvalsh(0.5 * (x + np.conj(np.swapaxes(x, -1, -2)))).min()


@needs_adapol_02
def test_exact_fermion_poles_are_recovered():
  """Three fermionic poles with PSD 2x2 weights: recovered to near machine precision with n_poles = 3."""
  rng = np.random.default_rng(1)
  z = _mesh("f", False)
  e = np.array([-0.8, 0.1, 1.3])
  x = np.array([_psd(rng, 2, 1, 0.3) for _ in e])
  f = pole_fit.eval_poles(z, e, x, "f")
  poles, weights, err = pole_fit.fit_poles(f, z, 3, "fermion")
  assert poles.shape == (3,) and weights.shape == (3, 2, 2)
  assert np.allclose(poles, e, atol=1e-8)
  assert err < 1e-10
  assert _min_eig(weights) > -1e-12


@needs_adapol_02
def test_noisy_continuum_fit_is_causal():
  """Noisy fermionic continuum, 4x4: the weights are PSD, the pole count is odd, the error is reported."""
  rng = np.random.default_rng(2)
  z = _mesh("f", False)
  e = np.linspace(-1.5, 1.5, 151)
  x = np.array([_psd(rng, 4, 1, np.sqrt(max(1 - (ee / 1.5) ** 2, 0.0)) * 2.0 / e.size) for ee in e])
  f = pole_fit.eval_poles(z, e, x, "f")
  f = f + 1e-4 * (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape))
  # adapol 0.1 hybfit (sdp) on the same data: max error 0.208 (4 -> 5 poles) and 0.0586 (7 poles)
  for n_poles, ref in ((4, 0.208), (7, 0.0586)):
    poles, weights, err = pole_fit.fit_poles(f, z, n_poles, "f", psd=True)
    assert poles.size % 2 == 1 and poles.size <= n_poles + 1
    assert _min_eig(weights) >= -1e-12
    fit = pole_fit.eval_poles(z, poles, weights, "f")
    assert np.isclose(err, np.abs(fit - f).max())
    assert err < 1.05 * ref


@needs_adapol_02
def test_boson_ph_symmetric_fit():
  """ph-symmetric bosonic data on the w_n >= 0 mesh (with w = 0): real symmetric PSD weights, exact at
  the generating poles, and the z = 0 convention of the kernel (-sum_p X_p)."""
  rng = np.random.default_rng(3)
  z = _mesh("b", True)
  e = np.array([-1.1, -0.4, 0.4, 1.1])
  w = [np.real(_psd(rng, 3, 2, 0.2)) for _ in range(2)]
  x = np.array([w[1], w[0], w[0], w[1]])
  f = pole_fit.eval_poles(z, e, x, "b")
  assert np.allclose(f[0], -x.sum(axis=0))
  poles, weights, err = pole_fit.fit_poles(f, z, 5, "boson")
  assert err < 1e-8 * np.abs(f).max()
  assert _min_eig(weights) > -1e-10
  kept = np.abs(weights).max(axis=(1, 2)) > 1e-8
  assert np.allclose(np.sort(poles[kept]), e, atol=1e-6)


@needs_adapol_02
def test_psd_lstsq_matches_unconstrained_when_inactive_and_projects_otherwise():
  rng = np.random.default_rng(4)
  z = _mesh("f", False)
  poles = np.array([-1.0, -0.2, 0.5, 1.4])
  k = pole_fit.pole_kernel(z, poles, "f")
  x_true = np.array([_psd(rng, 3, 2, 0.2) for _ in poles])
  f = np.einsum("wp,pab->wab", k, x_true)
  x_ls = pole_fit._herm_lstsq(k, f)
  assert np.allclose(x_ls, x_true, atol=1e-10)
  # make one weight indefinite: the constrained solution is PSD and fits better than the projection
  x_bad = x_true.copy()
  x_bad[1] -= 0.15 * np.eye(3)
  f_bad = np.einsum("wp,pab->wab", k, x_bad)
  x_psd = pole_fit._psd_lstsq(k, f_bad, pole_fit._herm_lstsq(k, f_bad))
  assert _min_eig(x_psd) >= -1e-12
  r_psd = np.linalg.norm(pole_fit._residual(k, x_psd, f_bad))
  r_proj = np.linalg.norm(pole_fit._residual(k, pole_fit._psd_project(x_bad), f_bad))
  assert r_psd < r_proj


def test_bath_orbitals_reconstruct_the_weights():
  rng = np.random.default_rng(5)
  poles = np.array([-0.5, 0.3])
  x = np.array([_psd(rng, 3, 2, 1.0), _psd(rng, 3, 1, 1.0)])
  energies, hyb, x_trunc = pole_fit.bath_orbitals(poles, x)
  assert energies.size == 3 and hyb.shape == (3, 3)
  z = _mesh("f", False)
  assert np.allclose(pole_fit.eval_poles(z, energies, x_trunc, "f"), pole_fit.eval_poles(z, poles, x, "f"))


def test_old_adapol_raises_a_clear_error(monkeypatch):
  """An adapol without approx_freq_aaa (the 0.1 API) is refused with a message naming the version."""
  fake = types.ModuleType("adapol")
  fake.hybfit = lambda *a, **k: None
  fake.__file__ = "/fake/adapol/__init__.py"
  monkeypatch.setitem(sys.modules, "adapol", fake)
  with pytest.raises(ImportError, match=r"adapol >= 0\.2"):
    pole_fit.fit_poles(np.ones(4), 1j * np.arange(1, 5), 1, "f")
