/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==========================================================================
 */

#ifndef COQUI_METHODS_GW_LINE_LQSGW_HPP
#define COQUI_METHODS_GW_LINE_LQSGW_HPP

/**
 * Linearized quasiparticle self-consistent GW on the line at T = 0 (driver scheme "lqsgw").
 *
 * The sector fits of each k (fit_sigma_sectors) are a real-pole representation of the correlation self-energy,
 *     Sigma_c(w) = sum_l g_l / (w - w_l),      w and w_l relative to mu (the vertex of the line),
 * whose bases have no pole in (-ghh, gpp) around mu, so its value and slope at mu are the s -> 0 limits along the rays
 * (analytic in the gap; no closure, no continuation):
 *     S0 = Sigma_c(0)       = - sum_l g_l / w_l,
 *     S1 = dSigma_c/dw |_0  = - sum_l g_l / w_l^2.
 * The fitted residues are Hermitian only to the fit accuracy: S0, S1 are Hermitized and the anti-Hermitian parts are
 * reported; S1 is not guaranteed <= 0, hence the check lambda_min(Z^-1) > 0. The closure's upfolded form (d_j, W_j,
 * g_j = W_j W_j^dag) gives the same S0, S1 to the closure tolerance (test only: it carries the closure noise floor).
 * With K = H0 + F - mu + S0 and Z^-1 = 1 - S1 (>= 1), the quasiparticle Hamiltonian is
 *     H_QP - mu = Z^1/2 K Z^1/2,
 * the form of methods/SCF/qp/linearized_qp.hpp (Sigma(iw) ~ A + iw B, A = S0, B = S1), here taken on the real axis at
 * T = 0 instead of a fit at the lowest Matsubara frequencies. A pole of Sigma_c within pole_tol of mu (a metal, or a
 * gap that closed) is an error: the expansion at w = 0 does not exist there.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "configuration.hpp"
#include "nda/nda.hpp"
#include "nda/linalg.hpp"
#include "mpi3/communicator.hpp"
#include "utilities/check.hpp"
#include "methods/GW_line/closure.hpp"

namespace methods::gw_line {

struct lqsgw_k_t {
  nda::array<ComplexType, 2> Hrel_qp;   ///< (nb, nb) H_QP - mu = Z^1/2 K Z^1/2 (Hermitian)
  nda::array<ComplexType, 2> S0;        ///< (nb, nb) Sigma_c(mu) (Hermitized)
  nda::array<ComplexType, 2> S1;        ///< (nb, nb) dSigma_c/dw at mu (Hermitized)
  nda::array<double, 1> zqp;            ///< (nb) <v_n | Z | v_n> over the eigenvectors of Hrel_qp (ascending energies)
  nda::array<double, 1> eqp;            ///< (nb) eigenvalues of Hrel_qp, ascending
  double zinv_min = 0.0;                ///< smallest eigenvalue of Z^-1 = 1 - S1
  double z_max    = 0.0;                ///< largest eigenvalue of Z (sanity bound)
  double antiherm = 0.0;                ///< max |anti-Hermitian part| of S0, S1 before Hermitization
  double wmin     = std::numeric_limits<double>::max();   ///< min_l |w_l|
};

namespace detail_lqsgw {
inline nda::array<ComplexType, 2> hermitize(nda::array<ComplexType, 2> const &A, double *antiherm = nullptr) {
  const long n = A.extent(0);
  nda::array<ComplexType, 2> H(n, n);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) {
      H(i, j) = 0.5 * (A(i, j) + std::conj(A(j, i)));
      if (antiherm) *antiherm = std::max(*antiherm, std::abs(0.5 * (A(i, j) - std::conj(A(j, i)))));
    }
  return H;
}
} // namespace detail_lqsgw

/**
 * One k: Hrel (nb, nb) = H0 + F - mu (KS basis); w (np) mu-relative real poles with residue matrices g (np, nb, nb) (the
 * sector fits sigma_poles_t, or the closure's upfolded form). k is only used in error messages.
 */
inline lqsgw_k_t lqsgw_kpoint(nda::array<ComplexType, 2> const &Hrel, nda::array<double, 1> const &w,
                              nda::array<ComplexType, 3> const &g, double pole_tol, long k = -1) {
  const long nb = Hrel.extent(0), np = w.size();
  utils::check(Hrel.extent(1) == nb and g.extent(0) == np and g.extent(1) == nb and g.extent(2) == nb,
               "gw_line lqsgw: shape mismatch (k = {})", k);
  lqsgw_k_t r;
  nda::array<ComplexType, 2> S0(nb, nb), S1(nb, nb);
  S0() = ComplexType(0.0);
  S1() = ComplexType(0.0);
  for (long l = 0; l < np; ++l) {
    r.wmin = std::min(r.wmin, std::abs(w(l)));
    utils::check(std::abs(w(l)) > pole_tol,
                 "gw_line lqsgw: a Sigma_c pole at w - mu = {:.3e} Ha (k = {}, |w| <= lqsgw_pole_tol = {:.1e}): the expansion at mu "
                 "needs a gapped system; use beta > 0 for metals",
                 w(l), k, pole_tol);
    const double a = 1.0 / w(l), b = a * a;
    for (long p = 0; p < nb; ++p)
      for (long q = 0; q < nb; ++q) {
        S0(p, q) -= g(l, p, q) * a;
        S1(p, q) -= g(l, p, q) * b;
      }
  }
  r.S0 = detail_lqsgw::hermitize(S0, &r.antiherm);
  r.S1 = detail_lqsgw::hermitize(S1, &r.antiherm);
  // Z^-1 = 1 - S1 and its inverse square root (Hermitian)
  nda::matrix<ComplexType> Zinv(nb, nb);
  for (long p = 0; p < nb; ++p)
    for (long q = 0; q < nb; ++q) Zinv(p, q) = (p == q ? 1.0 : 0.0) - r.S1(p, q);
  auto [lz, Uz] = nda::linalg::eigenelements(Zinv);
  r.zinv_min = lz(0);
  for (long n = 1; n < nb; ++n) r.zinv_min = std::min(r.zinv_min, lz(n));
  utils::check(r.zinv_min > 0.0, "gw_line lqsgw: Z^-1 = 1 - dSigma/dw is not positive definite at k = {} (min eigenvalue {:.3e})",
               k, r.zinv_min);
  r.z_max = 1.0 / r.zinv_min;
  // Z^1/2 = U diag(lz^-1/2) U^dag, Z = U diag(lz^-1) U^dag (gemm)
  nda::matrix<ComplexType> Uh(Uz), Uf(Uz);
  for (long n = 0; n < nb; ++n) {
    Uh(nda::range::all, n) *= 1.0 / std::sqrt(lz(n));
    Uf(nda::range::all, n) *= 1.0 / lz(n);
  }
  nda::matrix<ComplexType> Zh = Uh * nda::dagger(Uz), Zf = Uf * nda::dagger(Uz);
  nda::array<ComplexType, 2> K(nb, nb);
  for (long p = 0; p < nb; ++p)
    for (long q = 0; q < nb; ++q) K(p, q) = Hrel(p, q) + r.S0(p, q);
  nda::matrix<ComplexType> Km(detail_lqsgw::hermitize(K));
  nda::matrix<ComplexType> Hq = Zh * Km * Zh;
  r.Hrel_qp = detail_lqsgw::hermitize(nda::array<ComplexType, 2>(Hq));
  auto [eq, Vq] = nda::linalg::eigenelements(nda::matrix<ComplexType>(r.Hrel_qp));
  r.eqp = nda::array<double, 1>(eq);
  r.zqp = nda::array<double, 1>(nb);
  nda::matrix<ComplexType> ZV = Zf * Vq;   // z_n = <v_n|Z|v_n>
  for (long n = 0; n < nb; ++n) {
    ComplexType z = 0.0;
    for (long p = 0; p < nb; ++p) z += std::conj(Vq(p, n)) * ZV(p, n);
    r.zqp(n) = std::real(z);
  }
  return r;
}

/// The closure's upfolded form Sigma_c(w) = W (w - d)^-1 W^dag as (w, g) residue matrices (tests: S0, S1 vs the sector fits).
inline std::pair<nda::array<double, 1>, nda::array<ComplexType, 3>> lqsgw_upfold_residues(nda::array<double, 1> const &d,
                                                                                           nda::array<ComplexType, 2> const &W) {
  const long np = d.size(), nb = W.extent(0);
  nda::array<ComplexType, 3> g(np, nb, nb);
  for (long j = 0; j < np; ++j)
    for (long p = 0; p < nb; ++p)
      for (long q = 0; q < nb; ++q) g(j, p, q) = W(p, j) * std::conj(W(q, j));
  return {nda::array<double, 1>(d), std::move(g)};
}

struct lqsgw_step_out_t {
  nda::array<ComplexType, 3> Hrel_qp;   ///< (nk, nb, nb) H_QP - mu of this iteration (unmixed)
  nda::array<double, 2> zqp;            ///< (nk, nb) Z_qp of the eigenvectors (ascending energies)
  double zinv_min = std::numeric_limits<double>::max();
  double z_max    = 0.0;
  double antiherm = 0.0;
  double wmin     = std::numeric_limits<double>::max();
  double fit_res_p = 0.0, fit_res_h = 0.0;   ///< max over k of max|S - K g| / max|S| at the nodes (particle, hole sector)
};

namespace detail_lqsgw {
/// relative residual of one sector fit: max_{z,p,q} |S(z) - sum_l g_l / (z - w_l)| / max |S| (gemm over the flattened nb^2)
inline double sector_residual(nda::array<ComplexType, 1> const &zeta, nda::array<ComplexType, 3> const &S,
                              nda::array<double, 1> const &w, nda::array<ComplexType, 3> const &g, long l0, long r) {
  const long nz = zeta.size(), nb2 = S.extent(1) * S.extent(2);
  double smax = 0.0;
  for (auto const &x : S) smax = std::max(smax, std::abs(x));
  if (smax == 0.0) return 0.0;
  nda::matrix<ComplexType> K(nz, r), G(r, nb2), Sm(nz, nb2);
  for (long iz = 0; iz < nz; ++iz)
    for (long l = 0; l < r; ++l) K(iz, l) = 1.0 / (zeta(iz) - w(l0 + l));
  for (long l = 0; l < r; ++l)
    for (long a = 0; a < nb2; ++a) G(l, a) = g.data()[(l0 + l) * nb2 + a];
  for (long iz = 0; iz < nz; ++iz)
    for (long a = 0; a < nb2; ++a) Sm(iz, a) = S.data()[iz * nb2 + a];
  nda::matrix<ComplexType> D = Sm - K * G;
  double dmax = 0.0;
  for (auto const &x : D) dmax = std::max(dmax, std::abs(x));
  return dmax / smax;
}
} // namespace detail_lqsgw

/**
 * All k: Hrel (nk, nb, nb) = H0 + F - mu; Sig_p / Sig_h: the rows of this rank (k_rows = their global k; replicated rows:
 * every rank holds all k and the k are dealt round robin). Collective over comm (sum reduction of disjoint k blocks).
 */
inline lqsgw_step_out_t lqsgw_step(boost::mpi3::communicator &comm, nda::array<ComplexType, 3> const &Hrel,
                                   nda::array<ComplexType, 4> const &Sig_p, nda::array<ComplexType, 4> const &Sig_h,
                                   std::vector<long> const &k_rows, bool distributed, nda::array<ComplexType, 1> const &zeta,
                                   line_basis_t const &bp, line_basis_t const &bh, double pole_tol) {
  auto all      = nda::range::all;
  const long nk = Hrel.extent(0), nb = Hrel.extent(1);
  lqsgw_step_out_t out;
  out.Hrel_qp = nda::array<ComplexType, 3>(nk, nb, nb);
  out.zqp     = nda::array<double, 2>(nk, nb);
  out.Hrel_qp() = ComplexType(0.0);
  out.zqp()     = 0.0;
  for (long l = 0; l < long(k_rows.size()); ++l) {
    const long k = k_rows[l];
    if (not distributed and k % comm.size() != comm.rank()) continue;
    nda::array<ComplexType, 3> Sp(Sig_p(l, all, all, all)), Sh(Sig_h(l, all, all, all));
    auto sp = fit_sigma_sectors(bp, bh, zeta, Sp, Sh);   // the real-pole Sigma_c itself: no closure (its noise floor)
    nda::array<ComplexType, 2> Hk(Hrel(k, all, all));
    auto r = lqsgw_kpoint(Hk, sp.w, sp.g, pole_tol, k);
    // fit_sigma_sectors stores the hole poles first (bh.rank), then the particle poles (bp.rank)
    out.fit_res_h = std::max(out.fit_res_h, detail_lqsgw::sector_residual(zeta, Sh, sp.w, sp.g, 0, bh.rank));
    out.fit_res_p = std::max(out.fit_res_p, detail_lqsgw::sector_residual(zeta, Sp, sp.w, sp.g, bh.rank, bp.rank));
    out.Hrel_qp(k, all, all) = r.Hrel_qp;
    out.zqp(k, all)          = r.zqp;
    out.zinv_min             = std::min(out.zinv_min, r.zinv_min);
    out.z_max                = std::max(out.z_max, r.z_max);
    out.antiherm             = std::max(out.antiherm, r.antiherm);
    out.wmin                 = std::min(out.wmin, r.wmin);
  }
  if (comm.size() > 1) {
    comm.all_reduce_in_place_n(out.Hrel_qp.data(), out.Hrel_qp.size(), std::plus<>{});
    comm.all_reduce_in_place_n(out.zqp.data(), out.zqp.size(), std::plus<>{});
    out.zinv_min = comm.all_reduce_value(out.zinv_min, boost::mpi3::min<>{});
    out.z_max    = comm.all_reduce_value(out.z_max, boost::mpi3::max<>{});
    out.antiherm = comm.all_reduce_value(out.antiherm, boost::mpi3::max<>{});
    out.wmin     = comm.all_reduce_value(out.wmin, boost::mpi3::min<>{});
    out.fit_res_p = comm.all_reduce_value(out.fit_res_p, boost::mpi3::max<>{});
    out.fit_res_h = comm.all_reduce_value(out.fit_res_h, boost::mpi3::max<>{});
  }
  return out;
}

} // namespace methods::gw_line

#endif
