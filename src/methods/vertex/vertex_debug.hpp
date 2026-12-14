#ifndef COQUI_VERTEX_DEBUG_HPP
#define COQUI_VERTEX_DEBUG_HPP

/**
 * The debug interface for the vertex code's diagnostic switches.
 * The switches are keys of a process-wide registry filled from the TOML string
 *     vertex_debug = "sigdyn_route=poles, dynbse_union=0, scf_causality_meter=0"
 * (comma-separated key=value pairs; a bare key means "1"), with the environment variable COQUI_<KEY uppercased> as the
 * fallback when a key is not set in the TOML. Keys are documented at their consumers; `vertex_debug::list()` logs the
 * registry once at startup (MBPT_drivers).
 *
 * No switch may be dropped, misread or sourced silently:
 *  - set() ABORTS on a key that is not in known_keys() below. known_keys() is the authoritative list: every key a consumer
 *    reads (grep 'vertex_debug::(number|flag|text|get)\("<key>"' and the "// vertex_debug: <key>" tags under src/, tests
 *    included) must be in it. A consumer key that is missing here is still READ (get / number / flag / text never check
 *    the list), but cannot be set from the TOML until it is added -- the abort names the list.
 *  - keys are case-insensitive: both set() and get() lowercase them.
 *  - number() ABORTS on a value it cannot parse, and number() / flag() accept "true" / "false", "on" / "off",
 *    "yes" / "no" as 1 / 0 (flag() also aborts on an unparseable value).
 *  - a value taken from the environment fallback COQUI_<KEY> is logged ONCE per key at level 1 as a [WARNING]: an inherited
 *    shell variable changes the run without appearing in the input file.
 *  - the registry is process-wide and every MBPT driver section calls set() with ITS OWN vertex_debug string (MBPT_drivers.cpp,
 *    one call per gw / evgw / qpgw section; calls do not accumulate). set() therefore CLEARS the registry first, so a later
 *    section of the same process does not inherit the switches of an earlier one. Sections that never call set()
 *    (hf, gf2, ...) keep whatever the last vertex section set -- they read at most the scf_causality_* and scf_causal_proj*
 *    switches of scf_loop.
 */

#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <algorithm>
#include <cctype>

#include "utilities/check.hpp"
#include "IO/app_loggers.h"

namespace methods {
namespace vertex_debug {

  /** Every vertex_debug key a consumer under src/ reads, lowercased. Keep it sorted; add a key HERE when adding
   *  a consumer (set() aborts on anything else). */
  inline std::set<std::string> const &known_keys() {
    static const std::set<std::string> k = {
        "allreduce_chunk", "cache_w_device", "cache_w_redist", "dyn_dev_extra_gb", "dyn_dressed", "dyn_fam_fuse", "dyn_host_pin_gb",
        "dyn_lu_threads", "dyn_r1_fuse", "dyn_rung_gram", "dyn_rung_pair", "dyn_rung_proj", "dyn_rung_recon_check", "dyn_rung_recon_host_gb", "dyn_rung_recon_stage", "dyn_view_sub", "dynbse_cb_gemm",
        "dynbse_collapse_loop", "dynbse_dev_batch", "dynbse_dev_kbig", "dynbse_dev_nres", "dynbse_dev_rung_fuse", "dynbse_dev_sigma",
        "dynbse_dev_stream", "dynbse_dev_stream_check", "dynbse_dev_stream_g", "dynbse_dev_stream_layout", "dynbse_dev_stream_nb",
        "dynbse_dev_stream_unit", "dynbse_dev_unit", "dynbse_group_sched", "dynbse_unit_times", "sym_unfold_verbose", "sym_unfold_check", "sc_unfold_check", "sc_unfold_rcond", "dynbse_l0_active", "dynbse_l0_asm_gemm",
        "dynbse_l0_device", "dynbse_l0_fused", "dynbse_l0_fz_bench", "dynbse_l0_fz_cfg", "dynbse_l0_pb", "dynbse_refit_loop",
        "dynbse_ritz", "dynbse_sq_cache", "dynbse_tfold", "dynbse_tkeep", "dynbse_union", "dynbse_vmask", "eps_readout_device",
        "eta_device", "head_meter", "inject_device", "interp_cache", "kd_blas_threads", "keep_host_w", "l2_blas_threads",
        "ladder_cond_abort", "ladder_cond_all_nu", "ladder_cond_block", "ladder_cond_iters", "ladder_cond_warn", "lin_static_limit", "park_w_device",
        "pi_hooks_device", "rung_dump", "rung_pi_corrected", "rung_dump_exit", "rung_rank", "sc_wcache_rows", "scf_causality_abort", "scf_causality_matrix", "scf_causality_meter",
        "scf_causal_proj", "scf_causal_proj_maxit", "scf_causal_proj_tol", "scf_causal_proj_rho", "scf_causal_proj_wmax",
        "scf_causal_proj_wmin", "scf_causal_proj_nw", "scf_causal_proj_select", "scf_causal_proj_warn", "scf_causal_proj_device", "scf_causal_proj_dump",
        "sigdyn_bases_cache", "sigdyn_blas_threads", "sigdyn_dev_acc_rows", "sigdyn_dev_dump_slots", "sigdyn_ckpt_keep", "sigdyn_ckpt_tol", "sigdyn_ckpt_tol_g", "sigdyn_families", "sigdyn_finish_device", "sigdyn_gram",
        "sigdyn_grid_tol", "sigdyn_legs", "sigdyn_route", "sigdyn_sketch", "sigdyn_test_nnu", "sigdyn_test_nq",
        "sigma_allow_nonconserving", "sigma_preflight", "sigpair_ibz_diag", "sigpair_ibz_dump", "sym_dt", "sym_fold_conv", "sym_fold_dt",
        "sym_trev_notrans", "trev_w_check", "vertex_rdecay", "w0_dyson_device", "wbar_dump", "wbar_dump_exit", "wbar_load"
    };
    return k;
  }
  /** the known keys as one line (for the abort message) */
  inline std::string known_keys_list() {
    std::string s;
    for (auto const &k : known_keys()) s += (s.empty() ? "" : ", ") + k;
    return s;
  }

  /** RETIRED keys -> what replaced them. set() aborts on them with that message (never "unknown key", never ignored), and the
   *  environment fallback is checked the same way (retired_check). */
  inline std::map<std::string, std::string> const &retired_keys() {
    static const std::map<std::string, std::string> k = {
        {"dyn_rung_rank", "the frequency-factorized dynamic rung is an input feature now: pol_vertex_dyn_rung_rank = R (fixed rank) "
                          "and / or pol_vertex_dyn_rung_tol = e (the smallest rank meeting the rung-level error e); its time "
                          "functions are computed once per W update and shared by the P and Sigma passes"},
        {"dyn_rung_build_rank", "the per-tau rung built from factorized matrices was a diagnostic of the per-call time "
                                "functions, which no longer exist; use pol_vertex_dyn_rung_rank / pol_vertex_dyn_rung_tol"}};
    return k;
  }

  inline std::map<std::string, std::string> &registry() { static std::map<std::string, std::string> r; return r; }

  inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
  }

  /** parse "k1=v1, k2=v2, k3" into the registry. The registry is CLEARED first (one call per driver section, see
   *  the header), and an unknown key aborts with the list of known keys. */
  inline void set(std::string const &spec) {
    auto trim = [](std::string s) {
      const auto b = s.find_first_not_of(" \t"), e = s.find_last_not_of(" \t");
      return (b == std::string::npos) ? std::string() : s.substr(b, e - b + 1);
    };
    registry().clear();
    size_t pos = 0;
    while (pos <= spec.size()) {
      const size_t nxt = spec.find(',', pos);
      const std::string item = trim(spec.substr(pos, (nxt == std::string::npos ? spec.size() : nxt) - pos));
      if (not item.empty()) {
        const size_t eq = item.find('=');
        const std::string key = lower(trim(eq == std::string::npos ? item : item.substr(0, eq)));
        utils::check(retired_keys().count(key) == 0, "vertex_debug: the key \"{}\" (in vertex_debug = \"{}\") is RETIRED: {}. ABORTING.",
                     key, spec, retired_keys().count(key) ? retired_keys().at(key) : std::string());
        utils::check(known_keys().count(key) > 0,
                     "vertex_debug: unknown key \"{}\" in vertex_debug = \"{}\" (an unknown key would be stored and "
                     "never read, i.e. the requested switch would silently not happen). Fix the spelling; the known keys are: {}.",
                     key, spec, known_keys_list());
        registry()[key] = (eq == std::string::npos) ? std::string("1") : trim(item.substr(eq + 1));
      }
      if (nxt == std::string::npos) break;
      pos = nxt + 1;
    }
  }

  /** the value of a key: the TOML registry first, then the environment variable COQUI_<KEY>. The key is matched
   *  case-insensitively, and an environment-sourced value is logged once per key as a [WARNING]. */
  inline std::optional<std::string> get(std::string const &key_in) {
    const std::string key = lower(key_in);
    auto it = registry().find(key);
    if (it != registry().end()) return it->second;
    std::string env = "COQUI_" + key;
    std::transform(env.begin(), env.end(), env.begin(), [](unsigned char c) { return std::toupper(c); });
    if (const char *e = std::getenv(env.c_str())) {
      static std::mutex mtx;
      static std::set<std::string> logged;
      bool first = false;
      {
        std::lock_guard<std::mutex> lk(mtx);
        first = logged.insert(key).second;
      }
      if (first)
        app_log(1, "  [WARNING] vertex_debug {} = {} taken from the environment ({})", key, std::string(e), env);
      return std::string(e);
    }
    return std::nullopt;
  }
  /** "true" / "on" / "yes" -> 1, "false" / "off" / "no" -> 0, else a number consumed in full; nullopt = garbage */
  inline std::optional<double> parse_number(std::string const &v_in) {
    const std::string v = lower(v_in);
    if (v == "true" or v == "on" or v == "yes") return 1.0;
    if (v == "false" or v == "off" or v == "no") return 0.0;
    try {
      size_t used = 0;
      const double d = std::stod(v, &used);
      if (v.find_first_not_of(" \t", used) != std::string::npos) return std::nullopt;   // trailing garbage ("1x", "0.5,3")
      return d;
    } catch (...) {
      return std::nullopt;
    }
  }
  /** a boolean switch: set and not "0" / "false" / "off" / "no" (an unparseable value aborts) */
  inline bool flag(std::string const &key) {
    auto v = get(key);
    if (not v) return false;
    if (v->find_first_not_of(" \t") == std::string::npos) return false;   // "key=" (empty value): off
    auto d = parse_number(*v);
    utils::check(d.has_value(),
                 "vertex_debug: switch \"{}\" = \"{}\" is not a boolean (use 1 / 0, true / false, on / off, yes / no).",
                 lower(key), *v);
    return *d != 0.0;
  }
  /** a numeric switch with a default (an unparseable value aborts) */
  inline double number(std::string const &key, double dflt) {
    auto v = get(key);
    if (not v) return dflt;
    auto d = parse_number(*v);
    utils::check(d.has_value(),
                 "vertex_debug: \"{}\" = \"{}\" is not a number (true / false, on / off, yes / no are read as 1 / 0). The "
                 "default {} is not substituted for a malformed value; fix the value.", lower(key), *v, dflt);
    return *d;
  }
  /** a string switch with a default */
  inline std::string text(std::string const &key, std::string const &dflt) {
    auto v = get(key);
    return v ? *v : dflt;
  }
  /** abort when a retired key reaches a consumer through the environment fallback COQUI_<KEY> (set() catches the TOML) */
  inline void retired_check() {
    for (auto const &[k, why] : retired_keys()) {
      std::string env = "COQUI_" + k;
      std::transform(env.begin(), env.end(), env.begin(), [](unsigned char c) { return std::toupper(c); });
      utils::check(std::getenv(env.c_str()) == nullptr, "vertex_debug: the environment variable {} sets the RETIRED key \"{}\": {}. "
                   "ABORTING.", env, k, why);
    }
  }
  /** the registry as one line ("" when empty) */
  inline std::string list() {
    std::string s;
    for (auto const &[k, v] : registry()) s += (s.empty() ? "" : ", ") + k + "=" + v;
    return s;
  }

} // namespace vertex_debug
} // namespace methods

#endif // COQUI_VERTEX_DEBUG_HPP
