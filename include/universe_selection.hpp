// Copyright 2026 Pierre Talbot

#ifndef TURBO_UNIVERSE_SELECTION_HPP
#define TURBO_UNIVERSE_SELECTION_HPP

#include <algorithm>
#include <string>
#include "battery/utility.hpp"
#include "lala/zinterval.hpp"
#include "lala/pir.hpp"
#include "universe_kind.hpp"

/** \file universe_selection.hpp
 * The preprocessing is always performed over 64-bit intervals with infinity arithmetic (`Itv64Inf`).
 * Once the root node is preprocessed, we select the lightest universe that is sound for solving the instance.
 *
 * It is enough to look at the root node.
 * The domains only shrink during the search, and a propagator returns immediately when one of its domains is empty.
 * Therefore, a propagator only computes on bounds that are inside the domains of the root node, and all its intermediate results are bounded by these domains.
 */

using Itv32Bounded = lala::ZInterval<int, lala::BoundedArithmetic<int>>;
using Itv32Inf = lala::ZInterval<int, lala::InfinityArithmetic<int>>;
using Itv64Inf = lala::ZInterval<long long int, lala::InfinityArithmetic<long long int>>;

template <class Itv>
constexpr const char* name_of_abstract_domain() {
  if constexpr(std::is_same_v<Itv, Itv32Bounded>) { return "pir_itv32_bounded_z"; }
  else if constexpr(std::is_same_v<Itv, Itv32Inf>) { return "pir_itv32_z"; }
  else {
    static_assert(std::is_same_v<Itv, Itv64Inf>, "Unknown abstract domain.");
    return "pir_itv64_z";
  }
}

struct UniverseSelection {
  /** The lightest universe that is sound, and that does not lose any solution. */
  UniverseKind kind;
  /** Why the lighter universes are rejected (empty if there is none). */
  std::string reason;
};

/** Select the lightest universe for solving the constraints `iprop` on the variables of `store`, where `VT` is the type of the bounds of the lighter universes (`int` in Turbo, smaller types are useful for testing):
 *   - `B32` (`BoundedArithmetic<VT>`): the domains are finite, and no computation can overflow `VT`.
 *   - `INF32` (`InfinityArithmetic<VT>`): the domains are finite and representable in `VT`, but a computation can overflow.
 *     The overflows are saturated. No pruning is lost, because a value that is not representable is outside of all the domains.
 *   - `INF64`: the other cases.
 *     In particular, a variable with an infinite bound can be fixed to a value that is not representable in `VT`.
 */
template <class VT, class Store, class IProp>
UniverseSelection select_universe(const Store& store, const IProp& iprop) {
  static_assert(sizeof(VT) <= sizeof(int), "The products of two bounds must be representable in 64 bits.");
  using lala::PIROp;
  using wide = long long int;
  /** The minimal and maximal values of `VT` represent the infinities.
   * We further keep one value free on each side, so a saturated bound (`largest()` or `smallest()`) is never in a domain. */
  constexpr wide limit = static_cast<wide>(battery::limits<VT>::inf()) - 2;
  auto magnitude = [&](int x) {
    return std::max(std::abs(static_cast<wide>(store[x].lb().load())), std::abs(static_cast<wide>(store[x].ub().load())));
  };
  auto domain = [&](int x) {
    return "[" + std::to_string(store[x].lb().load()) + ", " + std::to_string(store[x].ub().load()) + "]";
  };

  for(int i = 0; i < store.vars(); ++i) {
    if(store[i].lb().is_top() || store[i].ub().is_top()) {
      return {UniverseKind::INF64, "the variable " + std::to_string(i) + " has an infinite bound"};
    }
    // The increment is for the strict inequalities and the branching decisions.
    if(magnitude(i) + 1 > limit) {
      return {UniverseKind::INF64, "the domain " + domain(i) + " of the variable " + std::to_string(i) + " is too large"};
    }
  }

  /** From here, all the magnitudes are below 2^31, so nothing overflows in `wide`. */
  for(int i = 0; i < store.vars(); ++i) {
    // The width of a domain is computed when branching.
    if(static_cast<wide>(store[i].ub().load()) - static_cast<wide>(store[i].lb().load()) > limit) {
      return {UniverseKind::INF32, "the width of the domain " + domain(i) + " of the variable " + std::to_string(i) + " can overflow"};
    }
  }
  for(int i = 0; i < iprop.num_deductions(); ++i) {
    auto bytecode = iprop.load_deduce(i);
    wide x = magnitude(bytecode.x);
    wide y = magnitude(bytecode.y);
    wide z = magnitude(bytecode.z);
    /** The largest intermediate result, in absolute value, of `tell` and `ask` on `x = y <op> z`. */
    wide largest;
    switch(bytecode.op) {
      case PIROp::ZADD: largest = std::max({y + z, x + z, x + y}); break;
      case PIROp::ZMUL: largest = y * z; break;
      case PIROp::ZTDIV:
      case PIROp::ZFDIV:
      case PIROp::ZCDIV:
      case PIROp::ZEDIV: largest = std::max((x + 1) * z + 1, y + 1); break;
      // These operators only compute the predecessor or successor of a bound.
      case PIROp::ZMIN:
      case PIROp::ZMAX:
      case PIROp::ZEQ:
      case PIROp::ZLEQ: largest = 0; break;
      default: largest = limit + 1; break;
    }
    if(largest > limit) {
      return {UniverseKind::INF32, std::string("the constraint x = y ") + lala::string_of_sig(symbol_of(bytecode.op))
        + " z can overflow, with x in " + domain(bytecode.x) + ", y in " + domain(bytecode.y) + " and z in " + domain(bytecode.z)};
    }
  }
  return {UniverseKind::B32, ""};
}

#endif
