// Copyright 2023 Pierre Talbot

#ifndef TURBO_COMMON_SOLVING_HPP
#define TURBO_COMMON_SOLVING_HPP

#include <atomic>
#include <algorithm>
#include <chrono>
#include <thread>
#include <csignal>
#include <random>
#include <fstream>
#include <string>
#include <type_traits>

#include "config.hpp"
#include "statistics.hpp"

#include "battery/utility.hpp"
#include "battery/allocator.hpp"
#include "battery/vector.hpp"
#include "battery/shared_ptr.hpp"

#include "lala/vstore.hpp"
#include "lala/zinterval.hpp"
#include "lala/pir.hpp"
#include "lala/fixpoint.hpp"

#include "lala/simplifier.hpp"

#include "search_strategy.hpp"
#include "interpretation.hpp"

#include "lala/flatzinc_parser.hpp"
#include "lala/tcn_parser.hpp"
#include "lala/tcn_writer.hpp"

#ifdef WITH_XCSP3PARSER
  #include "lala/XCSP3_parser.hpp"
#endif

using namespace lala;

/** Selection of the abstract universe.
 *
 * The preprocessing is always performed over 64-bit intervals with infinity arithmetic (`Itv64Inf`).
 * Once the root node is preprocessed, we select the lightest universe that is sound for solving the instance.
 *
 * It is enough to look at the root node.
 * The domains only shrink during the search, and a propagator returns immediately when one of its domains is empty.
 * Therefore, a propagator only computes on bounds that are inside the domains of the root node, and all its intermediate results are bounded by these domains.
 */

using Itv16Bounded = lala::ZInterval<short, lala::BoundedArithmetic<short>>;
using Itv16Inf = lala::ZInterval<short, lala::InfinityArithmetic<short>>;
using Itv32Bounded = lala::ZInterval<int, lala::BoundedArithmetic<int>>;
using Itv32Inf = lala::ZInterval<int, lala::InfinityArithmetic<int>>;
using Itv64Inf = lala::ZInterval<long long int, lala::InfinityArithmetic<long long int>>;
using ItvFloatBounded = lala::ZInterval<float, lala::BoundedArithmetic<float>>;
using ItvFloatInf = lala::ZInterval<float, lala::InfinityArithmetic<float>>;
using ItvDoubleBounded = lala::ZInterval<double, lala::BoundedArithmetic<double>>;
using ItvDoubleInf = lala::ZInterval<double, lala::InfinityArithmetic<double>>;

/** Call `f(std::type_identity<Itv>{})` where `Itv` is the type of the intervals of the universe `kind`. */
template <class F>
auto dispatch_universe(UniverseKind kind, F&& f) {
  switch(kind) {
    case UniverseKind::B16: return f(std::type_identity<Itv16Bounded>{});
    case UniverseKind::INF16: return f(std::type_identity<Itv16Inf>{});
    case UniverseKind::B32: return f(std::type_identity<Itv32Bounded>{});
    case UniverseKind::INF32: return f(std::type_identity<Itv32Inf>{});
    case UniverseKind::BFLOAT: return f(std::type_identity<ItvFloatBounded>{});
    case UniverseKind::INFFLOAT: return f(std::type_identity<ItvFloatInf>{});
    case UniverseKind::BDOUBLE: return f(std::type_identity<ItvDoubleBounded>{});
    case UniverseKind::INFDOUBLE: return f(std::type_identity<ItvDoubleInf>{});
    default: assert(kind == UniverseKind::INF64); return f(std::type_identity<Itv64Inf>{});
  }
}

template <class Itv>
constexpr const char* name_of_abstract_domain() {
  if constexpr(std::is_same_v<Itv, Itv16Bounded>) { return "pir_itv16_bounded_z"; }
  else if constexpr(std::is_same_v<Itv, Itv16Inf>) { return "pir_itv16_z"; }
  else if constexpr(std::is_same_v<Itv, Itv32Bounded>) { return "pir_itv32_bounded_z"; }
  else if constexpr(std::is_same_v<Itv, Itv32Inf>) { return "pir_itv32_z"; }
  else if constexpr(std::is_same_v<Itv, ItvFloatBounded>) { return "pir_itv_float_bounded_z"; }
  else if constexpr(std::is_same_v<Itv, ItvFloatInf>) { return "pir_itv_float_z"; }
  else if constexpr(std::is_same_v<Itv, ItvDoubleBounded>) { return "pir_itv_double_bounded_z"; }
  else if constexpr(std::is_same_v<Itv, ItvDoubleInf>) { return "pir_itv_double_z"; }
  else {
    static_assert(std::is_same_v<Itv, Itv64Inf>, "Unknown abstract domain.");
    return "pir_itv64_z";
  }
}

/** Check that the constraints `iprop` on the variables of `store` can be solved over the universe `Itv` without losing any solution.
 *   - `Itv64Inf` is always sound.
 *   - Otherwise, the domains must be finite and representable in `Itv`.
 *     In particular, a variable with an infinite bound can be fixed to a value that is not representable.
 *   - With a bounded arithmetic, moreover, no computation can overflow.
 *     With an infinity arithmetic, the overflows are saturated.
 *     No pruning is lost, because a value that is not representable is outside of all the domains.
 * \return An empty string if `Itv` is sound, otherwise the reason why it is not. */
template <class Itv, class Store, class IProp>
std::string why_unsound(const Store& store, const IProp& iprop) {
  if constexpr(std::is_same_v<Itv, Itv64Inf>) { return ""; }
  using lala::PIROp;
  using Arith = typename Itv::arithmetic_type;
  using wide = long long int;
  /** We keep one value free on each side, so a saturated bound (`largest()` or `smallest()`) is never in a domain. */
  constexpr wide limit = static_cast<wide>(Arith::largest()) - 1;
  auto magnitude = [&](int x) {
    return std::max(std::abs(static_cast<wide>(store[x].lb().load())), std::abs(static_cast<wide>(store[x].ub().load())));
  };
  auto domain = [&](int x) {
    return "[" + std::to_string(store[x].lb().load()) + ", " + std::to_string(store[x].ub().load()) + "]";
  };

  for(int i = 0; i < store.vars(); ++i) {
    if(store[i].lb().is_top() || store[i].ub().is_top()) {
      return "the variable " + std::to_string(i) + " has an infinite bound";
    }
    // The increment is for the strict inequalities and the branching decisions.
    if(magnitude(i) >= limit) {
      return "the domain " + domain(i) + " of the variable " + std::to_string(i) + " is too large";
    }
  }

  if constexpr(Itv::is_bounded) {
    /** The width of a domain might not be representable in `Itv`, but it is computed in 64 bits when branching (`ZInterval::count`).
     * The products are saturated because two domains representable in `double` can overflow `wide`. */
    auto mul = [](wide a, wide b) { return battery::saturating_mul(a, b); };
    auto add = [](wide a, wide b) { return battery::saturating_add(a, b); };
    for(int i = 0; i < iprop.num_deductions(); ++i) {
      auto bytecode = iprop.load_deduce(i);
      wide x = magnitude(bytecode.x);
      wide y = magnitude(bytecode.y);
      wide z = magnitude(bytecode.z);
      /** The largest intermediate result, in absolute value, of `tell` and `ask` on `x = y <op> z`. */
      wide largest;
      switch(bytecode.op) {
        case PIROp::ZADD: largest = std::max({y + z, x + z, x + y}); break;
        case PIROp::ZMUL: largest = mul(y, z); break;
        case PIROp::ZTDIV:
        case PIROp::ZFDIV:
        case PIROp::ZCDIV:
        case PIROp::ZEDIV: largest = std::max(add(mul(x + 1, z), 1), y + 1); break;
        // These operators only compute the predecessor or successor of a bound.
        case PIROp::ZMIN:
        case PIROp::ZMAX:
        case PIROp::ZEQ:
        case PIROp::ZLEQ: largest = 0; break;
        default: largest = limit + 1; break;
      }
      if(largest > limit) {
        return std::string("the constraint x = y ") + lala::string_of_sig(symbol_of(bytecode.op))
          + " z can overflow, with x in " + domain(bytecode.x) + ", y in " + domain(bytecode.y) + " and z in " + domain(bytecode.z);
      }
    }
  }
  return "";
}

struct UniverseSelection {
  /** The lightest universe that is sound. */
  UniverseKind kind;
  /** Why the previous universe, in the order of `select_universe`, is rejected (empty if there is none). */
  std::string reason;
};

/** Select the lightest sound universe for solving the constraints `iprop` on the variables of `store`.
 * `INF16` is sound when the domains fit in 16 bits but a computation can overflow, but `B32` is usually faster.
 * The floating-point universes are only selected explicitly, by the option `-universe`. */
template <class Store, class IProp>
UniverseSelection select_universe(const Store& store, const IProp& iprop) {
  UniverseSelection selection{UniverseKind::INF64, ""};
  for(UniverseKind kind : {UniverseKind::B16, UniverseKind::B32, UniverseKind::INF32, UniverseKind::INF64}) {
    std::string reason = dispatch_universe(kind, [&]<class Itv>(std::type_identity<Itv>) { return why_unsound<Itv>(store, iprop); });
    if(reason.empty()) {
      selection.kind = kind;
      break;
    }
    selection.reason = reason;
  }
  return selection;
}

static std::atomic<bool> got_signal;
static void (*prev_sigint)(int);
static void (*prev_sigterm)(int);

void signal_handler(int signum)
{
  std::signal(SIGINT, signal_handler); // re-arm
  std::signal(SIGTERM, signal_handler); // re-arm
  got_signal = true; // volatile
  if (signum == SIGINT && prev_sigint != SIG_DFL && prev_sigint != SIG_IGN) {
    (*prev_sigint)(signum);
  }
  if (signum == SIGTERM && prev_sigterm != SIG_DFL && prev_sigterm != SIG_IGN) {
    (*prev_sigterm)(signum);
  }
}

void block_signal_ctrlc() {
  prev_sigint = std::signal(SIGINT, signal_handler);
  prev_sigterm = std::signal(SIGTERM, signal_handler);
}

template <class A>
bool must_quit(A& a) {
  if(static_cast<bool>(got_signal)) {
    a.prune();
    return true;
  }
  return false;
}

/** Check if the timeout of the current execution is exceeded and returns `false` otherwise.
 * It also update the statistics relevant to the solving duration and the exhaustive flag if we reach the timeout.
 */
template <class A, class Timepoint>
bool check_timeout(A& a, const Timepoint& start) {
  a.stats.update_timer(Timer::OVERALL, start);
  if(a.config.timeout_ms == 0) {
    return true;
  }
  if(a.stats.time_ms_of(Timer::OVERALL) >= static_cast<int64_t>(a.config.timeout_ms)) {
    if(a.config.verbose_solving) {
      printf("%% CPU: Timeout reached.\n");
    }
    a.prune();
    return false;
  }
  return true;
}

/** This is a simple wrapper aimed at giving a unique type to the allocator, to use them in AbstractDeps. */
template <class Alloc, size_t n>
struct UniqueAlloc {
  Alloc allocator;
  UniqueAlloc() = default;
  CUDA UniqueAlloc(const Alloc& alloc): allocator(alloc) {}
  UniqueAlloc(const UniqueAlloc& alloc) = default;
  UniqueAlloc(UniqueAlloc&& alloc) = default;
  UniqueAlloc& operator=(const UniqueAlloc& alloc) = default;
  UniqueAlloc& operator=(UniqueAlloc&& alloc) = default;
  CUDA void* allocate(size_t bytes) {
    return allocator.allocate(bytes);
  }
  CUDA void deallocate(void* data) {
    allocator.deallocate(data);
  }
};

template <class Alloc, size_t n>
struct UniqueLightAlloc {
  CUDA void* allocate(size_t bytes) {
    return Alloc{}.allocate(bytes);
  }
  CUDA void deallocate(void* data) {
    Alloc{}.deallocate(data);
  }
};

/** This class is parametrized by a universe of discourse, which is the domain of the variables in the store and various allocators:
 * - BasicAllocator: default allocator, used to allocate abstract domains, the environment, storing intermediate results, etc.
 * - PropAllocator: allocator used for the PC abstract domain, to allocate the propagators.
 * - StoreAllocator: allocator used for the store, to allocate the variables.
 *
 * Normally, you should use the fastest memory for the store, then for the propagators and then for the rest.
 */
template <class Universe,
  class BasicAllocator,
  class PropAllocator,
  class StoreAllocator>
struct AbstractDomains {
  using universe_type = typename Universe::basic_type;

  /** Version of the abstract domains with a simple allocator, to represent the best solutions. */
  using LIStore = VStore<universe_type, BasicAllocator>;

  using IStore = VStore<Universe, StoreAllocator>;
  using IProp = PIR<IStore, PropAllocator>; // Interval Propagators using the TNF representation of propagators.
  using ISimplifier = Simplifier<IProp, BasicAllocator>;
  using strategies_type = SearchStrategies<BasicAllocator>;

  using basic_allocator_type = BasicAllocator;
  using prop_allocator_type = PropAllocator;
  using store_allocator_type = StoreAllocator;

  using this_type = AbstractDomains<Universe, BasicAllocator, PropAllocator, StoreAllocator>;

  struct tag_copy_cons{};
  struct tag_gpu_block_copy{};

  /** We copy `other` in a new element, and ignore every variable not used in a GPU block.
   * This is because copying everything in each block is very slow.
   *
   * NOTE: It is not the allocation itself that is slow, I think it calling many copy constructors for atomic variables (note that in simplifier we have an atomic memory if the underlying domain has one).
  */
  template <class U2, class BasicAlloc2, class PropAllocator2, class StoreAllocator2>
  CUDA AbstractDomains(const tag_gpu_block_copy&,
    bool enable_sharing, // `true` if the propagators are not in the shared memory.
    const AbstractDomains<U2, BasicAlloc2, PropAllocator2, StoreAllocator2>& other,
    const BasicAllocator& basic_allocator = BasicAllocator(),
    const PropAllocator& prop_allocator = PropAllocator(),
    const StoreAllocator& store_allocator = StoreAllocator())
   : basic_allocator(basic_allocator)
   , prop_allocator(prop_allocator)
   , store_allocator(store_allocator)
   , solver_output(basic_allocator)
   , config(other.config, basic_allocator)
   , stats(other.stats)
   , env(basic_allocator)
   , minimize_obj_var(other.minimize_obj_var)
   , store(store_allocator)
   , iprop(prop_allocator)
   , simplifier(basic_allocator)
   , best(basic_allocator)
   , objective(other.objective)
   , strategies(other.strategies, basic_allocator)
  {
    iprop_types.aty = other.iprop_types.aty;
    iprop_types.sub.aty = other.iprop_types.sub.aty;
    AbstractDeps<BasicAllocator, PropAllocator, StoreAllocator> deps{enable_sharing, basic_allocator, prop_allocator, store_allocator};
    store = deps.template clone<IStore>(other.store);
    iprop = deps.template clone<IProp>(other.iprop);
    // `best` is not shared with the other abstract elements: it is a store of its own, holding the
    // best solution found so far.
    if constexpr(std::is_same_v<universe_type, typename U2::basic_type>) {
      best = battery::allocate_shared<LIStore, BasicAllocator>(basic_allocator, *other.best, basic_allocator);
    }
    else {
      // The universe changes between the preprocessing and the solving, when there is no solution yet.
      // All the variables of `other.best` are at top, which cannot be converted to a bounded universe.
      assert(other.best->is_top());
      best = battery::allocate_shared<LIStore, BasicAllocator>(basic_allocator, other.best->vars(), basic_allocator);
    }
  }

  template <class U2, class BasicAlloc2, class PropAllocator2, class StoreAllocator2>
  CUDA AbstractDomains(const AbstractDomains<U2, BasicAlloc2, PropAllocator2, StoreAllocator2>& other,
    const BasicAllocator& basic_allocator = BasicAllocator(),
    const PropAllocator& prop_allocator = PropAllocator(),
    const StoreAllocator& store_allocator = StoreAllocator(),
    const tag_copy_cons& tag = tag_copy_cons{})
   : AbstractDomains(tag_gpu_block_copy{}, false, other, basic_allocator, prop_allocator, store_allocator)
  {
    solver_output = other.solver_output;
    env = other.env;
    simplifier = battery::allocate_shared<ISimplifier, BasicAllocator>(basic_allocator, *other.simplifier, typename ISimplifier::light_copy_tag{}, iprop, basic_allocator);
  }

  CUDA AbstractDomains(const this_type& other,
    const BasicAllocator& basic_allocator = BasicAllocator(),
    const PropAllocator& prop_allocator = PropAllocator(),
    const StoreAllocator& store_allocator = StoreAllocator())
   : this_type(other, basic_allocator, prop_allocator, store_allocator, tag_copy_cons{})
  {}

  template <class Alloc>
  CUDA AbstractDomains(const Configuration<Alloc>& config,
   const BasicAllocator& basic_allocator = BasicAllocator(),
   const PropAllocator& prop_allocator = PropAllocator(),
   const StoreAllocator& store_allocator = StoreAllocator())
  : basic_allocator(basic_allocator)
  , prop_allocator(prop_allocator)
  , store_allocator(store_allocator)
  , config(config, basic_allocator)
  , stats(0,0,false,config.print_statistics)
  , env(basic_allocator)
  , solver_output(basic_allocator)
  , store(store_allocator)
  , iprop(prop_allocator)
  , simplifier(basic_allocator)
  , best(basic_allocator)
  , strategies(basic_allocator)
  {
    if(config.subproblems_power != -1) {
      size_t num_subproblems = 1;
      num_subproblems <<= config.subproblems_power;
      stats.eps_num_subproblems = num_subproblems;
    }
  }

  AbstractDomains(AbstractDomains&& other) = default;

  BasicAllocator basic_allocator;
  PropAllocator prop_allocator;
  StoreAllocator store_allocator;

  abstract_ptr<IStore> store;
  abstract_ptr<IProp> iprop;
  // The abstract types of `iprop` and of its sub-domain `store`: the variables are declared in `env` under the abstract type of `store`.
  lala::atypes<IProp> iprop_types;
  abstract_ptr<ISimplifier> simplifier;
  // The best solution found so far. It is a store of its own, not shared with `store`.
  abstract_ptr<LIStore> best;

  // The objective of the problem, or a satisfaction objective if the problem has none.
  Objective objective;
  // The search strategies, in the order they must be applied along a branch of the search tree.
  strategies_type strategies;

  // The environment of variables, storing the mapping between variable's name and their representation in the abstract domains.
  VarEnv<BasicAllocator> env;

  // Information about the output of the solutions expected by MiniZinc.
  SolverOutput<BasicAllocator> solver_output;

  // The barebones architecture only supports minimization.
  // In case of maximization, we create a new objective variable that is the negation of the original one.
  AVar minimize_obj_var;

  Configuration<BasicAllocator> config;
  Statistics<BasicAllocator> stats;

  /** The abstract type of the variables of `store` in `env`. */
  CUDA AType store_aty() const {
    return iprop_types.sub.aty;
  }

  CUDA void allocate(int num_vars, bool with_simplifier) {
    env = VarEnv<basic_allocator_type>{basic_allocator};
    // The order matters: the abstract type of the store is 0 and the one of the propagators is 1 (see the annotation `abstract(n)`).
    iprop_types.sub.aty = env.extends_abstract_dom();
    store = battery::allocate_shared<IStore, StoreAllocator>(store_allocator, num_vars, store_allocator);
    iprop_types.aty = env.extends_abstract_dom();
    iprop = battery::allocate_shared<IProp, PropAllocator>(prop_allocator, store, prop_allocator);
    if(with_simplifier) {
      simplifier = battery::allocate_shared<ISimplifier, BasicAllocator>(basic_allocator, store_aty(), iprop, basic_allocator);
    }
    best = battery::allocate_shared<LIStore, BasicAllocator>(basic_allocator, num_vars, basic_allocator);
    objective = Objective{};
    strategies = strategies_type(basic_allocator);
    if(config.verbose_solving) {
      printf("%% Abstract domain allocated.\n");
    }
  }

private:
  // We first try to interpret, and if it does not work, we interpret again with the diagnostics mode turned on.
  CUDA bool interpret_and_diagnose_and_tell(const FormulaArena<basic_allocator_type>& arena) {
    IDiagnostics diagnostics;
    if(!interpret_and_tell_cn(*iprop, iprop_types, arena, env, objective, strategies, diagnostics)) {
      IDiagnostics diagnostics2;
      interpret_and_tell_cn<true>(*iprop, iprop_types, arena, env, objective, strategies, diagnostics2);
      diagnostics2.print();
      return false;
    }
    return true;
  }

public:
  /** Interpret the formula held by `arena` (the conjunction of its roots). */
  CUDA bool interpret(const FormulaArena<basic_allocator_type>& arena) {
    if(config.verbose_solving) {
      printf("%% Interpreting the formula...\n");
    }
    if(!interpret_and_diagnose_and_tell(arena)) {
      return false;
    }
    if(config.print_ast) {
      printf("%% Interpreted AST:\n");
      Arena interpreted(basic_allocator);
      interpreted.print(deinterpret_in(typed(*iprop, iprop_types), env, interpreted), true);
      printf("\n");
    }
    if(config.verbose_solving) {
      printf("%% Formula has been interpreted.\n");
    }
    /** If some variables were added during the interpretation, we must resize `best` as well.
     * If we don't do it now, it will be done during the solving (when extracting a solution) which will lead to a resize of the underlying store.
     * The problem is that the resize will be done on the device! If it was allocated in managed memory, it will be now reallocated in device memory, leading to a segfault later on.
    */
    if(store->vars() != best->vars()) {
      store->extract(*best);
      best->join_top();
    }
    if(objective.is_minimization()) {
      minimize_obj_var = objective.objective_var();
    }
    else if(objective.is_maximization()) {
      auto minobj = env.variable_of("__MINIMIZE_OBJ");
      assert(minobj.has_value());
      assert(minobj->get().avar_of(store_aty()).has_value());
      minimize_obj_var = minobj->get().avar_of(store_aty()).value();
    }
    stats.variables = store->vars();
    stats.constraints = iprop->num_deductions();
    push_default_strategy();
    return true;
  }

  using Arena = FormulaArena<basic_allocator_type>;

  /** Parse a constraint network in the FlatZinc, XCSP3 or TCN format into `arena` (the conjunction of its roots).
   * The formula is then syntactically simplified in place (stage `eval`).
  */
  void parse_cn(Arena& arena) {
    bool parsed = false;
    if(config.input_format() == InputFormat::FLATZINC) {
      parsed = parse_flatzinc(std::string(config.problem_path.data()), arena, solver_output);
    }
#ifdef WITH_XCSP3PARSER
    else if(config.input_format() == InputFormat::XCSP3) {
      parsed = parse_xcsp3(std::string(config.problem_path.data()), arena, solver_output);
    }
#endif
    else if(config.input_format() == InputFormat::TCN) {
      parsed = parse_tcn(std::string(config.problem_path.data()), arena, solver_output);
    }
    if(!parsed) {
      std::cerr << "Could not parse input file." << std::endl;
      exit(EXIT_FAILURE);
    }

    if(config.verbose_solving) {
      printf("%% Input file parsed\n");
    }
    if(config.print_ast) {
      printf("%% Parsed AST:\n");
      arena.print();
      printf("\n");
    }
    // The TCN format is a lower-level language (Booleans are integers), hence it is not checked.
    if(config.input_format() != InputFormat::TCN) {
      WFDiagnostic<basic_allocator_type> diag;
      if(!is_wellformed(arena, VarEnv<basic_allocator_type>(), diag)) {
        printf("%% The input formula is not well-formed.\n");
        diag.print();
        exit(EXIT_FAILURE);
      }
      if(config.verbose_solving) {
        printf("%% Input formula is well-formed.\n");
      }
    }
    stats.print_stat("parsed_variables", num_quantified_vars(arena));
    stats.print_stat("parsed_constraints", num_constraints(arena));
    eval(arena);
    if(config.verbose_solving) {
      printf("%% Formula syntactically simplified.\n");
    }
    if(config.print_ast) {
      printf("%% Simplified AST:\n");
      arena.print();
      printf("\n");
    }
  }

  // Given maximize(x), add the variable __MINIMIZE_OBJ with constraint __MINIMIZE_OBJ = -x, right after maximize(x).
  void add_minimize_objective_var(Arena& arena, const typename Arena::Existential& max_var) {
    battery::vector<Term, basic_allocator_type> rs(basic_allocator);
    rs.reserve(arena.roots().size() + 2);
    for(size_t i = 0; i < arena.roots().size(); ++i) {
      Term root = arena.roots()[i];
      rs.push_back(root);
      if(arena.is_app_of(root, sig::MAXIMIZE) && arena.child(root, 0).is_var()) {
        SymID minimize_obj("__MINIMIZE_OBJ");
        const auto& sort = battery::get<1>(max_var);
        Term x = arena.child(root, 0);
        rs.push_back(arena.make_exists(minimize_obj, sort));
        Term neg = arena.make(sort.is_real() ? sig::RNEG : sig::ZNEG, {x});
        rs.push_back(arena.make(sort.is_real() ? sig::REQ : sig::ZEQ, {Term::var(minimize_obj), neg}));
      }
    }
    arena.set_roots(battery::span<const Term>(rs.data(), rs.size()));
  }

  void print_preprocessing_stats(const SimplifierStats& preprocessing_stats) const {
    stats.print_array_stat("preprocessing_icse_eliminated_constraints", preprocessing_stats.eliminated_constraints_by_icse_, [](const auto& v) { return string_of_array(v, [](auto v) { return std::to_string(v); }); });
    stats.print_array_stat("preprocessing_algsimp_eliminated_constraints", preprocessing_stats.eliminated_constraints_by_as_, [](auto v) { return std::to_string(v); });
    stats.print_array_stat("preprocessing_algsimp_eliminated_eq_constraints", preprocessing_stats.eliminated_equality_constraints_, [](auto v) { return std::to_string(v); });
    stats.print_array_stat("preprocessing_entailment_eliminated_constraints", preprocessing_stats.eliminated_entailed_constraints_, [](auto v) { return std::to_string(v); });
    stats.print_array_stat("preprocessing_eliminated_variables", preprocessing_stats.eliminated_useless_variables_, [](auto v) { return std::to_string(v); });
  }

  /** The preprocessing of the formula held by `arena`: each stage rewrites the formula in place. */
  void preprocess_tcn(Arena& arena) {
    ternarize(arena, VarEnv<BasicAllocator>(), {0,1,2});
    battery::vector<Term, basic_allocator_type> extra(basic_allocator);
    normalize(arena, extra);
    size_t num_vars = num_quantified_vars(arena);
    allocate(num_vars, true);
    if(!interpret(arena)) {
      exit(EXIT_FAILURE);
    }
    analyze_tcn("tcn");
    simplifier->init_env(env);
    if(config.disable_simplify) {
      /** Even when we don't simplify, we still need to initialize the equivalence classes.
       * This is necessary to call `print_variable` on `simplifier` when finding a solution. */
      simplifier->initialize(num_vars, 0);
      return;
    }
    // The TNF is the roots of the arena: the simplifier edits them in place.
    battery::span<const Term> tnf = arena.roots();
    simplifier->initialize_tnf(num_vars, arena, tnf);
    SimplifierStats preprocessing_stats;
    UB<bool> has_changed = true;
    GaussSeidelIteration fp_engine;
    /** We apply several preprocessing steps until we reach a fixpoint. */
    while(!iprop->is_bot() && has_changed) {
      has_changed = false;
      preprocessing_stats.prepare_next_iteration();
      fp_engine.fixpoint(iprop->num_deductions(),
        [&](size_t i) { return iprop->deduce(i); },
        [&](){ return iprop->is_bot(); },
        has_changed);
      if(has_changed) {
        simplifier->meet_equivalence_classes();
      }
      has_changed.join(simplifier->algebraic_simplify(arena, preprocessing_stats));
      simplifier->eliminate_entailed_constraints(arena, tnf, preprocessing_stats,
        [&](Term constraint) {
          IDiagnostics diagnostics;
          typename IProp::template ask_type<basic_allocator_type> ask_value;
          bool ok = interpret_ask_in(typed(*iprop, iprop_types), arena, constraint, env, ask_value, diagnostics);
          assert(ok);
          return ok && iprop->ask(ask_value);
        });
      // if(num_vars < 1000000) { // otherwise ICSE is too slow, needs to be improved.
        has_changed.join(simplifier->i_cse(arena, tnf, preprocessing_stats));
      // }
      if(has_changed) {
        simplifier->meet_equivalence_classes();
      }
      // In theory, this could be done only at the end, but as we are statistics freak, we do it at every iteration to know how many variables are eliminated at each step.
      simplifier->eliminate_useless_variables(arena, tnf, preprocessing_stats);
    }
    print_preprocessing_stats(preprocessing_stats);
    simplifier->deinterpret(arena, true);
    // The extra-logical formulas (objective, search strategies) are added back, substituted.
    for(size_t i = 0; i < extra.size(); ++i) {
      arena.push_root(simplifier->substitute(arena, extra[i]));
    }
    if(config.verbose_solving) {
      printf("%% Formula simplified.\n");
    }
    num_vars = num_quantified_vars(arena);
    if(iprop->is_bot()) {
      return;
    }
    // if no variable remains, the problem is trivially satisfiable, but we still might need to enumerate the solutions.
    if(num_vars == 0) {
      return;
    }
    // The blocks replaced by the stages are reclaimed before the second interpretation.
    arena.compact();
    arena.shrink_to_fit();
    allocate(num_vars, false);
    if(!interpret(arena)) {
      exit(EXIT_FAILURE);
    }
    analyze_tcn("preprocessed_tcn");
  }

  /** Load a TCN file directly into the abstract domain, skipping ternarization,
   *  normalization and simplification. Constraints are interpreted in the exact
   *  order they appear in the file. */
  void load_tcn(Arena& arena) {
    size_t num_vars = num_quantified_vars(arena);
    allocate(num_vars, true);
    iprop->disable_sort_bytecodes();
    if(!interpret(arena)) {
      exit(EXIT_FAILURE);
    }
    analyze_tcn("tcn");
    simplifier->init_env(env);
    simplifier->initialize(num_vars, 0);
  }

  void dump_preprocessed_tcn_if_needed() {
    if(config.dump_preprocessed_tcn.size() == 0) {
      return;
    }
    if(store->is_bot() || iprop->is_bot()) {
      std::cerr << "Cannot dump preprocessed TCN because the abstract state is bottom." << std::endl;
      exit(EXIT_FAILURE);
    }
    std::ofstream out(config.dump_preprocessed_tcn.data());
    if(!out) {
      std::cerr << "Cannot open preprocessed TCN output file " << config.dump_preprocessed_tcn.data() << std::endl;
      exit(EXIT_FAILURE);
    }
    // A maximization objective is already encoded in the network by `minimize_obj_var`.
    write_preprocessed_tcn(out, *store, *iprop, objective.is_optimization() ? minimize_obj_var.vid() : -1);
    // The last strategy is the default one: it is added again when the file is loaded.
    for(int i = 0; i + 1 < strategies.size(); ++i) {
      write_tcn_search(out, string_of_variable_order(strategies[i].var_order),
        string_of_value_order(strategies[i].val_order), strategies[i].vars);
    }
    if(config.verbose_solving) {
      printf("%% Preprocessed TCN written to %s\n", config.dump_preprocessed_tcn.data());
    }
  }

  const char* name_of_entailed_removal() const {
    #ifdef TURBO_NO_ENTAILED_PROP_REMOVAL
      return "deactivated";
    #else
      return "by_indexes_scan";
    #endif
  }

  void preprocess() {
    auto start = stats.start_timer_host();
    Arena arena(basic_allocator);
    parse_cn(arena);
    if(!config.disable_network_analysis) {
        analyze_cn(arena);
    }
    stats.print_stat("preprocessing_abstract_domain", name_of_abstract_domain<universe_type>());
    stats.print_stat("entailed_prop_removal", name_of_entailed_removal());
    auto max_var = find_maximize_var(arena);
    if(max_var.has_value()) {
      auto max_var_decl = find_existential_of(arena, max_var.value());
      if(max_var_decl.has_value()) {
        add_minimize_objective_var(arena, max_var_decl.value());
      }
    }
    if(config.input_format() == InputFormat::TCN) {
      load_tcn(arena);
    }
    else {
      preprocess_tcn(arena);
    }
    dump_preprocessed_tcn_if_needed();
    push_eps_strategy();
    std::mt19937 random_generator(config.seed);
    ::shuffle_random_strategies(strategies, store_aty(), store->vars(), random_generator);
    stats.stop_timer(Timer::PREPROCESSING, start);
    stats.print_timing_stat("preprocessing_time", Timer::PREPROCESSING);
    stats.print_mzn_end_stats();
  }

private:
  /** The search strategies declared in the model do not necessarily cover every variable of the
   * store, in particular the variables introduced by ternarization, and a model may declare no
   * strategy at all. We therefore add a last strategy ranging over the whole store (an empty set
   * of variables means "all the variables of the store"): without it, `split` finds no variable
   * to branch on, the subtree is skipped and the search is not exhaustive.
   * It must come last so that it does not override the strategies declared in the model. */
  CUDA void push_default_strategy() {
    battery::vector<AVar, basic_allocator_type> vars(basic_allocator);
    strategies.push_back(StrategyType<basic_allocator_type>(
      VariableOrder::FIRST_FAIL, ValueOrder::MIN, std::move(vars)));
  }

  void push_eps_strategy() {
    if(config.eps_var_order == "default") {
      return;
    }
    auto var_strat = variable_order_of_string(config.eps_var_order);
    if(!var_strat.has_value()) {
      printf("Unrecognized option `-eps_var_order %s`\n", config.eps_var_order.data());
      exit(EXIT_FAILURE);
    }
    auto value_strat = value_order_of_string(config.eps_value_order);
    if(!value_strat.has_value()) {
      printf("Unrecognized option `-eps_value_order %s`\n", config.eps_value_order.data());
      exit(EXIT_FAILURE);
    }
    ::push_eps_strategy(strategies, var_strat.value(), value_strat.value());
  }

  template <class F>
  void analyze_cn(const F& f) const {
    if(config.verbose_solving) {
      printf("%% Analyzing the constraint network before preprocessing and ternarization...\n");
    }
    auto stats_fcn = analyze_formula(f);
    stats.print_stat("fcn_variables", stats_fcn.num_vars);
    stats.print_stat("fcn_constraints", stats_fcn.num_cons);
    if(config.verbose_solving > 1) {
      printf("%%     (A constraint is a formula occuring in a non-reified context).\n");
    }
    stats.print_stat("fcn_var_occurrences", stats_fcn.num_var_occurrences);
    stats.print_dict_stat("fcn_histogram_symbols", stats_fcn.ops,
      [](const auto& key) { return "'" + std::string(string_of_sig_txt(key)) + "'"; },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the number of times a function or predicate symbol occurs in the formula. Top-level conjunctions and unary constraints are discarded.)\n");
    }
    stats.print_dict_stat("fcn_histogram_reified_predicates", stats_fcn.reified_predicates,
      [](const auto& key) { return "'" + std::string(string_of_sig_txt(key)) + "'"; },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Count all the predicate symbols occuring in the formula in a reified context, e.g., below a NOT, OR, or inside an arithmetic expression).\n");
    }
    stats.print_dict_stat("fcn_histogram_vars_degree", stats_fcn.histogram_vars_degree,
      [](const auto& key) { return std::to_string(key); },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the degree of the variables in the formula: histogram_vars_degree[var_degree] = number of variables with degree var_degree in the formula. Repetition of variables in the same constraints are counted).\n");
    }
    stats.print_dict_stat("fcn_histogram_constraints_degree", stats_fcn.histogram_contraints_degree,
      [](const auto& key) { return "('" + std::string(string_of_sig_txt(key.first)) + "', " + std::to_string(key.second) + ")"; },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the degree of the constraints in the formula: histogram_constraints_degree[(predicate_symbol, constraint_degree)] = number of constraints of symbol predicate_symbol with degree constraint_degree in the formula).\n");
    }
  }

  struct TCNStatistics {
    std::unordered_map<SymID, size_t> ops;
    std::unordered_map<SymID, size_t> reified_predicates;
    std::vector<size_t> vars_occurrences;

    std::unordered_map<size_t, size_t> histogram_assigned_vars_degree;
    std::unordered_map<size_t, size_t> histogram_unassigned_vars_degree;
    std::unordered_map<size_t, size_t> histogram_vars_dom_size;

    size_t num_unassigned_var_occurrences = 0;
    size_t num_assigned_var_occurrences = 0;
    size_t num_assigned_vars = 0;
    size_t num_unbounded_vars = 0;

    TCNStatistics(size_t num_vars):
      vars_occurrences(num_vars, 0) {}
  };

  /** Analyze a TCN, similarly to `analyze_formula` but specialized to TCN.
   * Since there are no constant in a TCN, we also distinguish between assigned and unassigned variables.
   */
  void analyze_tcn(std::string prefix_tcn_stat) const {
    stats.print_stat(prefix_tcn_stat + "_variables", store->vars());
    stats.print_stat(prefix_tcn_stat + "_constraints", iprop->num_deductions());
    TCNStatistics stats_tcn(store->vars());
    if(config.disable_network_analysis) {
      return;
    }
    if(config.verbose_solving) {
      printf("%% Analyzing the ternary constraint network...\n");
    }
    for(int i = 0; i < iprop->num_deductions(); ++i) {
      bytecode_type bytecode = iprop->load_deduce(i);
      stats_tcn.vars_occurrences[bytecode.x]++;
      stats_tcn.vars_occurrences[bytecode.y]++;
      stats_tcn.vars_occurrences[bytecode.z]++;
      /** We count the number of occurrences of each operator.
       * Because TCN has only <= and = as comparison operators, their negation is obtained using `0 = (y = z)` for `y != z` and `0 = (y <= z)` for `y > z`.
       * If we used `analyze_formula` on TCN, such operators would be counted as reified predicates since `0` and `1` are variables in TCN.
       * Furthermore, we would not be able to distinguish between `=` and `!=` predicates.
       * Here, we check the domain of the variable `x` to see if it is a singleton domain or not, in order to decide whether we have a reified predicate or not.
       */
      auto xdom = iprop->project(bytecode.x);
      SymID op = symbol_of(bytecode.op);
      // = and <= cases.
      if(is_arithmetic_comparison(op)) {
        // Not reified case.
        if(xdom.lb().load() == xdom.ub().load()) {
          // Negated case.
          if(xdom.lb().load() == 0) {
            stats_tcn.ops[negate_arithmetic_comparison(op)]++;
          }
          else {
            stats_tcn.ops[op]++;
          }
        }
        // Reified case.
        else {
          stats_tcn.ops[op]++;
          stats_tcn.reified_predicates[op]++;
        }
      }
      // Arithmetic operators case.
      else {
        stats_tcn.ops[op]++;
      }
    }
    for(size_t i = 0; i < store->vars(); ++i) {
      auto card = (*store)[i].count();
      if(card.is_top()) {
        stats_tcn.num_unbounded_vars++;
      }
      else {
        stats_tcn.histogram_vars_dom_size[card.load()]++;
      }
      if(card.is_top() || card.load() > 2) {
        stats_tcn.histogram_unassigned_vars_degree[stats_tcn.vars_occurrences[i]]++;
        stats_tcn.num_unassigned_var_occurrences += stats_tcn.vars_occurrences[i];
      }
      else if(card.load() == 2) {
        stats_tcn.num_assigned_vars++;
        stats_tcn.histogram_assigned_vars_degree[stats_tcn.vars_occurrences[i]]++;
        stats_tcn.num_assigned_var_occurrences += stats_tcn.vars_occurrences[i];
      }
    }

    stats.print_stat(prefix_tcn_stat + "_assigned_variables", stats_tcn.num_assigned_vars);
    stats.print_stat(prefix_tcn_stat + "_unbounded_variables", stats_tcn.num_unbounded_vars);
    stats.print_stat(prefix_tcn_stat + "_unassigned_var_occurrences", stats_tcn.num_unassigned_var_occurrences);
    stats.print_stat(prefix_tcn_stat + "_assigned_var_occurrences", stats_tcn.num_assigned_var_occurrences);
    stats.print_dict_stat(prefix_tcn_stat + "_histogram_symbols", stats_tcn.ops,
      [](const auto& key) { return "'" + std::string(string_of_sig_txt(key)) + "'"; },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the number of times a function or predicate symbol `op` occurs in each ternary constraint `x = y op z`.)\n");
    }
    stats.print_dict_stat(prefix_tcn_stat + "_histogram_reified_predicates", stats_tcn.reified_predicates,
      [](const auto& key) { return "'" + std::string(string_of_sig_txt(key)) + "'"; },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Count all the predicate symbols `op` in ternary constraint `x = y op z` such that `x` is not assigned, `op` can be `<=` or `=`.).\n");
    }
    stats.print_dict_stat(prefix_tcn_stat + "_histogram_unassigned_vars_degree", stats_tcn.histogram_unassigned_vars_degree,
      [](const auto& key) { return std::to_string(key); },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the degree of the unassigned variables in the formula: `histogram_unassigned_vars_degree[var_degree]` = number of unassigned variables with degree `var_degree`. Repetition of variables in the same constraints are counted).\n");
    }
    stats.print_dict_stat(prefix_tcn_stat + "_histogram_assigned_vars_degree", stats_tcn.histogram_assigned_vars_degree,
      [](const auto& key) { return std::to_string(key); },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the degree of the assigned variables in the formula: `histogram_assigned_vars_degree[var_degree]` = number of assigned variables with degree `var_degree`. Repetition of variables in the same constraints are counted).\n");
    }
    stats.print_dict_stat(prefix_tcn_stat + "_histogram_vars_dom_size", stats_tcn.histogram_vars_dom_size,
      [](const auto& key) { return std::to_string(key); },
      [](const auto& value) { return std::to_string(value); });
    if(config.verbose_solving > 1) {
      printf("%%     (Histogram of the size of the domains of the variables: `histogram_vars_dom_size[dom_size]` = number of variables with domain size `dom_size`).\n");
    }
  }

public:
  CUDA bool is_printing_intermediate_sol() {
    return objective.is_satisfaction() || config.print_intermediate_solutions;
  }

  CUDA void print_solution() {
    print_solution(*best);
  }

  template <class BestStore>
  CUDA void print_solution(const BestStore& best_store) {
    solver_output.print_solution(env, best_store, *simplifier);
    stats.print_mzn_separator();
  }

  /** The search is interrupted (timeout, CTRL-C, ...), hence it is not exhaustive. */
  CUDA void prune() {
    stats.exhaustive = false;
  }

  CUDA void print_final_solution() {
    if(!is_printing_intermediate_sol() && stats.solutions > 0) {
      print_solution();
    }
    stats.print_mzn_final_separator();
  }

  CUDA void print_mzn_statistics() {
    if(config.print_statistics) {
      config.print_mzn_statistics();
      stats.print_mzn_statistics(config.or_nodes);
      if(objective.is_optimization() && !best->is_top()) {
        stats.print_mzn_objective(best->project(objective.objective_var().vid()), objective.is_minimization());
      }
      stats.print_mzn_end_stats();
    }
  }

};

template <class Universe, class Allocator = battery::standard_allocator>
using CP = AbstractDomains<Universe,
  battery::statistics_allocator<Allocator>,
  battery::statistics_allocator<UniqueLightAlloc<Allocator, 0>>,
  battery::statistics_allocator<UniqueLightAlloc<Allocator, 1>>>;

#endif
