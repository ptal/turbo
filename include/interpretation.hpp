// Copyright 2025 Pierre Talbot

#ifndef TURBO_INTERPRETATION_HPP
#define TURBO_INTERPRETATION_HPP

#include <optional>

#include "battery/utility.hpp"
#include "battery/vector.hpp"
#include "battery/string.hpp"
#include "battery/tuple.hpp"
#include "battery/variant.hpp"
#include "battery/allocator.hpp"

#include "lala/logic/logic.hpp"
#include "lala/lb.hpp"
#include "lala/ub.hpp"
#include "lala/zinterval.hpp"
#include "lala/universes/nbitset.hpp"
#include "lala/vstore.hpp"

#include "lala/pir.hpp"

#include "search_strategy.hpp"

/**
 * This file gathers the interpretation of logical formulas into the abstract universes and
 * abstract domains used by Turbo, and the deinterpretation going the other way.
 *
 * Interpretation is deliberately kept outside of the abstract domains: a domain is a lattice and
 * has no reason to know about logical formulas -- the same domains are useful for program
 * analysis or neural network verification, where the concrete object is not a formula. Moreover,
 * a product of domains admits more than one interpretation of the same formula, so there is no
 * single interpretation function that belongs "inside" a domain.
 *
 * The file is layered bottom-up:
 *   1. Diagnostics: `IDiagnostics` and the macros used to report why a formula is uninterpretable.
 *   2. Environment: interpretation of quantifiers and variable occurrences into `AVar`.
 *   3. Lattice properties: what interpretation needs to know about an abstract element.
 *   4. Abstract universes: `LB`, `UB`, `NBitset`, `ZInterval`.
 *   5. Generic interpretation: `ginterpret_in` and friends, shared by all lattices.
 *   6. Abstract domains: `VStore`, `PIR`, `Simplifier`.
 *   7. Constraint network: the top-level dispatch specific to Turbo's input language.
 */

namespace lala {

/* ------------------------------------------------------------------------------------------- *
 * 1. Diagnostics
 * ------------------------------------------------------------------------------------------- */

/** `IDiagnostics` is used to diagnose why a formula cannot be interpreted (error) or if it was
    interpreted by under- or over-approximation (warnings).
    If a formula cannot be interpreted, we must explain why.
    This is similar to compilation errors in a compiler. */
class IDiagnostics {
public:
  using allocator_type = battery::standard_allocator;
  using this_type = IDiagnostics;

private:
  battery::string<allocator_type> ad_name;
  battery::string<allocator_type> description;
  /** A copy of the formula that could not be interpreted, as the only root of its arena (empty for a top-level diagnostics). */
  FormulaArena<allocator_type> uninterpretable_formula;
  AType aty;
  battery::vector<IDiagnostics, allocator_type> suberrors;
  bool fatal;

  CUDA void print_indent(int indent) const {
    printf("%% ");
    for(int i = 0; i < indent; ++i) {
      printf(" ");
    }
  }

  CUDA void print_line(const char* line, int indent) const {
    print_indent(indent);
    printf("%s", line);
  }

public:
  CUDA NI IDiagnostics(): fatal(false), aty(-2) {}   // -2 is a special value indicating it is a top-level diagnostics.

  // If fatal is false, it is considered as a warning.
  /** The formula that could not be interpreted is `uninterpretable_formula`, a term of `arena` (it is copied). */
  template <class FAlloc>
  CUDA NI IDiagnostics(bool fatal,
    battery::string<allocator_type> ad_name,
    battery::string<allocator_type> description,
    const FormulaArena<FAlloc>& arena,
    Term uninterpretable_formula,
    AType aty = UNTYPED)
   : fatal(fatal),
     ad_name(std::move(ad_name)),
     description(std::move(description)),
     aty(aty)
  {
    this->uninterpretable_formula.push_root(this->uninterpretable_formula.copy_from(arena, uninterpretable_formula), false);
  }

  CUDA NI this_type& add_suberror(IDiagnostics&& suberror) {
    fatal |= suberror.is_fatal();
    suberrors.push_back(std::move(suberror));
    return *this;
  }

  CUDA size_t num_suberrors() const {
    return suberrors.size();
  }

  /** Deletes all suberrors between `i` and `n-1`. */
  CUDA void cut(size_t i) {
    suberrors.resize(i);
    fatal = false;
    for(size_t j = 0; j < suberrors.size(); ++j) {
      if(suberrors[j].is_fatal()) {
        fatal = true;
        return;
      }
    }
  }

  /** This operator moves all `suberrors[i..(n-1)]` as a suberror of `suberrors[i-1]`.
   * If only warnings are present, `suberrors[i-1]` is converted into a warning.
   * If `succeeded` is true, then all suberrors are erased.
   */
  CUDA void merge(bool succeeded, size_t i) {
    assert(i > 0);
    assert(i <= suberrors.size());
    suberrors[i-1].fatal = !succeeded;
    for(size_t j = i; j < suberrors.size(); ++j) {
      // In case of success, we erase the fatal suberrors.
      if(!succeeded || !suberrors[j].is_fatal()) {
        suberrors[i-1].add_suberror(std::move(suberrors[j]));
      }
    }
    cut((suberrors[i-1].num_suberrors() == 0 && succeeded) ? i-1 : i);
  }

  CUDA NI void print(int indent = 0) const {
    // If it is not a top-level error, we print it, otherwise all errors are listed as `suberrors`.
    if(aty != -2) {
      if(fatal) {
        print_line("[error] ", indent);
      }
      else {
        print_line("[warning] ", indent);
      }
      print_line("Uninterpretable formula.", indent);
      print_indent(indent);
      printf("  Abstract domain: %s\n", ad_name.data());
      print_line("  Abstract type: ", indent);
      if(aty == UNTYPED) {
        printf("untyped\n");
      }
      else {
        printf("%d\n", aty);
      }
      print_line("  Formula: ", indent);
      uninterpretable_formula.print();
      printf("\n");
      print_indent(indent);
      printf("  Description: %s\n", description.data());
    }
    else {
      indent -= 2;
    }
    for(int i = 0; i < suberrors.size(); ++i) {
      suberrors[i].print(indent + 2);
      printf("\n");
    }
  }

  CUDA bool is_fatal() const { return fatal; }
  CUDA bool has_warning() const {
    for(int i = 0; i < suberrors.size(); ++i) {
      if(!suberrors[i].is_fatal()) {
        return true;
      }
    }
    return false;
  }
};

#define INTERPRETATION_ERROR(MSG) \
  if constexpr(diagnose) { \
    diagnostics.add_suberror(IDiagnostics(true, name, (MSG), arena, term)); \
  }

#define INTERPRETATION_WARNING(MSG) \
  if constexpr(diagnose) { \
    diagnostics.add_suberror(IDiagnostics(false, name, (MSG), arena, term)); \
  }

#define RETURN_INTERPRETATION_ERROR(MSG) \
  INTERPRETATION_ERROR(MSG) \
  return false;

#define RETURN_INTERPRETATION_WARNING(MSG) \
  INTERPRETATION_WARNING(MSG) \
  return true;

/** This macro creates a high-level error message that is possibly erased if `call` does not lead to any error.
 * If `call` leads to errors, these errors are moved as suberrors of the high-level error message.
 * Additionally, `merge` is executed if `call` does not lead to any error.
 */
#define CALL_WITH_ERROR_CONTEXT_WITH_MERGE(MSG, CALL, MERGE) \
  size_t error_context = 0; \
  if constexpr(diagnose) { \
    diagnostics.add_suberror(IDiagnostics(false, name, (MSG), arena, term)); \
    error_context = diagnostics.num_suberrors(); \
  } \
  bool res = CALL; \
  if constexpr(diagnose) { \
    diagnostics.merge(res, error_context); \
  } \
  if(res) { MERGE; } \
  return res;

#define CALL_WITH_ERROR_CONTEXT(MSG, CALL) \
  CALL_WITH_ERROR_CONTEXT_WITH_MERGE(MSG, CALL, {})

/* ------------------------------------------------------------------------------------------- *
 * 2. Environment
 * ------------------------------------------------------------------------------------------- */

/** A string in the allocator `FAlloc` of the formula's arena, used to build diagnostics messages. */
template <class FAlloc> using fstring = battery::string<FAlloc>;

/** Interpret an existential quantifier in `env` as a variable of the abstract element typed `aty`, and return the abstract variable created.
 * Variable redeclaration does not lead to an error, instead the abstract type of the variable is
 * added to the abstract variables list (`avars`) of the variable. */
template <bool diagnose = false, class FAlloc, class Alloc>
CUDA NI bool interpret_existential_in(const FormulaArena<FAlloc>& arena, Term term, VarEnv<Alloc>& env, AType aty, AVar& avar, IDiagnostics& diagnostics) {
  const char* name = "VarEnv";
  const auto vname = battery::get<0>(arena.exists(term));
  if(aty == UNTYPED) {
    RETURN_INTERPRETATION_ERROR("Untyped abstract type: variable `" + fstring<FAlloc>(vname.to_string().c_str()) + "` has no abstract type.");
  }
  auto var = env.variable_of(vname);
  if(var.has_value()) {
    if(var->get().sort != battery::get<1>(arena.exists(term))) {
      RETURN_INTERPRETATION_ERROR("Invalid redeclaration with different sort: variable `" + fstring<FAlloc>(vname.to_string().c_str()) + "` has already been declared and the sort does not coincide.");
    }
  }
  avar = env.extends_vars(aty, vname, battery::get<1>(arena.exists(term)));
  return true;
}

/** Interpret an occurrence of a logical variable in `env` as its abstract variable in the abstract element typed `aty`.
 * If `aty` is `UNTYPED`, the first abstract variable declared is taken as a representative. */
template <bool diagnose = false, class FAlloc, class Alloc>
CUDA NI bool interpret_lv_in(const FormulaArena<FAlloc>& arena, Term term, const VarEnv<Alloc>& env, AType aty, AVar& avar, IDiagnostics& diagnostics) {
  const char* name = "VarEnv";
  const auto& vname = term.var();
  auto var = env.variable_of(vname);
  if(var.has_value()) {
    if(aty != UNTYPED) {
      auto avarf = var->get().avar_of(aty);
      if(avarf.has_value()) {
        avar = AVar(*avarf);
        return true;
      }
      else {
        RETURN_INTERPRETATION_ERROR("Variable `" + fstring<FAlloc>(vname.to_string().c_str()) + "` has not been declared in the abstract domain `" + fstring<FAlloc>::from_int(aty) + "`.");
      }
    }
    else {
      // We take the first abstract variable as a representative. Need more thought on this, but currently we need it for the simplifier, because each variable is typed in both PC and Simplifier, and this interpretation fails.
      avar = AVar(var->get().avars[0]);
      return true;
    }
  }
  else {
    RETURN_INTERPRETATION_ERROR("Undeclared variable `" + fstring<FAlloc>(vname.to_string().c_str()) + "`.");
  }
}

/** A variable environment can interpret formulas of two forms, in the abstract element typed `aty`:
 *    - Existential formula, which requires a valid abstract type (`aty != UNTYPED`).
 *    - Variable occurrence (see `interpret_lv_in` for `aty == UNTYPED`).
 * It returns an abstract variable (`AVar`) corresponding to the variable created (existential) or
 * already present (occurrence). */
template <bool diagnose = false, class FAlloc, class Alloc>
CUDA NI bool interpret_in(const FormulaArena<FAlloc>& arena, Term term, VarEnv<Alloc>& env, AType aty, AVar& avar, IDiagnostics& diagnostics) {
  const char* name = "VarEnv";
  if(arena.is_exists(term)) {
    return interpret_existential_in<diagnose>(arena, term, env, aty, avar, diagnostics);
  }
  else if(term.is_var()) {
    return interpret_lv_in<diagnose>(arena, term, env, aty, avar, diagnostics);
  }
  else {
    RETURN_INTERPRETATION_ERROR("Unsupported formula: `VarEnv` can only interpret quantifiers and occurrences of variables.");
  }
}

/** Interpret an occurrence of a variable as an abstract variable of the abstract element typed `aty`. */
template <bool diagnose = false, class FAlloc, class Alloc>
CUDA NI bool interpret_var_in(const FormulaArena<FAlloc>& arena, Term term, const VarEnv<Alloc>& env, AType aty, AVar& avar, IDiagnostics& diagnostics) {
  const char* name = "VarEnv";
  if(term.is_var()) {
    return interpret_lv_in<diagnose>(arena, term, env, aty, avar, diagnostics);
  }
  else {
    RETURN_INTERPRETATION_ERROR("Unsupported formula: expected an occurrence of a variable.");
  }
}

/* ------------------------------------------------------------------------------------------- *
 * 3. Lattice properties
 * ------------------------------------------------------------------------------------------- */

/** The lattice-theoretic properties of an abstract element that interpretation needs to know:
 * whether the concretization preserves the bottom and top elements, meet and join, and the covers
 * of the concrete domain. They describe the abstract element, but they are *used* only when
 * interpreting a formula in it, so they live here rather than in the lattices themselves --
 * lala-interval in particular is deliberately free of any interpretation vocabulary.
 *
 * Specialize this class for every abstract element that can be interpreted in. */
template <class A>
struct lattice_properties;

/** A lower bound over the integers: the concretization preserves everything, and the integers
 * have covers (`prev`/`next` are `k-1`/`k+1`). */
template <class VT, class Mem>
struct lattice_properties<LB<VT, Mem>> {
  constexpr static const bool is_abstract_universe = true;
  constexpr static const bool preserve_bot = true;
  constexpr static const bool preserve_top = true;
  constexpr static const bool preserve_meet = true;
  constexpr static const bool preserve_join = true;
  constexpr static const bool preserve_concrete_covers = true;
};

template <class VT, class Mem>
struct lattice_properties<UB<VT, Mem>> : lattice_properties<LB<VT, Mem>> {};

/** An interval does not preserve joins: the join of two intervals over-approximates their union. */
template <class VT, class Arith, class Mem>
struct lattice_properties<ZInterval<VT, Arith, Mem>> {
  constexpr static const bool is_abstract_universe = true;
  constexpr static const bool preserve_bot = true;
  constexpr static const bool preserve_top = true;
  constexpr static const bool preserve_meet = true;
  constexpr static const bool preserve_join = false;
  constexpr static const bool preserve_concrete_covers = true;
};

template <size_t N, class Mem, class T>
struct lattice_properties<NBitset<N, Mem, T>> {
  constexpr static const bool is_abstract_universe = true;
  constexpr static const bool preserve_bot = true;
  constexpr static const bool preserve_top = true;
  constexpr static const bool preserve_meet = true;
  constexpr static const bool preserve_join = true;
  constexpr static const bool preserve_concrete_covers = false;
};

/** A store of variables preserves whatever its universe preserves, and additionally has an exact
 * bottom (a single variable at bottom makes the whole store bottom) and top. */
template <class U, class Alloc>
struct lattice_properties<VStore<U, Alloc>> {
  using universe = lattice_properties<U>;
  constexpr static const bool is_abstract_universe = false;
  constexpr static const bool preserve_bot = true;
  constexpr static const bool preserve_top = true;
  constexpr static const bool preserve_meet = universe::preserve_meet;
  constexpr static const bool preserve_join = universe::preserve_join;
  constexpr static const bool preserve_concrete_covers = universe::preserve_concrete_covers;
};

template <class A, class Alloc>
struct lattice_properties<PIR<A, Alloc>> {
  using sub = lattice_properties<A>;
  constexpr static const bool is_abstract_universe = false;
  constexpr static const bool preserve_bot = true;
  constexpr static const bool preserve_top = sub::preserve_top;
  constexpr static const bool preserve_meet = sub::preserve_meet;
  constexpr static const bool preserve_join = sub::preserve_join;
  constexpr static const bool preserve_concrete_covers = sub::preserve_concrete_covers;
};

/** The abstract types (`AType`) of an abstract element of type `A`, and of its sub-elements.
 * An abstract type identifies an abstract element in the environment (`VarEnv`): for instance,
 * the variables of a store are declared in the environment under the abstract type of this store.
 * The abstract elements are not aware of their abstract types: these are given alongside the
 * element to the interpretation functions, usually through a `Typed` view.
 * Abstract universes have no abstract type, hence the empty primary template. */
template <class A>
struct atypes {};

template <class U, class Alloc>
struct atypes<VStore<U, Alloc>> {
  AType aty = UNTYPED;
};

/** The abstract type of `PIR` itself, and the abstract types of its sub-domain. */
template <class A, class Alloc>
struct atypes<PIR<A, Alloc>> {
  AType aty = UNTYPED;
  atypes<A> sub;
};

/** The abstract type of the store of variables underlying an abstract element. */
template <class U, class Alloc>
CUDA AType store_aty_of(const atypes<VStore<U, Alloc>>& types) {
  return types.aty;
}

template <class A, class Alloc>
CUDA AType store_aty_of(const atypes<PIR<A, Alloc>>& types) {
  return store_aty_of(types.sub);
}

/** A read-only view on an abstract element of type `A` together with its abstract types.
 * The interpretation functions of the abstract domains take such a view. */
template <class A>
struct Typed {
  using value_type = A;
  constexpr static const char* name = A::name;

  const A* a;
  atypes<A> types;

  CUDA const A& operator*() const { return *a; }
  CUDA const A* operator->() const { return a; }
  CUDA AType aty() const { return types.aty; }
};

template <class A>
CUDA Typed<A> typed(const A& a, const atypes<A>& types) {
  return Typed<A>{&a, types};
}

template <class A>
struct lattice_properties<Typed<A>> : lattice_properties<A> {};

/* ------------------------------------------------------------------------------------------- *
 * 4. Abstract universes
 * ------------------------------------------------------------------------------------------- */

/* --- LB and UB --- */

/** The logical symbols matching the order of a bound: `x >= k` for a lower bound, `x <= k` for an
 * upper bound. These are logical notions, so they belong here and not in lala-interval. */
template <class B>
struct bound_logic;

template <class VT, class Mem>
struct bound_logic<LB<VT, Mem>> {
  constexpr static const bool is_lower_bound = true;
  CUDA static constexpr SymID sig_order() { return sig::ZGEQ; }
  CUDA static constexpr SymID sig_strict_order() { return sig::ZGT; }
  /** The greatest value strictly below `v`, i.e. `x > v` is `x >= v+1` over the integers. */
  CUDA static constexpr VT strict(VT v) { return v + VT{1}; }
};

template <class VT, class Mem>
struct bound_logic<UB<VT, Mem>> {
  constexpr static const bool is_lower_bound = false;
  CUDA static constexpr SymID sig_order() { return sig::ZLEQ; }
  CUDA static constexpr SymID sig_strict_order() { return sig::ZLT; }
  CUDA static constexpr VT strict(VT v) { return v - VT{1}; }
};

namespace impl {
  /** Interpret an integer, Boolean or real constant into the value of a bound.
   * A real constant is rounded towards the bound so that the interpretation is an
   * over-approximation when telling, and an under-approximation when asking. */
  template<bool diagnose, bool is_tell, class B, class FAlloc>
  CUDA NI bool interpret_bound_constant(const FormulaArena<FAlloc>& arena, Term term, typename B::value_type& k, IDiagnostics& diagnostics) {
    using VT = typename B::value_type;
    constexpr bool is_lb = bound_logic<B>::is_lower_bound;
    const char* name = B::name;
    if(arena.is_int(term)) {
      auto z = arena.int_value(term);
      if(z == B::bot().load() || z == B::top().load()) {
        RETURN_INTERPRETATION_ERROR("Constant of sort `Int` with the minimal or maximal representable value of the underlying integer type. We use those values to model negative and positive infinities. Example: Suppose we use a byte type, `x >= 256` is interpreted as `x >= INF` which is always false and thus is different from the intended constraint.");
      }
      k = static_cast<VT>(z);
      return true;
    }
    else if(term.is_bool()) {
      k = term.boolean() ? VT{1} : VT{0};
      return true;
    }
    else if(arena.is_real(term)) {
      // A lower bound rounds up when telling (`x >= [l..u]` is entailed only from `u`), and an
      // upper bound rounds down; asking is the dual.
      constexpr bool round_up = (is_lb == is_tell);
      auto r = round_up ? battery::get<1>(arena.real(term)) : battery::get<0>(arena.real(term));
      k = round_up ? battery::ru_cast<VT>(r) : battery::rd_cast<VT>(r);
      return true;
    }
    RETURN_INTERPRETATION_ERROR("Only constants of sorts `Int`, `Bool` and `Real` can be interpreted by an integer bound.");
  }

  /** Interpret a formula of the form `x <sig> k` in a bound. */
  template<bool diagnose, bool is_tell, class B, class FAlloc>
  CUDA NI bool interpret_bound_x_op_k(const FormulaArena<FAlloc>& arena, Term term, B& bound, IDiagnostics& diagnostics) {
    using VT = typename B::value_type;
    using logic = bound_logic<typename B::basic_type>;
    const char* name = B::name;
    VT k;
    if(!interpret_bound_constant<diagnose, is_tell, typename B::basic_type>(arena, arena.child(term, 1), k, diagnostics)) {
      return false;
    }
    if constexpr(is_tell) {
      if(arena.op(term) == sig::ZEQ || arena.op(term) == logic::sig_order()) {  // e.g., x <= 4 or x >= 4
        bound.meet(typename B::basic_type(k));
      }
      else if(arena.op(term) == logic::sig_strict_order()) {  // e.g., x < 4 or x > 4
        bound.meet(typename B::basic_type(logic::strict(k)));
      }
      else {
        RETURN_INTERPRETATION_ERROR("The symbol `" + fstring<FAlloc>(string_of_sig(arena.op(term))) + "` is not supported in the tell language of this universe.");
      }
    }
    else {
      if(arena.op(term) == logic::sig_order()) {
        bound.meet(typename B::basic_type(k));
      }
      else if(arena.op(term) == sig::ZNEQ || arena.op(term) == logic::sig_strict_order()) {
        bound.meet(typename B::basic_type(logic::strict(k)));
      }
      else {
        RETURN_INTERPRETATION_ERROR("The symbol `" + fstring<FAlloc>(string_of_sig(arena.op(term))) + "` is not supported in the ask language of this universe.");
      }
    }
    return true;
  }

  /** Interpret `x in S` in a bound: the bound of the union of the elements of `S`. */
  template<bool diagnose, class B, class FAlloc>
  CUDA NI bool interpret_bound_set(const FormulaArena<FAlloc>& arena, Term term, B& tell, IDiagnostics& diagnostics) {
    using VT = typename B::value_type;
    using basic_type = typename B::basic_type;
    const char* name = B::name;
    if(!arena.is_set(arena.child(term, 1))) {
      RETURN_INTERPRETATION_ERROR("The constant `S` in a constraint `x in S` must be a set.");
    }
    const auto& set = arena.set_intervals(arena.child(term, 1));
    if(set.size() == 0) {
      tell.meet_bot();
      return true;
    }
    constexpr int bound_index = bound_logic<basic_type>::is_lower_bound ? 0 : 1;
    basic_type join_s = basic_type::bot();
    for(int i = 0; i < set.size(); ++i) {
      VT element;
      if(!interpret_bound_constant<diagnose, true, basic_type>(arena, battery::get<bound_index>(set[i]), element, diagnostics)) {
        return false;
      }
      join_s.join(basic_type(element));
    }
    tell.meet(join_s);
    return true;
  }

  /** A bound interprets `var int: x` as its top element. A Boolean variable is only
   * interpretable by an interval, which can represent the domain `[0..1]`. */
  template<bool diagnose, class B, class FAlloc>
  CUDA NI bool interpret_bound_type(const FormulaArena<FAlloc>& arena, Term term, B& tell, IDiagnostics& diagnostics) {
    const char* name = B::name;
    assert(arena.is_exists(term));
    const auto sort = battery::get<1>(arena.exists(term));
    if(sort.is_int()) {
      return true;   // `top()` is the initial value, nothing to meet.
    }
    else {
      const auto vname = battery::get<0>(arena.exists(term));
      RETURN_INTERPRETATION_ERROR("The type of `" + fstring<FAlloc>(vname.to_string().c_str()) + "` can only be `Int`.")
    }
  }

  template <class B> struct is_bound { static constexpr bool value = false; };
  template <class VT, class Mem> struct is_bound<LB<VT, Mem>> { static constexpr bool value = true; };
  template <class VT, class Mem> struct is_bound<UB<VT, Mem>> { static constexpr bool value = true; };
}

/** Expects a predicate of the form `x <op> k` where `x` is any variable's name and `k` a constant.
 * The symbol `<op>` is expected to be the order of the bound, its strict order, `=` or `in`.
 * An existential quantifier is interpreted as the top element. */
template<bool diagnose = false, class FAlloc, class Env, class B>
  requires impl::is_bound<typename B::basic_type>::value
CUDA NI bool interpret_tell_in(const FormulaArena<FAlloc>& arena, Term term, const Env&, B& tell, IDiagnostics& diagnostics) {
  const char* name = B::name;
  if(arena.is_exists(term)) {
    return impl::interpret_bound_type<diagnose>(arena, term, tell, diagnostics);
  }
  else if(arena.is_binary(term) && arena.child(term, 0).is_var() && arena.is_constant(arena.child(term, 1))) {
    if(arena.op(term) == sig::IN) {
      return impl::interpret_bound_set<diagnose>(arena, term, tell, diagnostics);
    }
    else {
      return impl::interpret_bound_x_op_k<diagnose, true>(arena, term, tell, diagnostics);
    }
  }
  else {
    RETURN_INTERPRETATION_ERROR("Only binary formulas of the form `x <sig> k` where x is a variable and k is a constant are supported.");
  }
}

template<bool diagnose = false, class FAlloc, class Env, class B>
  requires impl::is_bound<typename B::basic_type>::value
CUDA NI bool interpret_ask_in(const FormulaArena<FAlloc>& arena, Term term, const Env&, B& ask, IDiagnostics& diagnostics) {
  const char* name = B::name;
  if(arena.is_binary(term) && arena.child(term, 0).is_var() && arena.is_constant(arena.child(term, 1))) {
    return impl::interpret_bound_x_op_k<diagnose, false>(arena, term, ask, diagnostics);
  }
  else {
    RETURN_INTERPRETATION_ERROR("Only binary formulas of the form `x <sig> k` where x is a variable and k is a constant are supported.");
  }
}

template<IKind kind, bool diagnose = false, class FAlloc, class Env, class B>
  requires impl::is_bound<typename B::basic_type>::value
CUDA NI bool interpret_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, B& value, IDiagnostics& diagnostics) {
  if constexpr(kind == IKind::TELL) {
    return interpret_tell_in<diagnose>(arena, term, env, value, diagnostics);
  }
  else {
    return interpret_ask_in<diagnose>(arena, term, env, value, diagnostics);
  }
}

/* The deinterpretation functions build their formula in a `FormulaArena`, and return it (a `Term` of this arena). */

/** Deinterpret a bound to the logical constant it holds. */
template<class FAlloc, class VT, class Mem>
NI Term deinterpret_constant(const LB<VT, Mem>& a, FormulaArena<FAlloc>& arena) {
  return arena.make_int(a.load());
}

template<class FAlloc, class VT, class Mem>
NI Term deinterpret_constant(const UB<VT, Mem>& a, FormulaArena<FAlloc>& arena) {
  return arena.make_int(a.load());
}

/** \return \f$ x <op> k \f$ where `<op>` is the order of the bound. `true` is returned when the
 * bound is top, and `false` when it is bot: both are preserved exactly. */
template<class Env, class B, class FAlloc>
  requires impl::is_bound<typename B::basic_type>::value
NI Term deinterpret_in(const B& a, AVar avar, const Env& env, FormulaArena<FAlloc>& arena) {
  if(a.is_top()) {
    return Term::boolean(true);
  }
  else if(a.is_bot()) {
    return Term::boolean(false);
  }
  Term k = deinterpret_constant(a, arena);
  return arena.make(bound_logic<typename B::basic_type>::sig_order(), {Term::var(env.name_of(avar)), k});
}

/* --- NBitset --- */

namespace impl {
  template<bool diagnose, class FAlloc, size_t N, class Mem, class T>
  CUDA NI bool interpret_existential_bitset(const FormulaArena<FAlloc>& arena, Term term, NBitset<N, Mem, T>& k, IDiagnostics& diagnostics) {
    using basic_type = typename NBitset<N, Mem, T>::basic_type;
    const char* name = NBitset<N, Mem, T>::name;
    const auto sort = battery::get<1>(arena.exists(term));
    if(sort.is_int()) {
      return true;
    }
    else if(sort.is_bool()) {
      k.meet(basic_type(0,1));
      return true;
    }
    else {
      const auto vname = battery::get<0>(arena.exists(term));
      RETURN_INTERPRETATION_ERROR(("NBitset only supports variables of type `Int` or `Bool`, but `" + fstring<FAlloc>(vname.to_string().c_str()) + "` has another sort."));
    }
  }

  template<bool diagnose, bool negated, class FAlloc, size_t N, class Mem, class T>
  CUDA NI bool interpret_tell_set_bitset(const FormulaArena<FAlloc>& arena, Term term, Term k, NBitset<N, Mem, T>& tell, IDiagnostics& diagnostics) {
    using A = NBitset<N, Mem, T>;
    using basic_type = typename A::basic_type;
    const char* name = A::name;
    using sort_type = Sort<FAlloc>;
    std::optional<sort_type> sort = arena.sort(arena.child(term, 1));
    if(sort.has_value() &&
       (sort.value() == sort_type(sort_type::Set, sort_type(sort_type::Int))
     || sort.value() == sort_type(sort_type::Set, sort_type(sort_type::Bool))))
    {
      const auto& set = arena.set_intervals(arena.child(term, 1));
      basic_type join_s = basic_type::bot();
      bool over_appx = false;
      for(int i = 0; i < set.size(); ++i) {
        int l = arena.to_z(battery::get<0>(set[i]));
        int u = arena.to_z(battery::get<1>(set[i]));
        join_s.join(basic_type(l, u));
        if(l < 0 || u >= A::capacity() - 2) {
          over_appx = true;
        }
      }
      if constexpr(negated) {
        join_s = join_s.complement();
        // In any case both out-of-range flags must be set: if no element is below zero, then some
        // elements in the negation are; and if some elements are below zero it's not all of them.
        join_s.join_out_of_range();
      }
      tell.meet(join_s);
      if(over_appx) {
        RETURN_INTERPRETATION_WARNING("Constraint `x in S` is over-approximated because some elements of `S` fall outside the bitset.");
      }
      return true;
    }
    else {
      RETURN_INTERPRETATION_ERROR("NBitset only supports membership (`x in S`) where `S` is a set of integers.");
    }
  }

  template<bool diagnose, class FAlloc, size_t N, class Mem, class T>
  CUDA NI bool interpret_tell_x_op_k_bitset(const FormulaArena<FAlloc>& arena, Term term, logic_int k, SymID sig, NBitset<N, Mem, T>& tell, IDiagnostics& diagnostics) {
    using A = NBitset<N, Mem, T>;
    using basic_type = typename A::basic_type;
    const char* name = A::name;
    if(sig == sig::ZLT) {
      return interpret_tell_x_op_k_bitset<diagnose>(arena, term, k-1, sig::ZLEQ, tell, diagnostics);
    }
    else if(sig == sig::ZGT) {
      return interpret_tell_x_op_k_bitset<diagnose>(arena, term, k+1, sig::ZGEQ, tell, diagnostics);
    }
    else if(k < 0 || k >= A::capacity() - 2) {
      if((k == -1 && sig == sig::ZLEQ) || (k == A::capacity() - 2 && sig == sig::ZGEQ)) {
        // this is fine because x <= -1 and x >= n-2 can be represented exactly.
      }
      else {
        INTERPRETATION_WARNING("Constraint `x <op> k` is over-approximated because `k` is not representable in the bitset. Note that for a bitset of size `n`, the only values representable exactly are in the interval `[0, n-3]` because two bits are used to represent all negative values and all values exceeding the size of the bitset.");
        // If it is sig::ZNEQ, we can't give a better approximation than top.
        if(sig == sig::ZNEQ) {
          return true;
        }
      }
    }
    switch(sig) {
      case sig::ZEQ: tell.meet(basic_type(k, k)); break;
      case sig::ZNEQ: tell.meet(basic_type(k, k).complement()); break;
      case sig::ZLEQ: tell.meet(basic_type(-1, k)); break;
      case sig::ZGEQ: tell.meet(basic_type(k, A::capacity())); break;
      default: RETURN_INTERPRETATION_ERROR("This symbol is not supported.");
    }
    return true;
  }

  template<bool diagnose, bool negated, class FAlloc, size_t N, class Mem, class T>
  CUDA NI bool interpret_binary_bitset(const FormulaArena<FAlloc>& arena, Term term, NBitset<N, Mem, T>& tell, IDiagnostics& diagnostics) {
    const char* name = NBitset<N, Mem, T>::name;
    if(arena.op(term) == sig::IN) {
      return interpret_tell_set_bitset<diagnose, negated>(arena, term, arena.child(term, 1), tell, diagnostics);
    }
    else if(arena.is_int(arena.child(term, 1)) || arena.child(term, 1).is_bool()) {
      return interpret_tell_x_op_k_bitset<diagnose>(arena, term, arena.to_z(arena.child(term, 1)), arena.op(term), tell, diagnostics);
    }
    else {
      RETURN_INTERPRETATION_ERROR("Only integer and Boolean constants are supported in NBitset.");
    }
  }
}

/** Support the following language where all constants `k` are integer or Boolean values:
 *   * `var x:Z`
 *   * `var x:B`
 *   * `x <op> k` where `k` is an integer constant and `<op>` in {==, !=, <, <=, >, >=}.
 *   * `x in S` where `S` is a set of integers.
 * It can be over-approximated if the element `k` falls out of the bitset. */
template<bool diagnose = false, class FAlloc, class Env, size_t N, class Mem, class T>
CUDA NI bool interpret_tell_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, NBitset<N, Mem, T>& tell, IDiagnostics& diagnostics) {
  const char* name = NBitset<N, Mem, T>::name;
  if(arena.is_exists(term)) {
    return impl::interpret_existential_bitset<diagnose>(arena, term, tell, diagnostics);
  }
  else if(arena.is_unary(term) && arena.op(term) == sig::NOT && arena.is_binary(arena.child(term, 0))) {
    return impl::interpret_binary_bitset<diagnose, true>(arena, arena.child(term, 0), tell, diagnostics);
  }
  else if(arena.is_binary(term) && arena.child(term, 0).is_var() && arena.is_constant(arena.child(term, 1))) {
    return impl::interpret_binary_bitset<diagnose, false>(arena, term, tell, diagnostics);
  }
  else {
    RETURN_INTERPRETATION_ERROR("Only binary formulas of the form `x <sig> k` where if x is a variable and k is a constant are supported. We also supports existential quantifier and membership in a set of integers (x in S).");
  }
}

/** Support the same language than the "tell language" without existential. */
template<bool diagnose = false, class FAlloc, class Env, size_t N, class Mem, class T>
CUDA NI bool interpret_ask_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, NBitset<N, Mem, T>& k, IDiagnostics& diagnostics) {
  using basic_type = typename NBitset<N, Mem, T>::basic_type;
  const char* name = NBitset<N, Mem, T>::name;
  basic_type b = basic_type::top();
  FormulaArena<FAlloc> scratch;
  auto nf = negate_like(arena, term, scratch);
  if(!nf.has_value()) {
    RETURN_INTERPRETATION_ERROR("Could not negate the formula in order to ask-interpret it.");
  }
  if(arena.is_exists(term)) {
    RETURN_INTERPRETATION_ERROR("Existential quantification is not supported in ask interpretation.");
  }
  if(interpret_tell_in<diagnose>(scratch, nf.value(), env, b, diagnostics)) {
    k.meet(b.complement());
    return true;
  }
  else {
    return false;
  }
}

template<IKind kind, bool diagnose = false, class FAlloc, class Env, size_t N, class Mem, class T>
CUDA NI bool interpret_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, NBitset<N, Mem, T>& k, IDiagnostics& diagnostics) {
  if constexpr(kind == IKind::ASK) {
    return interpret_ask_in<diagnose>(arena, term, env, k, diagnostics);
  }
  else {
    return interpret_tell_in<diagnose>(arena, term, env, k, diagnostics);
  }
}

/* --- ZInterval --- */

/** Support the same language as the two bounds, and more:
 *    * `var x:B` is interpreted as the interval `[0..1]`. */
template<bool diagnose = false, class FAlloc, class Env, class VT, class Arith, class Mem>
CUDA NI bool interpret_tell_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, ZInterval<VT, Arith, Mem>& k, IDiagnostics& diagnostics) {
  using A = ZInterval<VT, Arith, Mem>;
  using basic_type = typename A::basic_type;
  const char* name = A::name;
  if(arena.is_exists(term)) {
    auto sort = arena.sort(term);
    if(sort.has_value() && sort->is_bool()) {
      k.meet(basic_type(VT{0}, VT{1}));
      return true;
    }
  }
  bool r;
  CALL_WITH_ERROR_CONTEXT(
    "No component of this interval can interpret this formula.",
      (r = interpret_tell_in<diagnose>(arena, term, env, k.lb(), diagnostics),
       r |= interpret_tell_in<diagnose>(arena, term, env, k.ub(), diagnostics),
       r));
}

/** Support the same language as the two bounds, and more:
 *    * `x != k` is under-approximated by interpreting `x != k` in the lower bound.
 *    * `x == k` is interpreted by over-approximating `x == k` in both bounds and then verifying both bounds are the same.
 *    * `x in {[l..u]}` is interpreted by under-approximating `x >= l` and `x <= u`. */
template<bool diagnose = false, class FAlloc, class Env, class VT, class Arith, class Mem>
CUDA NI bool interpret_ask_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, ZInterval<VT, Arith, Mem>& k, IDiagnostics& diagnostics) {
  using A = ZInterval<VT, Arith, Mem>;
  using basic_type = typename A::basic_type;
  const char* name = A::name;
  basic_type itv = basic_type::top();
  if(arena.is_binary(term) && arena.op(term) == sig::ZNEQ) {
    return interpret_ask_in<diagnose>(arena, term, env, k.lb(), diagnostics);
  }
  else if(arena.is_binary(term) && arena.op(term) == sig::ZEQ) {
    CALL_WITH_ERROR_CONTEXT_WITH_MERGE(
      "When interpreting equality, the underlying bounds LB and UB failed to agree on the same value.",
      (interpret_tell_in<diagnose>(arena, term, env, itv.lb(), diagnostics) &&
       interpret_tell_in<diagnose>(arena, term, env, itv.ub(), diagnostics) &&
       itv.lb().load() == itv.ub().load()),
      (k.meet(itv)));
  }
  else if(arena.is_binary(term) && arena.op(term) == sig::IN && arena.child(term, 0).is_var()
   && arena.is_set(arena.child(term, 1)) && arena.set_intervals(arena.child(term, 1)).size() == 1)
  {
    // Copies: with a `Term`, `s()[0]` is a temporary.
    const auto lb = battery::get<0>(arena.set_intervals(arena.child(term, 1))[0]);
    const auto ub = battery::get<1>(arena.set_intervals(arena.child(term, 1))[0]);
    FormulaArena<FAlloc> scratch;
    if(arena.equal(lb, ub)) {
      CALL_WITH_ERROR_CONTEXT(
        "Failed to interpret the decomposition of set membership `x in {[v..v]}` into equality `x == v`.",
        (interpret_ask_in<diagnose>(scratch, make_binary_like(arena, arena.child(term, 0), sig::ZEQ, lb, scratch), env, k, diagnostics)));
    }
    // An interval of sets is an interval of the inclusion order.
    SymID geq_sig = arena.is_set(lb) ? sig::SUPSETEQ : instantiate_op(arena, sig::GEQ, lb);
    SymID leq_sig = arena.is_set(ub) ? sig::SUBSETEQ : instantiate_op(arena, sig::LEQ, ub);
    CALL_WITH_ERROR_CONTEXT_WITH_MERGE(
      "Failed to interpret the decomposition of set membership `x in {[l..u]}` into `x >= l /\\ x <= u`.",
      (interpret_ask_in<diagnose>(scratch, make_binary_like(arena, arena.child(term, 0), geq_sig, lb, scratch), env, itv.lb(), diagnostics) &&
       interpret_ask_in<diagnose>(scratch, make_binary_like(arena, arena.child(term, 0), leq_sig, ub, scratch), env, itv.ub(), diagnostics)),
      (k.meet(itv))
    );
  }
  bool r;
  CALL_WITH_ERROR_CONTEXT(
    "No component of this interval can interpret this formula.",
      (r = interpret_ask_in<diagnose>(arena, term, env, k.lb(), diagnostics),
       r |= interpret_ask_in<diagnose>(arena, term, env, k.ub(), diagnostics),
       r));
}

template<IKind kind, bool diagnose = false, class FAlloc, class Env, class VT, class Arith, class Mem>
CUDA NI bool interpret_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, ZInterval<VT, Arith, Mem>& k, IDiagnostics& diagnostics) {
  if constexpr(kind == IKind::ASK) {
    return interpret_ask_in<diagnose>(arena, term, env, k, diagnostics);
  }
  else {
    return interpret_tell_in<diagnose>(arena, term, env, k, diagnostics);
  }
}

template<class Env, class VT, class Arith, class Mem, class FAlloc>
NI Term deinterpret_in(const ZInterval<VT, Arith, Mem>& a, AVar x, const Env& env, FormulaArena<FAlloc>& arena) {
  if(a.is_bot()) {
    return Term::boolean(false);
  }
  if(a.is_top()) {
    return Term::boolean(true);
  }
  if(a.lb().is_top()) {
    return deinterpret_in(a.ub(), x, env, arena);
  }
  else if(a.ub().is_top()) {
    return deinterpret_in(a.lb(), x, env, arena);
  }
  Term set = arena.make_set({deinterpret_constant(a.lb(), arena), deinterpret_constant(a.ub(), arena)});
  return arena.make(sig::IN, {Term::var(env.name_of(x)), set});
}

/** Deinterpret the interval to a logical constant, taken from the lower bound.
 * It is up to the caller to check that the interval is a singleton. */
template<class FAlloc, class VT, class Arith, class Mem>
NI Term deinterpret_constant(const ZInterval<VT, Arith, Mem>& a, FormulaArena<FAlloc>& arena) {
  return deinterpret_constant(a.lb(), arena);
}

/* ------------------------------------------------------------------------------------------- *
 * 5. Generic interpretation
 * ------------------------------------------------------------------------------------------- */

/** Interpret `true` in the lattice `L`.
 * \return `true` if `L` preserves the top element w.r.t. the concrete domain or if `true` is
 * interpreted by under-approximation (kind == ASK). */
template <class L, IKind kind, bool diagnose = false, class FAlloc>
CUDA bool ginterpret_true(const FormulaArena<FAlloc>& arena, Term term, IDiagnostics& diagnostics) {
  assert(arena.is_true(term));
  if constexpr(kind == IKind::ASK || lattice_properties<L>::preserve_top) {
    return true;
  }
  else {
    const char* name = L::name;
    RETURN_INTERPRETATION_ERROR("Bottom is not preserved, hence we cannot over-approximate `true` in this abstract domain.");
  }
}

/** Extended and unified interface to ask and tell interpretation of a formula in an abstract
 * domain. It provides a default interpretation for common formulas such as `true`, `false` and
 * conjunction whenever `A` satisfies some lattice-theoretic conditions. */
template <IKind kind, bool diagnose = false, class A, class FAlloc, class Env, class I>
CUDA bool ginterpret_in(const A& a, const FormulaArena<FAlloc>& arena, Term term, Env& env, I& intermediate, IDiagnostics& diagnostics) {
  const char* name = A::name;
  if(arena.is_true(term)) {
    return ginterpret_true<A, kind, diagnose>(arena, term, diagnostics);
  }
  else if(arena.is_false(term)) {
    if constexpr(kind == IKind::TELL || lattice_properties<A>::preserve_bot) {
      // We don't know how `bot` is represented by this abstract domain, so we just forward the interpretation call.
      return interpret_in<kind, diagnose>(a, arena, term, env, intermediate, diagnostics);
    }
    else {
      RETURN_INTERPRETATION_ERROR("Bot is not preserved, hence we cannot under-approximate `true` in this abstract domain.");
    }
  }
  else if(arena.is_app(term) && arena.op(term) == sig::AND) {
    if constexpr(kind == IKind::ASK || lattice_properties<A>::preserve_meet) {
      for(int i = 0; i < arena.children(term).size(); ++i) {
        if(!ginterpret_in<kind, diagnose>(a, arena, arena.child(term, i), env, intermediate, diagnostics)) {
          return false;
        }
      }
      return true;
    }
    else {
      RETURN_INTERPRETATION_ERROR("Meet is not preserved, hence we cannot over-approximate conjunctions in this abstract domain.");
    }
  }
  // In the other cases, we cannot provide a default interpretation, so we forward the call to the abstract domain.
  return interpret_in<kind, diagnose>(a, arena, term, env, intermediate, diagnostics);
}

/** Extended and unified interface to ask and tell interpretation of a formula in an abstract
 * universe. It provides a default interpretation for common formulas such as `true`, `false`,
 * conjunction and disjunction whenever `U` satisfies some lattice-theoretic conditions. */
template <IKind kind, bool diagnose = false, class FAlloc, class Env, class U>
CUDA bool ginterpret_in(const FormulaArena<FAlloc>& arena, Term term, const Env& env, U& value, IDiagnostics& diagnostics) {
  const char* name = U::name;
  if(arena.is_true(term)) {
    return ginterpret_true<U, kind, diagnose>(arena, term, diagnostics);
  }
  else if(arena.is_false(term)) {
    if constexpr(kind == IKind::TELL || lattice_properties<U>::preserve_bot) {
      value.meet_bot();
      return true;
    }
    else {
      RETURN_INTERPRETATION_ERROR("Bot is not preserved, hence we cannot under-approximate `true` in this abstract universe.");
    }
  }
  else if(arena.is_app(term)) {
    if(arena.op(term) == sig::AND) {
      if constexpr(kind == IKind::ASK || lattice_properties<U>::preserve_meet) {
        for(int i = 0; i < arena.children(term).size(); ++i) {
          if(!ginterpret_in<kind, diagnose>(arena, arena.child(term, i), env, value, diagnostics)) {
            return false;
          }
        }
        return true;
      }
      else {
        RETURN_INTERPRETATION_ERROR("Meet is not preserved, hence we cannot over-approximate conjunctions in this abstract universe.");
      }
    }
    else if(arena.op(term) == sig::OR) {
      if constexpr(kind == IKind::TELL || lattice_properties<U>::preserve_join) {
        using U2 = typename U::basic_type;
        U2 join_value = U2::bot();
        for(int i = 0; i < arena.children(term).size(); ++i) {
          U2 x = U2::top();
          if(!ginterpret_in<kind, diagnose>(arena, arena.child(term, i), env, x, diagnostics)) {
            return false;
          }
          join_value.join(x);
        }
        value.meet(join_value);
        return true;
      }
      else {
        RETURN_INTERPRETATION_ERROR("Join is not preserved, hence we cannot under-approximate disjunctions in this abstract universe.");
      }
    }
  }
  // In the other cases, we cannot provide a default interpretation, so we forward the call to the abstract element.
  return interpret_in<kind, diagnose>(arena, term, env, value, diagnostics);
}

/** Top-level version of `ginterpret_in`, we restore `env` and `intermediate` in case of failure. */
template <IKind kind, bool diagnose = false, class A, class FAlloc, class Env, class I>
CUDA bool top_level_ginterpret_in(const A& a, const FormulaArena<FAlloc>& arena, Term term, Env& env, I& intermediate, IDiagnostics& diagnostics) {
  auto snap = env.snapshot();
  I copy = intermediate;
  if(ginterpret_in<kind, diagnose>(a, arena, term, env, intermediate, diagnostics)) {
    return true;
  }
  else {
    env.restore(snap);
    intermediate = std::move(copy);
    return false;
  }
}

namespace impl {
  /** The top element of a store; its abstract type is declared in `env`. */
  template <class U, class Alloc, class Env, class Alloc2>
  CUDA VStore<U, Alloc> make_top_in(Env& env, atypes<VStore<U, Alloc>>& types, const Alloc2& alloc) {
    types.aty = env.extends_abstract_dom();
    return VStore<U, Alloc>::top(alloc);
  }

  /** The top element of `PIR` and of its sub-domain; the abstract type of the sub-domain is declared first in `env`. */
  template <class A, class Alloc, class Env, class Alloc2>
  CUDA PIR<A, Alloc> make_top_in(Env& env, atypes<PIR<A, Alloc>>& types, const Alloc2& alloc) {
    using sub_allocator_type = typename A::allocator_type;
    sub_allocator_type sub_alloc{};
    auto sub = battery::allocate_shared<A>(sub_alloc, make_top_in(env, types.sub, sub_alloc));
    types.aty = env.extends_abstract_dom();
    return PIR<A, Alloc>(std::move(sub), alloc);
  }
}

/** The top element of `A`. The abstract types of an abstract domain are declared in `env` and stored in `types`. */
template <class A, class Alloc = battery::standard_allocator, class Env>
CUDA A make_top(Env& env, atypes<A>& types, Alloc alloc = Alloc{}) {
  if constexpr(lattice_properties<A>::is_abstract_universe) {
    return A::top();
  }
  else {
    return impl::make_top_in(env, types, alloc);
  }
}

template <bool diagnose = false, class TellAlloc = battery::standard_allocator, class FAlloc, class Env, class L>
CUDA bool interpret_and_tell(const FormulaArena<FAlloc>& arena, Term term, Env& env, L& value, const atypes<L>& types, IDiagnostics& diagnostics, TellAlloc tell_alloc = TellAlloc{}) {
  if constexpr(lattice_properties<L>::is_abstract_universe) {
    return ginterpret_in<IKind::TELL, diagnose>(arena, term, env, value, diagnostics);
  }
  else {
    typename L::template tell_type<TellAlloc> tell(tell_alloc);
    if(top_level_ginterpret_in<IKind::TELL, diagnose>(typed(value, types), arena, term, env, tell, diagnostics)) {
      value.deduce(tell);
      return true;
    }
    else {
      return false;
    }
  }
}

template <class A, bool diagnose = false, class FAlloc, class Env, class TellAlloc = typename A::allocator_type>
CUDA std::optional<A> create_and_interpret_and_tell(const FormulaArena<FAlloc>& arena, Term term,
 Env& env, atypes<A>& types, IDiagnostics& diagnostics,
 typename A::allocator_type alloc = typename A::allocator_type{},
 TellAlloc tell_alloc = TellAlloc{})
{
  auto snap = env.snapshot();
  A a{make_top<A>(env, types, alloc)};
  if(interpret_and_tell<diagnose>(arena, term, env, a, types, diagnostics, tell_alloc)) {
    return {std::move(a)};
  }
  else {
    env.restore(snap);
    return {};
  }
}

/* ------------------------------------------------------------------------------------------- *
 * 6. Abstract domains
 * ------------------------------------------------------------------------------------------- */

/* --- VStore --- */

namespace impl {
  template <bool diagnose, class FAlloc, class Env, class I, class U, class Alloc>
  CUDA NI bool interpret_existential_store(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, Env& env,
    I& tell, IDiagnostics& diagnostics)
  {
    using Alloc2 = typename I::allocator_type;
    using A = VStore<U, Alloc>;
    using basic_universe_type = typename A::basic_universe_type;
    assert(arena.is_exists(term));
    typename A::template var_dom<Alloc2> k;
    if(interpret_tell_in<diagnose>(arena, term, env, k.dom, diagnostics)) {
      AVar avar;
      if(interpret_in<diagnose>(arena, term, env, store.aty(), avar, diagnostics)) {
        assert(avar.aty() == store.aty());
        k.idx = avar.vid();
        tell.push_back(k);
        return true;
      }
    }
    return false;
  }

  /** Interpret a predicate without variables. */
  template <bool diagnose, class FAlloc, class Env, class I, class U, class Alloc>
  CUDA NI bool interpret_zero_predicate_store(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, const Env& env,
    I& tell, IDiagnostics& diagnostics)
  {
    using Alloc2 = typename I::allocator_type;
    using A = VStore<U, Alloc>;
    const char* name = A::name;
    if(arena.is_true(term)) {
      return true;
    }
    else if(arena.is_false(term)) {
      tell.push_back(typename A::template var_dom<Alloc2>(-1, U::bot()));
      return true;
    }
    else {
      RETURN_INTERPRETATION_ERROR("Only `true` and `false` can be interpreted in the store without being named.");
    }
  }

  /** Interpret a predicate with a single variable occurrence. */
  template <IKind kind, bool diagnose, class FAlloc, class Env, class I, class U, class Alloc>
  CUDA NI bool interpret_unary_predicate_store(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, const Env& env,
    I& tell, IDiagnostics& diagnostics)
  {
    using Alloc2 = typename I::allocator_type;
    using A = VStore<U, Alloc>;
    using basic_universe_type = typename A::basic_universe_type;
    const char* name = A::name;
    basic_universe_type u;
    bool res = ginterpret_in<kind, diagnose>(arena, term, env, u, diagnostics);
    if(res) {
      auto var = var_in(arena, term, env);
      if(!var.has_value()) {
        RETURN_INTERPRETATION_ERROR("Undeclared variable.");
      }
      auto avar = var->get().avar_of(store.aty());
      if(!avar.has_value()) {
        RETURN_INTERPRETATION_ERROR("The variable was not declared in the current abstract element (but exists in other abstract elements).");
      }
      assert(avar->aty() == store.aty());
      tell.push_back(typename A::template var_dom<Alloc2>(avar->vid(), u));
      return true;
    }
    else {
      RETURN_INTERPRETATION_ERROR("Could not interpret a unary predicate in the underlying abstract universe.");
    }
  }

  template <IKind kind, bool diagnose, class FAlloc, class Env, class I, class U, class Alloc>
  CUDA NI bool interpret_predicate_store(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, Env& env,
    I& tell, IDiagnostics& diagnostics)
  {
    const char* name = VStore<U, Alloc>::name;
    if constexpr(kind == IKind::TELL) {
      if(arena.is_exists(term)) {
        return interpret_existential_store<diagnose>(store, arena, term, env, tell, diagnostics);
      }
    }
    switch(num_vars(arena, term)) {
      case 0: return interpret_zero_predicate_store<diagnose>(store, arena, term, env, tell, diagnostics);
      case 1: return interpret_unary_predicate_store<kind, diagnose>(store, arena, term, env, tell, diagnostics);
      default: RETURN_INTERPRETATION_ERROR("Interpretation of n-ary predicate is not supported in VStore.");
    }
  }
}

/** The store of variables expects a formula with a single variable (including existential
 * quantifiers) that can be handled by the abstract universe `U`.
 *
 * Variables must be existentially quantified before a formula containing variables can be
 * interpreted. Variables are immediately assigned to an index of `VStore` and initialized to
 * \f$ \top_U \f$. Shadowing/redeclaration of variables with existential quantifier is not
 * supported.  The variable mapping is added to the environment only if the interpretation
 * succeeds.
 *
 * There is a small quirk: different stores might be produced if quantifiers do not appear in the
 * same order, because we attribute the first available index to variables when interpreting the
 * quantifier. In that case, the store will only be equivalent modulo the `env` structure. */
template <IKind kind, bool diagnose = false, class FAlloc, class Env, class I, class U, class Alloc>
CUDA NI bool interpret_in(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, Env& env, I& intermediate, IDiagnostics& diagnostics) {
  return impl::interpret_predicate_store<kind, diagnose>(store, arena, term, env, intermediate, diagnostics);
}

template <bool diagnose = false, class FAlloc, class Env, class I, class U, class Alloc>
CUDA NI bool interpret_tell_in(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, Env& env, I& tell, IDiagnostics& diagnostics) {
  return interpret_in<IKind::TELL, diagnose>(store, arena, term, env, tell, diagnostics);
}

/** Similar to `interpret_tell_in` but does not support existential quantifiers and therefore
 * leaves `env` unchanged. */
template <bool diagnose = false, class FAlloc, class Env, class I, class U, class Alloc>
CUDA NI bool interpret_ask_in(const Typed<VStore<U, Alloc>>& store, const FormulaArena<FAlloc>& arena, Term term, const Env& env, I& ask, IDiagnostics& diagnostics) {
  return interpret_in<IKind::ASK, diagnose>(store, arena, term, const_cast<Env&>(env), ask, diagnostics);
}

namespace impl {
  template<class U2, class Env, class FAlloc, class U, class Alloc>
  NI Term deinterpret_var_store(const Typed<VStore<U, Alloc>>& store,
    AVar avar, const U2& dom, const Env& env, FormulaArena<FAlloc>& arena)
  {
    return deinterpret_in(dom, avar, env, arena);
  }

  /** Deinterpret an element `vd` of the intermediate representation of a store (the index `-1` represents `false`). */
  template<class VarDom, class Env, class FAlloc, class U, class Alloc>
  NI Term deinterpret_var_dom_store(const Typed<VStore<U, Alloc>>& store,
    const VarDom& vd, const Env& env, FormulaArena<FAlloc>& arena)
  {
    if(vd.idx == -1) {
      return Term::boolean(false);
    }
    return deinterpret_var_store(store, AVar(store.aty(), vd.idx), vd.dom, env, arena);
  }
}

template<class Env, class U, class Alloc, class FAlloc>
NI Term deinterpret_in(const Typed<VStore<U, Alloc>>& store, const Env& env, FormulaArena<FAlloc>& arena) {
  if(store->vars() == 0) {
    return Term::boolean(!store->is_bot());
  }
  battery::vector<Term, FAlloc> children(arena.get_allocator());
  for(int i = 0; i < store->vars(); ++i) {
    AVar v(store.aty(), i);
    children.push_back(arena.make_exists(env.name_of(v), env.sort_of(v)));
    children.push_back(impl::deinterpret_var_store(store, v, (*store)[i], env, arena));
  }
  return arena.make(sig::AND, battery::span<const Term>(children.data(), children.size()));
}

template<class I, class Env, class U, class Alloc, class FAlloc>
NI Term deinterpret_in(const Typed<VStore<U, Alloc>>& store, const I& intermediate, const Env& env, FormulaArena<FAlloc>& arena) {
  if(intermediate.size() == 0) {
    return Term::boolean(true);
  }
  else if(intermediate.size() == 1) {
    return impl::deinterpret_var_dom_store(store, intermediate[0], env, arena);
  }
  else {
    battery::vector<Term, FAlloc> children(arena.get_allocator());
    for(int i = 0; i < intermediate.size(); ++i) {
      children.push_back(impl::deinterpret_var_dom_store(store, intermediate[i], env, arena));
    }
    return arena.make(sig::AND, battery::span<const Term>(children.data(), children.size()));
  }
}

/* --- PIR --- */

namespace impl {
  /** We interpret `term` in `intermediate`; only one constraint is added to
   * `intermediate` if the interpretation succeeds. */
  template <IKind kind, bool diagnose, class FAlloc, class Env, class Intermediate, class A, class Alloc>
  CUDA bool interpret_formula_pir(const Typed<PIR<A, Alloc>>& pir, const FormulaArena<FAlloc>& arena, Term term, Env& env, Intermediate& intermediate, IDiagnostics& diagnostics) {
    const char* name = PIR<A, Alloc>::name;
    if(arena.is_binary(term)) {
      SymID sig = arena.op(term);
      // Expect constraint of the form X = Y <OP> Z, or Y <OP> Z = X.
      int left = arena.is_binary(arena.child(term, 0)) ? 1 : 0;
      int right = arena.is_binary(arena.child(term, 1)) ? 1 : 0;
      if((sig == sig::ZEQ || sig == sig::EQUIV)  && (left + right == 1)) {
        const auto& X = arena.child(term, left);
        const auto& Y = arena.child(term, right, 0);
        const auto& Z = arena.child(term, right, 1);
        // The operators supported by the bytecode (`PIROp`): +, *, min, max, the integer divisions, = and <=.
        std::optional<PIROp> op = pir_op_of(arena.op(arena.child(term, right)));
        if(X.is_var() && Y.is_var() && Z.is_var() && op.has_value()) {
          bytecode_type bytecode;
          bytecode.op = *op;
          // The variables are resolved in the sub-domain, and the bytecode stores their indices.
          AVar x, y, z;
          if( interpret_var_in<diagnose>(arena, X, env, pir.types.sub.aty, x, diagnostics)
           && interpret_var_in<diagnose>(arena, Y, env, pir.types.sub.aty, y, diagnostics)
           && interpret_var_in<diagnose>(arena, Z, env, pir.types.sub.aty, z, diagnostics))
          {
            bytecode.x = x.vid();
            bytecode.y = y.vid();
            bytecode.z = z.vid();
            intermediate.bytecodes.push_back(bytecode);
            return true;
          }
          RETURN_INTERPRETATION_ERROR("Could not interpret the variables in the environment.");
        }
      }
    }
    RETURN_INTERPRETATION_ERROR("The shape of this formula is not supported.");
  }
}

/** PIR expects a non-conjunctive formula \f$ c \f$ which can either be interpreted in the
 * sub-domain `A` or in the current domain. */
template <IKind kind, bool diagnose = false, class FAlloc, class Env, class I, class A, class Alloc>
CUDA NI bool interpret_in(const Typed<PIR<A, Alloc>>& pir, const FormulaArena<FAlloc>& arena, Term term, Env& env, I& intermediate, IDiagnostics& diagnostics) {
  const char* name = PIR<A, Alloc>::name;
  size_t error_context = 0;
  if constexpr(diagnose) {
    diagnostics.add_suberror(IDiagnostics(false, name, "Uninterpretable formula in both PIR and its sub-domain.", arena, term));
    error_context = diagnostics.num_suberrors();
  }
  bool res = false;
  if(interpret_in<kind, diagnose>(typed(*pir->subdomain(), pir.types.sub), arena, term, env, intermediate.sub_value, diagnostics)) {
    res = true;
  }
  if(!res) {
    res = impl::interpret_formula_pir<kind, diagnose>(pir, arena, term, env, intermediate, diagnostics);
  }
  if constexpr(diagnose) {
    diagnostics.merge(res, error_context);
  }
  return res;
}

template <bool diagnose = false, class FAlloc, class Env, class I, class A, class Alloc>
CUDA NI bool interpret_tell_in(const Typed<PIR<A, Alloc>>& pir, const FormulaArena<FAlloc>& arena, Term term, Env& env, I& tell, IDiagnostics& diagnostics) {
  return interpret_in<IKind::TELL, diagnose>(pir, arena, term, env, tell, diagnostics);
}

template <bool diagnose = false, class FAlloc, class Env, class I, class A, class Alloc>
CUDA NI bool interpret_ask_in(const Typed<PIR<A, Alloc>>& pir, const FormulaArena<FAlloc>& arena, Term term, const Env& env, I& ask, IDiagnostics& diagnostics) {
  return interpret_in<IKind::ASK, diagnose>(pir, arena, term, const_cast<Env&>(env), ask, diagnostics);
}

namespace impl {
  template<class Env, class FAlloc, class A, class Alloc>
  NI Term deinterpret_bytecode(const Typed<PIR<A, Alloc>>& pir, bytecode_type bytecode, const Env& env, FormulaArena<FAlloc>& arena) {
    AType sub_aty = pir.types.sub.aty;
    Term X = Term::var(env.name_of(AVar(sub_aty, bytecode.x)));
    Term Y = Term::var(env.name_of(AVar(sub_aty, bytecode.y)));
    Term Z = Term::var(env.name_of(AVar(sub_aty, bytecode.z)));
    Term rhs = arena.make(symbol_of(bytecode.op), {Y, Z});
    return arena.make(sig::ZEQ, {X, rhs});
  }
}

template<class Env, class A, class Alloc, class FAlloc>
NI Term deinterpret_in(const Typed<PIR<A, Alloc>>& pir, const Env& env, bool remove_entailed, size_t& num_entailed, FormulaArena<FAlloc>& arena) {
  battery::vector<Term, FAlloc> children(arena.get_allocator());
  children.push_back(deinterpret_in(typed(*pir->subdomain(), pir.types.sub), env, arena));
  for(int i = 0; i < pir->num_deductions(); ++i) {
    if(remove_entailed && pir->ask(i)) {
      num_entailed++;
      continue;
    }
    children.push_back(impl::deinterpret_bytecode(pir, pir->load_deduce(i), env, arena));
  }
  return arena.make(sig::AND, battery::span<const Term>(children.data(), children.size()));
}

template<class Env, class A, class Alloc, class FAlloc>
NI Term deinterpret_in(const Typed<PIR<A, Alloc>>& pir, const Env& env, FormulaArena<FAlloc>& arena) {
  size_t num_entailed = 0;
  return deinterpret_in(pir, env, false, num_entailed, arena);
}

template<class I, class Env, class A, class Alloc, class FAlloc>
NI Term deinterpret_in(const Typed<PIR<A, Alloc>>& pir, const I& intermediate, const Env& env, FormulaArena<FAlloc>& arena) {
  battery::vector<Term, FAlloc> children(arena.get_allocator());
  children.push_back(deinterpret_in(typed(*pir->subdomain(), pir.types.sub), intermediate.sub_value, env, arena));
  for(int i = 0; i < intermediate.bytecodes.size(); ++i) {
    children.push_back(impl::deinterpret_bytecode(pir, intermediate.bytecodes[i], env, arena));
  }
  return arena.make(sig::AND, battery::span<const Term>(children.data(), children.size()));
}

} // namespace lala

/* ------------------------------------------------------------------------------------------- *
 * 7. Constraint network: the top-level dispatch, specific to Turbo's input language
 * ------------------------------------------------------------------------------------------- */

/** The diagnostics macros (`RETURN_INTERPRETATION_ERROR`, ...) name `IDiagnostics` unqualified.
 * We only import that one name, so that this global section names the rest of `lala` explicitly. */
using lala::IDiagnostics;

/** The result of interpreting a constraint network: the constraints to be told to the
 * propagators domain `IProp`, the objective and the search strategies. */
template <class IProp, class Alloc>
struct interpreted_cn {
  using allocator_type = Alloc;

  typename IProp::template tell_type<Alloc> constraints;
  Objective objective;
  SearchStrategies<Alloc> strategies;

  CUDA interpreted_cn(const Alloc& alloc = Alloc{})
   : constraints(alloc), strategies(alloc)
  {}

  interpreted_cn(const interpreted_cn&) = default;
  interpreted_cn(interpreted_cn&&) = default;
  interpreted_cn& operator=(const interpreted_cn&) = default;
  interpreted_cn& operator=(interpreted_cn&&) = default;

  CUDA allocator_type get_allocator() const {
    return strategies.get_allocator();
  }
};

/** Interpret `minimize(x)` or `maximize(x)` in `objective`, where `x` is a variable of the store typed `store_aty`.
 * An objective already fixed to a constant is ignored (warning), as it makes the problem a
 * satisfaction problem. */
template <bool diagnose = false, class FAlloc, class Env>
CUDA NI bool interpret_objective(const lala::FormulaArena<FAlloc>& arena, lala::Term term, Env& env, lala::AType store_aty, Objective& objective, IDiagnostics& diagnostics) {
  const char* name = "Objective";
  assert(arena.is_app(term) && (arena.op(term) == lala::sig::MINIMIZE || arena.op(term) == lala::sig::MAXIMIZE));
  if(arena.child(term, 0).is_var()) {
    if(!objective.is_satisfaction()) {
      RETURN_INTERPRETATION_ERROR("Multi-objective optimization is not supported.");
    }
    lala::AVar x;
    if(!lala::interpret_var_in<diagnose>(arena, arena.child(term, 0), env, store_aty, x, diagnostics)) {
      return false;
    }
    objective = Objective(x, arena.op(term) == lala::sig::MINIMIZE);
    return true;
  }
  // If the objective variable is already fixed to a constant, we ignore this predicate.
  // If there is only one objective, it becomes a satisfaction problem.
  else if(lala::num_vars(arena, arena.child(term, 0)) == 0) {
    RETURN_INTERPRETATION_WARNING("This objective is already fixed to a constant, thus it is ignored.");
  }
  else {
    RETURN_INTERPRETATION_ERROR("Optimization predicates expect a variable to optimize (not an expression). Instead, you can create a new variable with the expression to optimize.");
  }
}

/** Interpret a predicate of the form `search(VariableOrder, ValueOrder, x_1, x_2, ..., x_n)` in `strat`, where `x_1, ..., x_n` are variables of the store typed `store_aty`. */
template <bool diagnose = false, class FAlloc, class Env, class Alloc>
CUDA NI bool interpret_strategy(const lala::FormulaArena<FAlloc>& arena, lala::Term term, Env& env, lala::AType store_aty, StrategyType<Alloc>& strat, IDiagnostics& diagnostics) {
  const char* name = "SearchStrategy";
  // The variable and value orders are nullary extended symbols, e.g., `input_order`.
  auto is_order = [&arena](lala::Term t) { return arena.is_app(t) && !arena.is_builtin(t) && arena.arity(t) == 0; };
  if(!(arena.is_app(term)
    && arena.op(term) == "search"
    && arena.arity(term) >= 2
    && is_order(arena.child(term, 0))
    && is_order(arena.child(term, 1))))
  {
    RETURN_INTERPRETATION_ERROR("A search strategy must be a predicate of the form `search(input_order, indomain_min, x1, ..., xN)`.");
  }
  lala::SymID var_order_str = arena.op(arena.child(term, 0));
  lala::SymID val_order_str = arena.op(arena.child(term, 1));
  if(var_order_str == "input_order") { strat.var_order = VariableOrder::INPUT_ORDER; }
  else if(var_order_str == "first_fail") { strat.var_order = VariableOrder::FIRST_FAIL; }
  else if(var_order_str == "anti_first_fail") { strat.var_order = VariableOrder::ANTI_FIRST_FAIL; }
  else if(var_order_str == "smallest") { strat.var_order = VariableOrder::SMALLEST; }
  else if(var_order_str == "largest") { strat.var_order = VariableOrder::LARGEST; }
  else if(var_order_str == "random") { strat.var_order = VariableOrder::RANDOM; }
  else {
    RETURN_INTERPRETATION_ERROR("This variable order strategy is unsupported.");
  }
  if(val_order_str == "indomain_min") { strat.val_order = ValueOrder::MIN; }
  else if(val_order_str == "indomain_max") { strat.val_order = ValueOrder::MAX; }
  else if(val_order_str == "indomain_median") {
    printf("WARNING: indomain_median is not supported since we use interval domain. It is replaced by SPLIT");
    strat.val_order = ValueOrder::SPLIT;
  }
  else if(val_order_str == "indomain_split") { strat.val_order = ValueOrder::SPLIT; }
  else if(val_order_str == "indomain_reverse_split") { strat.val_order = ValueOrder::REVERSE_SPLIT; }
  else {
    RETURN_INTERPRETATION_ERROR("This value order strategy is unsupported.");
  }
  for(int i = 2; i < arena.arity(term); ++i) {
    if(arena.child(term, i).is_var()) {
      strat.vars.push_back(lala::AVar{});
      if(!lala::interpret_var_in<diagnose>(arena, arena.child(term, i), env, store_aty, strat.vars.back(), diagnostics)) {
        return false;
      }
    }
    else if(lala::num_vars(arena, arena.child(term, i)) > 0) {
      RETURN_INTERPRETATION_ERROR("The predicate `search` only supports variables or constants, but an expression containing a variable was passed to it.");
    }
    // Ignore constant expressions.
    else {}
  }
  return true;
}

/** Route each conjunct of the constraint network to the element interpreting it.
 * `true` is interpreted exactly since all the elements involved preserve the top element. */
template <bool diagnose = false, class IProp, class FAlloc, class Env, class Alloc>
CUDA NI bool interpret_cn_in(const lala::Typed<IProp>& iprop, const lala::FormulaArena<FAlloc>& arena, lala::Term term, Env& env,
  interpreted_cn<IProp, Alloc>& intermediate, IDiagnostics& diagnostics)
{
  if(arena.is_true(term)) {
    return true;
  }
  else if(arena.is_app(term) && arena.op(term) == lala::sig::AND) {
    for(int i = 0; i < arena.children(term).size(); ++i) {
      if(!interpret_cn_in<diagnose>(iprop, arena, arena.child(term, i), env, intermediate, diagnostics)) {
        return false;
      }
    }
    return true;
  }
  else if(arena.is_app(term) && (arena.op(term) == lala::sig::MINIMIZE || arena.op(term) == lala::sig::MAXIMIZE)) {
    return interpret_objective<diagnose>(arena, term, env, lala::store_aty_of(iprop.types), intermediate.objective, diagnostics);
  }
  else if(arena.is_app(term) && arena.op(term) == "search") {
    StrategyType<Alloc> strat(intermediate.get_allocator());
    if(!interpret_strategy<diagnose>(arena, term, env, lala::store_aty_of(iprop.types), strat, diagnostics)) {
      return false;
    }
    intermediate.strategies.push_back(std::move(strat));
    return true;
  }
  // Any other formula is a constraint, interpreted in the propagators domain (and, for the
  // formulas it cannot represent, in its underlying store of variables).
  return lala::ginterpret_in<lala::IKind::TELL, diagnose>(iprop, arena, term, env, intermediate.constraints, diagnostics);
}

/** Interpret the constraint network held by `arena` (the conjunction of its roots), see the version on a formula below. */
template <bool diagnose = false, class TellAlloc = battery::standard_allocator,
  class IProp, class FAlloc, class Env, class Alloc>
CUDA NI bool interpret_and_tell_cn(IProp& iprop, const lala::atypes<IProp>& types, const lala::FormulaArena<FAlloc>& arena, Env& env,
  Objective& objective, SearchStrategies<Alloc>& strategies, IDiagnostics& diagnostics,
  TellAlloc tell_alloc = TellAlloc{})
{
  auto snap = env.snapshot();
  interpreted_cn<IProp, TellAlloc> intermediate(tell_alloc);
  intermediate.objective = objective;
  auto roots = arena.roots();
  for(size_t i = 0; i < roots.size(); ++i) {
    if(!interpret_cn_in<diagnose>(lala::typed(iprop, types), arena, roots[i], env, intermediate, diagnostics)) {
      env.restore(snap);
      return false;
    }
  }
  iprop.deduce(intermediate.constraints);
  objective = intermediate.objective;
  for(int i = 0; i < intermediate.strategies.size(); ++i) {
    strategies.push_back(StrategyType<Alloc>(intermediate.strategies[i], strategies.get_allocator()));
  }
  return true;
}

#endif
