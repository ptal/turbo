// Copyright 2021 Pierre Talbot

#ifndef TURBO_ABSTRACT_TESTING_HPP
#define TURBO_ABSTRACT_TESTING_HPP

#include <gtest/gtest.h>
#include <gtest/gtest-spi.h>

#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/lb.hpp"
#include "lala/ub.hpp"
#include "lala/logic/ast.hpp"
#include "lala/flatzinc_parser.hpp"

#include "interpretation.hpp"

/** Helpers to test the interpretation of logical formulas in the abstract universes and abstract
 * domains. They live in Turbo because interpretation does: an abstract universe or domain is a
 * lattice and has no `interpret` member anymore. The purely lattice-theoretic helpers
 * (`bot_top_test`, `join_meet_generic_test`, ...) stay in lala-core, next to the lattices. */

using namespace lala;
using namespace battery;

using Arena = FormulaArena<standard_allocator>;

static SymID var_x = "x";
static SymID var_y = "y";

/** The abstract type given to the declaration `term` (a term of `arena`) by an annotation `abstract(n)`, or `UNTYPED`. */
inline AType abstract_type_of(const Arena& arena, Term term, const AbstractTypes& types) {
  if(arena.is_exists(term)) {
    auto it = types.find(arena.exists_var(term));
    if(it != types.end()) {
      return it->second;
    }
  }
  return UNTYPED;
}

/** The conjunction of the roots of `arena`, as one term: the interpretation functions take a single formula. */
inline Term conjunction_of_roots(Arena& arena) {
  return arena.make(sig::AND, arena.roots());
}

/** Parse `fzn` into `arena`, ternarize it (if `ternarize_formula`) and normalize it, as the solver does before interpreting.
 * \return The conjunction of the roots. */
inline Term parse_and_normalize(const char* fzn, Arena& arena, const VarEnv<standard_allocator>& env, bool ternarize_formula) {
  EXPECT_TRUE(parse_flatzinc_str<standard_allocator>(fzn, arena)) << fzn;
  if(ternarize_formula) {
    ternarize(arena, env);
    arena.print(); printf("\n");
  }
  battery::vector<Term, standard_allocator> extra;
  normalize(arena, extra);
  return conjunction_of_roots(arena);
}

/** Interpret the declarations of `fzn` in a fresh environment, each in the abstract element given by its annotation `abstract(n)`. */
inline VarEnv<standard_allocator> env_with(const char* fzn) {
  VarEnv<standard_allocator> env;
  AbstractTypes types;
  Arena arena;
  EXPECT_TRUE(parse_flatzinc_str<standard_allocator>(fzn, arena, types)) << fzn;
  IDiagnostics diagnostics;
  for(Term root : arena.roots()) {
    AVar avar;
    EXPECT_TRUE(interpret_in(arena, root, env, abstract_type_of(arena, root, types), avar, diagnostics));
  }
  return env;
}

/** The abstract types given by `make_top` to an abstract element created in an empty environment.
 * The tests create their abstract elements in a fresh environment, so these are their abstract types. */
template <class L>
lala::atypes<L> default_atypes() {
  VarEnv<standard_allocator> env;
  lala::atypes<L> types;
  make_top<L>(env, types);
  return types;
}

/** Initialize an environment with a single integer variable named `x` in the abstract domain typed `0`. */
inline VarEnv<standard_allocator> env_with_x() {
  return env_with("var int: x :: abstract(0);");
}

template<IKind kind, class L>
void interpret_must_error(const char* fzn, VarEnv<standard_allocator> env = VarEnv<standard_allocator>{}) {
  static_assert(kind == IKind::TELL || lattice_properties<L>::is_abstract_universe);
  Arena arena;
  EXPECT_TRUE(parse_flatzinc_str<standard_allocator>(fzn, arena)) << fzn;
  Term term = conjunction_of_roots(arena);
  IDiagnostics diagnostics;
  lala::atypes<L> types;
  L value = make_top<L>(env, types);
  bool res;
  if constexpr(lattice_properties<L>::is_abstract_universe) {
    res = ginterpret_in<kind, true>(arena, term, env, value, diagnostics);
  }
  else {
    if constexpr(kind == IKind::TELL) {
      typename L::template tell_type<standard_allocator> tell;
      res = top_level_ginterpret_in<kind, true>(typed(value, types), arena, term, env, tell, diagnostics);
    }
    else {
      typename L::template ask_type<standard_allocator> ask;
      res = top_level_ginterpret_in<kind, true>(typed(value, types), arena, term, env, ask, diagnostics);
    }
  }
  if(res) {
    EXPECT_TRUE(false) << "The formula should not be interpretable: ";
    value.print();
    printf("\n");
  }
}

template<class L>
void both_interpret_must_error(const char* fzn, VarEnv<standard_allocator> env = VarEnv<standard_allocator>{}) {
  interpret_must_error<IKind::TELL, L>(fzn, env);
  interpret_must_error<IKind::ASK, L>(fzn, env);
}

template <IKind kind, bool ternarize_formula = false, class L>
void interpret_must_succeed(const char* fzn, L& value, VarEnv<standard_allocator>& env, bool has_warning = false) {
  static_assert(kind == IKind::TELL || lattice_properties<L>::is_abstract_universe);
  Arena arena;
  Term term = parse_and_normalize(fzn, arena, env, ternarize_formula);
  IDiagnostics diagnostics;
  bool res;
  if constexpr(lattice_properties<L>::is_abstract_universe) {
    res = ginterpret_in<kind, true>(arena, term, env, value, diagnostics);
  }
  else {
    if constexpr(kind == IKind::TELL) {
      res = interpret_and_tell<true>(arena, term, env, value, default_atypes<L>(), diagnostics);
    }
    else {
      typename L::template ask_type<standard_allocator> ask;
      res = top_level_ginterpret_in<kind, true>(typed(value, default_atypes<L>()), arena, term, env, ask, diagnostics);
    }
  }
  if(!res) {
    diagnostics.print();
    EXPECT_TRUE(false) << "The formula should be interpretable: " << fzn;
  }
  if(diagnostics.has_warning() && !has_warning) {
    diagnostics.print();
    EXPECT_TRUE(false) << "The formula generates a warning but should not: " << fzn;
  }
  EXPECT_EQ(diagnostics.has_warning(), has_warning);
}

/** Create an abstract element in `env`, interpret `fzn` in it, and store its abstract types in `types`. */
template <class L, bool ternarize_formula = false>
L create_and_interpret_and_tell(const char* fzn, VarEnv<standard_allocator>& env, lala::atypes<L>& types, bool has_warning = false) {
  Arena arena;
  Term term = parse_and_normalize(fzn, arena, env, ternarize_formula);
  printf("normalized:\n"); arena.print(term, true); printf("\n");
  IDiagnostics diagnostics;
  auto value = create_and_interpret_and_tell<L, true>(arena, term, env, types, diagnostics);
  if(diagnostics.is_fatal()) {
    diagnostics.print();
  }
  EXPECT_FALSE(diagnostics.is_fatal());
  EXPECT_EQ(diagnostics.has_warning(), has_warning);
  EXPECT_TRUE(value.has_value());
  return std::move(value.value());
}

template <class L, bool ternarize_formula = false>
L create_and_interpret_and_tell(const char* fzn, VarEnv<standard_allocator>& env, bool has_warning = false) {
  lala::atypes<L> types;
  return create_and_interpret_and_tell<L, ternarize_formula>(fzn, env, types, has_warning);
}

template <class L, bool ternarize_formula = false>
L create_and_interpret_and_tell(const char* fzn, bool has_warning = false) {
  VarEnv<standard_allocator> env;
  return create_and_interpret_and_tell<L, ternarize_formula>(fzn, env, has_warning);
}

template <IKind kind, class L>
void expect_interpret_equal_to(const char* fzn, const L& expect, VarEnv<standard_allocator> env = VarEnv<standard_allocator>{}, bool has_warning = false) {
  L value{L::top()};
  interpret_must_succeed<kind>(fzn, value, env, has_warning);
  EXPECT_EQ(value, expect);
}

/** When we expect an exact interpretation. */
template <class L>
void expect_both_interpret_equal_to(const char* fzn, const L& expect, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>{}, bool has_warning = false) {
  expect_interpret_equal_to<IKind::TELL>(fzn, expect, env, has_warning);
  expect_interpret_equal_to<IKind::ASK>(fzn, expect, env, has_warning);
}

template <class L, bool ternarize_formula = false>
bool interpret_and_ask(const char* fzn, L& value, VarEnv<standard_allocator>& env, bool has_warning = false) {
  Arena arena;
  Term term = parse_and_normalize(fzn, arena, env, ternarize_formula);
  printf("normalized:\n"); arena.print(term, true); printf("\n");
  IDiagnostics diagnostics;
  typename L::template ask_type<standard_allocator> ask;
  if(!ginterpret_in<IKind::ASK, true>(typed(value, default_atypes<L>()), arena, term, env, ask, diagnostics)) {
    diagnostics.print();
    EXPECT_TRUE(false) << "The formula should be (ask-)interpretable: " << fzn;
  }
  EXPECT_EQ(diagnostics.has_warning(), has_warning);
  return value.ask(ask);
}

/** `true` must be interpreted by the top element and `false` by the bottom element.
 * This is the interpretation half of lala-core's `bot_top_test`. */
template <class A>
void bot_top_interpret_test() {
  A bot = A::bot();
  A top = A::top();
  expect_interpret_equal_to<IKind::TELL, A>("constraint true;", top);
  expect_interpret_equal_to<IKind::TELL, A>("constraint false;", bot);
  if constexpr(lattice_properties<A>::is_abstract_universe) {
    expect_interpret_equal_to<IKind::ASK, A>("constraint true;", top);
    expect_interpret_equal_to<IKind::ASK, A>("constraint false;", bot);
  }
}

template <class A>
void generic_abs_test() {
  A a;
  auto env = env_with_x();
  interpret_must_succeed<IKind::TELL>("constraint int_ge(x, 0);", a, env);
  A r{};
  r.abs(A::top());
  EXPECT_EQ(r, a);
}

/** Check that \f$ \llbracket . \rrbracket = \llbracket . \rrbracket \circ \rrbacket . \llbracket \circ \llbracket . \rrbracket \f$ */
template <class L, bool ternarize_formula = false>
void check_interpret_idempotence(const char* fzn) {
  VarEnv<standard_allocator> env1, env2;
  lala::atypes<L> types1, types2;
  L value1 = create_and_interpret_and_tell<L, ternarize_formula>(fzn, env1, types1);
  Arena a1;
  Term f1 = deinterpret_in(typed(value1, types1), env1, a1);
  a1.print(f1, true);
  printf("\n");
  L value2 = make_top<L>(env2, types2);
  IDiagnostics diagnostics;
  EXPECT_TRUE(interpret_and_tell(a1, f1, env2, value2, types2, diagnostics));
  EXPECT_EQ(value1, value2);
  Arena a2;
  Term f2 = deinterpret_in(typed(value2, types2), env2, a2);
  a2.print(f2, true);
  printf("\n");
  EXPECT_TRUE(a1.equal(f1, a2, f2));
}

#endif
