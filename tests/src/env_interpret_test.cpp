// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/flatzinc_parser.hpp"
#include "abstract_testing.hpp"

#include <optional>

using namespace lala;
using namespace battery;


template <class Env>
std::optional<AVar> interpret2(Env& env, const char* fzn) {
  AbstractTypes types;
  Arena arena;
  EXPECT_TRUE(parse_flatzinc_str<standard_allocator>(fzn, arena, types));
  EXPECT_EQ(arena.roots().size(), 1);
  Term term = arena.roots()[0];
  AVar avar;
  IDiagnostics diagnostics;
  if(interpret_in(arena, term, env, abstract_type_of(arena, term, types), avar, diagnostics)) {
    return {avar};
  }
  else {
    return {};
  }
}

void check_env_state1(VarEnv<standard_allocator>& env) {
  EXPECT_EQ(env.num_abstract_doms(), 0);
  EXPECT_EQ(env.num_vars(), 0);
  EXPECT_FALSE(interpret2(env, "var int: x;").has_value()); // Not typed.
  EXPECT_EQ(env.num_abstract_doms(), 0);
  EXPECT_EQ(env.num_vars(), 0);
}

void check_env_state2(VarEnv<standard_allocator>& env) {
  EXPECT_EQ(env.num_abstract_doms(), 1);
  EXPECT_EQ(env.num_vars(), 1);
  EXPECT_EQ(env.num_vars_in(0), 1);
  EXPECT_TRUE(env.contains(AVar(0, 0)));
  EXPECT_TRUE(env.contains("x"));
  EXPECT_TRUE(env.variable_of("x").has_value());
  EXPECT_EQ(*(env.variable_of("x")->get().avar_of(0)), AVar(0, 0));
  EXPECT_FALSE(interpret2(env, "var int: x;").has_value()); // untyped.
  EXPECT_TRUE(interpret2(env, "var int: x :: abstract(0);").has_value());
  EXPECT_FALSE(interpret2(env, "var float: x;").has_value()); // different sort.
}

void check_env_state3(VarEnv<standard_allocator>& env) {
  EXPECT_EQ(env.num_abstract_doms(), 1);
  EXPECT_EQ(env.num_vars(), 2);
  EXPECT_EQ(env.num_vars_in(0), 2);
  EXPECT_TRUE(env.contains(AVar(0, 1)));
  EXPECT_TRUE(env.contains("y"));
  EXPECT_TRUE(env.variable_of("y").has_value());
  EXPECT_EQ(*(env.variable_of("y")->get().avar_of(0)), AVar(0, 1));
}

void check_env_state4(VarEnv<standard_allocator>& env) {
  EXPECT_EQ(env.num_abstract_doms(), 2);
  EXPECT_EQ(env.num_vars_in(1), 1);
  EXPECT_EQ(env.num_vars(), 3);
  EXPECT_TRUE(env.contains(AVar(1, 0)));
  EXPECT_TRUE(env.contains("z"));
  EXPECT_TRUE(env.variable_of("z").has_value());
  EXPECT_FALSE(env.variable_of("z")->get().avar_of(0).has_value());
  EXPECT_EQ(*(env.variable_of("z")->get().avar_of(1)), AVar(1, 0));
}

void check_env_state5(VarEnv<standard_allocator>& env) {
  EXPECT_EQ(env.num_abstract_doms(), 11);
  EXPECT_EQ(env.num_vars(), 4);
  EXPECT_EQ(env.num_vars_in(1), 2);
  EXPECT_EQ(env.num_vars_in(2), 0);
  EXPECT_EQ(env.num_vars_in(9), 0);
  EXPECT_EQ(env.num_vars_in(10), 1);
  EXPECT_TRUE(env.variable_of("w").has_value());
  EXPECT_FALSE(env.variable_of("w")->get().avar_of(4).has_value());
  EXPECT_EQ(*(env.variable_of("w")->get().avar_of(10)), AVar(10, 0));
}

TEST(AST, VarEnv) {
  VarEnv<standard_allocator> env;
  check_env_state1(env);
  auto snap1 = env.snapshot();

  auto x = interpret2(env, "var int: x :: abstract(0);");
  EXPECT_TRUE(x.has_value());
  EXPECT_EQ(x.value(), AVar(0, 0));
  check_env_state2(env);
  auto snap2 = env.snapshot();

  auto y = interpret2(env, "var int: y :: abstract(0);");
  EXPECT_TRUE(y.has_value());
  EXPECT_EQ(y.value(), AVar(0, 1));
  check_env_state3(env);
  auto snap3 = env.snapshot();

  auto z = interpret2(env, "var int: z :: abstract(1);");
  EXPECT_TRUE(z.has_value());
  EXPECT_EQ(z.value(), AVar(1, 0));
  check_env_state4(env);
  auto snap4 = env.snapshot();

  EXPECT_TRUE(interpret2(env, "var int: x :: abstract(1);").has_value());
  auto w = interpret2(env, "var bool: w :: abstract(10);");
  EXPECT_TRUE(w.has_value());
  EXPECT_EQ(w.value(), AVar(10, 0));
  check_env_state5(env);
  auto snap5 = env.snapshot();

  printf("Start restoring snapshots...\n");

  env.restore(snap5);
  check_env_state5(env);
  env.restore(snap4);
  check_env_state4(env);
  env.restore(snap3);
  check_env_state3(env);
  env.restore(snap2);
  check_env_state2(env);
  env.restore(snap1);
  check_env_state1(env);
}

/** The abstract element in which an existential is declared is given by the caller, not by the formula. */
TEST(VarEnvInterpretation, ExistentialTypedByCaller) {
  VarEnv<standard_allocator> env;
  Arena arena;
  Term x = arena.make_exists(SymID("x"), Sort<standard_allocator>(Sort<standard_allocator>::Int));
  AVar avar;
  IDiagnostics diagnostics;
  EXPECT_FALSE(interpret_in(arena, x, env, UNTYPED, avar, diagnostics)); // No abstract element to declare it in.
  EXPECT_EQ(env.num_vars(), 0);
  EXPECT_TRUE(interpret_in(arena, x, env, 2, avar, diagnostics));
  EXPECT_EQ(avar, AVar(2, 0));
  EXPECT_EQ(*(env.variable_of("x")->get().avar_of(2)), AVar(2, 0));
}

/** An occurrence of a variable declared in several abstract elements resolves to the abstract variable of the requested element,
 * and to the first one declared when the request is `UNTYPED`. */
TEST(VarEnvInterpretation, OccurrenceInSeveralElements) {
  using S = Sort<standard_allocator>;
  VarEnv<standard_allocator> env;
  AVar avar;
  IDiagnostics diagnostics;
  Arena arena;
  Term x_decl = arena.make_exists(SymID("x"), S(S::Int));
  EXPECT_TRUE(interpret_in(arena, x_decl, env, 0, avar, diagnostics));
  EXPECT_TRUE(interpret_in(arena, x_decl, env, 1, avar, diagnostics));
  Term x = Term::var(SymID("x"));
  EXPECT_TRUE(interpret_in(arena, x, env, 0, avar, diagnostics));
  EXPECT_EQ(avar, AVar(0, 0));
  EXPECT_TRUE(interpret_in(arena, x, env, 1, avar, diagnostics));
  EXPECT_EQ(avar, AVar(1, 0));
  EXPECT_TRUE(interpret_in(arena, x, env, UNTYPED, avar, diagnostics));
  EXPECT_EQ(avar, AVar(0, 0));
  EXPECT_TRUE(interpret_var_in(arena, x, env, 1, avar, diagnostics));
  EXPECT_EQ(avar, AVar(1, 0));
  EXPECT_FALSE(interpret_in(arena, x, env, 2, avar, diagnostics)); // Not declared in the element 2.
  EXPECT_FALSE(interpret_in(arena, Term::var(SymID("undeclared")), env, 0, avar, diagnostics));
}

/** The abstract types given by `abstract(n)` come from the parser's side table, and override nothing else. */
TEST(VarEnvInterpretation, AbstractTypesFromTheParser) {
  VarEnv<standard_allocator> env;
  AbstractTypes types;
  Arena arena;
  ASSERT_TRUE(parse_flatzinc_str<standard_allocator>("var int: x :: abstract(1); var int: y;", arena, types));
  ASSERT_EQ(arena.roots().size(), 2);
  Term x = arena.roots()[0];
  Term y = arena.roots()[1];
  AVar avar;
  IDiagnostics diagnostics;
  EXPECT_TRUE(interpret_in(arena, x, env, abstract_type_of(arena, x, types), avar, diagnostics));
  EXPECT_EQ(avar, AVar(1, 0));
  EXPECT_FALSE(interpret_in(arena, y, env, abstract_type_of(arena, y, types), avar, diagnostics)); // `y` has no abstract type.
  EXPECT_TRUE(interpret_in(arena, y, env, 0, avar, diagnostics));
  EXPECT_EQ(avar, AVar(0, 0));
}
