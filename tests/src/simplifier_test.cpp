// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "abstract_testing.hpp"

#include "battery/shared_ptr.hpp"
#include "lala/vstore.hpp"
#include "lala/zinterval.hpp"
#include "lala/pir.hpp"
#include "lala/simplifier.hpp"

#include <optional>
#include <string>

using namespace lala;
using namespace battery;

using Itv = ZInterval<int>;
using IStore = VStore<Itv, standard_allocator>;
using IPIR = PIR<IStore>;

namespace {
  struct Simplified {
    /** The operator of the constraint `x = y <op> z` after simplification. */
    SymID op;
    /** Are `x` and `y` equivalent? */
    bool eliminated;
  };

  /** Simplify the constraint `x = y <div> z` (`div` is a FlatZinc predicate) with `y` in `dom_y` and `z` in `dom_z`. */
  Simplified simplify_division(const std::string& div, const std::string& dom_y, const std::string& dom_z) {
    std::string fzn = "var -100..100: x; var " + dom_y + ": y; var " + dom_z + ": z; constraint " + div + "(y, z, x);";
    Arena arena;
    EXPECT_TRUE(parse_flatzinc_str<standard_allocator>(fzn, arena)) << fzn;
    ternarize(arena, VarEnv<standard_allocator>(), {0,1,2});
    battery::vector<Term, standard_allocator> extra;
    normalize(arena, extra);
    size_t n = num_quantified_vars(arena);
    VarEnv<standard_allocator> env;
    lala::atypes<IPIR> types;
    IDiagnostics diagnostics;
    auto pir = create_and_interpret_and_tell<IPIR, true>(arena, conjunction_of_roots(arena), env, types, diagnostics);
    EXPECT_TRUE(pir.has_value()) << fzn;
    auto pir_ptr = battery::allocate_shared<IPIR, standard_allocator>(standard_allocator{}, pir.value(), pir->subdomain());
    Simplifier<IPIR, standard_allocator> simplifier(types.sub.aty, pir_ptr);
    simplifier.init_env(env);
    simplifier.initialize_tnf(n, arena, arena.roots());
    SimplifierStats stats;
    stats.prepare_next_iteration();
    ::testing::internal::CaptureStdout();
    simplifier.algebraic_simplify(arena, stats);
    EXPECT_EQ(::testing::internal::GetCapturedStdout(), "") << fzn;
    std::optional<SymID> op;
    for(Term root : arena.roots()) {
      if(is_tnf(arena, root)) {
        EXPECT_FALSE(op.has_value()) << "a single constraint is expected in " << fzn;
        op = arena.op(arena.child(root, 1));
      }
    }
    EXPECT_TRUE(op.has_value()) << fzn;
    return {op.value_or(sig::ZEQ), stats.eliminated_constraints_by_as() == 1};
  }
}

/** The Euclidean division by a non-negative number is a floor division, and the truncated division too if the dividend is non-negative. */
TEST(Simplifier, RewriteIntoFloorDivision) {
  for(const char* div : {"int_tdiv", "int_fdiv", "int_ediv"}) {
    EXPECT_EQ(simplify_division(div, "0..10", "0..5").op, sig::ZFDIV) << div;
    EXPECT_EQ(simplify_division(div, "3..10", "2..5").op, sig::ZFDIV) << div;
  }
  EXPECT_EQ(simplify_division("int_cdiv", "0..10", "2..5").op, sig::ZCDIV);
  EXPECT_EQ(simplify_division("int_ediv", "-10..10", "0..5").op, sig::ZFDIV);
  EXPECT_EQ(simplify_division("int_ediv", "-10..-1", "1..5").op, sig::ZFDIV);
  for(auto [dom_y, dom_z] : {std::pair{"-1..10", "2..5"}, std::pair{"0..10", "-1..5"}, std::pair{"-10..-1", "-5..-1"}}) {
    EXPECT_EQ(simplify_division("int_tdiv", dom_y, dom_z).op, sig::ZTDIV);
    EXPECT_EQ(simplify_division("int_fdiv", dom_y, dom_z).op, sig::ZFDIV);
    EXPECT_EQ(simplify_division("int_ediv", dom_y, dom_z).op, dom_z[0] == '-' ? sig::ZEDIV : sig::ZFDIV);
    EXPECT_EQ(simplify_division("int_cdiv", dom_y, dom_z).op, sig::ZCDIV);
  }
}

TEST(Simplifier, DivisionByOne) {
  for(const char* div : {"int_tdiv", "int_fdiv", "int_cdiv", "int_ediv"}) {
    EXPECT_TRUE(simplify_division(div, "-10..10", "1..1").eliminated) << div;
    EXPECT_FALSE(simplify_division(div, "-10..10", "1..2").eliminated) << div;
  }
}

/** The rewriting is only correct if the divisions agree. */
TEST(Simplifier, DivisionsAgree) {
  for(int y = -50; y <= 50; ++y) {
    for(int z = 1; z <= 50; ++z) {
      if(y >= 0) { EXPECT_EQ(battery::tdiv(y, z), battery::fdiv(y, z)); }
      EXPECT_EQ(battery::ediv(y, z), battery::fdiv(y, z));
    }
  }
}
