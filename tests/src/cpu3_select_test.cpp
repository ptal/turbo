// Copyright 2026 Ching-Yao Tang
//
// Direct tests of cpu3's branching-variable selection layer. The tie-break rule of the
// tournament and the cursor's permanent-property rule are pinned here instead of being
// inferred from a node count on a full benchmark run.

#include <gtest/gtest.h>
#include <vector>
#include <utility>

// config.hpp reads this macro, which the turbo target defines in CMakeLists.txt (line 83) but the
// test targets do not.
#ifndef CUDA_THREADS_PER_BLOCK
#define CUDA_THREADS_PER_BLOCK 256
#endif

#include "cpu_solving.hpp"

using namespace cpu3;

using Itv = Itv64Inf;

namespace {

/** Hand-built solver state: a store of `doms.size()` variables, a propagator shell with zero
 *  bytecodes, and one strategy with an EMPTY variable list (= every variable). SharedProblem
 *  and Worker are neither copyable nor movable, so the fixture owns everything in place. */
struct Fixture {
  BasicAlloc<Itv> basic_alloc;
  typename CP<Itv>::store_allocator_type store_alloc;
  typename CP<Itv>::prop_allocator_type prop_alloc;
  battery::shared_ptr<IStore<Itv>, typename CP<Itv>::store_allocator_type> store;
  battery::shared_ptr<IProp<Itv>, typename CP<Itv>::prop_allocator_type> iprop;
  StrategiesType<Itv> strategies;
  LIStore<Itv> best;
  Statistics<BasicAlloc<Itv>> stats;
  SharedProblem<Itv> P;
  Worker<Itv> W;

  Fixture(const std::vector<Itv>& doms, VariableOrder order)
   : basic_alloc(), store_alloc(), prop_alloc()
   , store(battery::allocate_shared<IStore<Itv>, typename CP<Itv>::store_allocator_type>(
       store_alloc, static_cast<int>(doms.size()), store_alloc))
   , iprop(battery::allocate_shared<IProp<Itv>, typename CP<Itv>::prop_allocator_type>(
       prop_alloc, store, prop_alloc))
   , strategies(make_strategies(order))
   , best(static_cast<int>(doms.size()), basic_alloc)
   , stats()
   , P(*iprop, static_cast<int>(doms.size()), strategies, 0, -1)
   , W(P, *store, best, stats)
  {
    for(int i = 0; i < static_cast<int>(doms.size()); ++i) {
      store->embed(i, doms[i]);
    }
  }

  static StrategiesType<Itv> make_strategies(VariableOrder order) {
    // Parentheses, not braces: braces select the initializer_list constructor and leave a
    // stray default (INPUT_ORDER) strategy at index 0 in front of the one pushed below.
    StrategiesType<Itv> s(BasicAlloc<Itv>{});
    battery::vector<lala::AVar, BasicAlloc<Itv>> no_vars(BasicAlloc<Itv>{});
    s.push_back(StrategyType<BasicAlloc<Itv>>(order, ValueOrder::MIN, std::move(no_vars)));
    return s;
  }
};

} // namespace

TEST(Cpu3Select, TieKeepsSmallestIndex) {
  // first_fail, two variables with the SAME domain size. The fold-left tournament must
  // keep the first one, because meet() returns true only on a strict improvement.
  // This is spec gate 6.1(5), pinned directly instead of inferred from a node count.
  Fixture f({Itv(0, 5), Itv(10, 15)}, VariableOrder::FIRST_FAIL);
  int chosen = -1;
  ValueOrder vo = ValueOrder::MAX;
  EXPECT_EQ(select_branching_var(f.P, f.W, chosen, vo), SelectResult::SPLIT);
  EXPECT_EQ(vo, ValueOrder::MIN);  // the out-parameter is overwritten from the strategy
  EXPECT_EQ(chosen, 0);
}

TEST(Cpu3Select, StrictImprovementSwitchesIndex) {
  // first_fail, the second variable strictly smaller -> it wins.
  Fixture f({Itv(0, 5), Itv(10, 12)}, VariableOrder::FIRST_FAIL);
  int chosen = -1;
  ValueOrder vo = ValueOrder::MAX;
  EXPECT_EQ(select_branching_var(f.P, f.W, chosen, vo), SelectResult::SPLIT);
  EXPECT_EQ(chosen, 1);
}

TEST(Cpu3Select, CursorAdvancesOnlyPastSingletons) {
  // Invariant (a): a singleton is a permanent property, so the cursor may pass it;
  // an unbounded-but-not-singleton variable is a temporary property and must NOT
  // advance the cursor, or that variable is permanently abandoned on this path.
  Fixture f({Itv(3, 3), Itv::top(), Itv(0, 4)}, VariableOrder::INPUT_ORDER);
  int chosen = -1;
  ValueOrder vo = ValueOrder::MAX;
  // Variable 1 is unbounded, hence not splittable; the scan skips it and picks variable 2,
  // but the cursor itself must stay on variable 1.
  EXPECT_EQ(select_branching_var(f.P, f.W, chosen, vo), SelectResult::SPLIT);
  EXPECT_EQ(chosen, 2);
  EXPECT_EQ(f.W.current_strategy, 0);
  EXPECT_EQ(f.W.next_unassigned_var, 1);   // passed the singleton at 0, stopped at the unbounded 1
}

TEST(Cpu3Select, EmptyVarsMeansEveryVariable) {
  // An empty strategy vars list is the project convention for "all variables",
  // so var_at(s, i) == i and strategy_size(s) == P.num_vars.
  Fixture f({Itv(0, 1), Itv(0, 2), Itv(0, 3)}, VariableOrder::INPUT_ORDER);
  EXPECT_EQ(strategy_size(f.P, 0), 3);
  EXPECT_EQ(var_at(f.P, 0, 2), 2);
}
