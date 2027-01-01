// Copyright 2026 Ching-Yao Tang
//
// Direct tests of the state cpu3's search threads share and mutate (`SharedProgress`).
// An end-to-end run with several search threads can only see a lost update or a subproblem index
// handed out twice through its effect on the solver's answer, and only in the runs where the race
// happens to fall the wrong way: these tests are the only place where the atomicity of
// SharedProgress's operations is observable directly, and the only place where the contention is
// forced rather than hoped for. Each one therefore starts eight threads and releases them
// together, so that the operation under test really is contended -- eight calls made one after
// another from one thread prove nothing about a compare-and-swap loop.
//
// No assertion is made from a spawned thread: each thread accumulates into its own slot and
// the main thread checks the invariants after the join.

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

// config.hpp reads this macro, which the turbo target defines in CMakeLists.txt but the
// test targets do not.
#ifndef CUDA_THREADS_PER_BLOCK
#define CUDA_THREADS_PER_BLOCK 256
#endif

#include "cpu_solving.hpp"

namespace {

using Itv = Itv64Inf;

constexpr size_t num_threads = 8;

/** Releases every thread at the same instant, so that the contended operation really is
 *  contended. Spinning is deliberate: a condition variable would wake the threads one at a
 *  time through its mutex and serialise exactly the overlap these tests need. */
class SpinBarrier {
  std::atomic<size_t> arrived;
  const size_t expected;
public:
  explicit SpinBarrier(size_t expected): arrived(0), expected(expected) {}
  void wait() {
    arrived.fetch_add(1);
    while(arrived.load() < expected) { std::this_thread::yield(); }
  }
};

/** Runs `body(t)` on `num_threads` threads released together, and joins them all. */
template <class F>
void run_contended(const F& body) {
  SpinBarrier barrier(num_threads);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for(size_t t = 0; t < num_threads; ++t) {
    threads.emplace_back([&barrier, &body, t]{ barrier.wait(); body(t); });
  }
  for(std::thread& thread : threads) { thread.join(); }
}

size_t total(const std::vector<size_t>& per_thread) {
  size_t sum = 0;
  for(size_t v : per_thread) { sum += v; }
  return sum;
}

} // namespace

// The queue is an index allocator: no subproblem may be solved twice and none may be left
// unsolved. Worker `i` starts on subproblem `i`, so the counter starts at the number of
// workers and the queue hands out `num_threads` .. `num_subproblems - 1`.
TEST(SharedProgress, TakeNextHandsOutEachIndexExactlyOnce) {
  constexpr size_t num_subproblems = 10000;
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<std::vector<size_t>> taken(num_threads);
  run_contended([&](size_t t) {
    for(;;) {
      const size_t k = G.take_next_subproblem(t);
      if(k >= num_subproblems) { break; }
      taken[t].push_back(k);
    }
  });

  std::vector<size_t> all;
  for(const std::vector<size_t>& per_thread : taken) {
    all.insert(all.end(), per_thread.begin(), per_thread.end());
  }
  std::sort(all.begin(), all.end());
  ASSERT_EQ(all.size(), num_subproblems - num_threads);
  // Both halves of the invariant, counted separately: a sorted run of the right length could
  // still contain a duplicate paired with a hole.
  size_t handed_out_twice = 0;
  size_t skipped = 0;
  for(size_t i = 1; i < all.size(); ++i) {
    if(all[i] == all[i - 1]) { ++handed_out_twice; }
    else { skipped += all[i] - all[i - 1] - 1; }
  }
  EXPECT_EQ(handed_out_twice, size_t{0});
  EXPECT_EQ(skipped, size_t{0});
  EXPECT_EQ(all.front(), num_threads);
  EXPECT_EQ(all.back(), num_subproblems - 1);
  // Each thread consumed exactly one index past the end before it left the queue.
  EXPECT_EQ(G.next_subproblem.load(), num_subproblems + num_threads);
}

// Thread `t` publishes base-t, base-(t+8), ...: its own sequence descends, and at every
// iteration all eight threads are competing to tighten the same bound, which is 16000
// overlapping read-modify-writes over the run.
TEST(SharedProgress, PublishBoundKeepsTheBestUnderContention) {
  constexpr size_t iterations = 2000;
  constexpr cpu3::value_t<Itv> base = 1000000;
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<cpu3::value_t<Itv>> best_improvement(num_threads, cpu3::SharedProgress<Itv>::no_bound);
  std::vector<size_t> regressions(num_threads, 0);
  run_contended([&](size_t t) {
    cpu3::value_t<Itv> tightest_seen = cpu3::SharedProgress<Itv>::no_bound;
    for(size_t i = 0; i < iterations; ++i) {
      const cpu3::value_t<Itv> v = base - static_cast<cpu3::value_t<Itv>>(i * num_threads + t);
      if(G.publish_bound(v)) {
        best_improvement[t] = std::min(best_improvement[t], v);
        tightest_seen = std::min(tightest_seen, v);
      }
      // The shared bound only ever tightens, so no thread can observe it looser than the
      // tightest value it has already published or read. A read-modify-write that is not
      // atomic drops a better bound, and that shows up here as the bound moving back up.
      const cpu3::value_t<Itv> now = G.global_best_bound.load();
      if(now > tightest_seen) { ++regressions[t]; }
      else { tightest_seen = now; }
    }
  });

  EXPECT_EQ(total(regressions), size_t{0});
  const cpu3::value_t<Itv> global_min =
    base - static_cast<cpu3::value_t<Itv>>(iterations * num_threads - 1);
  EXPECT_EQ(G.global_best_bound.load(), global_min);
  // No improvement that publish_bound reported was lost afterwards.
  for(size_t t = 0; t < num_threads; ++t) {
    EXPECT_LE(G.global_best_bound.load(), best_improvement[t]);
  }
}

// The universe is selected per instance, so the shared bound has to be right in each of them.
template <class Itv>
class SharedBound : public ::testing::Test {};
using Universes = ::testing::Types<Itv32Bounded, Itv32Inf, Itv64Inf>;
TYPED_TEST_SUITE(SharedBound, Universes);

// The worst objective value representable must not be taken for `no_bound`, which would leave the
// bound unpublished. The best one must be stored without truncation, and looking for a strictly
// better solution from there (`bound - 1`, as solve_subproblem does) must fail, not wrap around.
TYPED_TEST(SharedBound, ExtremeObjectiveValues) {
  using value_t = cpu3::value_t<TypeParam>;
  constexpr value_t worst = battery::limits<value_t>::inf() - value_t{1};
  constexpr value_t best = -worst;
  cpu3::SharedProgress<TypeParam> G(2);
  auto strictly_better = [&](value_t bound) {
    TypeParam objective(best, worst);
    objective.meet(TypeParam(TypeParam::lb_type::top(), typename TypeParam::ub_type(bound - value_t{1})));
    return objective;
  };

  EXPECT_TRUE(G.publish_bound(worst));
  EXPECT_NE(G.global_best_bound.load(), cpu3::SharedProgress<TypeParam>::no_bound);
  EXPECT_FALSE(G.publish_bound(worst)) << "a tie is not an improvement";
  EXPECT_FALSE(strictly_better(G.global_best_bound.load()).is_bot());

  EXPECT_TRUE(G.publish_bound(best));
  EXPECT_EQ(G.global_best_bound.load(), best);
  EXPECT_FALSE(G.publish_bound(worst));
  EXPECT_TRUE(strictly_better(G.global_best_bound.load()).is_bot());
}

// Thread `t` targets t, t+8, t+16, ...: the eight threads interleave, so each one regularly
// raises to a target another thread has already passed (the no-op path) and regularly raises
// past every other thread (the winning path). The counter is read after every single raise,
// so a transient regression is caught and not just a wrong final value.
TEST(SharedProgress, RaiseNextSubproblemIsMonotone) {
  constexpr size_t raises = 2000;
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<size_t> regressions(num_threads, 0);
  std::vector<size_t> below_target(num_threads, 0);
  run_contended([&](size_t t) {
    size_t observed = 0;
    for(size_t i = 0; i < raises; ++i) {
      const size_t target = i * num_threads + t;
      G.raise_next_subproblem(target);
      const size_t now = G.next_subproblem.load();
      if(now < observed) { ++regressions[t]; }   // the counter moved backwards
      if(now < target) { ++below_target[t]; }    // the raise did not reach its own target
      observed = now;
    }
  });

  EXPECT_EQ(total(regressions), size_t{0});
  EXPECT_EQ(total(below_target), size_t{0});
  EXPECT_EQ(G.next_subproblem.load(), raises * num_threads - 1);
}

// 800 calls from eight threads at once against a limit of 400, so that half of them really do
// contend inside the compare-and-swap loop instead of taking the early return past a limit that
// was reached in the first few calls. Three invariants, and the third is the one a lost place
// breaks: the number of calls GIVEN a place must be exactly the limit, because a place is the
// caller's licence to report that solution.
TEST(SharedProgress, CountSolutionReachesTheLimitExactlyOnce) {
  constexpr size_t calls_per_thread = 100;
  constexpr size_t limit = num_threads * calls_per_thread / 2;
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<size_t> reached(num_threads, 0);
  std::vector<size_t> placed(num_threads, 0);
  run_contended([&](size_t t) {
    for(size_t i = 0; i < calls_per_thread; ++i) {
      const size_t place = G.count_solution(limit);
      if(place != 0) { ++placed[t]; }
      if(place == limit) { ++reached[t]; }
    }
  });

  EXPECT_EQ(total(reached), size_t{1});
  EXPECT_EQ(G.solutions_found.load(), limit);
  // One place too few means a solution was counted and then dropped -- which is what reporting
  // the outcome as a bare flag, and re-reading the counter to tell the two `false`s apart, used
  // to do under contention. One too many means a solution past the limit was reported.
  EXPECT_EQ(total(placed), limit);
}

// `-a` sets stop_after_n_solutions to 0, which means "enumerate everything": the limit that stops
// the counter must not apply. What the branch for it prevents is NOT an early stop. Without it,
// `while(current < limit)` with an unsigned limit of 0 is never entered, so count_solution(0)
// would return 0 on every call; nothing would ever be told to stop, and `solutions_found` would
// simply stay frozen at 0 -- while every caller read that 0 as "the limit was reached, this
// solution is not part of the answer" and DISCARDED the solution. Complete enumeration would
// become complete rejection.
// The branch is unreachable from the solver as it stands: record_solution's only call to
// count_solution sits inside an `if(stop_after_n_solutions != 0)`. It is kept because the
// function's parameter is config.stop_after_n_solutions, whose own encoding of "-a" is 0, and
// this test is then the only thing holding that contract in place for the first caller that
// moves the guard.
TEST(SharedProgress, CountSolutionWithoutALimitNeverStops) {
  constexpr size_t calls_per_thread = 100;
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<size_t> unplaced(num_threads, 0);
  std::vector<size_t> placed(num_threads, 0);
  run_contended([&](size_t t) {
    for(size_t i = 0; i < calls_per_thread; ++i) {
      const size_t place = G.count_solution(0);
      if(place == 0) { ++unplaced[t]; } else { ++placed[t]; }
    }
  });

  EXPECT_EQ(total(unplaced), size_t{0});
  EXPECT_EQ(total(placed), num_threads * calls_per_thread);
  EXPECT_EQ(G.solutions_found.load(), num_threads * calls_per_thread);
}

TEST(SharedProgress, ClaimWordRoundTripsAtTheMaximumPower) {
  // -sub 30 is the maximum (cpu_solving.hpp:87): L needs 30 bits, r needs 5.
  for(auto [L, r] : {std::pair<size_t,int>{0, 30}, {(size_t{1} << 30) - 32, 5}, {8, 2}}) {
    size_t gotL = 0, gotT = 0;
    cpu3::SharedProgress<Itv>::unpack_claim(cpu3::SharedProgress<Itv>::pack_claim(L, r), gotL, gotT);
    EXPECT_EQ(gotL, L);
    EXPECT_EQ(gotT, L + (size_t{1} << r));
  }
  EXPECT_NE(cpu3::SharedProgress<Itv>::pack_claim(0, 1), cpu3::SharedProgress<Itv>::NO_CLAIM);
}

TEST(SharedProgress, ClaimSettledSucceedsExactlyOnce) {
  // Eight threads racing for ONE subtree. Exactly one licence to report may be issued.
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<size_t> won(num_threads, 0);
  run_contended([&](size_t t) { if(G.claim_settled(8, 2)) { ++won[t]; } });
  EXPECT_EQ(total(won), size_t{1});
  EXPECT_EQ(G.claim_overflow.load(), size_t{0});
}

TEST(SharedProgress, ClaimSettledAllowsDisjointSubtrees) {
  // Eight threads, eight DIFFERENT subtrees: every one must be granted.
  cpu3::SharedProgress<Itv> G(num_threads);
  std::vector<size_t> won(num_threads, 0);
  run_contended([&](size_t t) { if(G.claim_settled(t * 4, 2)) { ++won[t]; } });
  EXPECT_EQ(total(won), num_threads);
  EXPECT_EQ(G.claim_overflow.load(), size_t{0});
}

TEST(SharedProgress, IsClaimedUsesContainmentNotEquality) {
  cpu3::SharedProgress<Itv> G(num_threads);
  ASSERT_TRUE(G.claim_settled(8, 2));              // [8, 12)
  EXPECT_FALSE(G.is_claimed(7));
  EXPECT_TRUE(G.is_claimed(8));
  EXPECT_TRUE(G.is_claimed(11));
  EXPECT_FALSE(G.is_claimed(12));
}

TEST(SharedProgress, RetirementNeverDropsAnOccupiedClaim) {
  // One worker parks on an index inside [8,12); that claim must survive every later insert.
  cpu3::SharedProgress<Itv> G(num_threads);
  ASSERT_TRUE(G.claim_settled(8, 2));
  G.current_idx_for_test(0, 9);
  for(size_t i = 0; i < 10 * num_threads; ++i) { G.claim_settled(100 + i * 4, 2); }
  EXPECT_TRUE(G.is_claimed(9));
  EXPECT_EQ(G.claim_overflow.load(), size_t{0});
}

TEST(SharedProgress, ClaimTableReusesSlotsInSteadyState) {
  // num_threads slots, 10x that many claims: every insert past the first few MUST overwrite.
  // A table that cannot retire would report overflow; one that retires too eagerly would
  // grant the same subtree twice.
  //
  // What this covers, honestly: ONE reused slot, not six. The constructor parks current_idx[i]
  // on i, so [0, 4) and [4, 8) are permanently occupied and hold slots 0 and 1 forever; the
  // linear first-fit scan then finds slot 2 retirable for every insert from the third onward and
  // slots 3..7 are never written. So "the table rotates its slots" is exercised at a rotation
  // width of one. Deliberately not restructured -- the retirement rule, which is what this test
  // is for, is the same rule whichever slot it fires on.
  cpu3::SharedProgress<Itv> G(num_threads);
  constexpr size_t claims = 10 * num_threads;
  size_t granted = 0;
  for(size_t i = 0; i < claims; ++i) { if(G.claim_settled(i * 4, 2)) { ++granted; } }
  EXPECT_EQ(granted, claims);
  EXPECT_EQ(G.claim_overflow.load(), size_t{0});
  // No OCCUPIED claim was retired along the way. [0, 4) and [4, 8) are occupied for the whole
  // run by current_idx 0..3 and 4..7, so both must still be in the table after 10x num_threads
  // inserts have swept through it.
  EXPECT_TRUE(G.is_claimed(0));
  EXPECT_TRUE(G.is_claimed(5));
  // The table remembers what it has just stored. It must NOT be asserted to remember all of
  // them: forgetting an old claim is deliberate, and is the whole reason the slots are reusable.
  // Only an evicted-too-early claim is a defect, and RetirementNeverDropsAnOccupiedClaim is what
  // pins that.
  EXPECT_FALSE(G.claim_settled((claims - 1) * 4, 2));
}

TEST(SharedProgress, TakeAndPublishAreAtomicAgainstRetire) {
  // Eight threads alternate taking indices and claiming the subtree their index falls in. If a
  // take could publish its index late, a live claim would look
  // retirable, get overwritten, and be granted a second time.
  cpu3::SharedProgress<Itv> G(num_threads);
  // The L of every grant, not just how many: a count is what let this test pass the defect it
  // exists to catch. Each thread appends to its own vector and the main thread pools them after
  // the join, as everywhere else in this file.
  std::vector<std::vector<size_t>> granted(num_threads);
  run_contended([&](size_t t) {
    for(size_t i = 0; i < 200; ++i) {
      const size_t k = G.take_next_subproblem(t);
      const size_t L = (k >> 2) << 2;
      if(G.claim_settled(L, 2)) { granted[t].push_back(L); }
    }
  });
  std::vector<size_t> all;
  for(const std::vector<size_t>& per_thread : granted) {
    all.insert(all.end(), per_thread.begin(), per_thread.end());
  }
  std::sort(all.begin(), all.end());
  // The assertion, exact: pooled over the threads, no aligned 4-wide subtree was granted twice.
  // This was a bound with slack in it -- `total(granted) <= (highest >> 2) + 1`, worth about two
  // spare grants -- which a SINGLE double grant passes. A rare duplicate is exactly the defect
  // the claim table exists to rule out, so the tolerance has to be zero.
  size_t granted_twice = 0;
  for(size_t i = 1; i < all.size(); ++i) {
    if(all[i] == all[i - 1]) { ++granted_twice; }
  }
  EXPECT_EQ(granted_twice, size_t{0});
  // Anti-vacuity: an empty pool has no duplicate either. 8 threads x 200 take-and-claim rounds
  // cannot leave nothing granted.
  EXPECT_GT(all.size(), size_t{0});
  // Every index handed out lies in exactly one aligned 4-wide subtree, so the grants also cannot
  // exceed the number of subtrees touched. Implied by the duplicate check above; kept because it
  // is the bound that connects the grants to the indices actually handed out.
  const size_t highest = G.next_subproblem.load();
  EXPECT_LE(all.size(), (highest >> 2) + 1);
}

TEST(SharedProgress, ClaimOverflowStillGrantsTheClaim) {
  // Fill every slot with a claim that a worker is parked inside, so nothing is free or
  // retirable. The next claim has nowhere to go; it must still be granted (a duplicate report is
  // today's behaviour, a lost solution would be new) and the overflow must be counted.
  cpu3::SharedProgress<Itv> G(num_threads);
  for(size_t w = 0; w < num_threads; ++w) {
    ASSERT_TRUE(G.claim_settled(100 + w * 4, 2));
    G.current_idx_for_test(w, 100 + w * 4);
  }
  EXPECT_EQ(G.claim_overflow.load(), size_t{0});
  EXPECT_TRUE(G.claim_settled(1000, 2));
  EXPECT_EQ(G.claim_overflow.load(), size_t{1});
}
