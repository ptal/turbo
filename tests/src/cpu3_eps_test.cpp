// Copyright 2026 Ching-Yao Tang
//
// Direct tests of the EPS (embarrassingly parallel search) index arithmetic of cpu3. A shift
// that is off by one stops the 2^d subproblems from partitioning the search space and silently
// loses solutions, so the arithmetic is pinned here instead of being inferred from a full
// benchmark run.

#include <gtest/gtest.h>

// config.hpp reads this macro, which the turbo target defines in CMakeLists.txt but the
// test targets do not.
#ifndef CUDA_THREADS_PER_BLOCK
#define CUDA_THREADS_PER_BLOCK 256
#endif

#include "cpu_solving.hpp"

TEST(DeriveSubproblemsPower, FlaglessYieldsZero) {
  EXPECT_EQ(cpu3::derive_subproblems_power(-1, 0, 300), 0);   // -arch cpu3 alone -> 1 subproblem
}
TEST(DeriveSubproblemsPower, ExplicitWins) {
  EXPECT_EQ(cpu3::derive_subproblems_power(0, 8, 300), 0);
  EXPECT_EQ(cpu3::derive_subproblems_power(4, 1, 300), 4);
}
TEST(DeriveSubproblemsPower, DerivedFromThreads) {
  EXPECT_EQ(cpu3::derive_subproblems_power(-1, 1, 300), 9);    // 2^9=512 >= 300
  EXPECT_EQ(cpu3::derive_subproblems_power(-1, 8, 300), 12);   // 2^12=4096 >= 2400
  EXPECT_EQ(cpu3::derive_subproblems_power(-1, 128, 300), 16); // 2^16=65536 >= 38400
}
TEST(DeriveSubproblemsPower, RejectsOverflowingPower) {
  // subproblems_power is an int; 1 << 31 and beyond is undefined behaviour.
  EXPECT_DEATH(cpu3::derive_subproblems_power(40, 1, 300), "subproblems_power");
}
TEST(DeriveSubproblemsPower, RejectsOverflowingDerivedPower) {
  EXPECT_DEATH(cpu3::derive_subproblems_power(-1, size_t{1} << 40, 300), "subproblems_power");
}
TEST(DeriveSubproblemsPower, PinsTheMaximumPowerOnBothSides) {
  // The boundary itself, from both sides: 30 is the largest shift count this int may carry and
  // must be accepted, 31 is undefined behaviour and must be refused. A > where a >= belongs
  // changes nothing a test of one side alone would notice.
  EXPECT_EQ(cpu3::derive_subproblems_power(30, 1, 300), 30);
  EXPECT_DEATH(cpu3::derive_subproblems_power(31, 1, 300), "subproblems_power");
}
TEST(ValidatedNumWorkers, PinsTheMaximumOnBothSides) {
  EXPECT_EQ(cpu3::validated_num_workers(0), size_t{1});       // no -p at all means one worker
  EXPECT_EQ(cpu3::validated_num_workers(1024), size_t{1024});
  EXPECT_DEATH(cpu3::validated_num_workers(1025), "exceeds the maximum");
}
TEST(BranchIndex, ReadsPathMsbFirst) {
  // k=2 over d=2 is the path "10": first branch right, then left.
  EXPECT_EQ(cpu3::branch_index(2, 1), 1u);
  EXPECT_EQ(cpu3::branch_index(2, 0), 0u);
}
TEST(SkipTarget, JumpsPastTheWholeSubtree) {
  EXPECT_EQ(cpu3::skip_target(0, 2), 4u);   // leaf after 0 left turns of 2 -> skip 0..3
  EXPECT_EQ(cpu3::skip_target(0, 1), 2u);   // leaf after 1 left turn      -> skip "00","01"
  EXPECT_EQ(cpu3::skip_target(5, 1), 6u);
}
TEST(SubtreeBase, ClearsTheLowBitsAndTilesTheIndexSpace) {
  // `L` is k with its low r bits dropped: the first index of the range [L, L + 2^r) that one dive
  // leaf settles, and the value handed to claim_settled. An off-by-one here is worse than a
  // duplicate report -- it claims the WRONG range, so the indices of the real one are reported by
  // nobody, which is the loss the whole mechanism exists to prevent.
  //
  // Every expectation below is a written-out literal. Deriving one with `(k >> r) << r` would be
  // the implementation checking itself and would pass for any shift direction.
  EXPECT_EQ(cpu3::subtree_base(4, 2), 4u);   // "100": k is already the base of [4, 8)
  EXPECT_EQ(cpu3::subtree_base(5, 2), 4u);   // "101": same leaf, so the same claim as 4
  EXPECT_EQ(cpu3::subtree_base(7, 2), 4u);   // the last index of [4, 8)
  EXPECT_EQ(cpu3::subtree_base(8, 2), 8u);   // the next range begins; it does not run on from 4
  EXPECT_EQ(cpu3::subtree_base(0, 2), 0u);
  // r == 1 is the smallest r a claim can carry (claim_settled asserts r >= 1): one bit dropped.
  EXPECT_EQ(cpu3::subtree_base(6, 1), 6u);
  EXPECT_EQ(cpu3::subtree_base(7, 1), 6u);
  // The widest ranges the solver can reach: -sub is capped at 30, so an index is below
  // 2^30 == 1073741824, and 1073741823 is the largest one there is.
  EXPECT_EQ(cpu3::subtree_base(1073741823, 29), 536870912u);  // = 2^29, the upper half
  EXPECT_EQ(cpu3::subtree_base(1073741823, 30), 0u);          // one range covers every index

  // The two properties the claim arithmetic rests on, checked with multiplication and remainder
  // instead of the shift under test. `width` is doubled rather than shifted for the same reason.
  //  - k lies inside [L, L + 2^r): the claimer's own index is in the range it inserts, which is
  //    what keeps its slot occupied until every worker has left the range (spec C5).
  //  - L is a multiple of the width: ranges tile the index space rather than straddling each
  //    other, which is what makes two claims identical or disjoint, never nested (spec C2).
  const size_t ks[] = {0, 1, 5, 6, 255, 256, 1000, 1073741823};
  for(size_t k : ks) {
    size_t width = 2;                        // r == 1
    for(int r = 1; r <= 30; ++r, width *= 2) {
      const size_t L = cpu3::subtree_base(k, r);
      EXPECT_LE(L, k)            << "k=" << k << " r=" << r;
      EXPECT_LT(k - L, width)    << "k=" << k << " r=" << r;
      EXPECT_EQ(L % width, 0u)   << "k=" << k << " r=" << r;
    }
  }
}
