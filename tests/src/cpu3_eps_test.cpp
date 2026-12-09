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
