// Copyright 2026 Ching-Yao Tang
//
// What cpu prints when several workers find solutions of the same optimization problem.
// FlatZinc readers take the last solution before `==========` for the optimum, so with `-i` the
// printed objective values must only ever improve, whichever worker found them. The order in
// which two workers reach record_solution is imposed here, because a real run only shows the
// problem when the threads happen to interleave the wrong way.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <gtest/gtest.h>

// config.hpp reads this macro, which the turbo target defines in CMakeLists.txt but the
// test targets do not.
#ifndef CUDA_THREADS_PER_BLOCK
#define CUDA_THREADS_PER_BLOCK 256
#endif

#include "cpu_solving.hpp"

using Itv = Itv64Inf;

namespace {

/** Two workers on `minimize obj` with obj in 0..10, printing intermediate solutions. */
struct TwoWorkers {
  std::string path;
  Configuration<battery::standard_allocator> config;
  std::unique_ptr<CP<Itv>> cp;
  std::unique_ptr<cpu::SharedProblem<Itv>> P;
  cpu::SharedProgress<Itv> G;
  std::unique_ptr<cpu::WorkerSlot<Itv>> a, b;
  std::chrono::steady_clock::time_point start;

  TwoWorkers(): G(2), start(std::chrono::steady_clock::now()) {
    // One file per test, because ctest may run the tests of this binary in parallel.
    path = testing::TempDir()
         + testing::UnitTest::GetInstance()->current_test_info()->name() + ".fzn";
    std::ofstream(path) << "var 0..10: obj :: output_var;\nsolve minimize obj;\n";
    config.problem_path = path.c_str();
    config.print_intermediate_solutions = true;
    cp = std::make_unique<CP<Itv>>(config);
    cp->preprocess();
    P = std::make_unique<cpu::SharedProblem<Itv>>(*cp->iprop, cp->store->vars(), cp->strategies,
                                              false, cp->minimize_obj_var.vid());
    a = std::make_unique<cpu::WorkerSlot<Itv>>(*P, *cp, 0);
    b = std::make_unique<cpu::WorkerSlot<Itv>>(*P, *cp, 1);
  }

  ~TwoWorkers() { std::remove(path.c_str()); }

  /** Let `slot`'s worker reach a solution whose objective is `v`. */
  void find(cpu::WorkerSlot<Itv>& slot, int v) {
    slot.store->embed(P->obj_vid, Itv(v));
    cpu::record_solution(*P, slot.worker, G, *cp, start);
  }
};

const std::string printed(int v) {
  return "obj=" + std::to_string(v) + ";\n----------\n";
}

} // namespace

TEST(CpuOutput, WorseSolutionOfAnotherWorkerIsNotPrinted) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  t.find(*t.a, 3);
  t.find(*t.b, 5);
  EXPECT_EQ(testing::internal::GetCapturedStdout(), printed(3));
}

TEST(CpuOutput, EqualSolutionOfAnotherWorkerIsNotPrintedAgain) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  t.find(*t.a, 3);
  t.find(*t.b, 3);
  EXPECT_EQ(testing::internal::GetCapturedStdout(), printed(3));
}

TEST(CpuOutput, BetterSolutionOfAnotherWorkerIsPrinted) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  t.find(*t.a, 5);
  t.find(*t.b, 3);
  EXPECT_EQ(testing::internal::GetCapturedStdout(), printed(5) + printed(3));
}

// Worker a publishes 5 and then has to wait for `print_lock`; by the time it gets the lock, 3 has
// been published. Printing 5 now would put it after the better solution.
TEST(CpuOutput, SolutionOvertakenWhileWaitingToPrintIsNotPrinted) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  std::thread slow;
  {
    std::lock_guard<std::mutex> printing(t.G.print_lock);
    slow = std::thread([&t]{ t.find(*t.a, 5); });
    while(t.G.global_best_bound.load() != 5) { std::this_thread::yield(); }
    t.G.publish_bound(3);
  }
  slow.join();
  EXPECT_EQ(testing::internal::GetCapturedStdout(), "");
}

namespace {

/** What the whole solver prints on `model`, when asked for all the solutions. */
std::string output_of(const std::string& model) {
  const std::string path = testing::TempDir()
    + testing::UnitTest::GetInstance()->current_test_info()->name() + ".fzn";
  std::ofstream(path) << model;
  Configuration<battery::standard_allocator> config;
  config.problem_path = path.c_str();
  config.stop_after_n_solutions = 0;
  testing::internal::CaptureStdout();
  cpu_solve(config);
  const std::string output = testing::internal::GetCapturedStdout();
  std::remove(path.c_str());
  return output;
}

} // namespace

// The search stops at a node where z is still unbounded. All the constraints are entailed there,
// so the lower bound of obj is reached by a solution and nothing better is left in the node.
TEST(CpuOutput, OptimumOfAnEntailedUnboundedNodeIsProved) {
  const std::string output = output_of(
    "var 0..10: obj :: output_var;\n"
    "var int: z :: output_var;\n"
    "constraint int_le(5, z);\n"
    "solve minimize obj;\n");
  EXPECT_NE(output.find("obj=0;\nz=5;\n----------\n==========\n"), std::string::npos) << output;
}

// Without an objective, only one solution of such a node is printed: the others are missing, so
// the search must not claim to be complete.
TEST(CpuOutput, EntailedUnboundedNodeIsNotFullyEnumerated) {
  const std::string output = output_of(
    "var int: z :: output_var;\n"
    "constraint int_le(5, z);\n"
    "solve satisfy;\n");
  EXPECT_NE(output.find("z=5;\n----------\n"), std::string::npos) << output;
  EXPECT_EQ(output.find("=========="), std::string::npos) << output;
}
