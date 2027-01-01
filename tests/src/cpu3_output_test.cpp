// Copyright 2026 Ching-Yao Tang
//
// What cpu3 prints when several workers find solutions of the same optimization problem.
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
  std::unique_ptr<cpu3::SharedProblem<Itv>> P;
  cpu3::SharedProgress<Itv> G;
  std::unique_ptr<cpu3::WorkerSlot<Itv>> a, b;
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
    P = std::make_unique<cpu3::SharedProblem<Itv>>(*cp->iprop, cp->store->vars(), cp->strategies,
                                              false, cp->minimize_obj_var.vid());
    a = std::make_unique<cpu3::WorkerSlot<Itv>>(*P, *cp, 0);
    b = std::make_unique<cpu3::WorkerSlot<Itv>>(*P, *cp, 1);
  }

  ~TwoWorkers() { std::remove(path.c_str()); }

  /** Let `slot`'s worker reach a solution whose objective is `v`. */
  void find(cpu3::WorkerSlot<Itv>& slot, int v) {
    slot.store->embed(P->obj_vid, Itv(v));
    cpu3::record_solution(*P, slot.worker, G, *cp, start);
  }
};

const std::string printed(int v) {
  return "obj=" + std::to_string(v) + ";\n----------\n";
}

} // namespace

TEST(Cpu3Output, WorseSolutionOfAnotherWorkerIsNotPrinted) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  t.find(*t.a, 3);
  t.find(*t.b, 5);
  EXPECT_EQ(testing::internal::GetCapturedStdout(), printed(3));
}

TEST(Cpu3Output, EqualSolutionOfAnotherWorkerIsNotPrintedAgain) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  t.find(*t.a, 3);
  t.find(*t.b, 3);
  EXPECT_EQ(testing::internal::GetCapturedStdout(), printed(3));
}

TEST(Cpu3Output, BetterSolutionOfAnotherWorkerIsPrinted) {
  TwoWorkers t;
  testing::internal::CaptureStdout();
  t.find(*t.a, 5);
  t.find(*t.b, 3);
  EXPECT_EQ(testing::internal::GetCapturedStdout(), printed(5) + printed(3));
}

// Worker a publishes 5 and then has to wait for `print_lock`; by the time it gets the lock, 3 has
// been published. Printing 5 now would put it after the better solution.
TEST(Cpu3Output, SolutionOvertakenWhileWaitingToPrintIsNotPrinted) {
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
