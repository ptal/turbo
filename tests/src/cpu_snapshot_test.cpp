// Copyright 2026 Ching-Yao Tang
//
// How cpu goes back to a node of the search tree. The last levels are saved and restored
// directly, and older ones are replayed from the root of the subproblem. A node restored wrongly
// does not crash: it silently loses solutions, so the restored state is compared with the one the
// search had there, and whole searches are compared with a known number of solutions.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

// config.hpp reads this macro, which the turbo target defines in CMakeLists.txt but the
// test targets do not.
#ifndef CUDA_THREADS_PER_BLOCK
#define CUDA_THREADS_PER_BLOCK 256
#endif

#include "cpu_solving.hpp"

using Itv = Itv64Inf;

namespace {

/** One file per test, because ctest may run the tests of this binary in parallel. */
std::string write_model(const std::string& model) {
  const std::string path = testing::TempDir()
    + testing::UnitTest::GetInstance()->current_test_info()->name() + ".fzn";
  std::ofstream(path) << model;
  return path;
}

/** `p0,p1,...` if numbered, `p,p,...` otherwise, with n elements and the prefix p. */
std::string repeat(int n, const std::string& prefix, bool numbered) {
  std::string s;
  for(int i = 0; i < n; ++i) {
    s += (i == 0 ? "" : ",") + prefix + (numbered ? std::to_string(i) : "");
  }
  return s;
}

std::string booleans(int n, const std::string& annotation) {
  std::string s;
  for(int i = 0; i < n; ++i) {
    s += "var 0..1: x" + std::to_string(i) + annotation + ";\n";
  }
  return s;
}

std::string search(int n, const std::string& value_order) {
  return "solve :: int_search([" + repeat(n, "x", true) + "],input_order," + value_order + ",complete) ";
}

/** x0 <= x1 <= ... with n booleans. It has n + 1 solutions, and its leftmost branch has n levels. */
std::string chain(int n) {
  std::string s = booleans(n, " :: output_var");
  for(int i = 0; i + 1 < n; ++i) {
    s += "constraint int_le(x" + std::to_string(i) + ",x" + std::to_string(i + 1) + ");\n";
  }
  return s + search(n, "indomain_min") + "satisfy;\n";
}

/** What the whole solver prints on `model`, when asked for all the solutions and the statistics. */
std::string solve(const std::string& model, size_t or_nodes = 0, int subproblems_power = -1) {
  const std::string path = write_model(model);
  Configuration<battery::standard_allocator> config;
  config.problem_path = path.c_str();
  config.stop_after_n_solutions = 0;
  config.print_statistics = true;
  config.or_nodes = or_nodes;
  config.subproblems_power = subproblems_power;
  testing::internal::CaptureStdout();
  cpu_solve(config);
  const std::string output = testing::internal::GetCapturedStdout();
  std::remove(path.c_str());
  return output;
}

/** The printed solutions, in order. */
std::vector<std::string> solutions_of(const std::string& output) {
  const std::string separator = "----------\n";
  std::vector<std::string> solutions;
  size_t from = 0;
  for(size_t to; (to = output.find(separator, from)) != std::string::npos; from = to + separator.size()) {
    solutions.push_back(output.substr(from, to - from));
  }
  return solutions;
}

bool contains(const std::string& output, const std::string& text) {
  return output.find(text) != std::string::npos;
}

/** A single worker, moved down the leftmost branch by hand. */
struct OneWorker {
  /** The state of the search at a node, just before branching. */
  struct Node {
    std::vector<Itv> domains;
    int strategy;
    int next_var;
  };

  std::string path_to_model;
  Configuration<battery::standard_allocator> config;
  std::unique_ptr<CP<Itv>> cp;
  std::unique_ptr<cpu::SharedProblem<Itv>> P;
  cpu::SharedProgress<Itv> G;
  std::unique_ptr<cpu::WorkerSlot<Itv>> slot;
  std::vector<Node> path;

  explicit OneWorker(const std::string& model): path_to_model(write_model(model)), G(1) {
    config.problem_path = path_to_model.c_str();
    cp = std::make_unique<CP<Itv>>(config);
    cp->preprocess();
    P = std::make_unique<cpu::SharedProblem<Itv>>(*cp->iprop, cp->store->vars(), cp->strategies,
                                                  false, -1);
    slot = std::make_unique<cpu::WorkerSlot<Itv>>(*P, *cp, 0);
  }

  ~OneWorker() { std::remove(path_to_model.c_str()); }

  cpu::Worker<Itv>& W() { return slot->worker; }

  std::vector<Itv> domains() {
    std::vector<Itv> d;
    for(int i = 0; i < W().store.vars(); ++i) {
      d.push_back(W().store[i]);
    }
    return d;
  }

  /** Branch `levels` times from the root, as solve_subproblem does, always taking the left child. */
  void descend(int levels) {
    W().wl.activate_all();
    for(int d = 0; d < levels; ++d) {
      cpu::fixpoint_step(W());
      if(d == 0) {
        W().root_snapshot = W().store.snapshot(W().store.get_allocator());
        W().root_strategy = W().current_strategy;
        W().root_next_var = W().next_unassigned_var;
      }
      int x = -1;
      ValueOrder vo;
      ASSERT_EQ(cpu::select_branching_var(*P, W(), x, vo), cpu::SelectResult::SPLIT);
      path.push_back(Node{domains(), W().current_strategy, W().next_unassigned_var});
      cpu::save_node(W());
      cpu::push_decision(W(), G, x, vo);
      auto& b = W().decisions[W().depth - 1];
      if(W().store.embed(b.var, b.next())) {
        W().wl.activate(b.var);
      }
    }
  }
};

} // namespace

// The nodes at depths 1..19 are saved, and there is room for the last 16 of them.
TEST(CpuSnapshot, RecentNodeIsRestoredWithoutPropagation) {
  OneWorker t(chain(40));
  ASSERT_NO_FATAL_FAILURE(t.descend(20));
  for(int d = 19; d >= 4; --d) {
    t.W().wl.reset();
    cpu::restore_node(t.W(), d);
    EXPECT_TRUE(t.W().wl.empty()) << "depth " << d;
    EXPECT_TRUE(t.domains() == t.path[d].domains) << "depth " << d;
    EXPECT_EQ(t.W().current_strategy, t.path[d].strategy) << "depth " << d;
    EXPECT_EQ(t.W().next_unassigned_var, t.path[d].next_var) << "depth " << d;
  }
}

// The nodes at depths 1..3 were overwritten by deeper ones, and the root is never saved.
TEST(CpuSnapshot, OverwrittenNodeIsReplayedFromTheRoot) {
  OneWorker t(chain(40));
  ASSERT_NO_FATAL_FAILURE(t.descend(20));
  for(int d = 3; d >= 0; --d) {
    t.W().wl.reset();
    cpu::restore_node(t.W(), d);
    EXPECT_EQ(t.W().wl.empty(), d == 0) << "depth " << d;   // the replayed decisions propagate
    cpu::fixpoint_step(t.W());
    EXPECT_TRUE(t.domains() == t.path[d].domains) << "depth " << d;
  }
}

// The search goes back through every level of a branch much deeper than what is saved. With 80
// levels, Worker::decisions grows on the way.
TEST(CpuSnapshot, DeepChainIsSearchedCompletely) {
  for(int n : {40, 80}) {
    const std::string output = solve(chain(n));
    EXPECT_EQ(solutions_of(output).size(), n + 1) << output;
    EXPECT_TRUE(contains(output, "%%%mzn-stat: nodes=" + std::to_string(2 * n + 1) + "\n")) << output;
    EXPECT_TRUE(contains(output, "\n==========\n")) << output;
  }
}

// A worker searches several subproblems in a row, so it still has nodes of the previous ones. All
// the assignments of 8 booleans but one are solutions.
TEST(CpuSnapshot, SubproblemsReportEachSolutionOnce) {
  const std::string output = solve(
    booleans(8, " :: output_var")
    + "constraint int_lin_le([" + repeat(8, "1", false) + "],[" + repeat(8, "x", true) + "],7);\n"
    + search(8, "indomain_min") + "satisfy;\n", 4, 3);
  const std::vector<std::string> solutions = solutions_of(output);
  EXPECT_EQ(solutions.size(), 255) << output;
  EXPECT_EQ(std::set<std::string>(solutions.begin(), solutions.end()).size(), 255) << output;
  EXPECT_TRUE(contains(output, "\n==========\n")) << output;
}

// Each solution improves the bound, after the nodes it backtracks to were saved.
TEST(CpuSnapshot, BoundFoundAfterSavingIsApplied) {
  const std::string output = solve(
    booleans(20, "")
    + "var 0..20: obj :: output_var;\n"
    + "constraint int_lin_eq([" + repeat(20, "1", false) + ",-1],[" + repeat(20, "x", true) + ",obj],0);\n"
    + search(20, "indomain_max") + "minimize obj;\n");
  EXPECT_TRUE(contains(output, "obj=0;\n----------\n==========\n")) << output;
  EXPECT_TRUE(contains(output, "%%%mzn-stat: nodes=41\n")) << output;
}

// The last decisions are on y0 and y1, which are not in the objective. So after backtracking to
// them, only the new bound can wake the constraint on obj. If it did not, 29 nodes would be needed.
TEST(CpuSnapshot, BoundFoundAfterSavingIsPropagated) {
  const std::string vars = repeat(3, "z", true) + "," + repeat(3, "x", true) + "," + repeat(2, "y", true);
  const std::string output = solve(
    "var 0..1: z0;\nvar 0..1: z1;\nvar 0..1: z2;\n" + booleans(3, "")
    + "var 0..1: y0;\nvar 0..1: y1;\nvar 0..3: obj :: output_var;\n"
      "constraint int_lin_le([1,1,1],[z0,z1,z2],2);\n"
      "constraint int_lin_le([-1,-1],[x0,y0],-1);\n"
      "constraint int_lin_le([-1,-1],[x1,y1],-1);\n"
      "constraint int_lin_le([1,1],[y0,y1],1);\n"
      "constraint int_lin_eq([1,1,1,-1],[x0,x1,x2,obj],0);\n"
      "solve :: int_search([" + vars + "],input_order,indomain_min,complete) minimize obj;\n");
  EXPECT_TRUE(contains(output, "obj=1;\n----------\n==========\n")) << output;
  EXPECT_TRUE(contains(output, "%%%mzn-stat: nodes=11\n")) << output;
}
