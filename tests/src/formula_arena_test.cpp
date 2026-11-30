// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/formula_arena.hpp"
#include "lala/flatzinc_parser.hpp"

using namespace lala;
using namespace battery;
namespace fs = std::filesystem;

using F = TFormula<standard_allocator>;
using Arena = FormulaArena<standard_allocator>;

namespace {
  /** The FlatZinc instances that Turbo must solve (`benchmarks/test-must-pass/fzn`), relative to the build directory. */
  std::vector<std::string> must_pass_instances() {
    std::vector<std::string> files;
    fs::path dir = fs::current_path() / ".." / ".." / "benchmarks" / "test-must-pass" / "fzn";
    for(const auto& entry : fs::directory_iterator(dir)) {
      if(entry.is_regular_file() && entry.path().extension() == ".fzn") {
        files.push_back(entry.path().string());
      }
    }
    std::sort(files.begin(), files.end());
    return files;
  }

  /** The roots of an arena do not distinguish a conjunction with a single conjunct from the conjunct itself. */
  F as_roots(const F& f) {
    if(f.is(F::Seq) && f.sig() == AND && f.seq().size() == 1) {
      return f.seq(0);
    }
    if(f.is(F::Seq) && f.sig() == AND && f.seq().size() == 0) {
      return F::make_true();
    }
    return f;
  }

  void expect_round_trip(const F& f, const char* stage, const std::string& file) {
    Arena arena;
    roots_from_tformula(f, arena);
    EXPECT_EQ(to_tformula(arena), as_roots(f)) << stage << " " << file;
    arena.compact();
    EXPECT_EQ(to_tformula(arena), as_roots(f)) << stage << " (after compact) " << file;
  }
}

/** Each stage of the preprocessing of the instances (parsing, `eval`, ternarization) converts to a `FormulaArena` and back without loss. */
TEST(FormulaArena, RoundTripOnInstances) {
  auto files = must_pass_instances();
  ASSERT_FALSE(files.empty());
  for(const auto& file : files) {
    auto f = parse_flatzinc<standard_allocator>(file);
    ASSERT_TRUE(f) << file;
    expect_round_trip(*f, "parsed", file);
    F e = eval(*f);
    expect_round_trip(e, "eval", file);
    F t = ternarize(e, VarEnv<standard_allocator>(), {0, 1, 2});
    expect_round_trip(t, "ternarized", file);
  }
}
