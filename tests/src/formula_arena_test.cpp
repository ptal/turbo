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

  /** `compact` keeps the formula (the roots and everything they reach), and does not make the arena larger. */
  void expect_compact_preserves(const Arena& arena, const char* stage, const std::string& file) {
    Arena compacted = arena;
    compacted.compact();
    ASSERT_EQ(compacted.roots().size(), arena.roots().size()) << stage << " " << file;
    for(size_t i = 0; i < arena.roots().size(); ++i) {
      EXPECT_TRUE(arena.equal(arena.roots()[i], compacted, compacted.roots()[i])) << stage << " " << file << " root " << i;
    }
    EXPECT_LE(compacted.bytes(), arena.bytes()) << stage << " " << file;
  }
}

/** After each in-place stage of the preprocessing of the instances (parsing, `eval`, ternarization), `compact` keeps the formula. */
TEST(FormulaArena, CompactOnInstances) {
  auto files = must_pass_instances();
  ASSERT_FALSE(files.empty());
  for(const auto& file : files) {
    Arena arena;
    ASSERT_TRUE(parse_flatzinc<standard_allocator>(file, arena)) << file;
    expect_compact_preserves(arena, "parsed", file);
    eval(arena);
    expect_compact_preserves(arena, "eval", file);
    ternarize(arena, VarEnv<standard_allocator>(), {0, 1, 2});
    expect_compact_preserves(arena, "ternarized", file);
  }
}
