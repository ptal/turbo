#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/flatzinc_parser.hpp"
#include "lala/vstore.hpp"
#include "lala/simplifier.hpp"
#include "lala/zinterval.hpp"
#include "lala/fixpoint.hpp"
#include "abstract_testing.hpp"
#include <optional>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <regex>

using namespace lala;
using namespace battery;
namespace fs = std::filesystem;
using Itv = ZInterval<int>;
using IStore = VStore<Itv, standard_allocator>;

/** `term` where the variables are renamed by `names` (new terms are built only where something is renamed). */
Term rename(Arena& a, Term term, const std::unordered_map<SymID, SymID>& names) {
  if(term.is_var()) {
    auto it = names.find(term.var());
    return it == names.end() ? term : Term::var(it->second);
  }
  else if(a.is_exists(term)) {
    auto it = names.find(a.exists_var(term));
    return it == names.end() ? term : a.make_exists(it->second, a.exists_sort(term));
  }
  else if(a.is_app(term)) {
    std::vector<Term> cs;
    bool changed = false;
    // `make` can reallocate the arena: the children are read by index, not through a span.
    for(size_t i = 0; i < a.arity(term); ++i) {
      cs.push_back(rename(a, a.child(term, i), names));
      changed |= cs.back() != a.child(term, i);
    }
    return changed ? a.make(a.op(term), battery::span<const Term>(cs.data(), cs.size()), false) : term;
  }
  return term;
}

/** The temporary variables of the ternary form are anonymous (`SymID::fresh`).
 * The expected outputs name them `__VAR_Z_<i>` and `__VAR_B_<i>`, numbered per sort in their order of declaration,
 * which is the order in which the ternarization introduces them. */
void name_temporaries(Arena& a) {
  std::unordered_map<SymID, SymID> names;
  int z = 0, b = 0;
  for(Term root : a.roots()) {
    if(a.is_exists(root)) {
      SymID x = a.exists_var(root);
      if(!x.is_named()) {
        names[x] = SymID(a.exists_sort(root).is_bool() ? "__VAR_B_" + std::to_string(b++) : "__VAR_Z_" + std::to_string(z++));
      }
    }
  }
  std::vector<Term> roots(a.roots().begin(), a.roots().end());
  for(Term& r : roots) {
    r = rename(a, r, names);
  }
  a.set_roots(battery::span<const Term>(roots.data(), roots.size()));
}

/** Some root of `expected` is `term` (an equality can be reversed). */
bool contains(const Arena& expected, Arena& a, Term term)
{
  Term reversed = term;
  if(a.is_app_of(term, sig::ZEQ) && a.arity(term) == 2) {
    Term l = a.child(term, 0);
    Term rhs = a.child(term, 1);
    reversed = a.make(sig::ZEQ, {rhs, l});
  }
  for(Term e : expected.roots()) {
    if(expected.equal(e, a, term) || expected.equal(e, a, reversed)) {
      return true;
    }
  }
  return false;
}

void test_ternarize(
  std::pair<std::string, std::optional<std::string>> formulas)
{
  Arena a;
  ASSERT_TRUE(parse_flatzinc<standard_allocator>(std::get<0>(formulas), a));
  if (a.roots().size() < 100)
  {
    printf("\n Orignal formula : ");
    a.print();
    printf("\n");
  }
  size_t original_vars = num_quantified_vars(a);
  size_t original_roots = a.roots().size();

  std::chrono::high_resolution_clock::time_point begin = std::chrono::high_resolution_clock::now();
  ternarize(a);
  std::chrono::high_resolution_clock::time_point end = std::chrono::high_resolution_clock::now();
  name_temporaries(a);
  if (a.roots().size() < 100)
  {
    printf("Ternarized formula : ");
    a.print();
    printf("\n");
  }

  printf("Time difference = %ld\n", std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());

  printf("NB variables original formula : %zu\n", original_vars);
  printf("NB constraints original formula : %zu\n", original_roots - original_vars);
  printf("NB variables ternarized formula : %zu\n", num_quantified_vars(a));
  printf("NB constraints ternarized formula : %zu\n", a.roots().size() - num_quantified_vars(a));

  if (std::get<1>(formulas).has_value())
  {
    Arena expected;
    ASSERT_TRUE(parse_flatzinc<standard_allocator>(std::get<1>(formulas).value(), expected));
    if (expected.roots().size() < 100)
    {
      printf("\n Expected formula : ");
      expected.print();
      printf("\n");
    }
    EXPECT_EQ(a.roots().size(), expected.roots().size());
    for (size_t i = 0; i < a.roots().size(); ++i)
    {
      Term root = a.roots()[i];
      bool found = contains(expected, a, root);
      if(!found) {
        a.print(root); printf(" not found\n");
      }
      EXPECT_TRUE(found);
    }
  }
  else {
    EXPECT_TRUE(a.roots().size() > 0);
  }

  for (size_t i = 0; i < a.roots().size(); ++i) {
    Term term = a.roots()[i];
    // test the form of the formula
    if (!::lala::is_extended_ternary_form(a, term)) {
      bool allowed = (a.is_app(term) && !a.is_builtin(term))
        || (a.is_app(term) && (a.op(term) == sig::MINIMIZE || a.op(term) == sig::MAXIMIZE || a.op(term) == sig::IN));
      if(!allowed) {
        a.print(term, true); printf("\n");
      }
      EXPECT_TRUE(allowed);
    }
  }
}

std::vector<std::pair<std::string, std::optional<std::string>>> get_test_cases(const std::string &test_directory)
{
  std::vector<std::pair<std::string, std::optional<std::string>>> test_cases;
  std::regex test_file_pattern(R"(.*\.fzn)");

  std::filesystem::path current_path = std::filesystem::current_path();
  std::filesystem::path back("..");

  for (const auto &entry : fs::directory_iterator(current_path / back / back / test_directory))
  {
    if (entry.is_regular_file())
    {
      const std::string filename = entry.path().filename().string();
      // Check if the file matches the format t<n>.input.fzn
      if (std::regex_match(filename, test_file_pattern) && filename.find(".output.fzn") == std::string::npos)
      {
        std::string input_file = entry.path().string();
        // Replace ".input.fzn" by ".output.fzn" to find the corresponding expected output file.
        std::string output_file = input_file;
        if (output_file.find(".input.fzn") != std::string::npos) {
          output_file.replace(output_file.find(".input.fzn"), 10, ".output.fzn");
        }
        else {
          output_file = "";
        }
        if (fs::exists(output_file)) {
          test_cases.emplace_back(input_file, output_file);
        }
        else {
          test_cases.emplace_back(input_file, std::nullopt);
        }
      }
    }
  }
  return test_cases;
}

class TernarizeTest : public ::testing::TestWithParam<std::pair<std::string, std::optional<std::string>>>
{
};

std::string testNameGenerator(const ::testing::TestParamInfo<std::pair<std::string, std::optional<std::string>>> &info)
{
  // Extraire le nom du fichier sans l'extension pour un nom plus lisible
  std::string filename = fs::path(std::get<0>(info.param)).stem().stem().string();
  filename.erase(std::remove(filename.begin(), filename.end(), '-'), filename.end());
  filename.erase(std::remove(filename.begin(), filename.end(), '_'), filename.end());
  filename.erase(std::remove(filename.begin(), filename.end(), '.'), filename.end());
  return filename;
}

TEST_P(TernarizeTest, RunTest)
{
  auto test_case = GetParam();
  test_ternarize(test_case);
}

INSTANTIATE_TEST_SUITE_P(
  DomainTest,
  TernarizeTest,
  ::testing::ValuesIn(get_test_cases("tests/data/fzn/domain")),
  testNameGenerator
);

INSTANTIATE_TEST_SUITE_P(
  BinaryConstraintTest,
  TernarizeTest,
  ::testing::ValuesIn(get_test_cases("tests/data/fzn/binary")),
  testNameGenerator
);

INSTANTIATE_TEST_SUITE_P(
  NaryTest,
  TernarizeTest,
  ::testing::ValuesIn(get_test_cases("tests/data/fzn/nary")),
  testNameGenerator
);

INSTANTIATE_TEST_SUITE_P(
  WordpressInstancesTest,
  TernarizeTest,
  ::testing::ValuesIn(get_test_cases("tests/data/fzn/wordpress")),
  testNameGenerator
);

// INSTANTIATE_TEST_SUITE_P(
//     MZN2022InstancesTest,
//     TernarizeTest,
//     ::testing::ValuesIn(get_test_cases("../turbo/benchmarks/data/mzn2022/")),
//     testNameGenerator
// );

// INSTANTIATE_TEST_SUITE_P(
//     EasyInstancesTest,
//     TernarizeTest,
//     ::testing::ValuesIn(get_test_cases("../turbo/benchmarks/data/")),
//     testNameGenerator
// );