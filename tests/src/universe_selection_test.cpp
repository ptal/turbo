// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include "battery/allocator.hpp"
#include "lala/vstore.hpp"
#include "common_solving.hpp"

using namespace lala;
using namespace battery;

/** We select a universe among the 8-bit ones, small enough to reach their limits often, and compare the propagators with the ones over 64 bits. */
using VT = signed char;

/** The bounded arithmetic, but it records the results that are not finite values of `VT`. */
struct CheckedArithmetic : BoundedArithmetic<VT> {
  constexpr static const bool has_infinities = false;
  static inline bool overflow = false;
  static VT check(int r) {
    overflow |= r <= std::numeric_limits<VT>::min() || r >= std::numeric_limits<VT>::max();
    return static_cast<VT>(r);
  }
  static VT clamp_lb(VT r) { return r; }
  static VT clamp_ub(VT r) { return r; }
  static VT neg(VT a) { return check(-int{a}); }
  static VT inc(VT a) { return check(int{a} + 1); }
  static VT dec(VT a) { return check(int{a} - 1); }
  static VT add(VT a, VT b) { return check(int{a} + int{b}); }
  static VT sub(VT a, VT b) { return check(int{a} - int{b}); }
  static VT mul(VT a, VT b) { return check(int{a} * int{b}); }
  static VT fdiv(VT a, VT b) { return check(battery::fdiv<int>(a, b)); }
  static VT cdiv(VT a, VT b) { return check(battery::cdiv<int>(a, b)); }
  static VT tdiv(VT a, VT b) { return check(battery::tdiv<int>(a, b)); }
};

using Itv8Checked = ZInterval<VT, CheckedArithmetic>;
using Itv8Bounded = ZInterval<VT, BoundedArithmetic<VT>>;
using Itv8Inf = ZInterval<VT, InfinityArithmetic<VT>>;
using Store = VStore<Itv64Inf, standard_allocator>;
using Prop = PIR<Store>;

struct Box { Itv64Inf x, y, z; };

static std::ostream& operator<<(std::ostream& s, const Box& b) { return s << b.x << " = " << b.y << " op " << b.z; }

static Prop make_problem(PIROp op, const Box& root) {
  auto store = battery::allocate_shared<Store, standard_allocator>(standard_allocator{}, 3);
  store->embed(0, root.x);
  store->embed(1, root.y);
  store->embed(2, root.z);
  Prop pir(store);
  typename Prop::template tell_type<standard_allocator> t;
  bytecode_type b;
  b.op = op; b.x = 0; b.y = 1; b.z = 2;
  t.bytecodes.push_back(b);
  pir.deduce(t);
  return pir;
}

struct Outcome {
  bool ask_before;
  bool is_bot;
  bool ask_after;
  Box box;
};

/** Propagate `box` once over the universe `U`, and convert the result in 64 bits. */
template <class U>
Outcome run(PIROp op, const Box& box) {
  auto store = battery::allocate_shared<VStore<U, standard_allocator>, standard_allocator>(standard_allocator{}, 3);
  store->embed(0, U(box.x));
  store->embed(1, U(box.y));
  store->embed(2, U(box.z));
  PIR<VStore<U, standard_allocator>> pir(store);
  bytecode_type b;
  b.op = op; b.x = 0; b.y = 1; b.z = 2;
  Outcome o;
  o.ask_before = pir.ask(b);
  pir.deduce(b);
  o.is_bot = pir.is_bot();
  o.ask_after = pir.ask(b);
  if(!o.is_bot) {
    o.box = Box{Itv64Inf(pir[0]), Itv64Inf(pir[1]), Itv64Inf(pir[2])};
  }
  return o;
}

static ::testing::AssertionResult same(const Outcome& a, const Outcome& b) {
  if(a.is_bot == b.is_bot && a.ask_before == b.ask_before && (a.is_bot ||
    (a.ask_after == b.ask_after && a.box.x == b.box.x && a.box.y == b.box.y && a.box.z == b.box.z)))
  {
    return ::testing::AssertionSuccess();
  }
  return ::testing::AssertionFailure() << a.box << " (bot=" << a.is_bot << ", ask=" << a.ask_before << a.ask_after << ") instead of "
    << b.box << " (bot=" << b.is_bot << ", ask=" << b.ask_before << b.ask_after << ")";
}

/** The other operators only compute the predecessor or successor of a bound, hence a bounded arithmetic is always sound if the domains fit. */
static bool can_overflow(PIROp op) {
  return op != PIROp::ZMIN && op != PIROp::ZMAX && op != PIROp::ZEQ && op != PIROp::ZLEQ;
}

class UniverseSelectionTest : public ::testing::TestWithParam<PIROp> {};

TEST_P(UniverseSelectionTest, SameAs64Bits) {
  const PIROp op = GetParam();
  const bool reified = op == PIROp::ZEQ || op == PIROp::ZLEQ;
  std::mt19937 rng(static_cast<int>(op) + 1);
  auto uniform = [&](int l, int u) { return std::uniform_int_distribution<int>(l, u)(rng); };
  // Various magnitudes, to be close to the limit of both the sums and the products.
  const int scales[] = {1, 4, 12, 40, 63, 124};
  auto random_root = [&]() {
    int s = scales[uniform(0, 5)];
    int a = uniform(-s, s), b = uniform(-s, s);
    // The bounds of the domains are often extremal.
    if(uniform(0, 3) == 0) { a = -s; }
    if(uniform(0, 3) == 0) { b = s; }
    return Itv64Inf(std::min(a, b), std::max(a, b));
  };
  auto random_sub = [&](const Itv64Inf& r) {
    int l = r.lb().load(), u = r.ub().load();
    int a = uniform(0, 3) == 0 ? l : uniform(l, u);
    int b = uniform(0, 3) == 0 ? u : uniform(l, u);
    if(uniform(0, 3) == 0) { b = a; }
    return Itv64Inf(std::min(a, b), std::max(a, b));
  };
  int num_bounded = 0, num_inf = 0;
  for(int i = 0; i < 20000 && !HasFailure(); ++i) {
    Box root{reified ? Itv64Inf(0, 1) : random_root(), random_root(), random_root()};
    Prop problem = make_problem(op, root);
    ASSERT_EQ(why_unsound<Itv8Inf>(*problem.subdomain(), problem), "") << root;
    const bool is_bounded = why_unsound<Itv8Bounded>(*problem.subdomain(), problem).empty();
    is_bounded ? ++num_bounded : ++num_inf;
    for(int j = 0; j < 8; ++j) {
      Box box = j == 0 ? root : Box{random_sub(root.x), random_sub(root.y), random_sub(root.z)};
      Outcome expected = run<Itv64Inf>(op, box);
      EXPECT_TRUE(same(run<Itv8Inf>(op, box), expected)) << "inf8 on " << box;
      if(is_bounded) {
        CheckedArithmetic::overflow = false;
        run<Itv8Checked>(op, box);
        EXPECT_FALSE(CheckedArithmetic::overflow) << "overflow on " << box << " with root " << root;
        EXPECT_TRUE(same(run<Itv8Bounded>(op, box), expected)) << "b8 on " << box;
      }
    }
  }
  // Both universes are tested, if the operator can overflow.
  EXPECT_GT(num_bounded, 1000);
  EXPECT_TRUE(can_overflow(op) ? num_inf > 1000 : num_inf == 0) << num_inf;
}

INSTANTIATE_TEST_SUITE_P(Operators, UniverseSelectionTest, ::testing::Values(
  PIROp::ZADD, PIROp::ZMUL, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZTDIV, PIROp::ZFDIV, PIROp::ZCDIV, PIROp::ZEDIV, PIROp::ZEQ, PIROp::ZLEQ));

static UniverseKind select(PIROp op, Itv64Inf x, Itv64Inf y, Itv64Inf z) {
  Prop problem = make_problem(op, Box{x, y, z});
  return select_universe(*problem.subdomain(), problem).kind;
}

template <class Itv>
static bool is_sound(PIROp op, Itv64Inf x, Itv64Inf y, Itv64Inf z) {
  Prop problem = make_problem(op, Box{x, y, z});
  return why_unsound<Itv>(*problem.subdomain(), problem).empty();
}

TEST(UniverseSelection, Limits16) {
  const long long limit = std::numeric_limits<short>::max() - 2;
  const Itv64Inf s(0, 10);
  EXPECT_EQ(select(PIROp::ZADD, s, s, s), UniverseKind::B16);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(1 - limit, limit - 1), s, s), UniverseKind::B16);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(0, limit), s, s), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(-limit, 0), s, s), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZADD, Itv64Inf(0, limit - 10), s, s), UniverseKind::B16);
  EXPECT_EQ(select(PIROp::ZADD, Itv64Inf(0, limit - 9), s, s), UniverseKind::B32);
  // The domains fit in 16 bits, but not the product.
  EXPECT_EQ(select(PIROp::ZMUL, s, Itv64Inf(0, 181), Itv64Inf(0, 181)), UniverseKind::B16);
  EXPECT_EQ(select(PIROp::ZMUL, s, Itv64Inf(0, 182), Itv64Inf(0, 182)), UniverseKind::B32);
  EXPECT_TRUE(is_sound<Itv16Inf>(PIROp::ZMUL, s, Itv64Inf(0, 182), Itv64Inf(0, 182)));
}

TEST(UniverseSelection, Limits32) {
  const long long limit = std::numeric_limits<int>::max() - 2;
  const Itv64Inf s(0, 10);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(0, limit - 1), s, s), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(0, limit), s, s), UniverseKind::INF64);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(-limit, 0), s, s), UniverseKind::INF64);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(-(1LL << 40), 1LL << 40), s, s), UniverseKind::INF64);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf::top(), s, s), UniverseKind::INF64);
  // The width of the domain is not representable, but it is computed in 64 bits when branching.
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(-(1LL << 30), 1LL << 30), s, s), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZMIN, Itv64Inf(1 - limit, limit - 1), s, s), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZADD, Itv64Inf(0, limit - 10), s, s), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZADD, Itv64Inf(0, limit - 9), s, s), UniverseKind::INF32);
  EXPECT_EQ(select(PIROp::ZMUL, s, Itv64Inf(0, 46340), Itv64Inf(0, 46340)), UniverseKind::B32);
  EXPECT_EQ(select(PIROp::ZMUL, s, Itv64Inf(0, 46341), Itv64Inf(0, 46341)), UniverseKind::INF32);
  EXPECT_EQ(select(PIROp::ZFDIV, Itv64Inf(0, 1 << 16), s, Itv64Inf(1, 1 << 15)), UniverseKind::INF32);
}

/** The limit is the largest integer `2^digits - 1` such that all the smaller ones are represented exactly, and not the largest floating-point number. */
template <class Bounded, class Inf>
static void test_floating_point_limits(int digits) {
  const long long limit = (1LL << digits) - 2;
  const Itv64Inf s(0, 10);
  for(const Itv64Inf& x : {Itv64Inf(0, limit - 1), Itv64Inf(1 - limit, limit - 1)}) {
    EXPECT_TRUE(is_sound<Bounded>(PIROp::ZMIN, x, s, s)) << x;
    EXPECT_TRUE(is_sound<Inf>(PIROp::ZMIN, x, s, s)) << x;
    // `x + z` is not represented exactly.
    EXPECT_FALSE(is_sound<Bounded>(PIROp::ZADD, x, s, s)) << x;
    EXPECT_TRUE(is_sound<Inf>(PIROp::ZADD, x, s, s)) << x;
    // This product overflows 64 bits with `double`.
    EXPECT_FALSE(is_sound<Bounded>(PIROp::ZMUL, s, x, x)) << x;
    EXPECT_FALSE(is_sound<Bounded>(PIROp::ZFDIV, x, s, x)) << x;
    EXPECT_TRUE(is_sound<Inf>(PIROp::ZMUL, s, x, x)) << x;
  }
  for(const Itv64Inf& x : {Itv64Inf(0, limit), Itv64Inf(-limit, 0), Itv64Inf::top(), Itv64Inf(0, std::numeric_limits<long long>::max() - 1)}) {
    EXPECT_FALSE(is_sound<Bounded>(PIROp::ZMIN, x, s, s)) << x;
    EXPECT_FALSE(is_sound<Inf>(PIROp::ZMIN, x, s, s)) << x;
  }
}

TEST(UniverseSelection, LimitsFloat) { test_floating_point_limits<ItvFloatBounded, ItvFloatInf>(24); }
TEST(UniverseSelection, LimitsDouble) { test_floating_point_limits<ItvDoubleBounded, ItvDoubleInf>(53); }

/** The same comparison with the universes used by Turbo, with domains and results close to their limits. */
class OverflowTest : public ::testing::TestWithParam<PIROp> {};

template <class Bounded, class Inf>
static void compare_with_64_bits(PIROp op) {
  const bool reified = op == PIROp::ZEQ || op == PIROp::ZLEQ;
  std::mt19937_64 rng(static_cast<int>(op) + 1);
  auto uniform = [&](long long l, long long u) { return std::uniform_int_distribution<long long>(l, u)(rng); };
  const long long max = static_cast<long long>(Inf::arithmetic_type::largest()) - 2; // The largest value accepted in these universes.
  const long long root = static_cast<long long>(std::sqrt(static_cast<double>(max)));
  const long long scales[] = {3, std::min(1000LL, root / 2), root, root + 2, max / 2, max};
  // A value often close to a bound, to zero, or to the limits.
  auto value = [&](long long l, long long u) {
    long long k = uniform(0, 3);
    return std::clamp(k == 0 ? l + uniform(0, 2) : (k == 1 ? u - uniform(0, 2) : (k == 2 ? uniform(-3, 3) : uniform(l, u))), l, u);
  };
  auto itv = [&](long long l, long long u) {
    long long a = value(l, u), b = value(l, u);
    return Itv64Inf(std::min(a, b), std::max(a, b));
  };
  auto root_itv = [&]() { long long s = scales[uniform(0, 5)]; return itv(-s, s); };
  int num_bounded = 0, num_inf = 0;
  for(int i = 0; i < 20000 && !::testing::Test::HasFailure(); ++i) {
    Box root{reified ? Itv64Inf(0, 1) : root_itv(), root_itv(), root_itv()};
    Prop problem = make_problem(op, root);
    ASSERT_EQ(why_unsound<Inf>(*problem.subdomain(), problem), "") << root;
    const bool is_bounded = why_unsound<Bounded>(*problem.subdomain(), problem).empty();
    is_bounded ? ++num_bounded : ++num_inf;
    for(int j = 0; j < 8; ++j) {
      auto sub = [&](const Itv64Inf& r) { return itv(r.lb().load(), r.ub().load()); };
      Box box = j == 0 ? root : Box{sub(root.x), sub(root.y), sub(root.z)};
      Outcome expected = run<Itv64Inf>(op, box);
      EXPECT_TRUE(same(run<Inf>(op, box), expected)) << name_of_abstract_domain<Inf>() << " on " << box;
      if(is_bounded) {
        EXPECT_TRUE(same(run<Bounded>(op, box), expected)) << name_of_abstract_domain<Bounded>() << " on " << box;
      }
    }
  }
  EXPECT_GT(num_bounded, 1000);
  EXPECT_TRUE(can_overflow(op) ? num_inf > 1000 : num_inf == 0) << num_inf;
}

TEST_P(OverflowTest, Itv16) { compare_with_64_bits<Itv16Bounded, Itv16Inf>(GetParam()); }
TEST_P(OverflowTest, Itv32) { compare_with_64_bits<Itv32Bounded, Itv32Inf>(GetParam()); }
TEST_P(OverflowTest, Float) { compare_with_64_bits<ItvFloatBounded, ItvFloatInf>(GetParam()); }
TEST_P(OverflowTest, Double) { compare_with_64_bits<ItvDoubleBounded, ItvDoubleInf>(GetParam()); }

INSTANTIATE_TEST_SUITE_P(Operators, OverflowTest, ::testing::Values(
  PIROp::ZADD, PIROp::ZMUL, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZTDIV, PIROp::ZFDIV, PIROp::ZCDIV, PIROp::ZEDIV, PIROp::ZEQ, PIROp::ZLEQ));

/** With domains up to the limits of 64 bits, and infinite bounds, no solution is lost, and an assignment is a solution only if it is one over the integers (computed in 128 bits). */
class Overflow64Test : public ::testing::TestWithParam<PIROp> {};

using int128 = __int128;

/** `y op z` over the integers, `z != 0` for the divisions. */
static int128 exact(PIROp op, int128 y, int128 z) {
  int128 q = z == 0 ? 0 : y / z;
  int128 r = z == 0 ? 0 : y % z;
  switch(op) {
    case PIROp::ZADD: return y + z;
    case PIROp::ZMUL: return y * z;
    case PIROp::ZMIN: return std::min(y, z);
    case PIROp::ZMAX: return std::max(y, z);
    case PIROp::ZTDIV: return q;
    case PIROp::ZFDIV: return q - (r != 0 && (r < 0) != (z < 0));
    case PIROp::ZCDIV: return q + (r != 0 && (r < 0) == (z < 0));
    case PIROp::ZEDIV: return q + (r < 0 ? (z > 0 ? -1 : 1) : 0);
    case PIROp::ZEQ: return y == z;
    case PIROp::ZLEQ: return y <= z;
    default: ADD_FAILURE() << "unknown operator"; return 0;
  }
}

TEST_P(Overflow64Test, Sound) {
  const PIROp op = GetParam();
  const bool is_div = op == PIROp::ZTDIV || op == PIROp::ZFDIV || op == PIROp::ZCDIV || op == PIROp::ZEDIV;
  std::mt19937_64 rng(static_cast<int>(op) + 1);
  auto uniform = [&](long long l, long long u) { return std::uniform_int_distribution<long long>(l, u)(rng); };
  const long long inf = std::numeric_limits<long long>::max();
  const long long max = inf - 1;
  const long long scales[] = {3, 1LL << 31, 3037000500LL, max / 2, max};
  auto value = [&]() {
    long long s = scales[uniform(0, 4)];
    long long k = uniform(0, 3);
    return k == 0 ? s - uniform(0, 2) : (k == 1 ? -s + uniform(0, 2) : uniform(-s, s));
  };
  auto finite = [&](int128 v) { return v >= -int128{max} && v <= int128{max}; };
  // An interval containing `v`, possibly with infinite bounds.
  auto around = [&](long long v) {
    auto distance = [&]() -> int128 { return uniform(0, 2) == 0 ? 0 : (uniform(0, 1) ? uniform(0, 5) : uniform(0, max)); };
    int128 l = v - distance(), u = v + distance();
    bool no_lb = uniform(0, 7) == 0 || !finite(l), no_ub = uniform(0, 7) == 0 || !finite(u);
    return Itv64Inf(no_lb ? -inf - 1 : static_cast<long long>(l), no_ub ? inf : static_cast<long long>(u));
  };
  auto contains = [&](const Itv64Inf& i, long long v) { return i.lb().load() <= v && v <= i.ub().load(); };
  int num_solutions = 0, num_overflows = 0;
  for(int i = 0; i < 200000 && !HasFailure(); ++i) {
    long long y = value(), z = value();
    if(is_div && z == 0) { continue; }
    int128 x = exact(op, y, z);
    if(finite(x)) {
      ++num_solutions;
      long long sx = static_cast<long long>(x);
      Box box{around(sx), around(y), around(z)};
      Outcome o = run<Itv64Inf>(op, box);
      EXPECT_FALSE(o.is_bot) << box;
      if(!o.is_bot) {
        EXPECT_TRUE(contains(o.box.x, sx) && contains(o.box.y, y) && contains(o.box.z, z))
          << box << " loses " << sx << " = " << y << " op " << z << ", result: " << o.box;
      }
      // The assignment is a solution, and it is not one anymore if `x` changes.
      EXPECT_TRUE(run<Itv64Inf>(op, Box{Itv64Inf(sx, sx), Itv64Inf(y, y), Itv64Inf(z, z)}).ask_after) << sx << " = " << y << " op " << z;
      if(sx < max) {
        EXPECT_TRUE(run<Itv64Inf>(op, Box{Itv64Inf(sx + 1, sx + 1), Itv64Inf(y, y), Itv64Inf(z, z)}).is_bot) << sx + 1 << " = " << y << " op " << z;
      }
    }
    else {
      ++num_overflows;
      // The result is not representable: there is no solution with a finite value of `x`.
      for(const Itv64Inf& dx : {Itv64Inf(-max, max), Itv64Inf(max, max), Itv64Inf(-max, -max)}) {
        Box box{dx, Itv64Inf(y, y), Itv64Inf(z, z)};
        EXPECT_TRUE(run<Itv64Inf>(op, box).is_bot) << box;
      }
    }
  }
  EXPECT_GT(num_solutions, 10000);
  if(op == PIROp::ZADD || op == PIROp::ZMUL) {
    EXPECT_GT(num_overflows, 10000);
  }
}

INSTANTIATE_TEST_SUITE_P(Operators, Overflow64Test, ::testing::Values(
  PIROp::ZADD, PIROp::ZMUL, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZTDIV, PIROp::ZFDIV, PIROp::ZCDIV, PIROp::ZEDIV, PIROp::ZEQ, PIROp::ZLEQ));

/** A domain larger than 64 bits is infinite, and thus solved over 64 bits. */
TEST(UniverseSelection, DomainLargerThan64Bits) {
  const Itv64Inf s(0, 10);
  const long long max = std::numeric_limits<long long>::max() - 1;
  EXPECT_EQ(select(PIROp::ZADD, Itv64Inf(-max, max), Itv64Inf(-max, max), Itv64Inf(-max, max)), UniverseKind::INF64);
  EXPECT_EQ(select(PIROp::ZMIN, s, s, Itv64Inf(0, max + 1)), UniverseKind::INF64);
  EXPECT_EQ(select(PIROp::ZMIN, s, s, Itv64Inf(-max - 2, 0)), UniverseKind::INF64);
}
