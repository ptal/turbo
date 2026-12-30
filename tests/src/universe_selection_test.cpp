// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <random>
#include "battery/allocator.hpp"
#include "lala/vstore.hpp"
#include "universe_selection.hpp"

using namespace lala;
using namespace battery;

/** We select a universe among the 8-bit ones, small enough to reach their limits often, and compare the propagators with the ones over 64 bits. */
using VT = signed char;

/** The bounded arithmetic, but it records the results that are not finite values of `VT`. */
struct CheckedArithmetic {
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
    auto selection = select_universe<VT>(*problem.subdomain(), problem);
    ASSERT_NE(selection.kind, UniverseKind::INF64) << root;
    selection.kind == UniverseKind::B32 ? ++num_bounded : ++num_inf;
    for(int j = 0; j < 8; ++j) {
      Box box = j == 0 ? root : Box{random_sub(root.x), random_sub(root.y), random_sub(root.z)};
      Outcome expected = run<Itv64Inf>(op, box);
      EXPECT_TRUE(same(run<Itv8Inf>(op, box), expected)) << "inf8 on " << box;
      if(selection.kind == UniverseKind::B32) {
        CheckedArithmetic::overflow = false;
        run<Itv8Checked>(op, box);
        EXPECT_FALSE(CheckedArithmetic::overflow) << "overflow on " << box << " with root " << root;
        EXPECT_TRUE(same(run<Itv8Bounded>(op, box), expected)) << "b8 on " << box;
      }
    }
  }
  // Both universes are tested.
  EXPECT_GT(num_bounded, 1000);
  EXPECT_GT(num_inf, 1000);
}

INSTANTIATE_TEST_SUITE_P(Operators, UniverseSelectionTest, ::testing::Values(
  PIROp::ZADD, PIROp::ZMUL, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZTDIV, PIROp::ZFDIV, PIROp::ZCDIV, PIROp::ZEDIV, PIROp::ZEQ, PIROp::ZLEQ));

static UniverseKind select32(PIROp op, Itv64Inf x, Itv64Inf y, Itv64Inf z) {
  Prop problem = make_problem(op, Box{x, y, z});
  return select_universe<int>(*problem.subdomain(), problem).kind;
}

TEST(UniverseSelection, Limits32) {
  const long long limit = std::numeric_limits<int>::max() - 2;
  const Itv64Inf s(0, 10);
  EXPECT_EQ(select32(PIROp::ZADD, s, s, s), UniverseKind::B32);
  EXPECT_EQ(select32(PIROp::ZMIN, Itv64Inf(0, limit - 1), s, s), UniverseKind::B32);
  EXPECT_EQ(select32(PIROp::ZMIN, Itv64Inf(0, limit), s, s), UniverseKind::INF64);
  EXPECT_EQ(select32(PIROp::ZMIN, Itv64Inf(-limit, 0), s, s), UniverseKind::INF64);
  EXPECT_EQ(select32(PIROp::ZMIN, Itv64Inf(-(1LL << 40), 1LL << 40), s, s), UniverseKind::INF64);
  EXPECT_EQ(select32(PIROp::ZMIN, Itv64Inf::top(), s, s), UniverseKind::INF64);
  // The width of the domain overflows.
  EXPECT_EQ(select32(PIROp::ZMIN, Itv64Inf(-(1LL << 30), 1LL << 30), s, s), UniverseKind::INF32);
  EXPECT_EQ(select32(PIROp::ZADD, Itv64Inf(0, limit - 10), s, s), UniverseKind::B32);
  EXPECT_EQ(select32(PIROp::ZADD, Itv64Inf(0, limit - 9), s, s), UniverseKind::INF32);
  EXPECT_EQ(select32(PIROp::ZMUL, s, Itv64Inf(0, 46340), Itv64Inf(0, 46340)), UniverseKind::B32);
  EXPECT_EQ(select32(PIROp::ZMUL, s, Itv64Inf(0, 46341), Itv64Inf(0, 46341)), UniverseKind::INF32);
  EXPECT_EQ(select32(PIROp::ZFDIV, Itv64Inf(0, 1 << 16), s, Itv64Inf(1, 1 << 15)), UniverseKind::INF32);
}
