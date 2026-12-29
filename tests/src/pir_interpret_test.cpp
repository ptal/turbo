// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include <gtest/gtest-spi.h>
#include "abstract_testing.hpp"

#include "battery/vector.hpp"
#include "battery/shared_ptr.hpp"

#include "lala/vstore.hpp"
#include "lala/zinterval.hpp"
#include "lala/pir.hpp"
#include "lala/fixpoint.hpp"

#include <format>

using namespace lala;
using namespace battery;

using zlb = LB<int>;
using zub = UB<int>;
using Itv = ZInterval<int>;
using IStore = VStore<Itv, standard_allocator>;
using IPIR = PIR<IStore>; // Interval Propagators Completion

const AType sty = 0;
const AType pty = 1;

template <class L>
void test_extract(const L& pir, bool is_ua) {
  AbstractDeps<standard_allocator> deps(standard_allocator{});
  L copy1(pir, deps);
  if(is_ua) {
    for(int i = 0; i < pir.vars(); ++i) {
      printf("pir[%d] = [%d,%d]\n", i, pir[i].lb().load(), pir[i].ub().load());
    }
    for(int i = 0; i < pir.num_deductions(); ++i) {
      EXPECT_TRUE(pir.ask(i)) << "pir.ask(" << i << ") == false";
    }
  }
  EXPECT_EQ(pir.is_extractable(), is_ua);
  if(pir.is_extractable()) {
    pir.extract(copy1);
    EXPECT_EQ(pir.is_top(), copy1.is_top());
    EXPECT_EQ(pir.is_bot(), copy1.is_bot());
    for(int i = 0; i < pir.vars(); ++i) {
      EXPECT_EQ(pir[i], copy1[i]);
    }
  }
}

template<class L>
void deduce_and_test(L& pir, int num_deds, const std::vector<Itv>& before, const std::vector<Itv>& after, bool is_ua) {
  EXPECT_EQ(pir.num_deductions(), num_deds);
  for(int i = 0; i < before.size(); ++i) {
    EXPECT_EQ(pir[i], before[i]) << "pir[" << i << "]";
  }
  GaussSeidelIteration{}.fixpoint(
    pir.num_deductions(),
    [&](size_t i) { return pir.deduce(i); });
  /** Note: We don't test has_changed anymore due to the internal variable, it usually changes due to the unbounded domains of the internal variables. */
  for(int i = 0; i < after.size(); ++i) {
    EXPECT_EQ(pir[i], after[i]) << "pir[" << i << "]";
  }
  test_extract(pir, is_ua);
}

template<class L>
void deduce_and_test(L& pir, int num_deds, const std::vector<Itv>& before_after, bool is_ua = false) {
  deduce_and_test(pir, num_deds, before_after, before_after, is_ua);
}

template<class L>
void deduce_and_test_bot(L& pir, int num_deds, const std::vector<Itv>& before) {
  EXPECT_EQ(pir.num_deductions(), num_deds);
  for(int i = 0; i < before.size(); ++i) {
    EXPECT_EQ(pir[i], before[i]) << "pir[" << i << "]";
  }
  UB<bool> has_changed = false;
  GaussSeidelIteration{}.fixpoint(
    pir.num_deductions(),
    [&](size_t i) { return pir.deduce(i); },
    has_changed
  );
  EXPECT_TRUE(has_changed);
  EXPECT_TRUE(pir.is_bot());
}

/** Run the propagators to a fixpoint and check the resulting domains: exactly `after` when
 * `test_completeness`, otherwise at least as weak as `after` (soundness). */
template<class L>
void deduce_and_test2(L& ipc, const std::vector<Itv>& before, const std::vector<Itv>& after, bool test_completeness, bool disable_before_test) {
  bool has_bot = std::ranges::any_of(after, [](const Itv& itv) { return itv.is_bot(); });
  // In case bottom is discovered before starting the fixpoint iteration.
  if(ipc.is_bot()) {
    EXPECT_TRUE(has_bot);
    return;
  }
  if(!disable_before_test) {
    for(int i = 0; i < before.size(); ++i) {
      EXPECT_EQ(ipc[i], before[i]) << "ipc[" << i << "]";
    }
  }
  // If all intervals are singleton from the beginning, we must test for completeness.
  if(std::ranges::all_of(before, [](const Itv& itv) { return itv.lb().load() == itv.ub().load(); })) {
    test_completeness = true;
  }
  UB<bool> has_changed = false;
  GaussSeidelIteration{}.fixpoint(
    ipc.num_deductions(),
    [&](size_t i) { return ipc.deduce(i); },
    has_changed);
  if(ipc.is_bot()) {
    EXPECT_TRUE(has_bot);
  }
  else {
    for(int i = 0; i < after.size(); ++i) {
      if(test_completeness) {
        EXPECT_EQ(ipc[i], after[i]) << ipc[i] << " == " << after[i] << "ipc[" << i << "]";
      }
      else {
        EXPECT_TRUE(after[i].leq(ipc[i])) << ipc[i] << " >= " << after[i] << " is false (unsound) ipc[" << i << "]";
      }
    }
  }
}

TEST(PIRTest, TernaryDiv) {
  Itv x = Itv(-4, 4);
  Itv y = Itv(-4, 4);
  Itv z = Itv(-5, -5);

  std::string fzn = std::format("var {}..{}: x; var {}..{}: y; var {}..{}: z;\
    constraint {}(y, z, x);", x.lb().load(), x.ub().load(), y.lb().load(), y.ub().load(), z.lb().load(), z.ub().load(), "int_ediv");

  std::vector<int> xs, ys, zs;
  for(int a = x.lb().load(); a <= x.ub().load(); ++a) {
    for(int b = y.lb().load(); b <= y.ub().load(); ++b) {
      for(int c = z.lb().load(); c <= z.ub().load(); ++c) {
        if(c != 0 && a == battery::ediv(b, c)) {
          xs.push_back(a);
          ys.push_back(b);
          zs.push_back(c);
          printf("%d = %d ediv %d\n", a, b, c);
        }
      }
    }
  }
  Itv x2 = xs.empty() ? Itv::bot() : Itv(std::ranges::min(xs), std::ranges::max(xs));
  Itv y2 = ys.empty() ? Itv::bot() : Itv(std::ranges::min(ys), std::ranges::max(ys));
  Itv z2 = zs.empty() ? Itv::bot() : Itv(std::ranges::min(zs), std::ranges::max(zs));

  IPIR a = create_and_interpret_and_tell<IPIR, true>(fzn.data());
  deduce_and_test2(a, {x,y,z}, {x2, y2, z2}, false, false);
}

TEST(PIRTest, TernaryProblem) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_ge(z, 5); constraint int_le(z, 5);\
    constraint int_plus(x, y, z);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10), Itv(5,5)}, {Itv(0,5), Itv(0,5), Itv(5,5)}, false);
}

TEST(PIRTest, ReifiedEquality) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_eq(x, int_eq(y,2));");
  deduce_and_test(pir, 1, {Itv(0,1), Itv::top()}, {Itv(0,1), Itv::top()}, false);
}

TEST(PIRTest, ReifiedIn) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var {1,2,4,5}: x; var bool: y;\
    constraint set_in_reif(x, 2..2, y);");
  /* Generated variables:
  ((var x:Z):-1 ∧
  (var __CONSTANT_1:Z):-1 ∧
  (var __VAR_B_0:B):-1 ∧
  (var __CONSTANT_2:Z):-1 ∧
  (var __VAR_B_1:B):-1 ∧
  (var __VAR_B_2:B):-1 ∧
  (var __CONSTANT_4:Z):-1 ∧
  (var __VAR_B_3:B):-1 ∧
  (var __CONSTANT_5:Z):-1 ∧
  (var __VAR_B_4:B):-1 ∧
  (var __VAR_B_5:B):-1 ∧
  (var y:B):-1 ∧
  */
  deduce_and_test(pir, 8,
    {Itv(1,5), Itv(1,1), Itv(0,1), Itv(2,2), Itv(0,1), Itv(0,1), Itv(4,4), Itv(0,1), Itv(5,5), Itv(0,1), Itv(0,1), Itv(0,1)},
    {Itv(1,5), Itv(1,1), Itv(1,1), Itv(2,2), Itv(0,1), Itv(0,1), Itv(4,4), Itv(0,1), Itv(5,5), Itv(1,1), Itv(0,1), Itv(0,1)},
    false);
}

// x + y = 5
TEST(PIRTest, AddEquality) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_plus(x, y, 5);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)}, {Itv(0,5), Itv(0,5)}, false);
}

// x + y = z, z <= 5
TEST(PIRTest, TemporalConstraint1Flat) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_le(z, 5);\
    constraint int_plus(x, y, z);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10), Itv(zlb::top(), zub(5))}, {Itv(0,5), Itv(0,5), Itv(0,5)}, false);
}

TEST(PIRTest, TemporalConstraint1) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_le(int_plus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)}, {Itv(0,5), Itv(0,5)}, false);
}

// x + y > 5 (x,y in [0..10])
TEST(PIRTest, TemporalConstraint2) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_gt(int_plus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)});
}

// x + y > 5 (x,y in [0..3])
TEST(PIRTest, TemporalConstraint3) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 3);\
    constraint int_ge(y, 0); constraint int_le(y, 3);\
    constraint int_gt(int_plus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,3), Itv(0,3)}, {Itv(3,3), Itv(3,3)}, true);
}

// x + y >= 5 (x,y in [0..3])
TEST(PIRTest, TemporalConstraint4) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 3);\
    constraint int_ge(y, 0); constraint int_le(y, 3);\
    constraint int_ge(int_plus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,3), Itv(0,3)}, {Itv(2,3), Itv(2,3)}, false);
}

// x + y = 5 (x,y in [0..4])
TEST(PIRTest, TemporalConstraint5) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 4);\
    constraint int_ge(y, 0); constraint int_le(y, 4);\
    constraint int_eq(int_plus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,4), Itv(0,4)}, {Itv(1,4), Itv(1,4)}, false);
}

// x - y <= 5 (x,y in [0..10])
TEST(PIRTest, TemporalConstraint6) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_le(int_minus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)});
}

// x - y <= -10 (x,y in [0..10])
TEST(PIRTest, TemporalConstraint7) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_le(int_minus(x, y), -10);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)}, {Itv(0,0), Itv(10,10)}, true);
}

// x - y >= 5 (x,y in [0..10])
TEST(PIRTest, TemporalConstraint8) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_ge(int_minus(x, y), 5);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)}, {Itv(5,10), Itv(0,5)}, false);
}

// x - y <= -5 (x,y in [0..10])
TEST(PIRTest, TemporalConstraint9) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_le(int_minus(x, y), -5);");
  deduce_and_test(pir, 1, {Itv(0,10), Itv(0,10)}, {Itv(0,5), Itv(5,10)}, false);
}

// x <= -5 + y (x,y in [0..10])
TEST(PIRTest, TemporalConstraint10) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_le(x, int_plus(-5, y));");
  deduce_and_test(pir, 2, {Itv(0,10), Itv(0,10)}, {Itv(0,5), Itv(5,10)}, false);
}

// TOP test x,y,z in [3..10] /\ x + y + z <= 8
TEST(PIRTest, TopProp) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 3); constraint int_le(x, 10);\
    constraint int_ge(y, 3); constraint int_le(y, 10);\
    constraint int_ge(z, 3); constraint int_le(z, 10);\
    constraint int_le(int_plus(int_plus(x, y),z), 8);");
  deduce_and_test_bot(pir, 2, {Itv(3,10), Itv(3,10), Itv(3,10)});
}

// x,y,z in [3..10] /\ x + y + z <= 9
TEST(PIRTest, TernaryAdd2) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 3); constraint int_le(x, 10);\
    constraint int_ge(y, 3); constraint int_le(y, 10);\
    constraint int_ge(z, 3); constraint int_le(z, 10);\
    constraint int_le(int_plus(int_plus(x, y),z), 9);");
  deduce_and_test(pir, 2, {Itv(3,10), Itv(3,10), Itv(3,10)}, {Itv(3,3), Itv(3,3), Itv(3,3)}, true);
}

// x,y,z in [3..10] /\ x + y + z <= 10
TEST(PIRTest, TernaryAdd3) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 3); constraint int_le(x, 10);\
    constraint int_ge(y, 3); constraint int_le(y, 10);\
    constraint int_ge(z, 3); constraint int_le(z, 10);\
    constraint int_le(int_plus(int_plus(x, y),z), 10);");
  deduce_and_test(pir, 2, {Itv(3,10), Itv(3,10), Itv(3,10)}, {Itv(3,4), Itv(3,4), Itv(3,4)}, false);
}

// x,y,z in [-2..2] /\ x + y + z <= -5
TEST(PIRTest, TernaryAdd4) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, -2); constraint int_le(x, 2);\
    constraint int_ge(y, -2); constraint int_le(y, 2);\
    constraint int_ge(z, -2); constraint int_le(z, 2);\
    constraint int_le(int_plus(int_plus(x, y),z), -5);");
  deduce_and_test(pir, 2, {Itv(-2,2), Itv(-2,2), Itv(-2,2)}, {Itv(-2,-1), Itv(-2,-1), Itv(-2,-1)}, false);
}

// x,y,z in [0..1] /\ 2x + y + 3z <= 2
TEST(PIRTest, PseudoBoolean1) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 1);\
    constraint int_ge(y, 0); constraint int_le(y, 1);\
    constraint int_ge(z, 0); constraint int_le(z, 1);\
    constraint int_le(int_plus(int_plus(int_times(2,x), y),int_times(3,z)), 2);");
  deduce_and_test(pir, 4, {Itv(0,1), Itv(0,1), Itv(0,1)}, {Itv(0,1), Itv(0,1), Itv(0,0)}, false);
}

// x,y,z in [0..1] /\ 2x + 5y + 3z <= 2
TEST(PIRTest, PseudoBoolean2) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 1);\
    constraint int_ge(y, 0); constraint int_le(y, 1);\
    constraint int_ge(z, 0); constraint int_le(z, 1);\
    constraint int_le(int_plus(int_plus(int_times(2,x), int_times(5,y)),int_times(3,z)), 2);");
  deduce_and_test(pir, 5, {Itv(0,1), Itv(0,1), Itv(0,1)}, {Itv(0,1), Itv(0,0), Itv(0,0)}, false);
  /** Technically, this is an extractable instance, but due to the decomposition, one ask constraint is failling.
   * Suppose `z4 <= 2 /\ z4 = z1 + z0`, we should detect the second constraint to be entailed whenever 2 >= z1 + z0.
   * But since we have the equality, we do not detect it, because we don't know that z4 is constant and not involved in any other constraint.
   */
}

// x,y,z in [0..1] /\ 3x + 5y + 3z <= 2
TEST(PIRTest, PseudoBoolean3) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 1);\
    constraint int_ge(y, 0); constraint int_le(y, 1);\
    constraint int_ge(z, 0); constraint int_le(z, 1);\
    constraint int_le(int_plus(int_plus(int_times(3,x), int_times(5,y)),int_times(3,z)), 2);");
  deduce_and_test(pir, 5, {Itv(0,1), Itv(0,1), Itv(0,1)}, {Itv(0,0), Itv(0,0), Itv(0,0)}, true);
}

// x,y,z in [0..1] /\ -x + y + 3z <= 2
TEST(PIRTest, PseudoBoolean4) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 1);\
    constraint int_ge(y, 0); constraint int_le(y, 1);\
    constraint int_ge(z, 0); constraint int_le(z, 1);\
    constraint int_le(int_plus(int_plus(int_neg(x), y),int_times(3,z)), 2);");
  deduce_and_test(pir, 4, {Itv(0,1), Itv(0,1), Itv(0,1)}, false);
}

// x in [-4..3], -x <= 2
TEST(PIRTest, NegationOp1) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, 2);\
    constraint int_ge(x, -4); constraint int_le(x, 3);\
    constraint int_le(int_neg(x), y);");
  deduce_and_test(pir, 2, {Itv(-4,3), Itv(2,2)}, {Itv(-2,3), Itv(2,2)}, false);
}

// x in [-4..3], -x <= -2
TEST(PIRTest, NegationOp2) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, -2);\
    constraint int_ge(x, -4); constraint int_le(x, 3);\
    constraint int_le(int_neg(x), y);");
  deduce_and_test(pir, 2, {Itv(-4,3), Itv(-2,-2)}, {Itv(2,3), Itv(-2,-2)}, false);
}

// x in [0..3], -x <= -2
TEST(PIRTest, NegationOp3) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, -2);\
    constraint int_ge(x, 0); constraint int_le(x, 3);\
    constraint int_le(int_neg(x), y);");
  deduce_and_test(pir, 2, {Itv(0,3), Itv(-2,-2)}, {Itv(2,3), Itv(-2,-2)}, false);
}

// x in [-4..-3], -x <= 4
TEST(PIRTest, NegationOp4) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, 4);\
    constraint int_ge(x, -4); constraint int_le(x, -3);\
    constraint int_le(int_neg(x), y);");
  deduce_and_test(pir, 2, {Itv(-4,-3), Itv(4, 4)}, false);
}

// x in [-4..3], -x >= -2
TEST(PIRTest, NegationOp5) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, -2);\
    constraint int_ge(x, -4); constraint int_le(x, 3);\
    constraint int_ge(int_neg(x), y);");
  deduce_and_test(pir, 2, {Itv(-4,3), Itv(-2,-2)}, {Itv(-4,2), Itv(-2,-2)}, false);
}

// x in [-4..3], -x > 2
TEST(PIRTest, NegationOp6) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, 2);\
    constraint int_ge(x, -4); constraint int_le(x, 3);\
    constraint int_gt(int_neg(x), y);");
  deduce_and_test(pir, 2, {Itv(-4,3), Itv(2,2)}, {Itv(-4,-3), Itv(2,2)}, false);
}

// x in [-4..3], -x >= 5
TEST(PIRTest, NegationOp7) {
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x;\
    var int: y;\
    constraint int_eq(y, 5);\
    constraint int_ge(x, -4); constraint int_le(x, 3);\
    constraint int_ge(int_neg(x), y);");
  deduce_and_test_bot(pir, 2, {Itv(-4,3), Itv(5,5)});
}

// Constraint of the form "b <=> (x - y <= k1 /\ y - x <= k2)".
TEST(PIRTest, ResourceConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: b;\
    constraint int_ge(x, 5); constraint int_le(x, 10);\
    constraint int_ge(y, 9); constraint int_le(y, 15);\
    constraint int_ge(b, 0); constraint int_le(b, 1);\
    constraint int_eq(b, bool_and(int_le(int_minus(x, y), 0), int_le(int_minus(y, x), 2)));", env);
  deduce_and_test(pir, 5, {Itv(5,10), Itv(9,15), Itv(0,1)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(b, 1);", pir, env);
  deduce_and_test(pir, 5, {Itv(5,10), Itv(9,15), Itv(1,1)}, {Itv(7,10), Itv(9,12), Itv(1,1)}, false);
}

TEST(PIRTest, ResourceConstraint2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: b;\
    constraint int_ge(x, 1); constraint int_le(x, 2);\
    constraint int_ge(y, 0); constraint int_le(y, 2);\
    constraint int_ge(b, 0); constraint int_le(b, 1);\
    constraint int_eq(b, bool_and(int_le(int_minus(x, y), 2), int_le(int_minus(y, x), -1)));", env);
  deduce_and_test(pir, 5, {Itv(1,2), Itv(0,2), Itv(0,1)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(b, 0);", pir, env);
  deduce_and_test(pir, 5, {Itv(1,2), Itv(0,2), Itv(0,0)}, {Itv(1,2), Itv(1,2), Itv(0,0)}, false);
}

TEST(PIRTest, Strict1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 10..10: y; constraint int_gt(x, y);", env);
  deduce_and_test_bot(pir, 1, {Itv(1,10)});
}

TEST(PIRTest, Strict2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 10..10: y; constraint int_lt(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10)}, {Itv(1,9)}, true);
}

TEST(PIRTest, Strict3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 10..10: y; constraint nbool_or(int_lt(x, y), int_gt(x, y));", env);
  deduce_and_test(pir, 5, {Itv(1,10)}, {Itv(1,9)}, true);
}

TEST(PIRTest, EqualConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 9..10: y; constraint int_eq(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10), Itv(9,10)}, {Itv(9,10), Itv(9,10)}, false);
}

TEST(PIRTest, EqualConstraint2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 1..2: y; constraint int_eq(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10), Itv(1,2)}, {Itv(1,2), Itv(1,2)}, false);
}

TEST(PIRTest, EqualConstraint3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 0..11: y; constraint int_eq(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10), Itv(0,11)}, {Itv(1,10), Itv(1,10)}, false);
}

TEST(PIRTest, EqualConstraint4) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 5..11: y; constraint int_eq(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10), Itv(5,11)}, {Itv(5,10), Itv(5,10)}, false);
}

TEST(PIRTest, NotEqualConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; constraint int_ne(x, 10);", env);
  deduce_and_test(pir, 1, {Itv(1,10)}, {Itv(1,9)}, true);
}

TEST(PIRTest, NotEqualConstraint2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 10..10: y; constraint int_ne(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10), Itv(10,10)}, {Itv(1,9), Itv(10,10)}, true);
}

TEST(PIRTest, NotEqualConstraint3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; var 1..1: y; constraint int_ne(x, y);", env);
  deduce_and_test(pir, 1, {Itv(1,10), Itv(1,1)}, {Itv(2,10), Itv(1,1)}, true);
}

TEST(PIRTest, NotEqualConstraint4) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..10: x; constraint bool_not(int_eq(x, 10));", env);
  deduce_and_test(pir, 1, {Itv(1,10)}, {Itv(1,9)}, true);
}

// Constraint of the form "a[b] = c".
TEST(PIRTest, ElementConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>(
    "array[1..3] of int: a = [10, 11, 12];\
    var 1..3: b; var 10..12: c;\
    constraint array_int_element(b, a, c);", env);
  deduce_and_test(pir, 12, {Itv(1,3), Itv(10, 12)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(c, 11);", pir, env);
  deduce_and_test(pir, 12, {Itv(1,3), Itv(10, 11)}, {Itv(1,2), Itv(10,11)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_ge(c, 11);", pir, env);
  deduce_and_test(pir, 12, {Itv(1,2), Itv(11, 11)}, {Itv(2,2), Itv(11,11)}, true);
}

// Constraint of the form "x = 5 xor y = 5".
TEST(PIRTest, XorConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint bool_xor(int_eq(x, 5), int_eq(y, 5));", env);
  deduce_and_test(pir, 3, {Itv::top(), Itv::top()}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(x, 1);", pir, env);
  deduce_and_test(pir, 3, {Itv(1, 1), Itv::top()}, {Itv(1, 1), Itv(5, 5)}, true);
}

// Constraint of the form "x = 5 xor y = 5".
TEST(PIRTest, XorConstraint2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 1..5: x; var 1..5: y;\
    constraint bool_xor(int_eq(x, 5), int_eq(y, 5));", env);
  deduce_and_test(pir, 3, {Itv(1, 5), Itv(1, 5)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(y, 5);", pir, env);
  deduce_and_test(pir, 3, {Itv(1, 5), Itv(5, 5)}, {Itv(1, 4), Itv(5, 5)}, true);
}

// Constraint of the form "x in {1,3}".
TEST(PIRTest, InConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var {1, 3}: x; var 2..3: y;", env);
  /* Generated variables:
  ((var x:Z):-1 ∧
  (var __CONSTANT_1:Z):-1 ∧
  (var __VAR_B_0:B):-1 ∧
  (var __CONSTANT_3:Z):-1 ∧
  (var __VAR_B_1:B):-1 ∧
  (var y:Z):-1
  */
  deduce_and_test(pir, 3, {Itv(1, 3), Itv(1, 1), Itv(0, 1), Itv(3, 3), Itv(0, 1), Itv(2,3)}, false);

  interpret_must_succeed<IKind::TELL, true>("constraint int_eq(x, y);", pir, env);
  deduce_and_test(pir, 4, {Itv(1, 3), Itv(1, 1), Itv(0, 1), Itv(3, 3), Itv(0, 1), Itv(2, 3)}, {Itv(3,3), Itv(1, 1), Itv(0, 0), Itv(3, 3), Itv(1, 1), Itv(3,3)}, true);
}

// min(x, y) = z
TEST(PIRTest, MinConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 0..4: x; var 2..5: y; var 0..10: z;\
    constraint int_min(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(0, 10)}, {Itv(0, 4), Itv(2, 5), Itv(0, 4)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(z, 3);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(0, 3)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(x, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(2, 5), Itv(0, 3)}, {Itv(0, 1), Itv(2, 5), Itv(0, 1)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(x, 0);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 0), Itv(2, 5), Itv(0, 1)}, {Itv(0, 0), Itv(2, 5), Itv(0, 0)}, true);
}

// min(x, y) = z
TEST(PIRTest, MinConstraint2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 0..4: x; var 2..5: y; var 0..10: z;\
    constraint int_min(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(0, 10)}, {Itv(0, 4), Itv(2, 5), Itv(0, 4)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(z, 3);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(0, 3)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(x, 4);", pir, env);
  deduce_and_test(pir, 1, {Itv(4, 4), Itv(2, 5), Itv(0, 3)}, {Itv(4, 4), Itv(2, 3), Itv(2, 3)}, false);
}

// min(x, y) = z
TEST(PIRTest, MinConstraint3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var 0..1: b1; var 0..1: b2;\
    constraint int_min(b1, b2, 1);", env);
  deduce_and_test(pir, 1, {Itv::top(), Itv(0, 1), Itv(0, 1)}, {Itv::top(), Itv(1,1), Itv(1, 1)}, true);

  interpret_must_succeed<IKind::TELL, true>("constraint int_eq(b1, int_le(x, 5));", pir, env);
  deduce_and_test(pir, 2, {Itv::top(), Itv(1,1), Itv(1, 1)}, {Itv(Itv::lb_type::top(), 5), Itv(1, 1), Itv(1, 1)}, true);

  interpret_must_succeed<IKind::TELL, true>("constraint int_eq(b2, int_ge(x, 5));", pir, env);
  deduce_and_test(pir, 3, {Itv(Itv::lb_type::top(), 5), Itv(1, 1), Itv(1, 1)}, {Itv(5, 5), Itv(1, 1), Itv(1, 1)}, true);
}

// max(x, y) = z
TEST(PIRTest, MaxConstraint1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 0..4: x; var 2..5: y; var 0..10: z;\
    constraint int_max(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(0, 10)}, {Itv(0, 4), Itv(2, 5), Itv(2, 5)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(z, 3);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(2, 3)}, {Itv(0, 3), Itv(2, 3), Itv(2, 3)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_le(x, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(2, 3), Itv(2, 3)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(y, 2);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(2, 2), Itv(2, 3)}, {Itv(0, 1), Itv(2, 2), Itv(2, 2)}, true);
}

// max(x, y) = z
TEST(PIRTest, MaxConstraint2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var 0..4: x; var 2..5: y; var 0..10: z;\
    constraint int_max(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(0, 10)}, {Itv(0, 4), Itv(2, 5), Itv(2, 5)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_ge(z, 5);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 4), Itv(2, 5), Itv(5, 5)}, {Itv(0, 4), Itv(5, 5), Itv(5, 5)}, true);
}

TEST(PIRTest, MaxConstraint3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var 0..1: b1; var 0..1: b2;\
    constraint int_max(b1, b2, 0);", env);
  deduce_and_test(pir, 1, {Itv::top(), Itv(0, 1), Itv(0, 1)}, {Itv::top(), Itv(0,0), Itv(0,0)}, true);

  interpret_must_succeed<IKind::TELL, true>("constraint int_eq(b1, int_le(x, 5));", pir, env);
  deduce_and_test(pir, 2, {Itv::top(), Itv(0,0), Itv(0,0)}, {Itv(6, Itv::ub_type::top()), Itv(0, 0), Itv(0, 0)}, true);

  interpret_must_succeed<IKind::TELL, true>("constraint int_eq(b2, int_ge(x, 7));", pir, env);
  deduce_and_test(pir, 3, {Itv(6, Itv::ub_type::top()), Itv(0, 0), Itv(0, 0)}, {Itv(6, 6), Itv(0, 0), Itv(0, 0)}, true);
}

TEST(PIRTest, BooleanClause1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("array[1..2] of var bool: x;\
    array[1..2] of var bool: y;\
    constraint bool_clause(x, y);", env);
  deduce_and_test(pir, 5, {Itv(0, 1), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(x[1], true);", pir, env);
  deduce_and_test(pir, 5, {Itv(1, 1), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
}

TEST(PIRTest, BooleanClause2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("array[1..2] of var bool: x;\
    array[1..2] of var bool: y;\
    constraint bool_clause(x, y);", env);
  deduce_and_test(pir, 5, {Itv(0, 1), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y[1], false);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 1), Itv(0, 1), Itv(0, 0), Itv(0, 1)}, false);
}

TEST(PIRTest, BooleanClause3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("array[1..2] of var bool: x;\
    array[1..2] of var bool: y;\
    constraint bool_clause(x, y);", env);
  deduce_and_test(pir, 5, {Itv(0, 1), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(x[1], false);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 0), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(x[2], false);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 0), Itv(0, 0), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y[1], true);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 0), Itv(0, 0), Itv(1, 1), Itv(0, 1)},  {Itv(0, 0), Itv(0, 0), Itv(1, 1), Itv(0, 0)}, true);
}

TEST(PIRTest, BooleanClause4) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("array[1..2] of var bool: x;\
    array[1..2] of var bool: y;\
    constraint bool_clause(x, y);", env);
  deduce_and_test(pir, 5, {Itv(0, 1), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(x[1], false);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 0), Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y[1], true);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 0), Itv(0, 1), Itv(1, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y[2], true);", pir, env);
  deduce_and_test(pir, 5, {Itv(0, 0), Itv(0, 1), Itv(1, 1), Itv(1, 1)},  {Itv(0, 0), Itv(1, 1), Itv(1, 1), Itv(1, 1)}, true);
}

TEST(PIRTest, IntTimes1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: x;\
    var 0..1: y;\
    var 0..1: z;\
    constraint int_times(x,y,z);", env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(x, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(1, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(1, 1), Itv(1, 1), Itv(0, 1)}, {Itv(1, 1), Itv(1, 1), Itv(1, 1)}, true);
}

TEST(PIRTest, IntTimes2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: x;\
    var 0..1: y;\
    var 0..1: z;\
    constraint int_times(x,y,z);", env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(0, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(z, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(0, 1), Itv(1, 1)}, {Itv(1, 1), Itv(1, 1), Itv(1, 1)}, true);
}

TEST(PIRTest, IntTimes3) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..0: x; \
    var 0..1: y; \
    var 0..1: z; \
    constraint int_times(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 0), Itv(0, 1), Itv(0, 1)}, {Itv(0, 0), Itv(0, 1), Itv(0, 0)}, true);
}

TEST(PIRTest, IntTimes4) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: x; \
    var 0..0: y; \
    var 0..1: z; \
    constraint int_times(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(0, 0), Itv(0, 1)}, {Itv(0, 1), Itv(0, 0), Itv(0, 0)}, true);
}

TEST(PIRTest, IntTimes5) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 1..2: x; \
    var 0..1: y; \
    var 0..0: z; \
    constraint int_times(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(1, 2), Itv(0, 1), Itv(0, 0)}, {Itv(1, 2), Itv(0, 0), Itv(0, 0)}, true);
}

TEST(PIRTest, IntTimes6) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: x; \
    var 1..2: y; \
    var 0..0: z; \
    constraint int_times(x, y, z);", env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(1, 2), Itv(0, 0)}, {Itv(0, 0), Itv(1, 2), Itv(0, 0)}, true);
}

TEST(PIRTest, IntDiv1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: x;\
    var 0..1: y;\
    var 0..1: z;\
    constraint int_div(x,y,z);", env);
  deduce_and_test(pir, 1, {Itv(0, 1), Itv(0, 1), Itv(0, 1)}, {Itv(0, 1), Itv(1, 1), Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(x, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(1, 1), Itv(1, 1), Itv(0, 1)}, {Itv(1, 1), Itv(1, 1), Itv(1, 1)}, true);
}

TEST(PIRTest, IntTDiv0y2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: y;\
    constraint int_tdiv(y,2,0);", env);
  deduce_and_test(pir, 1, {Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(1, 1)}, true);
}

TEST(PIRTest, IntFDiv0y2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: y;\
    constraint int_fdiv(y,2,0);", env);
  deduce_and_test(pir, 1, {Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(1, 1)}, true);
}

TEST(PIRTest, IntEDiv0y2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: y;\
    constraint int_ediv(y,2,0);", env);
  deduce_and_test(pir, 1, {Itv(0, 1)}, false);
  interpret_must_succeed<IKind::TELL>("constraint int_eq(y, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv(1, 1)}, true);
}

TEST(PIRTest, IntCDiv0y2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 0..1: y;\
    constraint int_cdiv(y,2,0);", env);
  deduce_and_test(pir, 1, {Itv(0, 1)}, {Itv(0, 0)}, true);
}

TEST(PIRTest, IntEDiv1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 2..10: x;\
    var -25..25: y;\
    var -2..3: z;\
    constraint int_ediv(y,z,x);", env);
  deduce_and_test(pir, 1, {Itv(2, 10), Itv(-25, 25), Itv(-2, 3)}, {Itv(2, 10), Itv(-20, 25), Itv(-2, 3)}, false);
}

TEST(PIRTest, IntCDiv1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 2..10: x;\
    var -25..25: y;\
    var -2..3: z;\
    constraint int_cdiv(y,z,x);", env);
  deduce_and_test(pir, 1, {Itv(2, 10), Itv(-25, 25), Itv(-2, 3)}, {Itv(2, 10), Itv(-20, 25), Itv(-2, 3)}, false);
}

TEST(PIRTest, IntTDiv1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 2..10: x;\
    var -25..25: y;\
    var -2..3: z;\
    constraint int_tdiv(y,z,x);", env);
  deduce_and_test(pir, 1, {Itv(2, 10), Itv(-25, 25), Itv(-2, 3)}, {Itv(2, 10), Itv(-21, 25), Itv(-2, 3)}, false);
}

TEST(PIRTest, IntFDiv1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var 2..10: x;\
    var -25..25: y;\
    var -2..3: z;\
    constraint int_fdiv(y,z,x);", env);
  deduce_and_test(pir, 1, {Itv(2, 10), Itv(-25, 25), Itv(-2, 3)}, {Itv(2, 10), Itv(-21, 25), Itv(-2, 3)}, false);
}

TEST(PIRTest, IntAbs1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var -15..5: x;\
    var -10..10: y;\
    constraint int_abs(x, y);", env);
  deduce_and_test(pir, 3, {Itv(-15, 5), Itv(-10, 10)}, {Itv(-10, 5), Itv(0, 10)}, false);
}

TEST(PIRTest, InfiniteDomain1) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var int: x; \
    var bool: b; \
    constraint int_eq(b, int_le(x,5));", env);
  deduce_and_test(pir, 1, {Itv::top(), Itv(0,1)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(b, 1);", pir, env);
  deduce_and_test(pir, 1, {Itv::top(), Itv(1,1)}, {Itv(Itv::lb_type::top(), 5), Itv(1,1)}, true);
}

TEST(PIRTest, InfiniteDomain2) {
  VarEnv<standard_allocator> env;
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("\
    var int: x; \
    var bool: b; \
    constraint int_eq(b, int_le(x,5));", env);
  deduce_and_test(pir, 1, {Itv::top(), Itv(0,1)}, false);

  interpret_must_succeed<IKind::TELL>("constraint int_eq(b, 0);", pir, env);
  deduce_and_test(pir, 1, {Itv::top(), Itv(0,0)}, {Itv(6, Itv::ub_type::top()), Itv(0,0)}, true);
}

namespace {
  template <PIRLang PL>
  using LPIR = PIR<IStore, standard_allocator, PL>;

  /** A PIR with the constraints `X = Y <op> Z` for each `op`, over the variables `X`, `Y` and `Z` of domains `x`, `y` and `z`. */
  IPIR pir_of(const std::vector<PIROp>& ops, Itv x, Itv y, Itv z) {
    auto store = battery::allocate_shared<IStore, standard_allocator>(standard_allocator{}, 3);
    store->embed(0, x);
    store->embed(1, y);
    store->embed(2, z);
    IPIR pir(store);
    typename IPIR::template tell_type<standard_allocator> tell;
    for(PIROp op : ops) {
      bytecode_type bytecode;
      bytecode.op = op;
      bytecode.x = 0;
      bytecode.y = 1;
      bytecode.z = 2;
      tell.bytecodes.push_back(bytecode);
    }
    pir.deduce(tell);
    return pir;
  }

  /** All the intervals in [l, u], and an empty one. */
  std::vector<Itv> intervals_in(int l, int u) {
    std::vector<Itv> res;
    res.push_back(Itv(u, l - 1));
    for(int i = l; i <= u; ++i) {
      for(int j = i; j <= u; ++j) {
        res.push_back(Itv(i, j));
      }
    }
    return res;
  }

  /** Propagating and asking the constraint of `pir` must give the same results in the language `PL` and in `PIRLang::FULL`. */
  template <PIRLang PL>
  bool same_as_full(const IPIR& pir) {
    EXPECT_TRUE(pir.smallest_language() <= PL);
    AbstractDeps<standard_allocator> deps_full(standard_allocator{});
    AbstractDeps<standard_allocator> deps_lang(standard_allocator{});
    IPIR full(pir, deps_full);
    LPIR<PL> lang(pir, deps_lang);
    if(full.num_deductions() != lang.num_deductions()) { return false; }
    // Two iterations: the first one narrows the domains, on which the second one is applied.
    for(int iter = 0; iter < 2; ++iter) {
      if(full.is_bot() != lang.is_bot()) { return false; }
      if(!full.is_bot() && full.ask(0) != lang.ask(0)) { return false; }
      if(full.deduce(0) != lang.deduce(0)) { return false; }
      if(full.is_bot() != lang.is_bot()) { return false; }
      for(int i = 0; !full.is_bot() && i < 3; ++i) {
        if(full[i] != lang[i]) { return false; }
      }
    }
    return true;
  }
}

/** On a non-negative divisor, the truncated division of the language `CP` is as precise as the general one. */
TEST(PIRLangTest, CPTruncatedDivision) {
  int checked = 0;
  for(Itv z : intervals_in(0, 4)) {
    for(Itv y : intervals_in(-6, 6)) {
      for(Itv x : intervals_in(-4, 4)) {
        ASSERT_TRUE(same_as_full<PIRLang::CP>(pir_of({PIROp::ZTDIV}, x, y, z)))
          << std::format("x=[{},{}] y=[{},{}] z=[{},{}]", x.lb().load(), x.ub().load(), y.lb().load(), y.ub().load(), z.lb().load(), z.ub().load());
        ++checked;
      }
    }
  }
  EXPECT_EQ(checked, 16 * 92 * 46);
  // Infinite bounds.
  for(Itv z : {Itv(0, Itv::ub_type::top()), Itv(1, Itv::ub_type::top()), Itv(0, 3)}) {
    for(Itv y : {Itv::top(), Itv(-7, Itv::ub_type::top()), Itv(Itv::lb_type::top(), 7), Itv(-7, 7)}) {
      for(Itv x : {Itv::top(), Itv(2, Itv::ub_type::top()), Itv(Itv::lb_type::top(), -2), Itv(-2, 3)}) {
        EXPECT_TRUE(same_as_full<PIRLang::CP>(pir_of({PIROp::ZTDIV}, x, y, z)));
      }
    }
  }
}

TEST(PIRLangTest, SameWithoutDivision) {
  for(PIROp op : {PIROp::ZADD, PIROp::ZMUL, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZEQ, PIROp::ZLEQ}) {
    for(Itv z : intervals_in(-2, 2)) {
      for(Itv y : intervals_in(-2, 2)) {
        for(Itv x : intervals_in(-3, 3)) {
          IPIR pir = pir_of({op}, x, y, z);
          if(op != PIROp::ZMUL) { ASSERT_TRUE(same_as_full<PIRLang::NODIV_NOMOD_NOMUL>(pir)); }
          ASSERT_TRUE(same_as_full<PIRLang::NODIV_NOMOD>(pir));
          ASSERT_TRUE(same_as_full<PIRLang::CP>(pir));
        }
      }
    }
  }
}

TEST(PIRLangTest, SmallestLanguage) {
  Itv xy(-10, 10);
  auto lang = [&](const std::vector<PIROp>& ops, Itv z) { return pir_of(ops, xy, xy, z).smallest_language(); };
  EXPECT_EQ(lang({}, xy), PIRLang::NODIV_NOMOD_NOMUL);
  EXPECT_EQ(lang({PIROp::ZADD, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZEQ, PIROp::ZLEQ}, xy), PIRLang::NODIV_NOMOD_NOMUL);
  EXPECT_EQ(lang({PIROp::ZMUL}, xy), PIRLang::NODIV_NOMOD);
  // The order of the operators does not matter.
  EXPECT_EQ(lang({PIROp::ZMUL, PIROp::ZTDIV}, Itv(1, 5)), PIRLang::CP);
  EXPECT_EQ(lang({PIROp::ZTDIV, PIROp::ZMUL}, Itv(1, 5)), PIRLang::CP);
  EXPECT_EQ(lang({PIROp::ZADD, PIROp::ZMUL, PIROp::ZMIN, PIROp::ZMAX, PIROp::ZEQ, PIROp::ZLEQ}, xy), PIRLang::NODIV_NOMOD);
  EXPECT_EQ(lang({PIROp::ZTDIV}, Itv(0, 5)), PIRLang::CP);
  EXPECT_EQ(lang({PIROp::ZTDIV}, Itv(1, 5)), PIRLang::CP);
  EXPECT_EQ(lang({PIROp::ZTDIV}, Itv(1, Itv::ub_type::top())), PIRLang::CP);
  EXPECT_EQ(lang({PIROp::ZTDIV}, Itv(-1, 5)), PIRLang::FULL);
  EXPECT_EQ(lang({PIROp::ZTDIV}, Itv(-5, -1)), PIRLang::FULL);
  EXPECT_EQ(lang({PIROp::ZTDIV}, Itv::top()), PIRLang::FULL);
  for(PIROp op : {PIROp::ZFDIV, PIROp::ZCDIV, PIROp::ZEDIV}) {
    EXPECT_EQ(lang({op}, Itv(1, 5)), PIRLang::FULL);
    EXPECT_EQ(lang({PIROp::ZADD, PIROp::ZTDIV, op}, Itv(1, 5)), PIRLang::FULL);
  }
}
