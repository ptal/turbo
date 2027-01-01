// Copyright 2026 Ching-Yao Tang

#include <gtest/gtest.h>
#include "abstract_testing.hpp"

#include "battery/vector.hpp"
#include "battery/shared_ptr.hpp"

#include "lala/vstore.hpp"
#include "lala/zinterval.hpp"
#include "lala/pir.hpp"

using namespace lala;
using namespace battery;

using Itv = ZInterval<int>;
using IStore = VStore<Itv, standard_allocator>;
using IPIR = PIR<IStore>;

const AType sty = 0;
const AType pty = 1;

// All tests use a single constraint `x = y + z` over three variables declared in the order x, y, z.

TEST(DeduceMask, XOnly) {  // y=[1,1] z=[2,2] x=[0,10] -> only x narrows
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 0); constraint int_le(x, 10);\
    constraint int_ge(y, 1); constraint int_le(y, 1);\
    constraint int_ge(z, 2); constraint int_le(z, 2);\
    constraint int_plus(y, z, x);");
  ASSERT_EQ(pir.num_deductions(), 1);
  int mask = pir.deduce(pir.load_deduce(0));
  EXPECT_EQ(mask, 0b100);
  EXPECT_EQ(pir[0], Itv(3, 3));
}

TEST(DeduceMask, YOnly) {  // x=[5,5] z=[2,2] y=[0,10] -> only y narrows
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 5); constraint int_le(x, 5);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_ge(z, 2); constraint int_le(z, 2);\
    constraint int_plus(y, z, x);");
  ASSERT_EQ(pir.num_deductions(), 1);
  int mask = pir.deduce(pir.load_deduce(0));
  EXPECT_EQ(mask, 0b010);
  EXPECT_EQ(pir[1], Itv(3, 3));
}

TEST(DeduceMask, ZOnly) {  // x=[5,5] y=[2,2] z=[0,10] -> only z narrows
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 5); constraint int_le(x, 5);\
    constraint int_ge(y, 2); constraint int_le(y, 2);\
    constraint int_ge(z, 0); constraint int_le(z, 10);\
    constraint int_plus(y, z, x);");
  ASSERT_EQ(pir.num_deductions(), 1);
  int mask = pir.deduce(pir.load_deduce(0));
  EXPECT_EQ(mask, 0b001);
  EXPECT_EQ(pir[2], Itv(3, 3));
}

TEST(DeduceMask, NoChange) {  // already at a fixpoint -> mask 0
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y; var int: z;\
    constraint int_ge(x, 5); constraint int_le(x, 5);\
    constraint int_ge(y, 2); constraint int_le(y, 2);\
    constraint int_ge(z, 3); constraint int_le(z, 3);\
    constraint int_plus(y, z, x);");
  ASSERT_EQ(pir.num_deductions(), 1);
  int mask = pir.deduce(pir.load_deduce(0));
  EXPECT_EQ(mask, 0);
}

TEST(DeduceMask, Aliasing) {
  // x = y + y, with y the same variable in both operand positions. Whichever embed
  // reports the change, the bit set must map back to y's vid, so the union of the
  // activated vids is the same either way.
  IPIR pir = create_and_interpret_and_tell<IPIR, true>("var int: x; var int: y;\
    constraint int_ge(x, 4); constraint int_le(x, 4);\
    constraint int_ge(y, 0); constraint int_le(y, 10);\
    constraint int_plus(y, y, x);");
  ASSERT_EQ(pir.num_deductions(), 1);
  auto bc = pir.load_deduce(0);
  EXPECT_EQ(bc.y, bc.z);
  int mask = pir.deduce(bc);
  EXPECT_NE(mask & 0b011, 0);
}
