// Copyright 2026 Ching-Yao Tang
//
// Multi-threaded CPU solver, selected with -arch cpu3.
//
// The depth-first search and the branch-and-bound loop are written directly against VStore and
// PIR: this file owns the decision stack, the node counting and the backtracking, and drives the
// abstract domains only through propagation, domain access and snapshot/restore of the store.
// Propagation is change-driven: a worklist re-runs only the constraints whose variables changed,
// and the search seeds it from the branching decisions themselves instead of recording which
// domains a backtrack touched.
// It is also the architecture a CPU-only build can run: the other entry point compiles to a stub
// that refuses to solve without a CUDA compiler (barebones_dive_and_solve.hpp:1073-1077).
//
// The problem is carved into 2^d independent subproblems (-sub d, or derived from the number of
// workers), each reached by diving d branching decisions down from the root, and a worker claims
// the next unsolved one from a shared counter. That is the same static decomposition the GPU
// solver performs, which is what makes the two comparable. d == 0 is a decomposition into one
// subproblem: the plain sequential search.
//
// -p N runs N search threads over that decomposition, the same flag that asks the GPU solver for
// N blocks. The main thread is worker 0 and the other N-1 are std::threads; there are far more
// subproblems than workers, which is what balances an irregular tree. Workers coordinate through
// a handful of atomics, a table of num_workers claim words -- written under `claim_lock`, read
// lock-free -- and a lock on stdout. There are therefore TWO mutexes in SharedProgress, and the
// rule that keeps them safe is that they are never held together in either direction: nothing
// prints inside `claim_lock`, and nothing claims inside `print_lock` (spec C9, recorded on
// `claim_lock` below). The search loop itself is unaware of how many workers there are.
//
// Solver state is split by write ownership:
// SharedProblem is built once and then read only,
// SharedProgress is the little that every search thread writes: behind atomics, except
//   `current_idx`, which is plain memory serialised by `claim_lock` -- that is precisely what
//   makes slot retirement exact (spec C4),
// Worker holds everything one search thread mutates,
// WorkerSlot owns the abstract domains and the allocator instances behind one Worker,
// so the search loop is shared by every thread without a single write being shared.
//
// Properties worth knowing before changing anything here. Each is true today and breaks when the
// thing named changes. The FIRST is a guarantee this file keeps; the two after it are deviations
// the caller has to live with. The spec is authoritative wherever this summary and it disagree:
// the invariants quoted in the first bullet are a convenience copy, not their definition.
// - On a satisfaction problem num_solutions counts DISTINCT solutions at every -p, -sub and -n:
//   no solution is counted twice, with the one named exception at the end of this bullet, so a run
//   that reaches the end of the search reports min(-n, the number of solutions) and -a reports
//   them all. What makes that true is that a settled subtree is reported by exactly one worker.
//   When a dive reaches a leaf ABOVE its subproblem root -- a node propagation has failed, or one
//   with nothing left to branch on, so either of dive_to_subproblem's two leaf exits -- the
//   remaining r bits of an index name branches that do not exist, so the whole index range
//   [L, L + 2^r) names that one single node.
//   The dive calls SharedProgress::claim_settled for the range, only the claimer reports it, and a
//   worker whose own index is already inside a live claim does not dive at all (eps_driver
//   section B1). Spec 5.3 states nine invariants, C1 to C9; three of them are quoted here
//   because they are the ones an edit to this file is likeliest to break, and each names what
//   breaks it: C2, two claims are disjoint or identical and never nested, so the report test is
//   exact equality of the packed (L, r) word and never interval containment; C6, the table holds
//   nothing but true facts and settledness never expires, so the lock-free is_claimed read before
//   a dive is sound in one direction only -- a claim it misses costs one wasted dive, a claim it
//   sees is real -- which is why (L, r) stays in ONE atomic word, a torn read being the one way
//   to forge a claim and skip a live subproblem; C4, index handout and current_idx publication
//   share one claim_lock critical section, which is what makes slot retirement exact.
//   The only route back to a duplicate report is the full-table fallback, which reports rather
//   than discards -- a duplicate is the old behaviour, a lost solution would be new -- and
//   cpu3_claim_overflow counts it: C5 proves num_workers slots always suffice, and the gates
//   require that counter to be 0. On an OPTIMIZATION problem num_solutions is a different
//   quantity in the first place, and order-dependent for a reason of its own: it counts the
//   improving solutions walked through on the way to the optimum, and which improving solutions a
//   run walks through depends on how good the shared bound was when it got there. -n does not
//   bound it there -- record_solution's shared counter sits in the satisfaction branch, so
//   count_solution is never called at all.
// - `exhaustive`, and therefore the final separator, is in principle order-dependent: close_leaf
//   clears it on the unbounded-objective and infinite-element paths, and whether a worker ever
//   enters such a subtree depends on how good the shared bound was when it got there. Soundness is
//   unaffected -- the optimum is never wrong, only the claim that it was proven. The trigger to
//   watch for is a test row that has an objective AND a non-exhaustive subtree that pruning
//   sometimes cuts away.
// - -cutnodes is a PER-WORKER budget, so -p N may explore up to N times the nodes asked for.

#ifndef TURBO_CPU_SOLVING_HPP
#define TURBO_CPU_SOLVING_HPP

#include <atomic>
#include <cassert>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common_solving.hpp"
#include "light_branch.hpp"
#include "search_strategy.hpp"

namespace cpu3 {

using CPT      = CP<Itv>;
using IStore   = typename CPT::IStore;
using IProp    = typename CPT::IProp;
using LIStore  = typename CPT::LIStore;
using BasicAlloc = typename CPT::basic_allocator_type;
using PropAlloc  = typename IProp::allocator_type;    // the bytecodes, shared by every worker
using StoreAlloc = typename IStore::allocator_type;   // store.snapshot() returns snapshot_type<StoreAlloc>
using value_t  = typename Itv::value_type;
using LB2      = typename Itv::lb_type::basic_type;   // lower-bound lattice LB: meet = max
using UB2      = typename Itv::ub_type::basic_type;   // upper-bound lattice UB: meet = min
using StrategiesType = SearchStrategies<BasicAlloc>;

/** The number of dive levels: 2^result subproblems. Derived from the RAW or_nodes
 *  (0 means 0), so a flagless run yields 0 and reproduces the sequential behaviour. */
inline int derive_subproblems_power(int explicit_power, size_t or_nodes, size_t factor) {
  // subproblems_power is an int and is used as a shift count: 1 << 31 and beyond is undefined
  // behaviour. This validates user input, so it reports on stderr.
  constexpr int max_power = 30;
  int p = explicit_power;
  if(p < 0) {
    p = 0;
    const size_t wanted = factor * or_nodes;
    while((size_t{1} << p) < wanted) {
      ++p;
      if(p > max_power) { break; }
    }
  }
  if(p > max_power) {
    fprintf(stderr, "%% ERROR: subproblems_power %d exceeds the maximum of %d.\n", p, max_power);
    exit(EXIT_FAILURE);
  }
  return p;
}

/** How many search threads to run: or_nodes, with 0 (no `-p` at all) meaning one, and an
 *  out-of-range value refused.
 *  Like derive_subproblems_power above this validates user input, so it reports on stderr. */
inline size_t validated_num_workers(size_t or_nodes) {
  // A worker is not a cheap object: WorkerSlot clones the store and the PIR shell for each one,
  // and every worker but the first is an OS thread. An absurd `-p` is therefore not merely slow,
  // it fails, so a value that cannot have been meant is turned into a diagnostic naming the flag
  // instead of a failure deep inside the allocation of the slots. It is refused here, and not
  // before anything at all, because the caller has by then already built `cp` and run
  // preprocess(): the model and the abstract domain are one allocation each, they do not depend
  // on `-p`, and they are what makes this message land after the parser's own diagnostics rather
  // than in the middle of them.
  //
  // What the cap does NOT do is guarantee that a request below it can be served. It bounds the
  // NUMBER ASKED FOR, not the machine's willingness to supply it: std::thread's constructor
  // throws std::system_error whenever the OS refuses another thread, which a `ulimit -u` or a
  // cgroup pids limit can do at any count, and an allocation for a slot can throw too. That is
  // handled where it happens, by the spawn loop in cpu_solve3, which joins what it already
  // started before letting the exception out.
  //
  // The limit is deliberately far above any machine this solver runs on -- the largest cluster
  // node available has 128 cores -- so that deliberate oversubscription stays available and only
  // values that cannot have been meant are refused.
  constexpr size_t max_workers = 1024;
  if(or_nodes > max_workers) {
    fprintf(stderr, "%% ERROR: -p %zu exceeds the maximum of %zu search threads.\n",
            or_nodes, max_workers);
    exit(EXIT_FAILURE);
  }
  return battery::max(size_t{1}, or_nodes);
}

/** Which child the path for subproblem k takes at this dive level. */
inline size_t branch_index(size_t k, int remaining_depth) {
  return (k & (size_t{1} << remaining_depth)) >> remaining_depth;
}

/** The first subproblem index outside the subtree k is in. */
inline size_t skip_target(size_t k, int remaining_depth) {
  return ((k >> remaining_depth) + 1) << remaining_depth;
}

/** The first subproblem index INSIDE the subtree k is in: the `L` of the claim that a dive leaf
 *  there makes. With skip_target it brackets the range [L, T) that one leaf settles, and every
 *  index in that range spells the same path down to it, so every dive stopping there computes the
 *  same pair (spec C1). */
inline size_t subtree_base(size_t k, int remaining_depth) {
  return (k >> remaining_depth) << remaining_depth;
}

/** Built once, then frozen. A multi-threaded variant keeps one instance shared by all search threads. */
struct SharedProblem {
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): variable vid -> the constraints that depend on it.
  battery::vector<int> csr;            // at most 3 * C ints (operand de-duplication below)
  battery::vector<int> csr_offset;     // V + 1 ints; csr_offset[v]..csr_offset[v+1] are v's constraints

  const StrategiesType& strategies;
  // Where a cursor starts, which is a different question when diving to a subproblem than when
  // searching below one. -eps_var_order makes push_eps_strategy insert a strategy at index 0
  // with an empty variable list (search_strategy.hpp:153-161), and an empty list means "every
  // variable", so that strategy imposes its own order on the whole tree in place of the search
  // annotations the model declared. It exists to carve the problem into subproblems: the dive is
  // the one part of the search that wants it, and everything below a subproblem root is the part
  // that must skip it.
  int   dive_first_strategy;           // always 0: the dive branches on the EPS strategy, if any
  int   solve_first_strategy;          // has_eps_strategy ? 1 : 0
  // = cp.minimize_obj_var.vid(); -1 means a satisfaction problem. The sentinel is the same
  // convention AVar already uses: AVar::vid() returns -1 for an untyped variable
  // (logic/ast.hpp:69-71), which is how a missing objective is encoded upstream. Holding a vid
  // rather than an AVar also matches VStore::project, which takes an `int`.
  int   obj_vid;

  /** `iprop` is read to build the reverse index and to count the constraints, and deliberately
   *  not kept: a PIR shell belongs to one search thread, because PIR::deduce_mask mutates that
   *  thread's store through `sub` (see Worker::iprop). */
  SharedProblem(const IProp& iprop, int num_vars, const StrategiesType& strategies,
                bool has_eps_strategy, int obj_vid)
   : num_vars(num_vars)
   , num_constraints(iprop.num_deductions())
   , csr()
   , csr_offset(num_vars + 1, 0)
   , strategies(strategies)
   , dive_first_strategy(0)
   , solve_first_strategy(has_eps_strategy ? 1 : 0)
   , obj_vid(obj_vid)
  {
    // A constraint x = y op z depends on at most three distinct variables.
    // Standard CSR build: count, prefix-sum, scatter.
    auto for_each_dep = [&](int c, auto f) {
      auto bc = iprop.load_deduce(c);
      int vx = bc.x, vy = bc.y, vz = bc.z;
      f(vx);
      if(vy != vx) { f(vy); }
      if(vz != vx && vz != vy) { f(vz); }
    };
    // step 1: count the number of constraints depending on each variable x.
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ ++csr_offset[v + 1]; });
    }
    // step 2: prefix sum -> CSR row offsets.
    for(int v = 0; v < num_vars; ++v) {
      csr_offset[v + 1] += csr_offset[v];
    }
    // step3: setup csr[i], scatter constraint ids into csr vector.
    csr.resize(csr_offset[num_vars]);
    battery::vector<int> cursor(csr_offset);
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ csr[cursor[v]++] = c; });
    }
  }

  // Copy and move construction are disabled. WorklistQueue binds const references straight
  // into this object's csr and csr_offset vectors; moving or copying a SharedProblem would
  // leave a live WorklistQueue pointing at a vector that has been emptied or left behind,
  // silently turning into zero constraints instead of a crash. Pass SharedProblem by
  // reference, never by value.
  SharedProblem(const SharedProblem&) = delete;
  SharedProblem(SharedProblem&&) = delete;
};

/** Mutable state shared by every search thread. The bound and the subproblem counter are a
 *  pruning accelerator and an index allocator, never the source of truth: the answer still
 *  comes from each worker's own `best_bound` plus the final reduction over the workers.
 *
 *  `lala::UB` with `battery::atomic_memory` is deliberately not reused here, even though the
 *  GPU's grid-wide state is built that way. `atomic_memory` offers only load, store and
 *  exchange (`cuda-battery/include/battery/memory.hpp:146`), so `UB::meet`
 *  (`lala-interval/include/lala/ub.hpp:99-105`) is a read-modify-write that is not atomic and
 *  drops a better bound whenever two threads overlap in it. The GPU can afford that because
 *  its shared bound is declared to be an approximation
 *  (`barebones_dive_and_solve.hpp:418-420`); with at most a few dozen CPU threads a
 *  compare-and-swap loop costs nothing measurable and needs no such argument. */
struct SharedProgress {
  /** No bound has been published yet. This is the underlying value of `Itv::ub_type::top()`
   *  (`ub.hpp:40`: `top() == inf()`), so comparing against it means the same thing as the
   *  `is_top()` test the GPU applies to its own shared bound. */
  static constexpr value_t no_bound = Itv::ub_type::top().load();

  std::atomic<value_t> global_best_bound;
  std::atomic<size_t>  next_subproblem;
  std::atomic<bool>    stop;             // the only cooperative termination signal
  std::atomic<size_t>  solutions_found;  // satisfaction problems only: the -n limit is global

  /** stdout is the one resource the search cannot partition, so every line a worker prints --
   *  intermediate solutions, the branching trace, the warnings, the timeout notice -- goes
   *  through here. The GPU does the same with `grid_data->print_lock`
   *  (barebones_dive_and_solve.hpp:656-658).
   *
   *  `alignas` is not cosmetic: the four atomics above fit in a single 64-byte cache line, and
   *  a std::mutex laid out right behind them would land in that same line, so taking the lock
   *  to print one solution would invalidate the line that `stop` is polled on at every node of
   *  every other worker. Giving the lock a line of its own keeps that line clean. The atomics
   *  are deliberately left together: the two polled per node (`stop` and `global_best_bound`)
   *  are loads, and the two written (`next_subproblem`, `solutions_found`) are written once per
   *  subproblem and once per solution, not once per node. */
  alignas(64) std::mutex print_lock;

  // ---- Settled-subtree claims (spec 5.1-5.3) -------------------------------------------------
  // They sit after `print_lock`, never among the atomics above: those share the line that `stop`
  // and `global_best_bound` are polled on at every node, and nothing here may dirty it.

  /** The slot scans below need it, and it is the size of both tables. A table of one slot per
   *  worker, not one entry per subproblem, because -sub goes up to 30 and 2^30 entries would
   *  be unaffordable. */
  const size_t num_workers;

  /** "Subtree [L, L + 2^r) is settled, and its reporter has been chosen." NO_CLAIM marks a free
   *  slot; it cannot collide with a real claim because r == 0 never produces one (that dive
   *  reached the subproblem root and settles nobody), so a packed word is never 0.
   *
   *  `(L, r)` is packed into ONE word because `is_claimed` reads without the lock: with two
   *  fields a reader could see L from one claim and r from another, a forged interval, and a
   *  forged interval is the one way `is_claimed` could make a worker skip a subproblem that has
   *  solutions of its own. A single 64-bit atomic load cannot be torn. */
  std::unique_ptr<std::atomic<uint64_t>[]> claims;

  /** The subproblem index each worker is on or has just taken. Deliberately NOT atomic: it is
   *  read and written only under `claim_lock`, and that is exactly what makes retirement exact
   *  (spec C4) -- taking an index and publishing it are one step with respect to every
   *  `claim_settled`, so a claim is never judged unoccupied while a worker is moving into it. */
  std::unique_ptr<size_t[]> current_idx;

  /** Serialises index handout, claim insertion and slot retirement. Lock order (spec C9): never
   *  held while `print_lock` is taken, so `close_leaf`, which prints, never runs inside it.
   *  `raise_next_subproblem` is a lock-free CAS loop and takes no lock, so calling it while
   *  holding this one is not lock nesting. */
  std::mutex claim_lock;

  /** Statistics, printed at the end of `cpu_solve3`. Neither is read by the search. */
  std::atomic<size_t> claims_lost;      // claim_settled returned false: someone else reports
  std::atomic<size_t> dives_skipped;    // a dive not taken because its index was already claimed
  /** No slot was free or retirable. The caller is still told `true`: reporting twice is the
   *  behaviour before this table existed, losing a solution would be a new defect. */
  std::atomic<size_t> claim_overflow;

  /** `next_subproblem` starts at `num_workers` because worker `i` begins on subproblem `i`,
   *  as on the GPU (`barebones_dive_and_solve.hpp:157` `subproblem_idx = blockIdx.x` and
   *  `:445` `next_subproblem(num_blocks)`). */
  explicit SharedProgress(size_t num_workers)
   : global_best_bound(no_bound)
   , next_subproblem(num_workers)
   , stop(false)
   , solutions_found(0)
   , num_workers(num_workers)
   , claims(new std::atomic<uint64_t>[num_workers])
   , current_idx(new size_t[num_workers])
   , claims_lost(0)
   , dives_skipped(0)
   , claim_overflow(0)
  {
    for(size_t i = 0; i < num_workers; ++i) {
      claims[i].store(NO_CLAIM, std::memory_order_relaxed);
      // Worker i starts on subproblem i, as WorkerSlot's `worker.subproblem_idx = idx` says.
      current_idx[i] = i;
    }
  }

  /** Tighten the shared bound. \return true if this call improved it. */
  bool publish_bound(value_t v) {
    value_t current = global_best_bound.load();
    // A failed compare_exchange_weak refreshes `current` with what is actually stored, so the
    // loop re-tests whether `v` still improves on the bound another thread installed. The
    // default sequentially consistent ordering is kept: this runs once per improving
    // solution, never once per node.
    while(v < current) {
      if(global_best_bound.compare_exchange_weak(current, v)) { return true; }
    }
    return false;
  }

  /** Raise the counter to at least `target`. */
  void raise_next_subproblem(size_t target) {
    size_t current = next_subproblem.load();
    while(current < target) {
      if(next_subproblem.compare_exchange_weak(current, target)) { return; }
    }
  }

  /** Free-slot sentinel of `claims`. See there for why no real claim packs to 0. */
  static constexpr uint64_t NO_CLAIM = 0;

  /** -sub is capped at 30, so L fits in 30 bits and r in 5; the low 8 bits hold r. */
  static uint64_t pack_claim(size_t L, int r) {
    return (uint64_t(L) << 8) | uint64_t(r);
  }

  /** Decode a non-NO_CLAIM word into the half-open interval [L, T) of subproblem indices. */
  static void unpack_claim(uint64_t word, size_t& L, size_t& T) {
    L = size_t(word >> 8);
    T = L + (size_t{1} << (word & 0xff));
  }

  /** \return the index to solve, or >= num_subproblems when the queue is drained.
   *
   *  Handing the index out and recording it in `current_idx` happen under one hold of
   *  `claim_lock` (spec C4): were the record written afterwards, a `claim_settled` could run in
   *  between, find no worker inside a claim this worker is about to enter, and retire it. */
  size_t take_next_subproblem(size_t worker_id) {
    std::lock_guard<std::mutex> guard(claim_lock);
    const size_t k = next_subproblem.fetch_add(1);
    current_idx[worker_id] = k;
    return k;
  }

  /** Test-only: park worker `worker_id` on index `k` without running a search, since
   *  `current_idx` is private to `claim_lock`. */
  void current_idx_for_test(size_t worker_id, size_t k) {
    std::lock_guard<std::mutex> guard(claim_lock);
    current_idx[worker_id] = k;
  }

  /** Try to become the reporter of the settled subtree [L, L + 2^r), r >= 1.
   *
   *  \return true if the caller is the reporter (it must report the subtree's one solution),
   *  false if an identical claim already exists (someone else reports). Either way
   *  `next_subproblem` is raised past the subtree, so no later `take_next_subproblem` hands out
   *  an index inside it. When the table has no usable slot the answer is still true and
   *  `claim_overflow` counts it: duplicate reports are what happened before this table, a lost
   *  solution would be new.
   *
   *  A slot is reusable when it is free or retirable, i.e. no worker's current index lies in
   *  its interval: such a claim can no longer be needed to stop anyone, which is why forgetting
   *  it is legal (spec C6). The scan is exact only because `current_idx` is read under the same
   *  lock that `take_next_subproblem` writes it under. */
  bool claim_settled(size_t L, int r) {
    // r == 0 would pack, for L == 0, to NO_CLAIM: the scan below would then match a FREE slot
    // and answer "someone else reports" for a subtree nobody claimed -- a lost solution.
    //
    // Both guards are deliberate, and in this order. The assert is the loud one, but it is
    // compiled out under NDEBUG, which is how every gate and every release build runs -- so in
    // Release it cannot prevent anything. The early return is what does, and it answers the way
    // the full-table fallback below answers: make the caller the reporter, because a duplicate
    // report is the behaviour before this table existed and a lost solution would be new. The
    // branch is unreachable today (both call sites sit inside `while(remaining_depth > 0)`); it
    // exists so that hoisting a claim out of that loop is a duplicate and never a silent loss.
    // Asserting FIRST keeps the Debug diagnostic alive: were the return placed above it, the
    // assert would be dead code and such a hoist would go unnoticed in every build.
    assert(r >= 1);
    if(r <= 0) { return true; }
    const uint64_t word = pack_claim(L, r);
    std::lock_guard<std::mutex> guard(claim_lock);
    for(size_t i = 0; i < num_workers; ++i) {
      if(claims[i].load(std::memory_order_relaxed) == word) {
        return false;
      }
    }
    for(size_t i = 0; i < num_workers; ++i) {
      const uint64_t old = claims[i].load(std::memory_order_relaxed);
      if(old != NO_CLAIM) {
        size_t oL, oT;
        unpack_claim(old, oL, oT);
        bool occupied = false;
        for(size_t w = 0; w < num_workers; ++w) {
          if(current_idx[w] >= oL && current_idx[w] < oT) { occupied = true; break; }
        }
        if(occupied) { continue; }
      }
      claims[i].store(word, std::memory_order_relaxed);
      raise_next_subproblem(L + (size_t{1} << r));
      return true;
    }
    claim_overflow.fetch_add(1, std::memory_order_relaxed);
    raise_next_subproblem(L + (size_t{1} << r));
    return true;
  }

  /** Is subproblem index `k` inside a live claim? Lock-free: a stale or missed answer only means
   *  a dive that could have been skipped is made, never a subproblem skipped wrongly, because
   *  each word is read whole (see `claims`). */
  bool is_claimed(size_t k) const {
    for(size_t i = 0; i < num_workers; ++i) {
      const uint64_t word = claims[i].load(std::memory_order_relaxed);
      if(word == NO_CLAIM) { continue; }
      size_t L, T;
      unpack_claim(word, L, T);
      if(k >= L && k < T) { return true; }
    }
    return false;
  }

  /** Claim a place for one solution, where `limit` is `config.stop_after_n_solutions` and 0 means
   *  "enumerate everything" (`-a`). Only `limit` places exist, so the counter stops there and the
   *  calls that arrive afterwards are told their solution is not part of the answer.
   *
   *  Every place goes to a DISTINCT solution leaf, so what the cap bounds is the number of
   *  solutions and not the number of reports, however many workers are searching: a leaf that
   *  several of them reach is reported by its one claimer, and the claim is made before
   *  record_solution reaches this function (dive_to_subproblem, and the file header's first
   *  bullet). The one exception is the exception everywhere else: when `claims` has no usable slot,
   *  `claim_settled` answers true to everybody rather than lose a solution, and then two workers
   *  CAN each take a place for the same leaf. `cpu3_claim_overflow` counts exactly that, C5 proves
   *  it cannot happen with `num_workers` slots, and the gates require it to be 0 -- so a non-zero
   *  value there is what invalidates the paragraph above.
   *
   *  \return the place this solution was given, counting from 1, or 0 when the limit had already
   *  been reached and this solution is not part of the answer. A caller stops the search when the
   *  place it got IS the limit, which exactly one call can be, and discards its solution on 0.
   *  Returning the place rather than a flag is what keeps the two outcomes apart: they were once
   *  both `false`, and telling them apart needed a second, non-atomic read of the counter that
   *  could see a peer's increment and make a worker throw away a solution it had already been
   *  given a place for. With `limit` 0 there is no limit to reach, so every call gets a place and
   *  0 is never returned. */
  size_t count_solution(size_t limit) {
    if(limit == 0) {
      return solutions_found.fetch_add(1) + 1;
    }
    size_t current = solutions_found.load();
    while(current < limit) {
      if(solutions_found.compare_exchange_weak(current, current + 1)) {
        return current + 1;
      }
    }
    return 0;
  }
};

/** Per-worker propagation queue. The CSR lives in SharedProblem; this only binds const
 *  references to it, so every worker gets an independent queue over one shared
 *  dependency graph. */
class WorklistQueue {
  const battery::vector<int>& csr;
  const battery::vector<int>& csr_offset;
  battery::vector<int>  queue;      // ring FIFO, capacity = max(C, 1)
  battery::vector<char> in_queue;   // de-duplication flags
  int head, tail, count, cap, nconsts;

public:
  explicit WorklistQueue(const SharedProblem& P)
   : csr(P.csr), csr_offset(P.csr_offset)
   , queue(P.num_constraints > 0 ? P.num_constraints : 1)
   , in_queue(P.num_constraints, (char)0)
   , head(0), tail(0), count(0)
   , cap(P.num_constraints > 0 ? P.num_constraints : 1)
   , nconsts(P.num_constraints)
  {}

  void push(int c) {
    if(!in_queue[c]) {
      in_queue[c] = 1;
      queue[tail] = c;
      tail = (tail + 1) % cap; ++count;
    }
  }
  int pop() {
    int c = queue[head];
    head = (head + 1) % cap;
    in_queue[c] = 0;
    --count;
    return c;
  }
  /** Enqueue every constraint that depends on variable `vid`. */
  void activate(int vid) {
    for(int k = csr_offset[vid]; k < csr_offset[vid + 1]; ++k) {
      push(csr[k]);
    }
  }
  void activate_all() {
    for(int c = 0; c < nconsts; ++c) {
      push(c);
    }
  }
  void reset() { while(count > 0) { pop(); } }
  bool empty() const  { return count == 0; }

  /** Drain the queue to a fixpoint. run(c) executes constraint c and must call activate()
   *  for every variable it changed. must_stop() allows an early exit (e.g. the store became
   *  bot), which can leave stale entries behind -- the caller clears them with reset() when
   *  backtracking. \return the number of pops. */
  template <class Run, class Stop>
  int fixpoint(const Run& run, const Stop& must_stop) {
    int iterations = 0;
    while(!empty() && !must_stop()) {
      run(pop());
      ++iterations;
    }
    return iterations;
  }
};

/** Search state owned by a single thread: one instance per thread, and nothing in it is shared
 *  with another. The domains it points at, and the allocators they were built with, are owned
 *  by the WorkerSlot below. */
struct Worker {
  // Domain state
  IStore& store;
  // Not const: PIR::deduce_mask mutates the store through `sub` (pir.hpp:340 is non-const).
  // One shell per search thread, each pointing at that thread's own store, while the bytecodes
  // stay shared through battery::root_ptr (the sharing path of PIR::init_bytecodes,
  // pir.hpp:174-187).
  IProp& iprop;
  // The root of the WHOLE problem, after it has been propagated to a fixpoint: the state a
  // worker goes back to before diving to its next subproblem, so that every subproblem is
  // carved out of the same tree. root_snapshot below is the other, lower level -- the root of
  // the subproblem currently being searched. Both have to be propagation fixpoints, for the
  // reason spelled out there.
  // PLACEHOLDER VALUE at construction, assigned by eps_driver before the first dive and never
  // again: unlike root_snapshot below, it describes the same node for the whole run.
  IStore::snapshot_type<StoreAlloc> problem_root_snapshot;
  // The type must be snapshot_type<StoreAlloc>: VStore::snapshot(alloc) returns
  // snapshot_type<decltype(alloc)>, and we pass store.get_allocator() (= StoreAlloc),
  // not BasicAlloc.
  //
  // STALE VALUE outside the subproblem currently being searched. The constructor below takes
  // this snapshot immediately, before the root node has been propagated, so until the first
  // subproblem it holds the unpropagated domains rather than any real root; from the second
  // subproblem onwards it holds the PREVIOUS subproblem's root, which is a fixpoint but of the
  // wrong subtree. The snapshot that belongs to the subproblem under way is taken in
  // solve_subproblem, at most once per subproblem, at the iteration where W.depth == 0, right
  // after that iteration's fixpoint and before the first branch is pushed. It has to be taken
  // there and not earlier: every later backtrack restores this snapshot without re-running any
  // propagator, which is sound only if the snapshot is itself already a propagation
  // fixpoint -- an unpropagated snapshot would let backtracking silently restore a domain
  // some propagator never got the chance to narrow.
  // It is not taken at all when the subproblem root is already bot after that first fixpoint,
  // and then whichever of the two stale values is in here is never read: the search loop breaks
  // on that same iteration (depth == 0, is_leaf), so no backtrack runs. What makes that safe is
  // the break, not the content of this field -- a reader must not conclude that the field is
  // harmless to read.
  IStore::snapshot_type<StoreAlloc> root_snapshot;
  // The cursor values to restore on backtracking, captured together with root_snapshot. They
  // are not the strategy's initial position: a subproblem root is reached by a dive, and its
  // cursor is wherever that dive and the EPS-strategy adjustment after it left off.
  int root_strategy;
  int root_next_var;

  // Search state
  battery::vector<LightBranch<Itv>> decisions;
  int depth;
  int current_strategy;
  int next_unassigned_var;
  // This worker's slot in SharedProgress::current_idx, which take_next_subproblem fills in.
  const size_t id;
  // The subproblem this worker is on. Worker i starts on subproblem i, which is why
  // SharedProgress::next_subproblem starts just past the last worker.
  size_t subproblem_idx;

  // Propagation state
  WorklistQueue wl;

  // Branch-and-bound state
  bool    has_best;
  value_t best_bound;
  LIStore& best_store;

  // Statistics (owned by the worker so that several workers can run without sharing counters)
  Statistics<BasicAlloc> stats;

  Worker(const SharedProblem& P, IStore& store, IProp& iprop, LIStore& best_store, size_t id)
   : store(store)
   , iprop(iprop)
   , problem_root_snapshot(store.snapshot(store.get_allocator()))
   , root_snapshot(store.snapshot(store.get_allocator()))
   , root_strategy(P.solve_first_strategy), root_next_var(0)
   , decisions(64)
   , depth(0)
   , current_strategy(P.dive_first_strategy), next_unassigned_var(0)
   , id(id)
   , subproblem_idx(0)
   , wl(P)
   , has_best(false), best_bound(0)
   , best_store(best_store)
   , stats()
  {}
};

/** One worker and everything behind it: the abstract domains it searches, the allocator
 *  instances those domains were built with, and the Worker holding its decision stack, its
 *  snapshots and its statistics. One slot per search thread, all of them built on the main
 *  thread BEFORE any thread starts, which is what keeps every allocation and every reference
 *  count below out of the parallel phase.
 *
 *  The allocator instances are freshly default-constructed per slot, and that is a correctness
 *  requirement rather than tidiness. CP<Itv> is parameterized by `battery::statistics_allocator`
 *  (common_solving.hpp:834-838), whose control block keeps its reference count next to its three
 *  counters in plain `size_t` fields (cuda-battery/include/battery/allocator.hpp:376-425). A
 *  worker allocates through its store's allocator on every subproblem it takes -- VStore::snapshot
 *  returns a vector that holds a copy of the allocator, so taking one and dropping it is a
 *  `counter++` / `counter--` pair -- so one control block shared by N threads is a torn reference
 *  count, and then a freed control block still in use. Splitting them costs nothing that matters:
 *  the sharing worth having is the propagator bytecodes, and PIR decides that on the allocator
 *  TYPE (`std::is_same_v<allocator_type, Alloc2>`, lala-pc/include/lala/pir.hpp:177-187) and not
 *  on the instance, while the allocators' own statistics are never printed on this path.
 *
 *  `deps` is one per slot for the same kind of reason: AbstractDeps caches what it has already
 *  copied, and guarantees that "A same object is always copied to the same type"
 *  (lala-core/include/lala/abstract_deps.hpp:31), so a single deps reused across slots would hand
 *  every worker the SAME store rather than one each. It is built with sharing enabled, which is
 *  what lets PIR::init_bytecodes hand out the root's bytecodes instead of copying the whole
 *  program once per worker; the store next to them is cloned either way.
 *
 *  Worker 0 gets a clone like everyone else instead of searching `cp`'s own store: the clone is
 *  value-identical (VStore copies its data array and its bot flag, PIR shares the bytecodes), and
 *  a uniform set of slots is what lets the final reduction over the workers have no special case.
 *  `cp.store` and `cp.iprop` are then read only, and `cp.best` is written once, at the end, by
 *  extract_best_store. */
struct WorkerSlot {
  // Declaration order is construction order, and it matters twice: `deps` has to exist before
  // the domains it clones, and the domains before the Worker that binds references to them.
  BasicAlloc  basic_alloc;
  PropAlloc   prop_alloc;
  StoreAlloc  store_alloc;
  AbstractDeps<BasicAlloc, PropAlloc, StoreAlloc> deps;
  abstract_ptr<IStore>  store;
  abstract_ptr<IProp>   iprop;
  abstract_ptr<LIStore> best_store;
  Worker worker;

  /** \param idx the subproblem this worker starts on; worker i starts on subproblem i, which is
   *  why SharedProgress::next_subproblem starts just past the last worker. */
  WorkerSlot(const SharedProblem& P, const CPT& cp, size_t idx)
   : basic_alloc(), prop_alloc(), store_alloc()
   , deps(true, basic_alloc, prop_alloc, store_alloc)
   // Both clones go through the SAME deps, and that is what makes the store this slot searches
   // and the store `iprop` deduces through one object rather than two: PIR's copy constructor
   // clones its own sub-domain through the deps it is handed, which finds the store already
   // registered there and hands back that one. The change-driven fixpoint depends on it --
   // fixpoint_step narrows the store through `iprop` and the search reads it back through
   // `store` -- and two stores would leave the search reading domains nothing ever narrowed.
   , store(deps.clone<IStore>(cp.store))
   , iprop(deps.clone<IProp>(cp.iprop))
   // `best` is a store of its own upstream and stays one here: a worker keeps the best solution
   // IT found, and the reduction after the join decides whose is the answer.
   , best_store(battery::allocate_shared<LIStore, BasicAlloc>(basic_alloc, *cp.best, basic_alloc))
   , worker(P, *store, *iprop, *best_store, idx)
  {
    worker.subproblem_idx = idx;
  }

  // The slots are held by pointer and never copied: a copy would duplicate the reference counts
  // of the allocators and leave the Worker's references pointing into the original slot.
  WorkerSlot(const WorkerSlot&) = delete;
  WorkerSlot(WorkerSlot&&) = delete;
};

/** Whether this worker must leave the tree now, because the wall clock has run past `-t`, or a
 *  signal arrived, or some other worker has already asked everyone to stop. This is the only
 *  place any of the three loops below decides to stop, and all three call it at every node.
 *
 *  Every worker polls its own clock; there is no nominated checker, and there must not be one. A
 *  worker leaves the driver loop as soon as the shared counter hands it an index past the last
 *  subproblem, which routinely happens while its peers are still deep inside long ones. A single
 *  nominated checker would therefore stop evaluating the timeout at an arbitrary point in the
 *  run, and `-t` would be silently unenforced from there on -- the run hangs instead of failing.
 *
 *  Polling `stop` at every node is equally load-bearing on the other side: SharedProgress::
 *  count_solution gives no place to a worker that arrives after the `-n` limit was reached, so
 *  every solution such a worker goes on to find is discarded. Without this check it would keep
 *  searching a tree whose answers can no longer be used.
 *
 *  Nothing here touches `cp.stats`, which is why `must_quit` and `check_timeout`
 *  (common_solving.hpp:79-103) are not reused: both of them write it through CP::prune, and with
 *  several workers that is one Statistics object written from every thread at once. A worker
 *  records the interruption in its OWN `stats.exhaustive` instead, and Statistics::meet ANDs
 *  those together (statistics.hpp:188) once the workers are folded back in after the join.
 *  \return true if this worker must stop. */
inline bool worker_must_stop(Worker& W, SharedProgress& G, const CPT& cp,
                             const std::chrono::steady_clock::time_point& start) {
  if(G.stop.load(std::memory_order_relaxed)) {
    // Every reason that raises `stop` is a reason part of the tree was left unexplored, so a
    // worker leaving on it has not been exhaustive either.
    W.stats.exhaustive = false;
    return true;
  }
  bool timed_out = false;
  if(cp.config.timeout_ms != 0) {
    const int64_t elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start).count();
    timed_out = elapsed_ms >= static_cast<int64_t>(cp.config.timeout_ms);
  }
  if(!timed_out && !static_cast<bool>(got_signal)) {
    return false;
  }
  W.stats.exhaustive = false;
  // Raising the flag and learning whether this worker is the one that raised it, in one step, so
  // that the line a timed-out CPU run has always printed is printed exactly once however many
  // workers notice the deadline at the same instant. Both gate scripts read that line to tell a
  // timed-out run from a behavioural difference.
  const bool already_stopped = G.stop.exchange(true);
  if(timed_out && !already_stopped && cp.config.verbose_solving) {
    std::lock_guard<std::mutex> printing(G.print_lock);
    printf("%% CPU: Timeout reached.\n");
  }
  return true;
}

/** Run the queued constraints, and every constraint a narrowed variable re-triggers, until the
 *  queue is empty or the store is bot. The early exit on bot can leave entries behind, which the
 *  caller clears with WorklistQueue::reset before restoring the store.
 *  \return the number of propagator calls, i.e. this node's share of `fixpoint_iterations`. */
inline int fixpoint_step(Worker& W) {
  auto run = [&](int c) {
    auto bc  = W.iprop.load_deduce(c);
    int mask = W.iprop.deduce_mask(bc);
    if(mask & 0b100) { W.wl.activate(bc.x); }
    if(mask & 0b010) { W.wl.activate(bc.y); }
    if(mask & 0b001) { W.wl.activate(bc.z); }
  };
  return W.wl.fixpoint(run, [&]{ return W.store.is_bot(); });
}

/** How many variables a strategy covers.
 *  An empty `vars` is the existing convention meaning "this strategy applies to every
 *  variable in the store". */
inline int strategy_size(const SharedProblem& P, int s) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? P.num_vars : static_cast<int>(vars.size());
}

/** The variable number (vid) itself for "the (s, i)-th variable". Index semantics match dom_at.
 *  Division of labour: dom_at is for "comparing" during a scan; var_at is for
 *  "recording the decision / embedding" once a variable has been chosen.
 *  Declared first because dom_at is defined as a one-line composition of it: the two cannot
 *  disagree about which variable (s, i) denotes. */
inline int var_at(const SharedProblem& P, int s, int i) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? i : vars[i].vid();
}

/** The **dom**ain (interval) of "the (s, i)-th variable".
 *  Naming: dom = domain; at = located at position (strategy s, index i) -- not a depth,
 *  not a point in time.
 *  Index i carries two different meanings:
 *    - vars is non-empty -> i indexes that strategy's own variable list; the store position
 *      is vars[i].vid()
 *    - vars is empty -> by convention "applies to every variable"; i is directly the store's
 *      variable number
 *  Implemented as store[var_at(s, i)], so the two functions always agree on the variable. */
inline const Itv& dom_at(const SharedProblem& P, const Worker& W, int s, int i) {
  return W.store[var_at(P, s, i)];
}

/** The three conditions under which we may branch on this variable.
 *  This is the strict form (both sides must be bounded), not SplitStrategy's "only check
 *  the side the value order needs": the weaker check does not block non-termination --
 *  x in [0, +inf) with indomain_min would produce x=0/x>0 -> x=1/x>1 -> ... an infinite
 *  descent. */
inline bool is_splittable(const Itv& dom) {
  return dom.lb().load() != dom.ub().load()
      && !dom.lb().is_top() && !dom.ub().is_top();
}

/** Advance the cursor to the first unassigned (non-singleton) variable.
 *
 *  INVARIANT: a cursor may only advance because of a PERMANENT property.
 *    - singleton is permanent: a domain only narrows as the search descends, so a singleton
 *      never turns back into an interval. Advancing past it is safe.
 *    - unbounded is TEMPORARY: propagation may give the variable finite bounds later.
 *      Advancing past it would permanently abandon that variable on this path.
 *  Violating this loses solutions silently. Two known violations exist: one mixes
 *  "non-singleton" and "both bounds finite" into a single guard and then advances the cursor
 *  to the selected index (barebones_dive_and_solve.hpp:256, :300, :315); the other advances
 *  the strategy cursor because "this strategy currently has nothing splittable", which is
 *  equally temporary. The correct behaviour is SplitStrategy::move_to_next_unassigned_var
 *  (split_strategy.hpp:218-232).
 *
 *  Deliberately NOT named ..._branching: the cursor tracks the boundary of the assigned
 *  prefix, not the variable we will branch on. They differ for two independent reasons:
 *  (a) the variable it stops at may be unbounded and therefore unsplittable;
 *  (b) FIRST_FAIL and friends pick some other variable in [cursor, n).
 */
inline void move_cursor_to_next_unassigned(const SharedProblem& P, Worker& W) {
  while(W.current_strategy < static_cast<int>(P.strategies.size())) {
    int n = strategy_size(P, W.current_strategy);
    while(W.next_unassigned_var < n) {
      const Itv& dom = dom_at(P, W, W.current_strategy, W.next_unassigned_var);
      if(dom.lb().load() != dom.ub().load()) {
        return;
      }   // non-singleton -> stop
      W.next_unassigned_var++;
    }
    // Every variable in this strategy is a singleton -- only then move to the next one.
    // Resetting to 0 is not going backwards -- the index space just changed underneath it.
    W.current_strategy++;
    W.next_unassigned_var = 0;
  }
}

enum class SelectResult {
  SPLIT,
  ALL_ASSIGNED,
  NO_SPLITTABLE
};

/** A fold-left tournament: pick the variable in [from, n) with the best key, ties broken by
 *  the smallest index.
 *
 *  The key does two things at once:
 *    (1) extracts the value being compared (width / upper bound / lower bound)
 *    (2) encodes the comparison direction through its return type (UB2 or LB2) -- UB's
 *        meet is min, LB's meet is max.
 *  So all four variable orders share this one loop; only the lambda passed in differs.
 *
 *  The single line `best.meet(challenger)` both "updates the best value" and "answers
 *  whether to switch index": it only returns true on a STRICT improvement
 *  (ub.hpp:99-105 and lb.hpp:98-104 in lala-interval), so on a tie best_i is left unchanged -- tie-breaking is
 *  "smallest index", matching SplitStrategy. */
template <class KeyFn>
bool pick_best_by_key(const SharedProblem& P, const Worker& W, int s, int from,
                      KeyFn key, int& out)
{
  int n = strategy_size(P, s);
  int best_i = -1;
  decltype(key(std::declval<const Itv&>())) best;
  for(int i = from; i < n; ++i) {
    const Itv& dom = dom_at(P, W, s, i);
    if(!is_splittable(dom)) {
      continue;
    }
    if(best_i == -1) {
      best = key(dom);
      best_i = i;
    }
    else if(best.meet(key(dom))) {
      best_i = i;
    }
  }
  if(best_i == -1) { return false; }
  out = var_at(P, s, best_i);
  return true;
}

/** Starting from strategy s, index from, pick one splittable variable following that
 *  strategy's variable order.
 *  READ-ONLY: Worker is declared const, so the compiler guarantees this never touches the
 *  cursor. */
inline bool pick_by_order(const SharedProblem& P, const Worker& W, int s, int from, int& out) {
  const auto& strat = P.strategies[s];
  switch(strat.var_order) {
    // INPUT_ORDER / RANDOM want the "first" splittable variable, so they leave as soon as
    // one is found. RANDOM follows the same path because randomisation already happened
    // once, during preprocess, when shuffle_random_strategies shuffled vars
    // (search_strategy.hpp:165-178).
    case VariableOrder::INPUT_ORDER:
    case VariableOrder::RANDOM: {
      int n = strategy_size(P, s);
      for(int i = from; i < n; ++i) {
        if(is_splittable(dom_at(P, W, s, i))) {
          out = var_at(P, s, i);
          return true;
        }
      }
      return false;
    }
    case VariableOrder::FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2(dom.ub().load() - dom.lb().load()); }, out);
    case VariableOrder::ANTI_FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2(dom.ub().load() - dom.lb().load()); }, out);
    case VariableOrder::LARGEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2(dom.ub().load()); }, out);
    case VariableOrder::SMALLEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2(dom.lb().load()); }, out);
    default:
      assert(false);
      return false;
  }
}

/** Called once per node by the main loop's step III.
 *  (1) advances the cursor and is the only place that moves it FORWARD; the backtrack step
 *      in cpu_solve3 (step IV below) additionally resets it wholesale to the root position,
 *      which is conservative and can never skip a variable.
 *  (2) is a read-only scan that never touches either cursor, so when nothing splittable is
 *      found the next node re-scans from the same position -- propagation may have bounded
 *      the blocking variable by then. */
inline SelectResult select_branching_var(const SharedProblem& P, Worker& W,
                                  int& out, ValueOrder& vo)
{
  move_cursor_to_next_unassigned(P, W);
  if(W.current_strategy >= static_cast<int>(P.strategies.size())) {
    return SelectResult::ALL_ASSIGNED;
  }
  for(int s = W.current_strategy; s < static_cast<int>(P.strategies.size()); ++s) {
    int from = (s == W.current_strategy) ? W.next_unassigned_var : 0;
    if(pick_by_order(P, W, s, from, out)) {
      vo = P.strategies[s].val_order;
      return SelectResult::SPLIT;
    }
  }
  return SelectResult::NO_SPLITTABLE;
}

/** Push a branching decision onto the decisions stack.
 *  The four value-order formulas are transcribed to match barebones::push_decision
 *  (barebones_dive_and_solve.hpp:353-392), which is already proven equivalent to
 *  SplitStrategy::make_branch (split_strategy.hpp:265-298, dispatched from :429-437).
 *  On the path every node takes this is arithmetic and no heap allocation -- contrast
 *  SplitStrategy, which builds a TFormula and runs the formula interpreter twice per node. The
 *  decision stack grows by doubling, so a node at a new maximum depth also reallocates it; and
 *  `G` is here for the unsupported-value-order path alone, which takes the print lock and ends
 *  the process. Neither happens on the ordinary path, and neither may be assumed away. */
inline void push_decision(Worker& W, SharedProgress& G, int x, ValueOrder vo) {
  if(W.depth == static_cast<int>(W.decisions.size())) {
    W.decisions.resize(W.decisions.size() * 2);
  }
  auto& b = W.decisions[W.depth];
  b.var = x;
  b.current_idx = -1;

  const Itv& dom = W.store.project(x);
  value_t l = dom.lb().load(), u = dom.ub().load();
  assert(l != u);                               // guaranteed by is_splittable

  switch(vo) {
    case ValueOrder::MIN:
      b.children[0] = Itv(l);
      b.children[1] = Itv(l + value_t{1}, dom.ub());
      break;
    case ValueOrder::MAX:
      b.children[0] = Itv(u);
      b.children[1] = Itv(dom.lb(), u - value_t{1});
      break;
    case ValueOrder::SPLIT: {
      // Written as l+(u-l)/2 rather than (l+u)/2 to avoid overflow.
      // Identical to SplitStrategy's median().lb() = l + fdiv(u-l, 2), since u >= l implies
      // u-l >= 0.
      value_t mid = l + (u - l) / value_t{2};
      b.children[0] = Itv(dom.lb(), mid);
      b.children[1] = Itv(mid + value_t{1}, dom.ub());
      break;
    }
    case ValueOrder::REVERSE_SPLIT: {
      value_t mid = l + (u - l) / value_t{2};
      b.children[0] = Itv(mid + value_t{1}, dom.ub());
      b.children[1] = Itv(dom.lb(), mid);
      break;
    }
    default:
      // MEDIAN does not apply to the interval domain, and it IS reachable: `-eps_value_order
      // median` is an accepted value (search_strategy.hpp:93-95), push_eps_strategy then installs
      // that value order as strategy 0 (search_strategy.hpp:154-161), and strategy 0 is the one
      // the dive branches on (SharedProblem::dive_first_strategy). Measured with
      // `-eps_var_order input_order -eps_value_order median -sub 2`: this case fires. Only the
      // search BELOW a subproblem root skips strategy 0, so `-sub 0` never reaches it.
      // assert(false) alone compiles to nothing under NDEBUG, which is how release builds run.
      // Without a guard that still fires there, execution would fall through leaving
      // b.children[] holding whatever this decisions[] slot held from an earlier, unrelated
      // node, and that stale domain would get embedded as if it were this split's outcome: a
      // silently wrong answer rather than a crash. Fail loudly in every build instead.
      //
      // Being reachable is also why this is not a bare printf followed by an exit(). Every other
      // search thread is still running, so the message goes through the print lock like every
      // other line a worker prints, and the process ends with abort() rather than exit(): exit()
      // joins nothing and stops nothing, it runs the atexit handlers and destroys the objects
      // with static storage duration while those threads are still inside the tree reading `cp`
      // and their stores, which is a use-after-destroy race laid on top of the error being
      // reported. abort() skips all of it, at the price of not flushing stdout -- hence the
      // explicit fflush. One message per worker that reached this case before the first abort()
      // landed is possible, and is left alone: under the lock they are whole lines.
      assert(false);
      {
        std::lock_guard<std::mutex> printing(G.print_lock);
        printf("%% ERROR: push_decision received ValueOrder::MEDIAN, which the interval domain "
               "does not support.\n");
        fflush(stdout);
      }
      abort();
  }

  // ropes[k] answers "if child k turns out to be a leaf, what should W.depth become".
  // W.depth == k means k decisions have been made, i.e. we stand at tree depth k;
  // decisions[i] is the decision made at tree depth i and its children sit at depth i+1.
  // ropes[0]: the left child is done but the right one still needs exploring, and both sit
  //           at the same depth, hence depth+1.
  // ropes[1]: the right child being a leaf means this decision is exhausted, which is the
  //           same situation as "the parent's current subtree is exhausted" -- and the parent
  //           already answered that question when it was pushed, so we inherit its answer.
  //           This is valid because every ancestor's current_idx stays constant for as long
  //           as this node lives: a parent only advances its current_idx when we backtrack
  //           to it, and by then this node is dead.
  b.ropes[0] = W.depth + 1;
  b.ropes[1] = W.depth > 0
             ? W.decisions[W.depth - 1].ropes[W.decisions[W.depth - 1].current_idx]
             : -1;                              // the root decision is exhausted -> whole tree done
  ++W.depth;
}

/** Record one solution. \return true means the search should stop early
 *  (stop_after_n_solutions). Replaces the CP::on_solution_node() that Turbo 1.3 removed;
 *  the four steps below mirror what it did, with one difference in order: 1.2 printed and
 *  then incremented `stats.solutions`, whereas this increments and then prints. The output is
 *  identical: CP::print_solution(const BestStore&) (common_solving.hpp:804-805) calls
 *  solver_output.print_solution(env, best_store, *simplifier), which never references `stats`
 *  or `solutions`, and stats.print_mzn_separator() (statistics.hpp:390-392), whose whole body
 *  is printf("----------\n"). Neither can observe the counter, and the early-stop check does not
 *  read it either: the -n limit counts solutions across all the workers, so it is the shared
 *  counter that answers it.
 *
 *  Using lb(obj) is correct for both ways a leaf can turn out to be entirely a solution:
 *    - at ALL_ASSIGNED, obj is a singleton, so lb == ub
 *    - at a NO_SPLITTABLE rescue, every propagator is entailed, so the whole box is a
 *      solution and lb(obj) is the best value within it (the rescue branch of close_leaf
 *      takes this path) */
inline bool record_solution(const SharedProblem& P, Worker& W, SharedProgress& G, CPT& cp,
                            const std::chrono::steady_clock::time_point& start) {
  bool reached_limit = false;
  if(P.obj_vid >= 0) {
    value_t v = W.store.project(P.obj_vid).lb().load();
    if(W.has_best && v >= W.best_bound) { return false; }
    W.best_bound = v;
    W.has_best = true;
    // Publishing the bound is not applying it: it changes no input of a split, so it cannot
    // change how the problem is carved into subproblems, and without it a bound found here
    // would prune only this worker's own subtrees.
    G.publish_bound(v);
    W.stats.timers.update_timer(Timer::LATEST_BEST_OBJ_FOUND, start);
  }
  // Satisfaction only: an optimization run keeps going until the tree is exhausted, because
  // only exhaustion proves the optimum.
  else if(cp.config.stop_after_n_solutions != 0) {
    // The -n limit counts solutions over the whole run, so the shared counter decides -- and it
    // has to decide BEFORE this solution is reported anywhere. num_solutions is the sum over
    // the workers, so a worker that reports first and asks afterwards makes the total depend on
    // how many workers happened to be in here, instead of being exactly min(n, reported).
    //
    // The place the counter hands out is the whole answer, and nothing else may be consulted to
    // interpret it: a second look at `solutions_found` would see the places the peers took in the
    // meantime and read them as "the limit was already reached", throwing away a solution this
    // worker has a place for and has yet to report. That is how a -n 3 -p 3 run used to report
    // fewer solutions than it had counted.
    const size_t place = G.count_solution(cp.config.stop_after_n_solutions);
    if(place == 0) {
      // The limit was already reached elsewhere, so this solution is not part of the answer:
      // it is not counted, not printed and not stored. The search stops either way.
      W.stats.exhaustive = false;
      return true;
    }
    reached_limit = (place == cp.config.stop_after_n_solutions);
  }
  W.store.extract(W.best_store);      // vstore.hpp:373-378 -- copies the whole data array and marks it non-bot
  ++W.stats.solutions;
  if(cp.is_printing_intermediate_sol()) {
    // Only stdout needs protecting here, and the reason is narrower than "this is all reading".
    // CP::print_solution(const BestStore&) (common_solving.hpp:804-807) is NOT a const member and
    // it does reach `cp.stats`: besides solver_output.print_solution(env, best_store,
    // *simplifier) it calls stats.print_mzn_separator(). That one is const and its whole body is
    // printf("----------\n") (statistics.hpp:390-392), so nothing in `cp` is written -- but a
    // change to either function can make that false without touching a line here.
    std::lock_guard<std::mutex> printing(G.print_lock);
    cp.print_solution(W.best_store);
  }
  if(reached_limit) {
    // This solution is the last one the limit allows, so it is reported and then the whole run
    // ends -- including the subproblems nobody has taken yet.
    W.stats.exhaustive = false;
    G.stop.store(true);
    return true;
  }
  return false;
}

/** Whether every propagator is currently entailed. O(C).
 *  cpu_solve2 pays a strictly larger test at every node: SearchTree::is_extractable
 *  delegates to PIR::is_extractable (pir.hpp:399-409), an O(C) ask loop followed by
 *  VStore's O(V) singleton check. Here the O(C) scan runs only on the rescue path. */
inline bool all_entailed(const SharedProblem& P, const Worker& W) {
  for(int i = 0; i < P.num_constraints; ++i) {
    if(!W.iprop.ask(i)) { return false; }
  }
  return true;
}

/** Pin every non-singleton variable to a finite representative value.
 *  Only sound when every propagator is entailed: the constraints then hold over the whole
 *  remaining box, so any point inside it is a solution and one may be picked freely.
 *  The representative is the finite side of the domain -- lb when it is finite, otherwise
 *  ub, and 0 when the variable is free in both directions, which every such domain contains.
 *  Narrowing the store here is safe because the caller turns this node into a leaf, and the
 *  backtrack step restores the store from the root snapshot before anything else reads it. */
inline void materialize_free_vars(const SharedProblem& P, Worker& W) {
  for(int i = 0; i < P.num_vars; ++i) {
    const Itv& dom = W.store.project(i);
    if(dom.lb().load() == dom.ub().load()) { continue; }   // already a singleton
    value_t v = !dom.lb().is_top() ? dom.lb().load()
              : !dom.ub().is_top() ? dom.ub().load()
              : value_t{0};
    W.store.embed(i, Itv(v));                                // Interval(value_type) is [v, v]
  }
}

/** Close a node that will not be branched on: `r` is what select_branching_var answered, and it
 *  was not SPLIT. A failed store is not handled here -- the caller recognises that before it
 *  ever selects a variable.
 *  The dive and the search loop both go through this function, and they must: a dive that took
 *  every leaf for a failure would skip the whole range of subproblem indices below a leaf that
 *  is in fact a solution, and that solution would be gone without a trace.
 *  \return true if the search must stop early (stop_after_n_solutions). */
inline bool close_leaf(const SharedProblem& P, Worker& W, SharedProgress& G, CPT& cp,
                       SelectResult r,
                       const std::chrono::steady_clock::time_point& start) {
  if(r == SelectResult::ALL_ASSIGNED) {
    // Every variable is a singleton: this leaf is a solution.
    // No entailment check is needed to reach that conclusion, unlike the NO_SPLITTABLE
    // rescue below (see all_entailed) -- the argument is sound only because
    // propagators here are in TNF: every constraint is x = y <op> z, so at a
    // propagation fixpoint where x, y and z are all singletons, a constraint that
    // disagreed with the values it was given would already have emptied a domain and
    // driven the store to bot, rather than leaving it looking like a solution. This
    // shortcut would silently print a non-solution on a backend that is not fully
    // ternarized, or behind a propagator weaker than "meet the computed value".
    // It also relies on the LAST search strategy covering every variable: common_solving.hpp
    // calls push_default_strategy() unconditionally at the end of interpret(), and an empty
    // variable list means "all variables". If that ever becomes conditional, this branch
    // prints non-solutions with no error.
    return record_solution(P, W, G, cp, start);
  }
  // NO_SPLITTABLE: an unbounded variable blocks every remaining strategy.
  // This subtree gets abandoned rather than searched -- at best a single point is
  // reported in place of a whole box. Neither "all solutions enumerated" nor "optimum
  // proven" holds any more, so the result must not be reported as exhaustive.
  // Without this line the final separator claims =====UNSATISFIABLE===== for a
  // satisfiable instance, or ========== for an unproven optimum.
  W.stats.exhaustive = false;
  if(P.obj_vid >= 0 && W.store.project(P.obj_vid).lb().is_top()) {
    // This is an optimization problem (turbo normalizes maximization into a
    // minimization objective, so an infinite lower bound is the only case to check)
    // and the objective itself has no finite lower bound within this box: there is no
    // best point to single out here. Materializing one anyway would pin the objective
    // to the only finite side available -- its current upper bound -- and report that
    // worst-within-the-box value as if it were a solution; the bound-tightening step
    // would then keep re-entering this same unbounded box under a strictly stronger
    // bound, without ever converging. Give up on this subtree instead of rescuing it.
    if(cp.config.verbose_solving >= 1) {
      std::lock_guard<std::mutex> printing(G.print_lock);
      printf("%% WARNING: objective has no finite lower bound, "
             "search is not exhaustive\n");
    }
  }
  else if(all_entailed(P, W)) {
    // Every propagator holds over the whole remaining box, so any point in it is a
    // solution. Pin the free variables to one such point so that what gets printed is
    // a concrete assignment rather than an unbounded interval: the printer emits
    // lb() per variable (solver_output.hpp:105, sort.hpp:92), which would otherwise
    // render an unbounded lower bound as the top symbol.
    materialize_free_vars(P, W);
    return record_solution(P, W, G, cp, start);
  }
  else if(cp.config.verbose_solving >= 1) {
    std::lock_guard<std::mutex> printing(G.print_lock);
    printf("%% WARNING: infinite element detected during branching, "
           "search is not exhaustive\n");
  }
  return false;
}

/** Dive from the problem root down to the root of subproblem `k`: a path of `d` branching
 *  decisions, read off `k`'s bits most significant first, 0 going left and 1 going right.
 *
 *  Each decision is applied to the store and then dropped, so the decision stack stays empty
 *  and the depth stays 0 the whole way down (barebones_dive_and_solve.hpp:696 does the same with
 *  `--block_data.depth`). That is what lets the search loop treat a subproblem root as an
 *  ordinary root: at depth 0 a fresh decision gets `ropes[1] == -1`, which the loop reads as
 *  "nothing left anywhere", and here it correctly means "nothing left in this subproblem".
 *  It also means the dive contributes nothing to peakDepth.
 *
 *  The objective bound is deliberately never applied while diving
 *  (barebones_dive_and_solve.hpp:752, "only if not diving"). Applying it would make the two
 *  children depend on the best value known at that instant, so two workers would cut the tree
 *  in different places and the subproblems would stop being a partition of it -- which loses
 *  solutions rather than merely slowing the search down. Publishing a bound found on the way
 *  down is a different act and does happen, in record_solution.
 *
 *  The property that ban protects is that THE DIVE IS DETERMINISTIC: every worker, diving to the
 *  same k, must reach the same node, or the 2^d subproblems are not one partition and the skip
 *  arithmetic settles indices nobody searched. It holds today for three reasons together, and
 *  anything that breaks one of them breaks the partition. Every worker starts the dive from an
 *  identical store -- problem_root_snapshot is a clone of the same cp.store brought to a fixpoint
 *  by the same activate_all queue. Every branching choice is then a function of that store alone:
 *  select_branching_var and push_decision read the store, the strategies (read only) and nothing
 *  shared. And no objective bound is ever applied in between, which is the ban above. The dive's
 *  propagation reaches the same fixpoint as the search loop's even though the two seed the
 *  worklist differently -- activate_all on the way in against the decision-driven activate the
 *  search uses -- because a fixpoint is a fixpoint: re-running every propagator at one narrows
 *  nothing, it only costs iterations. Which is why the queues differ and the subproblem roots
 *  do not.
 *
 *  When a leaf cuts the dive short, the range [L, T) of indices it settles names ONE node: every
 *  index in the range spells the same path, so every worker holding one arrives there. The leaf
 *  is therefore reported, and accounted for, by whichever worker wins `claim_settled` for that
 *  range; the others reach the same node and must stay silent, or the one solution standing there
 *  is printed once per index (spec 5.1-5.3).
 *
 *  \param remaining_depth out: how many levels were left undived, so the caller knows how large
 *  a subtree a leaf stands for.
 *  \param i_claimed out: true if a leaf was reached AND this worker is its claimer, which is who
 *  accounts for the indices the leaf settles. False on every other way out, the normal arrival at
 *  the subproblem root included: that arrival settles nothing and claims nothing.
 *  \return false if the subproblem root was not reached, either because a leaf came first --
 *  and then every subproblem index below that leaf has been dealt with here -- or because the
 *  search must stop. The caller tells the two apart with SharedProgress::stop, as the GPU does
 *  with its own stop flag (barebones_dive_and_solve.hpp:716, :740). */
inline bool dive_to_subproblem(const SharedProblem& P, Worker& W, SharedProgress& G, CPT& cp,
                               size_t k, int d, int& remaining_depth, bool& i_claimed,
                               const std::chrono::steady_clock::time_point& start) {
  remaining_depth = d;
  i_claimed = false;
  // Both leaf exits below claim with `remaining_depth` as the spec's `r`, which is exact BECAUSE
  // the decrement happens after them, at the bottom of the loop: at a leaf the path has consumed
  // k's bits d-1 .. remaining_depth and no more. The claim also stays inside this loop, never
  // hoisted out of it: the loop condition is what guarantees r >= 1, and `claim_settled(L, 0)`
  // would answer "someone else reports" for a subtree nobody claimed, which loses a solution.
  while(remaining_depth > 0) {
    // A dive level is a node like any other, so the deadline is evaluated here too and not only
    // at the two ends of the dive: a decomposition deep enough to matter is thousands of dives
    // long, and the whole run would otherwise be able to overshoot `-t` by a whole dive.
    if(worker_must_stop(W, G, cp, start)) { return false; }

    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += fixpoint_step(W);
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    W.stats.nodes++;
    bool stop_now = (W.stats.nodes >= cp.config.stop_after_n_nodes);
    if(stop_now) {
      W.stats.exhaustive = false;
    }

    // The same four-way analysis the search loop performs, minus the branching. The node limit
    // is checked after it, not before, so that a node which is both a solution and the last one
    // allowed still gets recorded.
    if(W.store.is_bot()) {
      // A failed node is a leaf too, and the only worker allowed to count it is its claimer: the
      // peers holding the other indices of [L, T) walk down to this very node and would each add
      // the same failure again. The nodes already counted above are kept whoever wins -- a loser
      // really did walk them.
      i_claimed = G.claim_settled(subtree_base(k, remaining_depth), remaining_depth);
      if(i_claimed) { W.stats.fails++; }
      else { G.claims_lost.fetch_add(1, std::memory_order_relaxed); }
      if(stop_now) { G.stop.store(true); }
      return false;
    }
    int x = -1;  ValueOrder vo;
    auto r = select_branching_var(P, W, x, vo);
    if(r != SelectResult::SPLIT) {
      // The claim decides who reports this leaf. A loser returns having touched nothing the
      // winner touches -- no close_leaf, so no solution printed, no `solutions` counted, no
      // `exhaustive` cleared -- because the winner has already done all of it for this same node.
      // Nothing may be inserted between a won claim and close_leaf (spec C8): a worker that won
      // and then left on a stop flag would take the solution with it, the peers having given up.
      // That the claim comes BEFORE record_solution -> count_solution is load-bearing too: the
      // other order would let a report that is about to be suppressed eat one of the `-n` places
      // first (spec 5.4).
      i_claimed = G.claim_settled(subtree_base(k, remaining_depth), remaining_depth);
      if(i_claimed) { stop_now |= close_leaf(P, W, G, cp, r, start); }
      else { G.claims_lost.fetch_add(1, std::memory_order_relaxed); }
      // Still unconditional: `stop_now` also carries this worker's node-budget verdict, which
      // the claim has nothing to do with.
      if(stop_now) { G.stop.store(true); }
      return false;
    }
    if(stop_now) {
      G.stop.store(true);
      return false;
    }

    push_decision(W, G, x, vo);
    --W.depth;                 // the dive records no decision
    --remaining_depth;
    const auto& b = W.decisions[W.depth];
    if(W.store.embed(b.var, b.children[branch_index(k, remaining_depth)])) {
      W.wl.activate(b.var);    // decision-driven activate: the branch the path commits to
    }
    W.stats.stop_timer(Timer::SEARCH, t);
  }
  return true;
}

/** Exhaustively search the subtree rooted at the worker's current store. */
inline void solve_subproblem(const SharedProblem& P, Worker& W, SharedProgress& G, CPT& cp,
                             const std::chrono::steady_clock::time_point& start) {
  // Repeatedly propagate to a fixpoint, pick a branching variable, and descend into a
  // child; when a leaf is reached (a full assignment, a failed store, or nothing left to
  // branch on), backtrack to the next unexplored sibling by restoring the root snapshot and
  // replaying the decisions still on the path, until the whole tree has been explored.
  while(true) {
    if(worker_must_stop(W, G, cp, start)) {
      break;
    }

    // -- I. Apply the current best bound --
    // Two tightenings, the shared bound first and this worker's own second, as on the GPU
    // (barebones_dive_and_solve.hpp:758-763). With a single worker the two are the same value:
    // record_solution publishes every bound it installs locally. With several, a worker that is
    // still deep inside a subproblem prunes with whatever its peers have proven meanwhile,
    // while its own bound stays the one that decides which stores are worth keeping.
    // Each embed call doubles as its if-condition: it is itself the act of applying the
    // bound, and its return value decides whether to activate.
    // On a left branch the bound was already inherited from the parent -> embed returns
    // false -> no activate (skips propagation that would find nothing new).
    // After a backtrack, restore widens obj back to its root value -> embed returns true ->
    // activate -> the bound's consequences get re-propagated.
    // This replaces SearchTree::deduce_root's approach of folding the bound into the root
    // and re-taking an unpropagated snapshot of it -- and is why root_snapshot here is
    // always a fixpoint.
    if(P.obj_vid >= 0) {
      bool tightened = false;
      value_t shared_bound = G.global_best_bound.load();
      if(shared_bound != SharedProgress::no_bound) {
        if(W.store.embed(P.obj_vid,
             Itv(Itv::lb_type::top(), Itv::ub_type(shared_bound - cpu3::value_t{1})))) {
          tightened = true;
        }
      }
      if(W.has_best) {
        if(W.store.embed(P.obj_vid,
             Itv(Itv::lb_type::top(), Itv::ub_type(W.best_bound - cpu3::value_t{1})))) {
          tightened = true;
        }
      }
      if(tightened) {
        W.wl.activate(P.obj_vid);   // bound-driven activate: re-propagate the strengthened objective
      }
    }

    // -- II. Propagate to a fixpoint --
    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += fixpoint_step(W);
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    // -- III. Analyze the node, then branch --
    // The four statements below are a local version of the CP::on_node() Turbo 1.3 removed.
    W.stats.nodes++;
    // W.depth is measured from the SUBPROBLEM root, because the dive leaves the stack empty and
    // the depth at 0. So the reported peakDepth is the deepest subtree below a subproblem root,
    // which understates the depth of the real search tree by up to `d`: at -sub d it is the true
    // peak minus the dive. The field is one of the six Layer 1 compares, and -sub 0 is the only
    // setting at which it means what its name says.
    W.stats.depth_max = battery::max(W.stats.depth_max, W.depth);
    // The node limit is PER WORKER, here and at the three other places it is tested (the dive,
    // and the two end-of-subproblem tests in eps_driver): `nodes` is the worker's own counter, so
    // `-cutnodes K` with `-p N` bounds the run at N * K nodes rather than at K, and the reported
    // `nodes` -- the sum over the workers -- can be up to N times the number asked for. Making it
    // a single global limit would mean one more shared atomic read-modify-write at every node of
    // every worker, which is a cost on every run in exchange for a flag whose purpose is to cap
    // an experiment. The limit is left per-worker deliberately; what must not happen is a reader
    // assuming it is global.
    bool stop_now = (W.stats.nodes >= cp.config.stop_after_n_nodes);
    if(stop_now) {
      W.stats.exhaustive = false;
    }

    bool is_leaf;
    if(W.store.is_bot()) {
      W.stats.fails++;
      is_leaf = true;
    }
    else {
      if(W.depth == 0) {                    // exactly once: take the fixpoint snapshot
        W.root_snapshot = W.store.snapshot(W.store.get_allocator());
        W.root_strategy = W.current_strategy;
        W.root_next_var = W.next_unassigned_var;
      }
      int x = -1;  ValueOrder vo;
      auto r = cpu3::select_branching_var(P, W, x, vo);
      if(r == cpu3::SelectResult::SPLIT) {
        cpu3::push_decision(W, G, x, vo);
        auto& b = W.decisions[W.depth - 1];
        if(cp.config.verbose_solving >= 3) {
          std::lock_guard<std::mutex> printing(G.print_lock);
          const Itv& d0 = W.store.project(b.var);
          printf("%% D%d split v%d [%lld..%lld] -> L[%lld..%lld] R[%lld..%lld]\n",
            W.depth - 1, b.var,
            (long long)d0.lb().load(), (long long)d0.ub().load(),
            (long long)b.children[0].lb().load(), (long long)b.children[0].ub().load(),
            (long long)b.children[1].lb().load(), (long long)b.children[1].ub().load());
        }
        // decision-driven activate; fixpoint_step's own is the propagation-driven one
        if(W.store.embed(b.var, b.next())) {
          W.wl.activate(b.var);
        }
        is_leaf = false;
      }
      else {
        is_leaf = true;
        stop_now |= cpu3::close_leaf(P, W, G, cp, r, start);
      }
    }
    if(stop_now) { break; }

    // -- IV. Backtrack --
    if(is_leaf) {
      if(W.depth == 0) {
        break;
      } // the root is itself a leaf -- search complete
      auto& last = W.decisions[W.depth - 1];
      int next_depth = last.ropes[last.current_idx];
      if(next_depth == -1) {
        break;
      } // the whole tree has been searched
      W.depth = next_depth;

      W.wl.reset();                         // an is_bot early exit can leave stale entries behind
      // Restoring widens domains back to the root. Widened variables need no activation:
      // root_snapshot is a propagation fixpoint, so every constraint is already satisfied
      // there. Only the replayed decisions narrow anything, so only they are activated.
      W.store.restore(W.root_snapshot);
      W.current_strategy    = W.root_strategy;
      W.next_unassigned_var = W.root_next_var;

      // Ancestors use current() (read in place); the deepest level uses next() (advances
      // current_idx). These cannot be merged: using current() everywhere would re-apply the
      // left branch and loop forever, and using next() everywhere would advance the
      // ancestors' current_idx and corrupt the decision path.
      for(int i = 0; i < W.depth - 1; ++i) {
        if(W.store.embed(W.decisions[i].var, W.decisions[i].current())) {
          W.wl.activate(W.decisions[i].var);                // decision-driven activate: replaying an ancestor
        }
      }
      auto& b = W.decisions[W.depth - 1];
      if(W.store.embed(b.var, b.next())) {
        W.wl.activate(b.var);                               // decision-driven activate: the new sibling branch
      }
    }
    W.stats.stop_timer(Timer::SEARCH, t);
  }
}

/** Fold one worker's statistics into `cp.stats`. Call once per worker.
 *  Statistics::meet adds every timer, which is right for FIXPOINT and SEARCH (total CPU time
 *  over all workers) but wrong for OVERALL (it would become N times the wall-clock time) and
 *  for LATEST_BEST_OBJ_FOUND. A worker never writes OVERALL, so its slot stays 0 and the sum
 *  is unaffected; LATEST_BEST_OBJ_FOUND is replaced by the earliest time among
 *  the workers that found a solution (as barebones_dive_and_solve.hpp:1045 does). */
inline void merge_worker_stats(CPT& cp, Worker& W) {
  bool had_solution = cp.stats.solutions > 0;
  int64_t before = cp.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND);
  int64_t worker = W.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND);
  cp.stats.meet(W.stats);
  int64_t best = before;
  if(W.stats.solutions > 0 && (!had_solution || worker < before)) { best = worker; }
  cp.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND) = best;
}

/** Copy the answer into `cp.best`, which is where print_final_solution prints from and where
 *  print_mzn_objective reads the objective value (common_solving.hpp:814-826). Every worker kept
 *  the best solution IT found, so one of them has to be picked, and this is the reduction
 *  barebones_dive_and_solve.hpp:1041-1065 performs over its blocks:
 *    - satisfaction: the workers' solutions are interchangeable, so the first one that recorded
 *      any is the answer.
 *    - optimization: the smallest bound wins; on a tie the worker that got there first, which
 *      keeps `best_obj_time` and the solution it refers to describing the same event.
 *  A worker's `solutions` counter is the test for "has a solution to offer", not `has_best`:
 *  record_solution writes `best_store` and increments the counter together, while `has_best` is
 *  the bound and stays false the whole run on a satisfaction problem.
 *  Call once, after every thread has been joined. */
inline void extract_best_store(const SharedProblem& P, CPT& cp,
                               const std::vector<std::unique_ptr<WorkerSlot>>& workers) {
  const Worker* best = nullptr;
  for(const std::unique_ptr<WorkerSlot>& slot : workers) {
    const Worker& W = slot->worker;
    if(W.stats.solutions == 0) { continue; }
    if(P.obj_vid < 0) { best = &W; break; }
    if(best == nullptr
       || W.best_bound < best->best_bound
       || (W.best_bound == best->best_bound
           && W.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND)
                < best->stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND)))
    {
      best = &W;
    }
  }
  if(best != nullptr) {
    best->best_store.extract(*cp.best);
  }
}

/** Set the statistics that belong to the whole run. Call once, after every worker has been
 *  merged. */
inline void finalize_stats(CPT& cp, const std::chrono::steady_clock::time_point& start,
                           size_t num_workers, size_t num_subproblems) {
  cp.stats.timers.update_timer(Timer::OVERALL, start);
  cp.stats.num_blocks = static_cast<int>(num_workers);
  cp.stats.eps_num_subproblems = num_subproblems;
}

/** Run one worker to completion: dive to the subproblem it owns, search it, take the next one
 *  the shared counter hands out, until there is none left. The problem is split into
 *  `num_subproblems == 2^d` subproblems, far more than there are workers, which is how the work
 *  balances out over an irregular tree. `d == 0` is a split into one subproblem, i.e. the plain
 *  sequential search: the dive has no level to descend and the loop runs once.
 *
 *  The stages are the ones each GPU block runs, in the same order
 *  (barebones_dive_and_solve.hpp:618-899), and the letters below are that function's. */
inline void eps_driver(const SharedProblem& P, Worker& W, SharedProgress& G, CPT& cp,
                       size_t num_subproblems, int d,
                       const std::chrono::steady_clock::time_point& start) {
  // A. Propagate the problem root to a fixpoint and keep it: this is the state every dive
  //    restores before carving out its subproblem, and it has to be a fixpoint for the reason
  //    given at Worker::root_snapshot. No node is counted here -- the root node is counted
  //    where it always was, by the first level of the dive, or by the search loop when there is
  //    nothing to dive. `fixpoint_iterations` IS counted, and every worker runs this stage,
  //    including the surplus ones that find their starting index already past the end and leave
  //    the loop below without searching anything. So at -p N the reported
  //    `fixpoint_iterations` -- the sum over the workers -- contains N root propagations rather
  //    than one. Duplicated deliberately: it is what makes every worker's dive start from an
  //    identical store, which is the determinism the partition rests on (see
  //    dive_to_subproblem).
  W.wl.activate_all();
  auto root_timer = W.stats.start_timer_host();
  W.stats.fixpoint_iterations += fixpoint_step(W);
  W.stats.stop_timer(Timer::FIXPOINT, root_timer);
  W.problem_root_snapshot = W.store.snapshot(W.store.get_allocator());
  bool at_problem_root = true;

  // B. One pass per subproblem this worker gets.
  while(W.subproblem_idx < num_subproblems) {
    if(worker_must_stop(W, G, cp, start)) { break; }

    // B1. Drop an index whose subtree a peer has already settled and claimed the right to report.
    //     That claim is published by the peer's own dive, at either of dive_to_subproblem's two
    //     leaf exits -- the failed node and the leaf that cannot be split -- which is where the
    //     fact this test reads is established; section E below only accounts for the range a
    //     claim covers. Diving to a claimed index would re-derive a node already known to be
    //     closed, throw the result away and account nothing -- the claimer accounted the whole
    //     range [L, T) at once, so a dropped index needs no accounting of its own here either.
    //     The GPU has no counterpart to this because it has no claim table.
    //
    //     `is_claimed` is lock-free and may be stale, which is sound in one direction only (spec
    //     C6): the table holds nothing but true facts and settledness never expires, so a claim
    //     this read misses costs exactly one dive -- the behaviour before this skip existed --
    //     whereas a claim it does see is always a real one. Nothing other than an `is_claimed`
    //     answer may ever send a worker down this path: a subproblem skipped with no claim
    //     behind it is a silently lost solution.
    //
    //     The next index is taken HERE, not at section G, which `continue` never reaches: it
    //     re-tests the loop condition, so a bare `continue` would re-test the same index
    //     forever. `at_problem_root` is deliberately left unwritten -- this runs before section C,
    //     so the store has not moved and the flag still describes where it is: still true when
    //     section A left it at the root, already false once a dive has dirtied it.
    //
    //     The skip is TRACED, not silent. The trace below announces every subproblem a worker
    //     solves, so without a line here an index a worker was handed would simply vanish from
    //     a -v -v transcript -- and that transcript is the first thing anyone debugging a
    //     suspected lost solution reads, which is this file's anti-goal. Printing is safe here
    //     by C9: `is_claimed` takes no lock and `take_next_subproblem` has not run yet, so
    //     `print_lock` is taken outside every `claim_lock` critical section.
    if(G.is_claimed(W.subproblem_idx)) {
      G.dives_skipped.fetch_add(1, std::memory_order_relaxed);
      if(cp.config.verbose_solving >= 2) {
        std::lock_guard<std::mutex> printing(G.print_lock);
        printf("%% Worker skips subproblem num %" PRIu64 ": settled and claimed by a peer\n",
               static_cast<uint64_t>(W.subproblem_idx));
      }
      W.subproblem_idx = G.take_next_subproblem(W.id);
      continue;
    }

    if(cp.config.verbose_solving >= 2) {
      std::lock_guard<std::mutex> printing(G.print_lock);
      printf("%% Worker solves subproblem num %" PRIu64 "\n",
             static_cast<uint64_t>(W.subproblem_idx));
    }

    // C. Back to the problem root, which is where the dive reads the path from. Restoring is
    //    skipped on the first pass only because the store is already there: section A left it
    //    at the root and drained the queue.
    if(!at_problem_root) {
      W.wl.reset();                       // an is_bot early exit can leave stale entries behind
      W.store.restore(W.problem_root_snapshot);
      W.wl.activate_all();
    }
    at_problem_root = false;
    W.current_strategy    = P.dive_first_strategy;
    W.next_unassigned_var = 0;
    W.depth               = 0;            // the dive leaves the decision stack empty

    // D. Dive to the root of this subproblem.
    int remaining_depth = d;
    bool i_claimed = false;
    bool reached = dive_to_subproblem(P, W, G, cp, W.subproblem_idx, d, remaining_depth,
                                      i_claimed, start);
    if(G.stop.load(std::memory_order_relaxed)) { break; }

    if(!reached) {
      // E. Account for the subproblems that are no longer reachable. A leaf `remaining_depth`
      //    levels above the subproblem root settles the whole subtree below it, and therefore
      //    every subproblem index that shares the path taken so far: the range [L, T).
      //
      //    No raise here. `claim_settled` raised the counter past T while holding `claim_lock`,
      //    which is strictly stronger than raising from this point: no index inside [L, T) can
      //    be handed out after the claim, whereas a raise deferred to here leaves the counter
      //    dealing out indices of an already-settled subtree for the whole return trip.
      //
      //    Who accounts: the claimer, for the whole range at once, whether or not it happens to
      //    hold the leftmost index of it. Losers add nothing, which is the point -- the
      //    accounting now follows the same single-winner rule as the reporting, instead of a
      //    second, independent one. Two mechanisms for one job is what let this subtree be
      //    reported twice while being counted once. This is a deliberate divergence from the
      //    GPU, which raises here and accounts by the leftmost index
      //    (barebones_dive_and_solve.hpp:809-816): it has no claim table, so the leftmost index
      //    is the only single-winner rule available to it.
      //
      //    Why `eps_solved + eps_skipped == num_subproblems` then holds at EVERY worker count,
      //    which run_layer5.sh assertion (4) checks across its whole -p ladder:
      //    - Settled subtrees are pairwise disjoint. A dive stops at the SHALLOWEST leaf on its
      //      path, so a deeper leaf nested inside an already-settled subtree is never reached
      //      by any dive: two claims are either identical or disjoint (spec C2), never nested.
      //    - Each settled subtree is accounted exactly once. Claims are compared for exact
      //      (L, r) equality under `claim_lock`, and the bullet above is what makes equality
      //      the whole test -- no claim is ever nested in another, so there is no containment
      //      case to miss. The second dive to reach this leaf therefore loses, and only the
      //      first one pays.
      //    - A raise can never jump an index OUT of the subtree it settled. The claimer's own
      //      index k satisfies L <= k (k is in the subtree) and k < counter (the counter handed
      //      k out, and it only moves up), so the range the raise passes over, [counter, T),
      //      lies inside [L, T) -- entirely within the settled subtree.
      //    Together: every index is either solved by the worker that took it or skipped once,
      //    by the one claimer of the one subtree that settled it. The equality is therefore a
      //    property of the claim protocol, not of there being a single worker. What it still
      //    needs is an uninterrupted run -- eps_solved is not incremented for a subproblem cut
      //    short, which is why the gate asserts it only on rows that ran to the end -- and a
      //    claim table that never ran out of slots, which `cpu3_claim_overflow` reports and the
      //    gate requires to be 0.
      if(i_claimed) {
        const size_t L = subtree_base(W.subproblem_idx, remaining_depth);
        const size_t T = skip_target(W.subproblem_idx, remaining_depth);
        W.stats.eps_skipped_subproblems += T - L;
      }
    }
    else {
      // F. Search this subproblem, which the search loop does not need to know is only a part
      //    of the tree: its store is at depth 0 with an empty decision stack, so `ropes[1] ==
      //    -1` ends the subproblem exactly as it would end a whole problem.
      // The dive was the one consumer of the EPS strategy, so the search below starts past it.
      // Transcribed from barebones_dive_and_solve.hpp:745-748, the reset of
      // next_unassigned_var included: index i means a different variable in a different
      // strategy (var_at is vars[i].vid() when vars is non-empty and the variable number
      // itself when it is empty), so clamping the strategy up to 1 while keeping an index into
      // strategy 0 would silently skip the variables before it in strategy 1.
      if(P.solve_first_strategy > 0) {      // i.e. there is an EPS strategy at index 0
        W.current_strategy    = battery::max(1, W.current_strategy);
        W.next_unassigned_var = 0;
      }
      solve_subproblem(P, W, G, cp, start);
      // Count the subproblem only if it was searched to the end: an interrupted one has not
      // been (barebones_dive_and_solve.hpp:864-868). Reading `stop` is enough to tell the two
      // apart because worker_must_stop raises it for EVERY way a search can be interrupted,
      // the timeout and the signal included -- a search loop that broke out without saying so
      // would be counted here as a subproblem solved.
      if(W.stats.nodes < cp.config.stop_after_n_nodes
         && !G.stop.load(std::memory_order_relaxed))
      {
        W.stats.eps_solved_subproblems += 1;
      }
    }

    // G. Move to the next subproblem. The post-increment is atomic, so no two workers can be
    //    handed the same index.
    W.subproblem_idx = G.take_next_subproblem(W.id);
  }
  if(W.stats.nodes < cp.config.stop_after_n_nodes && !G.stop.load(std::memory_order_relaxed)) {
    W.stats.num_blocks_done = 1;
  }
}

} // namespace cpu3

void cpu_solve3(const Configuration<battery::standard_allocator>& config) {
  std::cout << "% Solver: cpu_solve3 \n" << std::endl;
  auto start = std::chrono::steady_clock::now();

  CP<Itv> cp(config);
  cp.preprocess();                     // pointers to cp.store / cp.iprop are only valid after this
  if(cp.iprop->is_bot()) {
    cp.print_final_solution();
    cp.print_mzn_statistics();
    return;
  }

  // -p N search threads, the same flag that asks the GPU solver for N blocks. SharedProgress has
  // to be told how many there are: worker i starts on subproblem i, so the counter of unclaimed
  // subproblems starts just past the last worker. Asking for more workers than there are
  // subproblems is allowed and costs only the idle slots: the surplus workers are handed a
  // starting index that is already past the end and leave the driver loop without searching.
  // Asking for an absurd number of them is refused, and validated_num_workers says why.
  //
  // This has to come BEFORE the subproblem derivation below, and the order is a user-visible
  // property rather than a preference: the derivation multiplies or_nodes by subproblems_factor
  // (300 by default), so from or_nodes > 2^30 / 300 onwards it is the derivation that runs out of
  // range first and reports `subproblems_power 31 exceeds the maximum of 30` -- an internal number
  // the user never typed -- for what is really a `-p` out of range. Validating the flag the user
  // actually gave, first, is what makes the message name that flag at every value.
  const size_t num_workers = cpu3::validated_num_workers(cp.config.or_nodes);
  // How many subproblems to carve out, following the GPU's formula
  // (barebones_dive_and_solve.hpp:548-551). It must be derived from or_nodes AS GIVEN: with no
  // flag at all or_nodes is 0, the factor multiplies out to 0 and the result is 2^0 == 1
  // subproblem, which is the plain sequential search. -sub takes precedence and bypasses the
  // derivation entirely. Hence also why the normalization below cannot move up here.
  const int subproblems_power = cpu3::derive_subproblems_power(
    cp.config.subproblems_power, cp.config.or_nodes, cp.config.subproblems_factor);
  // The dive reads the path to subproblem k off the bits of k, so the two numbers below are two
  // names for one decomposition and eps_driver's skip arithmetic is only correct while
  // num_subproblems == 1 << subproblems_power. Nothing enforces that inside eps_driver; it is
  // established here, and this is the only call site.
  const size_t num_subproblems = size_t{1} << subproblems_power;
  // Only now may or_nodes be normalized, and it has to be: print_mzn_statistics passes it on as
  // the VERBOSITY argument of Statistics::print_mzn_statistics (common_solving.hpp:824,
  // statistics.hpp:338), where 0 drops the human-readable "[0.00M]" line that nodes,
  // fixpoint_iterations and num_deductions each print. (or_nodes doubling as a verbosity level
  // is an upstream quirk, not something this file introduces; this only avoids tripping on it.)
  cp.config.or_nodes = battery::max(size_t{1}, cp.config.or_nodes);

  cpu3::SharedProblem P(
    *cp.iprop,
    cp.store->vars(),
    cp.strategies,
    cp.config.eps_var_order != "default",
    cp.objective.is_satisfaction() ? -1 : cp.minimize_obj_var.vid());
  cpu3::SharedProgress G(num_workers);

  // Every worker's state is allocated here, on the main thread, while there is still only one
  // thread: see WorkerSlot for why that is required and not merely tidy. Held by pointer so that
  // the addresses the threads below capture cannot move, and declared after `cp` so that the
  // slots -- which share `cp.iprop`'s bytecodes -- are destroyed before their owner.
  std::vector<std::unique_ptr<cpu3::WorkerSlot>> workers;
  workers.reserve(num_workers);
  for(size_t i = 0; i < num_workers; ++i) {
    workers.push_back(std::make_unique<cpu3::WorkerSlot>(P, cp, i));
  }

  block_signal_ctrlc();                  // once, on the main thread, before the threads exist

  std::vector<std::thread> search_threads;
  search_threads.reserve(num_workers - 1);
  // One slot per spawned worker, so that a worker's own failure travels back to this thread
  // instead of ending the process. Sized before the threads start and never resized, which is
  // what makes the pointer each lambda captures stable; each thread writes only its own slot.
  std::vector<std::exception_ptr> worker_errors(num_workers - 1);

  // The only try/catch in this file. It is here because the alternative is not a worse error
  // message, it is no error message: std::thread's constructor throws std::system_error whenever
  // the OS refuses another thread (EAGAIN under a `ulimit -u` or a cgroup pids limit, which is
  // exactly what a `-p` sweep on a constrained cluster node walks into), and an exception leaving
  // this function destroys `search_threads` while the threads already spawned are still
  // joinable -- and ~thread calls std::terminate on a joinable thread. That bypasses the handler
  // in src/turbo.cpp:26-32 whose whole purpose is to turn an exception into a diagnostic and a
  // non-zero exit, leaving SIGABRT and silence. The same applies to anything eps_driver itself can
  // throw, std::bad_alloc from decisions.resize or store.snapshot included. So: stop the peers,
  // join every thread that was started, and let the exception out to be reported.
  try {
    for(size_t i = 1; i < num_workers; ++i) {
      cpu3::Worker* W = &workers[i]->worker;
      std::exception_ptr* error = &worker_errors[i - 1];
      search_threads.emplace_back(
        [&P, W, &G, &cp, num_subproblems, subproblems_power, start, error]{
          // A spawned thread cannot let an exception escape its top-level function -- that is
          // std::terminate by definition -- so it is parked here and rethrown on the main thread
          // after the join.
          try {
            cpu3::eps_driver(P, *W, G, cp, num_subproblems, subproblems_power, start);
          }
          catch(...) {
            *error = std::current_exception();
            G.stop.store(true);
          }
        });
    }
    // The main thread is worker 0 and searches like the rest, rather than supervising them: there
    // is nothing to supervise, because every worker polls its own clock (see worker_must_stop),
    // and a thread spent watching is a core not searching.
    cpu3::eps_driver(P, workers[0]->worker, G, cp, num_subproblems, subproblems_power, start);
  }
  catch(...) {
    G.stop.store(true);
    for(std::thread& search_thread : search_threads) {
      if(search_thread.joinable()) { search_thread.join(); }
    }
    throw;
  }
  for(std::thread& search_thread : search_threads) {
    search_thread.join();
  }
  // A worker that failed searched an unknown part of its subtree, so there is no partial answer
  // worth printing: report the first failure the way any other exception from here is reported.
  for(std::exception_ptr& error : worker_errors) {
    if(error) { std::rethrow_exception(error); }
  }

  // Single-threaded again: everything below reads the workers and writes `cp`.
  for(const std::unique_ptr<cpu3::WorkerSlot>& slot : workers) {
    cpu3::merge_worker_stats(cp, slot->worker);
  }
  cpu3::extract_best_store(P, cp, workers);
  cpu3::finalize_stats(cp, start, num_workers, num_subproblems);
  cp.print_final_solution();
  // Through Statistics::print_stat, which is public and honours `print_statistics`, so these
  // lines need no change to statistics.hpp (shared with the GPU solver). They go BEFORE
  // print_mzn_statistics because that call ends with `%%%mzn-stat-end`: a line printed after it
  // would sit outside the terminated block and not reliably be read as a statistic.
  cp.stats.print_stat("cpu3_claims_lost", G.claims_lost.load());
  cp.stats.print_stat("cpu3_dives_skipped", G.dives_skipped.load());
  cp.stats.print_stat("cpu3_claim_overflow", G.claim_overflow.load());
  cp.print_mzn_statistics();
}

#endif
