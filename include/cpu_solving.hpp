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
//
// The problem is carved into 2^d independent subproblems (-sub d, or derived from the number of
// workers), each reached by diving d branching decisions down from the root, and a worker takes
// the next unsolved one from a shared counter. d == 0 is a decomposition into one subproblem:
// the plain sequential search. -p N runs N search threads over that decomposition; the main
// thread is worker 0 and the other N-1 are std::threads. There are far more subproblems than
// workers, which is what balances an irregular tree, and the search loop itself is unaware of
// how many workers there are.
//
// Workers coordinate through a handful of atomics, a table of claims on settled subtrees --
// written under `claim_lock`, read lock-free -- and a lock on stdout. Those two mutexes are
// never held together in either direction: nothing prints inside `claim_lock`, and nothing
// claims inside `print_lock`. State is split by write ownership: SharedProblem is built once and
// then read only; SharedProgress is the little that every search thread writes; Worker holds
// what one search thread mutates; WorkerSlot owns the domains and allocators behind one Worker.
//
// Two things to know before changing anything here.
// - On a satisfaction problem num_solutions counts DISTINCT solutions at every -p, -sub and -n,
//   because a settled subtree is reported by exactly one worker. When a dive reaches a leaf
//   ABOVE its subproblem root, the index bits it never got to use name branches that do not
//   exist, so a whole range of subproblem indices names that one single node. The dive claims
//   the range, only the claimer reports the node, and a worker whose own index is already inside
//   a live claim does not dive at all. On an optimization problem num_solutions is a different
//   quantity -- it counts the improving solutions walked through on the way to the optimum, so
//   it depends on how good the shared bound was when a worker got there -- and -n does not bound
//   it. With -i fewer solutions may be printed than counted, because only those that improve on
//   every worker's are printed. `exhaustive`, and so the final separator, is order-dependent for
//   the same reason, though the optimum itself is never wrong: only the claim that it was proven.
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

template <class Itv> using IStore     = typename CP<Itv>::IStore;
template <class Itv> using IProp      = typename CP<Itv>::IProp;
template <class Itv> using LIStore    = typename CP<Itv>::LIStore;
template <class Itv> using BasicAlloc = typename CP<Itv>::basic_allocator_type;
template <class Itv> using PropAlloc  = typename IProp<Itv>::allocator_type;    // the bytecodes, shared by every worker
template <class Itv> using StoreAlloc = typename IStore<Itv>::allocator_type;   // store.snapshot() returns snapshot_type<StoreAlloc>
template <class Itv> using value_t    = typename Itv::value_type;
template <class Itv> using LB2        = typename Itv::lb_type::basic_type;   // lower-bound lattice LB: meet = max
template <class Itv> using UB2        = typename Itv::ub_type::basic_type;   // upper-bound lattice UB: meet = min
template <class Itv> using StrategiesType = SearchStrategies<BasicAlloc<Itv>>;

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
  // and every worker but the first is an OS thread. An absurd `-p` is therefore refused, here
  // rather than earlier so that the message lands after the parser's own diagnostics. The cap
  // bounds the number ASKED FOR, not the machine's willingness to supply it: a thread or an
  // allocation can still fail below it, which the spawn loop in solve handles by joining
  // what it already started before letting the exception out.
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
 *  index in that range spells the same path down to it, so every dive stopping there computes
 *  the same range. */
inline size_t subtree_base(size_t k, int remaining_depth) {
  return (k >> remaining_depth) << remaining_depth;
}

/** Built once, then frozen. A multi-threaded variant keeps one instance shared by all search threads. */
template <class Itv>
struct SharedProblem {
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): variable vid -> the constraints that depend on it.
  battery::vector<int> csr;            // at most 3 * C ints (operand de-duplication below)
  battery::vector<int> csr_offset;     // V + 1 ints; csr_offset[v]..csr_offset[v+1] are v's constraints

  const StrategiesType<Itv>& strategies;
  // Where a cursor starts, which is a different question when diving to a subproblem than when
  // searching below one. -eps_var_order makes push_eps_strategy insert a strategy at index 0
  // with an empty variable list, and an empty list means "every variable", so that strategy
  // imposes its own order on the whole tree in place of the model's search annotations. It
  // exists to carve the problem into subproblems: the dive is the one part of the search that
  // wants it, and everything below a subproblem root must skip it.
  int   dive_first_strategy;           // always 0: the dive branches on the EPS strategy, if any
  int   solve_first_strategy;          // has_eps_strategy ? 1 : 0
  // = cp.minimize_obj_var.vid(); -1 means a satisfaction problem, the same sentinel AVar::vid()
  // already returns for an untyped variable. Holding a vid rather than an AVar also matches
  // VStore::project, which takes an `int`.
  int   obj_vid;

  /** `iprop` is read to build the reverse index and to count the constraints, and deliberately
   *  not kept: a PIR shell belongs to one search thread, because PIR::deduce mutates that
   *  thread's store through `sub` (see Worker::iprop). */
  SharedProblem(const IProp<Itv>& iprop, int num_vars, const StrategiesType<Itv>& strategies,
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
  // into this object's csr and csr_offset vectors: a move would leave a live queue reading
  // emptied vectors through a null pointer, and a copy would leave it dangling once the
  // original is destroyed. Deleting both turns either mistake into a compile error. Pass
  // SharedProblem by reference, never by value.
  SharedProblem(const SharedProblem&) = delete;
  SharedProblem(SharedProblem&&) = delete;
};

/** Mutable state shared by every search thread. The bound and the subproblem counter are a
 *  pruning accelerator and an index allocator, never the source of truth: the answer still
 *  comes from each worker's own `best_bound` plus the final reduction over the workers.
 *
 *  `lala::UB` with `battery::atomic_memory` is deliberately not reused for the bound:
 *  `atomic_memory` offers only load, store and exchange, so `UB::meet` is a read-modify-write
 *  that is not atomic and drops a better bound whenever two threads overlap in it. At this
 *  thread count a compare-and-swap loop costs nothing measurable. */
template <class Itv>
struct SharedProgress {
  /** No bound has been published yet. This is the underlying value of `Itv::ub_type::top()`,
   *  so comparing against it means the same thing as an `is_top()` test. */
  static constexpr value_t<Itv> no_bound = Itv::ub_type::top().load();

  std::atomic<value_t<Itv>> global_best_bound;
  std::atomic<size_t>  next_subproblem;
  std::atomic<bool>    stop;             // the only cooperative termination signal
  std::atomic<size_t>  solutions_found;  // satisfaction problems only: the -n limit is global

  /** stdout is the one resource the search cannot partition, so every line a worker prints --
   *  intermediate solutions, the branching trace, the warnings, the timeout notice -- goes
   *  through here.
   *
   *  `alignas` is not cosmetic: the four atomics above fit in a single 64-byte cache line, and
   *  a std::mutex laid out right behind them would land in that same line, so taking the lock
   *  to print one solution would invalidate the line that `stop` is polled on at every node of
   *  every other worker. The atomics are left sharing that line on purpose: the two polled per
   *  node are loads, and the other two are written once per subproblem and once per solution. */
  alignas(64) std::mutex print_lock;

  // ---- Settled-subtree claims ----------------------------------------------------------------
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
   *  read and written only under `claim_lock`, which is what makes the slot scan in
   *  `claim_settled` exact -- taking an index and publishing it are one step as far as any claim
   *  is concerned, so a claim is never judged unoccupied while a worker is moving into it. */
  std::unique_ptr<size_t[]> current_idx;

  /** Serialises index handout, claim insertion and slot retirement. Never held while
   *  `print_lock` is taken, so `close_leaf`, which prints, never runs inside it.
   *  `raise_next_subproblem` is a lock-free CAS loop and takes no lock, so calling it while
   *  holding this one is not lock nesting. */
  std::mutex claim_lock;

  /** Statistics, printed at the end of `solve`. Neither is read by the search. */
  std::atomic<size_t> claims_lost;      // claim_settled returned false: someone else reports
  std::atomic<size_t> dives_skipped;    // a dive not taken because its index was already claimed
  /** No slot was free or retirable. The caller is still told `true`: reporting twice is the
   *  behaviour before this table existed, losing a solution would be a new defect. It stays 0 in
   *  practice, because a claimer's own index always lies inside the range it inserts, so no more
   *  than one claim per worker can be live at a time. */
  std::atomic<size_t> claim_overflow;

  /** `next_subproblem` starts at `num_workers` because worker `i` begins on subproblem `i`. */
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
  bool publish_bound(value_t<Itv> v) {
    value_t<Itv> current = global_best_bound.load();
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
   *  `claim_lock`: were the record written afterwards, a `claim_settled` could run in between,
   *  find no worker inside a claim this worker is about to enter, and retire it. */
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
   *  A slot is reusable when no worker's current index lies in its interval: such a claim can no
   *  longer stop anyone, so forgetting it costs nothing. The scan is exact only because
   *  `current_idx` is read under the same lock that `take_next_subproblem` writes it under. */
  bool claim_settled(size_t L, int r) {
    // r == 0 would pack, for L == 0, to NO_CLAIM: the scan below would then match a FREE slot
    // and answer "someone else reports" for a subtree nobody claimed -- a lost solution. The
    // assert is compiled out under NDEBUG, so in a release build the early return is what
    // prevents that, and it answers the way the full-table fallback below does. The branch is
    // unreachable today -- both call sites sit inside `while(remaining_depth > 0)` -- and exists
    // so that hoisting a claim out of that loop can only ever cost a duplicate report.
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
   *  Every place goes to a DISTINCT solution leaf, so the cap bounds the number of solutions and
   *  not the number of reports, however many workers are searching: a leaf several of them reach
   *  is reported by its one claimer, and that claim is made before record_solution gets here.
   *
   *  \return the place this solution was given, counting from 1, or 0 when the limit had already
   *  been reached and this solution is not part of the answer. A caller stops the search when the
   *  place it got IS the limit, which exactly one call can be, and discards its solution on 0.
   *  Returning the place rather than a flag is what keeps those two outcomes apart: a second,
   *  non-atomic read of the counter would see the places the peers took meanwhile and make a
   *  worker throw away a solution it already had a place for. */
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
  template <class Itv>
  explicit WorklistQueue(const SharedProblem<Itv>& P)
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
template <class Itv>
struct Worker {
  // Domain state
  IStore<Itv>& store;
  // Not const: PIR::deduce mutates the store through `sub`. One shell per search thread,
  // each pointing at that thread's own store, while the bytecodes stay shared through
  // battery::root_ptr (the sharing path of PIR::init_bytecodes).
  IProp<Itv>& iprop;
  // The root of the WHOLE problem, after it has been propagated to a fixpoint: the state a
  // worker goes back to before diving to its next subproblem, so that every subproblem is
  // carved out of the same tree. PLACEHOLDER VALUE at construction, assigned by eps_driver
  // before the first dive and never again.
  typename IStore<Itv>::template snapshot_type<StoreAlloc<Itv>> problem_root_snapshot;
  // The root of the subproblem currently being searched. The type must be
  // snapshot_type<StoreAlloc>, since we pass store.get_allocator() and not BasicAlloc.
  //
  // STALE VALUE outside that subproblem: the constructor takes it before the root has been
  // propagated, and from the second subproblem onwards it holds the previous subproblem's root.
  // The one belonging to the subproblem under way is taken in solve_subproblem, at the iteration
  // where W.depth == 0, right after that iteration's fixpoint. It has to be taken there and not
  // earlier: every later backtrack restores it without re-running any propagator, which is sound
  // only if it is itself already a fixpoint.
  typename IStore<Itv>::template snapshot_type<StoreAlloc<Itv>> root_snapshot;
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
  value_t<Itv> best_bound;
  LIStore<Itv>& best_store;

  // Statistics (owned by the worker so that several workers can run without sharing counters)
  Statistics<BasicAlloc<Itv>> stats;

  Worker(const SharedProblem<Itv>& P, IStore<Itv>& store, IProp<Itv>& iprop, LIStore<Itv>& best_store, size_t id)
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
 *  thread BEFORE any thread starts, which is what keeps every allocation out of the parallel
 *  phase.
 *
 *  The allocator instances are freshly default-constructed per slot, and that is a correctness
 *  requirement rather than tidiness: `battery::statistics_allocator`, which CP<Itv> is
 *  parameterized by, keeps its reference count in a plain `size_t`, and a worker allocates
 *  through its store's allocator on every subproblem it takes, so one control block shared by N
 *  threads is a torn reference count and then a freed block still in use. `deps` is per slot for
 *  a similar reason: it caches what it has already copied, so one deps reused across slots would
 *  hand every worker the SAME store rather than one each.
 *
 *  Worker 0 gets a clone like everyone else instead of searching `cp`'s own store, so that the
 *  final reduction over the workers has no special case. `cp.store` and `cp.iprop` are then read
 *  only, and `cp.best` is written once, at the end, by extract_best_store. */
template <class Itv>
struct WorkerSlot {
  // Declaration order is construction order, and it matters twice: `deps` has to exist before
  // the domains it clones, and the domains before the Worker that binds references to them.
  BasicAlloc<Itv>  basic_alloc;
  PropAlloc<Itv>   prop_alloc;
  StoreAlloc<Itv>  store_alloc;
  AbstractDeps<BasicAlloc<Itv>, PropAlloc<Itv>, StoreAlloc<Itv>> deps;
  abstract_ptr<IStore<Itv>>  store;
  abstract_ptr<IProp<Itv>>   iprop;
  abstract_ptr<LIStore<Itv>> best_store;
  Worker<Itv> worker;

  /** \param idx the subproblem this worker starts on; worker i starts on subproblem i, which is
   *  why SharedProgress::next_subproblem starts just past the last worker. */
  WorkerSlot(const SharedProblem<Itv>& P, const CP<Itv>& cp, size_t idx)
   : basic_alloc(), prop_alloc(), store_alloc()
   , deps(true, basic_alloc, prop_alloc, store_alloc)
   // Both clones go through the SAME deps, and that is what makes the store this slot searches
   // and the store `iprop` deduces through one object rather than two: PIR's copy constructor
   // clones its own sub-domain through the deps it is handed, which finds the store already
   // registered there and hands back that one. The change-driven fixpoint depends on it --
   // fixpoint_step narrows the store through `iprop` and the search reads it back through
   // `store` -- and two stores would leave the search reading domains nothing ever narrowed.
   , store(deps.template clone<IStore<Itv>>(cp.store))
   , iprop(deps.template clone<IProp<Itv>>(cp.iprop))
   // `best` is a store of its own upstream and stays one here: a worker keeps the best solution
   // IT found, and the reduction after the join decides whose is the answer.
   , best_store(battery::allocate_shared<LIStore<Itv>, BasicAlloc<Itv>>(basic_alloc, *cp.best, basic_alloc))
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
 *  Every worker polls its own clock, and there must be no nominated checker: a worker leaves the
 *  driver loop as soon as the shared counter hands it an index past the last subproblem, often
 *  while its peers are still deep inside long ones, so a nominated checker would stop evaluating
 *  the timeout at an arbitrary point and the run would hang instead of timing out.
 *
 *  `must_quit` and `check_timeout` are not reused because both write `cp.stats` through
 *  CP::prune, which with several workers is one Statistics object written from every thread at
 *  once. A worker records the interruption in its own `stats.exhaustive` instead.
 *  \return true if this worker must stop. */
template <class Itv>
inline bool worker_must_stop(Worker<Itv>& W, SharedProgress<Itv>& G, const CP<Itv>& cp,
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
  // workers notice the deadline at the same instant. A log reader needs that line to tell a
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
template <class Itv>
inline int fixpoint_step(Worker<Itv>& W) {
  auto run = [&](int c) {
    auto bc  = W.iprop.load_deduce(c);
    int mask = W.iprop.deduce(bc);
    if(mask & 0b100) { W.wl.activate(bc.x); }
    if(mask & 0b010) { W.wl.activate(bc.y); }
    if(mask & 0b001) { W.wl.activate(bc.z); }
  };
  return W.wl.fixpoint(run, [&]{ return W.store.is_bot(); });
}

/** How many variables a strategy covers.
 *  An empty `vars` is the existing convention meaning "this strategy applies to every
 *  variable in the store". */
template <class Itv>
inline int strategy_size(const SharedProblem<Itv>& P, int s) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? P.num_vars : static_cast<int>(vars.size());
}

/** The variable number (vid) itself for "the (s, i)-th variable". Index semantics match dom_at.
 *  Division of labour: dom_at is for "comparing" during a scan; var_at is for
 *  "recording the decision / embedding" once a variable has been chosen.
 *  Declared first because dom_at is defined as a one-line composition of it: the two cannot
 *  disagree about which variable (s, i) denotes. */
template <class Itv>
inline int var_at(const SharedProblem<Itv>& P, int s, int i) {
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
template <class Itv>
inline const Itv& dom_at(const SharedProblem<Itv>& P, const Worker<Itv>& W, int s, int i) {
  return W.store[var_at(P, s, i)];
}

/** The three conditions under which we may branch on this variable.
 *  This is the strict form (both sides must be bounded), not SplitStrategy's "only check
 *  the side the value order needs": the weaker check does not block non-termination --
 *  x in [0, +inf) with indomain_min would produce x=0/x>0 -> x=1/x>1 -> ... an infinite
 *  descent. */
template <class Itv>
inline bool is_splittable(const Itv& dom) {
  return dom.lb().load() != dom.ub().load()
      && !dom.lb().is_top() && !dom.ub().is_top();
}

/** Advance the cursor to the first unassigned (non-singleton) variable.
 *
 *  INVARIANT: a cursor may only advance because of a PERMANENT property.
 *    - singleton is permanent: a domain only narrows as the search descends, so a singleton
 *      never turns back into an interval. Advancing past it is safe.
 *    - unbounded is TEMPORARY: propagation may give the variable finite bounds later, so
 *      advancing past it would permanently abandon that variable on this path.
 *  Violating this loses solutions silently, and the easy way to do it is to fold "non-singleton"
 *  and "both bounds finite" into one guard. SplitStrategy::move_to_next_unassigned_var gets it
 *  right.
 *
 *  Deliberately NOT named ..._branching: the cursor tracks the boundary of the assigned prefix,
 *  not the variable we will branch on. They differ because the variable it stops at may be
 *  unbounded and therefore unsplittable, and because FIRST_FAIL and friends pick some other
 *  variable in [cursor, n). */
template <class Itv>
inline void move_cursor_to_next_unassigned(const SharedProblem<Itv>& P, Worker<Itv>& W) {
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
 *  The key does two things at once: it extracts the value being compared (width / upper bound /
 *  lower bound), and it encodes the comparison direction through its return type (UB2 or LB2) --
 *  UB's meet is min, LB's meet is max. So all four variable orders share this one loop; only the
 *  lambda passed in differs.
 *
 *  The single line `best.meet(challenger)` both updates the best value and answers whether to
 *  switch index: it only returns true on a STRICT improvement, so on a tie best_i is left
 *  unchanged -- tie-breaking is "smallest index", matching SplitStrategy. */
template <class Itv, class KeyFn>
bool pick_best_by_key(const SharedProblem<Itv>& P, const Worker<Itv>& W, int s, int from,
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
template <class Itv>
inline bool pick_by_order(const SharedProblem<Itv>& P, const Worker<Itv>& W, int s, int from, int& out) {
  const auto& strat = P.strategies[s];
  switch(strat.var_order) {
    // INPUT_ORDER / RANDOM want the "first" splittable variable, so they leave as soon as one is
    // found. RANDOM follows the same path because randomisation already happened once, during
    // preprocess, when shuffle_random_strategies shuffled vars.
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
        [](const Itv& dom){ return UB<size_t>(dom.count()); }, out);
    case VariableOrder::ANTI_FIRST_FAIL:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB<size_t>(dom.count()); }, out);
    case VariableOrder::LARGEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return LB2<Itv>(dom.ub().load()); }, out);
    case VariableOrder::SMALLEST:
      return pick_best_by_key(P, W, s, from,
        [](const Itv& dom){ return UB2<Itv>(dom.lb().load()); }, out);
    default:
      assert(false);
      return false;
  }
}

/** Called once per node by the main loop's step III.
 *  (1) advances the cursor and is the only place that moves it FORWARD; the backtrack step
 *      in solve_subproblem (step IV below) additionally resets it wholesale to the root position,
 *      which is conservative and can never skip a variable.
 *  (2) is a read-only scan that never touches either cursor, so when nothing splittable is
 *      found the next node re-scans from the same position -- propagation may have bounded
 *      the blocking variable by then. */
template <class Itv>
inline SelectResult select_branching_var(const SharedProblem<Itv>& P, Worker<Itv>& W,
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

/** Push a branching decision onto the decisions stack. The four value-order formulas below are
 *  equivalent to SplitStrategy::make_branch, but on the path every node takes this is arithmetic
 *  and no heap allocation -- contrast SplitStrategy, which builds a TFormula and runs the formula
 *  interpreter twice per node. The decision stack grows by doubling, so a node at a new maximum
 *  depth also reallocates it; and `G` is here for the unsupported-value-order path alone, which
 *  takes the print lock and ends the process. Neither happens on the ordinary path, and neither
 *  may be assumed away. */
template <class Itv>
inline void push_decision(Worker<Itv>& W, SharedProgress<Itv>& G, int x, ValueOrder vo) {
  if(W.depth == static_cast<int>(W.decisions.size())) {
    W.decisions.resize(W.decisions.size() * 2);
  }
  auto& b = W.decisions[W.depth];
  b.var = x;
  b.current_idx = -1;

  const Itv& dom = W.store.project(x);
  value_t<Itv> l = dom.lb().load(), u = dom.ub().load();
  assert(l != u);                               // guaranteed by is_splittable

  switch(vo) {
    case ValueOrder::MIN:
      b.children[0] = Itv(l);
      b.children[1] = Itv(l + value_t<Itv>{1}, dom.ub());
      break;
    case ValueOrder::MAX:
      b.children[0] = Itv(u);
      b.children[1] = Itv(dom.lb(), u - value_t<Itv>{1});
      break;
    case ValueOrder::SPLIT: {
      // midpoint() does not overflow, even on a domain wider than value_t can represent.
      value_t<Itv> mid = dom.midpoint();
      b.children[0] = Itv(dom.lb(), mid);
      b.children[1] = Itv(mid + value_t<Itv>{1}, dom.ub());
      break;
    }
    case ValueOrder::REVERSE_SPLIT: {
      value_t<Itv> mid = dom.midpoint();
      b.children[0] = Itv(mid + value_t<Itv>{1}, dom.ub());
      b.children[1] = Itv(dom.lb(), mid);
      break;
    }
    default:
      // MEDIAN does not apply to the interval domain, and it IS reachable: `-eps_value_order
      // median` is an accepted value, push_eps_strategy installs that value order as strategy 0,
      // and strategy 0 is the one the dive branches on. assert(false) alone compiles to nothing
      // under NDEBUG, and without a guard that still fires there, execution would fall through
      // leaving b.children[] holding whatever this slot held from an earlier, unrelated node --
      // a silently wrong answer rather than a crash. The message goes through the print lock
      // because the other search threads are still printing, and the process ends with abort()
      // rather than exit(): exit() would run the atexit handlers and destroy objects those
      // threads are still reading. abort() does not flush stdout, hence the explicit fflush.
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
  // ropes[1]: the right child being a leaf exhausts this decision, which is the same situation
  //           the parent already answered when it was pushed, so we inherit its answer. Valid
  //           because a parent only advances its current_idx when we backtrack to it, by which
  //           time this node is dead.
  b.ropes[0] = W.depth + 1;
  b.ropes[1] = W.depth > 0
             ? W.decisions[W.depth - 1].ropes[W.decisions[W.depth - 1].current_idx]
             : -1;                              // the root decision is exhausted -> whole tree done
  ++W.depth;
}

/** Record one solution. \return true means the search should stop early
 *  (stop_after_n_solutions). Replaces the CP::on_solution_node() that Turbo 1.3 removed; the
 *  steps below increment `stats.solutions` and then print, where 1.2 printed first, and no
 *  output can tell the difference.
 *
 *  Using lb(obj) is correct for both ways a leaf can turn out to be entirely a solution: at
 *  ALL_ASSIGNED obj is a singleton, so lb == ub; at a NO_SPLITTABLE rescue every propagator is
 *  entailed, so the whole box is a solution and lb(obj) is the best value within it. */
template <class Itv>
inline bool record_solution(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                            const std::chrono::steady_clock::time_point& start) {
  bool reached_limit = false;
  bool improves_on_peers = true;   // satisfaction: there is nothing to improve on, print them all
  if(P.obj_vid >= 0) {
    value_t<Itv> v = W.store.project(P.obj_vid).lb().load();
    if(W.has_best && v >= W.best_bound) { return false; }
    W.best_bound = v;
    W.has_best = true;
    // Publishing the bound is not applying it: it changes no input of a split, so it cannot
    // change how the problem is carved into subproblems, and without it a bound found here
    // would prune only this worker's own subtrees.
    improves_on_peers = G.publish_bound(v);
    W.stats.timers.update_timer(Timer::LATEST_BEST_OBJ_FOUND, start);
  }
  // Satisfaction only: an optimization run keeps going until the tree is exhausted, because
  // only exhaustion proves the optimum.
  else if(cp.config.stop_after_n_solutions != 0) {
    // The -n limit counts solutions over the whole run, so the shared counter decides -- and it
    // has to decide BEFORE this solution is reported anywhere. num_solutions is the sum over
    // the workers, so a worker that reports first and asks afterwards makes the total depend on
    // how many workers happened to be in here, instead of being exactly min(n, reported).
    // The place the counter hands out is the whole answer, and nothing else may be consulted to
    // interpret it: a second look at `solutions_found` would see the places the peers took in the
    // meantime and read them as "the limit was already reached", throwing away a solution this
    // worker has a place for and has yet to report.
    const size_t place = G.count_solution(cp.config.stop_after_n_solutions);
    if(place == 0) {
      // The limit was already reached elsewhere, so this solution is not part of the answer:
      // it is not counted, not printed and not stored. The search stops either way.
      W.stats.exhaustive = false;
      return true;
    }
    reached_limit = (place == cp.config.stop_after_n_solutions);
  }
  W.store.extract(W.best_store);      // copies the whole data array and marks it non-bot
  ++W.stats.solutions;
  // The objective values printed with -i must only ever improve: a FlatZinc reader takes the last
  // solution before `==========` for the optimum. Beating this worker's own best is therefore not
  // enough, it has to beat every worker's.
  if(improves_on_peers && cp.is_printing_intermediate_sol()) {
    // Only stdout needs protecting here, and the reason is narrower than "this is all reading".
    // CP::print_solution(const BestStore&) is NOT a const member and it does reach `cp.stats`,
    // through stats.print_mzn_separator(); that one is const and prints a separator and nothing
    // else, so nothing in `cp` is written -- but a change to either function can make that false
    // without touching a line here.
    std::lock_guard<std::mutex> printing(G.print_lock);
    // Asked again under the lock, since a peer may have found better while this worker waited.
    if(P.obj_vid < 0 || W.best_bound == G.global_best_bound.load()) {
      cp.print_solution(W.best_store);
    }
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

/** Whether every propagator is currently entailed. O(C), and only on the rescue path: the node
 *  test the lala SearchTree performs instead is an O(C) ask loop followed by an O(V) singleton
 *  check, at every node. */
template <class Itv>
inline bool all_entailed(const SharedProblem<Itv>& P, const Worker<Itv>& W) {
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
template <class Itv>
inline void materialize_free_vars(const SharedProblem<Itv>& P, Worker<Itv>& W) {
  for(int i = 0; i < P.num_vars; ++i) {
    const Itv& dom = W.store.project(i);
    if(dom.lb().load() == dom.ub().load()) { continue; }   // already a singleton
    value_t<Itv> v = !dom.lb().is_top() ? dom.lb().load()
              : !dom.ub().is_top() ? dom.ub().load()
              : value_t<Itv>{0};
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
template <class Itv>
inline bool close_leaf(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                       SelectResult r,
                       const std::chrono::steady_clock::time_point& start) {
  if(r == SelectResult::ALL_ASSIGNED) {
    // Every variable is a singleton: this leaf is a solution. No entailment check is needed to
    // reach that conclusion, unlike the NO_SPLITTABLE rescue below, and the argument is sound
    // only because propagators here are in TNF: every constraint is x = y <op> z, so at a
    // propagation fixpoint where x, y and z are all singletons, a constraint that disagreed with
    // the values it was given would already have driven the store to bot. This shortcut would
    // silently print a non-solution on a backend that is not fully ternarized, or behind a
    // propagator weaker than "meet the computed value". It also relies on the LAST search
    // strategy covering every variable, which push_default_strategy() guarantees today by
    // appending one with an empty variable list.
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
    // This is an optimization problem (turbo normalizes maximization into a minimization
    // objective, so an infinite lower bound is the only case to check) and the objective has no
    // finite lower bound within this box: there is no best point to single out. Materializing one
    // would pin the objective to its current upper bound and report that worst-within-the-box
    // value as if it were a solution, and the bound-tightening step would then keep re-entering
    // this same box under a strictly stronger bound without ever converging.
    if(cp.config.verbose_solving >= 1) {
      std::lock_guard<std::mutex> printing(G.print_lock);
      printf("%% WARNING: objective has no finite lower bound, "
             "search is not exhaustive\n");
    }
  }
  else if(all_entailed(P, W)) {
    // Every propagator holds over the whole remaining box, so any point in it is a solution. Pin
    // the free variables to one such point so that what gets printed is a concrete assignment
    // rather than an unbounded interval: the printer emits lb() per variable, which would
    // otherwise render an unbounded lower bound as the top symbol.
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
 *  Each decision is applied to the store and then dropped, so the decision stack stays empty and
 *  the depth stays 0 the whole way down. That is what lets the search loop treat a subproblem
 *  root as an ordinary root: at depth 0 a fresh decision gets `ropes[1] == -1`, which the loop
 *  reads as "nothing left anywhere", and here it correctly means "nothing left in this
 *  subproblem". It also means the dive contributes nothing to peakDepth.
 *
 *  The objective bound is never applied while diving, because THE DIVE MUST BE DETERMINISTIC:
 *  every worker diving to the same k has to reach the same node, or the 2^d subproblems are not
 *  a partition of the tree. Applying a bound would cut the tree in a different place for each
 *  worker, depending on what its peers had proven by the time it got there. Publishing a bound
 *  found on the way down is a different act and does happen, in record_solution.
 *
 *  When a leaf cuts the dive short, the whole range of indices it settles names ONE node, since
 *  they all spell the same path. The worker that wins `claim_settled` for the range reports and
 *  accounts for it; the others must stay silent, or that one solution is printed once per index.
 *
 *  \param remaining_depth out: how many levels were left undived, i.e. how large a subtree a
 *  leaf stands for.
 *  \param i_claimed out: true if a leaf was reached AND this worker is its claimer. False on
 *  every other way out, the normal arrival at the subproblem root included: that arrival settles
 *  nothing and claims nothing.
 *  \return false if the subproblem root was not reached, either because a leaf came first --
 *  and then every subproblem index below that leaf has been dealt with here -- or because the
 *  search must stop. The caller tells the two apart with SharedProgress::stop. */
template <class Itv>
inline bool dive_to_subproblem(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                               size_t k, int d, int& remaining_depth, bool& i_claimed,
                               const std::chrono::steady_clock::time_point& start) {
  remaining_depth = d;
  i_claimed = false;
  // Both leaf exits below claim a subtree `remaining_depth` levels deep, which is exact BECAUSE
  // the decrement happens after them, at the bottom of the loop: at a leaf the path has consumed
  // k's bits d-1 .. remaining_depth and no more. The claim also stays inside this loop, never
  // hoisted out of it: the loop condition is what guarantees a depth of at least 1. At depth 0
  // the node is the subproblem root itself, which belongs to index k alone, so there is nothing
  // to claim. claim_settled guards against such a call (an assert, and `true` in a release
  // build), so the mistake would cost a duplicate report at worst, never a lost solution.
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
      // winner touches -- no close_leaf, so no solution printed, nothing counted, `exhaustive`
      // untouched -- because the winner has already done all of it for this same node. Nothing
      // may be inserted between a won claim and close_leaf: a worker that won and then left on a
      // stop flag would take the solution with it, the peers having given up. That the claim
      // comes BEFORE record_solution -> count_solution matters too: the other order would let a
      // report that is about to be suppressed eat one of the `-n` places first.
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
template <class Itv>
inline void solve_subproblem(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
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
    // Two tightenings, the shared bound first and this worker's own second. With a single worker
    // the two are the same value: record_solution publishes every bound it installs locally. With
    // several, a worker still deep inside a subproblem prunes with whatever its peers have proven
    // meanwhile, while its own bound stays the one that decides which stores are worth keeping.
    // Each embed call doubles as its if-condition: it is itself the act of applying the bound,
    // and its return value decides whether to activate. This replaces SearchTree::deduce_root's
    // folding of the bound into the root and re-taking an unpropagated snapshot of it -- and is
    // why root_snapshot here is always a fixpoint.
    if(P.obj_vid >= 0) {
      bool tightened = false;
      value_t<Itv> shared_bound = G.global_best_bound.load();
      if(shared_bound != SharedProgress<Itv>::no_bound) {
        if(W.store.embed(P.obj_vid,
             Itv(Itv::lb_type::top(), typename Itv::ub_type(shared_bound - value_t<Itv>{1})))) {
          tightened = true;
        }
      }
      if(W.has_best) {
        if(W.store.embed(P.obj_vid,
             Itv(Itv::lb_type::top(), typename Itv::ub_type(W.best_bound - value_t<Itv>{1})))) {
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
    // peak minus the dive, and -sub 0 is the only setting at which it means what its name says.
    W.stats.depth_max = battery::max(W.stats.depth_max, W.depth);
    // The node limit is PER WORKER, here and at the three other places it is tested (the dive,
    // and the two end-of-subproblem tests in eps_driver): `nodes` is the worker's own counter, so
    // `-cutnodes K` with `-p N` bounds the run at N * K nodes rather than at K. Making it global
    // would mean one more shared read-modify-write at every node of every worker, in exchange for
    // a flag whose purpose is to cap an experiment. What must not happen is a reader assuming it
    // is global.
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
 *  is unaffected; LATEST_BEST_OBJ_FOUND is replaced by the earliest time among the workers that
 *  found a solution. */
template <class Itv>
inline void merge_worker_stats(CP<Itv>& cp, Worker<Itv>& W) {
  bool had_solution = cp.stats.solutions > 0;
  int64_t before = cp.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND);
  int64_t worker = W.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND);
  cp.stats.meet(W.stats);
  int64_t best = before;
  if(W.stats.solutions > 0 && (!had_solution || worker < before)) { best = worker; }
  cp.stats.timers.time_of(Timer::LATEST_BEST_OBJ_FOUND) = best;
}

/** Copy the answer into `cp.best`, which is where print_final_solution prints from and where
 *  print_mzn_objective reads the objective value. Every worker kept the best solution IT found,
 *  so one of them has to be picked:
 *    - satisfaction: the workers' solutions are interchangeable, so the first one that recorded
 *      any is the answer.
 *    - optimization: the smallest bound wins; on a tie the worker that got there first, which
 *      keeps `best_obj_time` and the solution it refers to describing the same event.
 *  A worker's `solutions` counter is the test for "has a solution to offer", not `has_best`:
 *  record_solution writes `best_store` and increments the counter together, while `has_best` is
 *  the bound and stays false the whole run on a satisfaction problem.
 *  Call once, after every thread has been joined. */
template <class Itv>
inline void extract_best_store(const SharedProblem<Itv>& P, CP<Itv>& cp,
                               const std::vector<std::unique_ptr<WorkerSlot<Itv>>>& workers) {
  const Worker<Itv>* best = nullptr;
  for(const std::unique_ptr<WorkerSlot<Itv>>& slot : workers) {
    const Worker<Itv>& W = slot->worker;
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
template <class Itv>
inline void finalize_stats(CP<Itv>& cp, const std::chrono::steady_clock::time_point& start,
                           size_t num_workers, size_t num_subproblems) {
  cp.stats.timers.update_timer(Timer::OVERALL, start);
  cp.stats.num_blocks = static_cast<int>(num_workers);
  cp.stats.eps_num_subproblems = num_subproblems;
}

/** Run one worker to completion: dive to the subproblem it owns, search it, take the next one
 *  the shared counter hands out, until there is none left. The problem is split into
 *  `num_subproblems == 2^d` subproblems, far more than there are workers, which is how the work
 *  balances out over an irregular tree. `d == 0` is a split into one subproblem, i.e. the plain
 *  sequential search: the dive has no level to descend and the loop runs once. */
template <class Itv>
inline void eps_driver(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                       size_t num_subproblems, int d,
                       const std::chrono::steady_clock::time_point& start) {
  // A. Propagate the problem root to a fixpoint and keep it: this is the state every dive
  //    restores before carving out its subproblem, and it has to be a fixpoint for the reason
  //    given at Worker::root_snapshot. No node is counted here -- the root node is counted by
  //    the first level of the dive, or by the search loop when there is nothing to dive.
  //    Every worker has to dive from an identical store, which is the determinism the partition
  //    rests on (see dive_to_subproblem), and gets one by running this same propagation itself.
  //    Propagating once before the workers are cloned would do as well. `fixpoint_iterations`
  //    therefore contains N root propagations at -p N rather than one.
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
    //     leaf exits. Diving to a claimed index would re-derive a node already known to be closed
    //     and throw the result away, and needs no accounting of its own -- the claimer accounted
    //     all of [L, T) at once.
    //
    //     `is_claimed` is lock-free and may be stale, which is sound in one direction only: a
    //     settled subtree never becomes unsettled, so a claim this read misses costs exactly one
    //     dive, whereas a claim it does see is always real. Nothing other than an `is_claimed`
    //     answer may send a worker down this path: a subproblem skipped with no claim behind it
    //     is a silently lost solution.
    //
    //     The next index is taken HERE, not at section G, which `continue` never reaches, and
    //     `at_problem_root` is left unwritten because this runs before section C, so the store
    //     has not moved. Printing is safe: `is_claimed` takes no lock, so `print_lock` is never
    //     nested inside `claim_lock`.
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
    //    at the root and drained the queue. The queue is left empty after a restore too: the
    //    snapshot is a fixpoint, so no constraint has anything to do before the first decision.
    if(!at_problem_root) {
      W.wl.reset();                       // an is_bot early exit can leave stale entries behind
      W.store.restore(W.problem_root_snapshot);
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
      //    The claimer accounts for the whole range at once, whether or not it holds the
      //    leftmost index of it, and the losers add nothing: one winner reports the leaf and
      //    that same winner counts it. Two independent single-winner rules for one job is what
      //    let a subtree be reported twice while being counted once.
      //
      //    There is no raise here because `claim_settled` already raised the counter past T
      //    while holding `claim_lock`, which is strictly stronger: deferring the raise to this
      //    point would leave the counter dealing out indices of an already-settled subtree for
      //    the whole return trip. The upshot is that `eps_solved + eps_skipped` adds up to
      //    `num_subproblems` at every worker count, as long as the run was not cut short and
      //    the claim table never ran out of slots.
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
      // next_unassigned_var is reset along with it: index i means a different variable in a
      // different strategy (var_at is vars[i].vid() when vars is non-empty and the variable
      // number itself when it is empty), so clamping the strategy up to 1 while keeping an index
      // into strategy 0 would silently skip the variables before it in strategy 1.
      if(P.solve_first_strategy > 0) {      // i.e. there is an EPS strategy at index 0
        W.current_strategy    = battery::max(1, W.current_strategy);
        W.next_unassigned_var = 0;
      }
      solve_subproblem(P, W, G, cp, start);
      // Count the subproblem only if it was searched to the end: an interrupted one has not been.
      // Reading `stop` is enough to tell the two apart because worker_must_stop raises it for
      // EVERY way a search can be interrupted, the timeout and the signal included -- a search
      // loop that broke out without saying so would be counted here as a subproblem solved.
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

/** Solve the preprocessed problem `cp`, where the domains of the variables are intervals of type `Itv`. */
template <class Itv>
void solve(CP<Itv>& cp, const std::chrono::steady_clock::time_point& start) {
  cp.stats.print_stat("abstract_domain", name_of_abstract_domain<Itv>());

  // -p N search threads. SharedProgress has to be told how many there are: worker i starts on
  // subproblem i, so the counter of unclaimed subproblems starts just past the last worker.
  // Asking for more workers than there are subproblems is allowed and costs only the idle slots.
  //
  // This has to come BEFORE the subproblem derivation below, and the order is user-visible: the
  // derivation multiplies or_nodes by subproblems_factor (300 by default), so from
  // or_nodes > 2^30 / 300 onwards it is the derivation that runs out of range first and reports
  // `subproblems_power 31 exceeds the maximum of 30` -- an internal number the user never typed
  // -- for what is really a `-p` out of range.
  const size_t num_workers = validated_num_workers(cp.config.or_nodes);
  // How many subproblems to carve out. It must be derived from or_nodes AS GIVEN: with no flag at
  // all or_nodes is 0, the factor multiplies out to 0 and the result is 2^0 == 1 subproblem,
  // which is the plain sequential search. -sub takes precedence and bypasses the derivation
  // entirely. Hence also why the normalization below cannot move up here.
  const int subproblems_power = derive_subproblems_power(
    cp.config.subproblems_power, cp.config.or_nodes, cp.config.subproblems_factor);
  // The dive reads the path to subproblem k off the bits of k, so the two numbers below are two
  // names for one decomposition and eps_driver's skip arithmetic is only correct while
  // num_subproblems == 1 << subproblems_power. Nothing enforces that inside eps_driver; it is
  // established here, and this is the only call site.
  const size_t num_subproblems = size_t{1} << subproblems_power;
  // Only now may or_nodes be normalized, and it has to be: print_mzn_statistics passes it on as
  // the VERBOSITY argument of Statistics::print_mzn_statistics, where 0 drops the human-readable
  // "[0.00M]" line that nodes, fixpoint_iterations and num_deductions each print. (or_nodes
  // doubling as a verbosity level is an upstream quirk, not something this file introduces.)
  cp.config.or_nodes = battery::max(size_t{1}, cp.config.or_nodes);

  SharedProblem<Itv> P(
    *cp.iprop,
    cp.store->vars(),
    cp.strategies,
    cp.config.eps_var_order != "default",
    cp.objective.is_satisfaction() ? -1 : cp.minimize_obj_var.vid());
  SharedProgress<Itv> G(num_workers);

  // Every worker's state is allocated here, on the main thread, while there is still only one
  // thread: see WorkerSlot for why that is required and not merely tidy. Held by pointer so that
  // the addresses the threads below capture cannot move, and declared after `cp` so that the
  // slots -- which share `cp.iprop`'s bytecodes -- are destroyed before their owner.
  std::vector<std::unique_ptr<WorkerSlot<Itv>>> workers;
  workers.reserve(num_workers);
  for(size_t i = 0; i < num_workers; ++i) {
    workers.push_back(std::make_unique<WorkerSlot<Itv>>(P, cp, i));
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
  // in src/turbo.cpp whose whole purpose is to turn an exception into a diagnostic and a non-zero
  // exit, leaving SIGABRT and silence. The same applies to anything eps_driver itself can throw.
  // So: stop the peers, join every thread that was started, and let the exception out.
  try {
    for(size_t i = 1; i < num_workers; ++i) {
      Worker<Itv>* W = &workers[i]->worker;
      std::exception_ptr* error = &worker_errors[i - 1];
      search_threads.emplace_back(
        [&P, W, &G, &cp, num_subproblems, subproblems_power, start, error]{
          // A spawned thread cannot let an exception escape its top-level function -- that is
          // std::terminate by definition -- so it is parked here and rethrown on the main thread
          // after the join.
          try {
            eps_driver(P, *W, G, cp, num_subproblems, subproblems_power, start);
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
    eps_driver(P, workers[0]->worker, G, cp, num_subproblems, subproblems_power, start);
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
  for(const std::unique_ptr<WorkerSlot<Itv>>& slot : workers) {
    merge_worker_stats(cp, slot->worker);
  }
  extract_best_store(P, cp, workers);
  finalize_stats(cp, start, num_workers, num_subproblems);
  cp.print_final_solution();
  // Through Statistics::print_stat, which is public and honours `print_statistics`, so these
  // lines need no change to statistics.hpp. They go BEFORE print_mzn_statistics because that call
  // ends with `%%%mzn-stat-end`: a line printed after it would sit outside the terminated block
  // and not reliably be read as a statistic.
  cp.stats.print_stat("cpu3_claims_lost", G.claims_lost.load());
  cp.stats.print_stat("cpu3_dives_skipped", G.dives_skipped.load());
  cp.stats.print_stat("cpu3_claim_overflow", G.claim_overflow.load());
  cp.print_mzn_statistics();
}

} // namespace cpu3

void cpu_solve3(const Configuration<battery::standard_allocator>& config) {
  std::cout << "% Solver: cpu_solve3 \n" << std::endl;
  if(config.universe != UniverseKind::AUTO) {
    printf("%% WARNING: -arch cpu3 ignores -universe (it always uses the lightest sound universe).\n");
  }
  auto start = std::chrono::steady_clock::now();

  CP<Itv64Inf> cp(config);
  cp.preprocess();                     // pointers to cp.store / cp.iprop are only valid after this
  if(cp.iprop->is_bot()) {
    cp.print_final_solution();
    cp.print_mzn_statistics();
    return;
  }
  switch(select_universe<int>(*cp.store, *cp.iprop).kind) {
    case UniverseKind::B32: { CP<Itv32Bounded> light(cp); cpu3::solve(light, start); break; }
    case UniverseKind::INF32: { CP<Itv32Inf> light(cp); cpu3::solve(light, start); break; }
    default: cpu3::solve(cp, start); break;
  }
}

#endif
