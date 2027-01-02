// Copyright 2026 Ching-Yao Tang
//
// Multi-threaded CPU solver, selected with -arch cpu.
//
// Decomposition. The search tree is cut into 2^d subproblems (-sub d, or derived from -p).
// Subproblem k is reached by diving d decisions down from the root, reading the bits of k as
// left/right choices. -p N runs N search threads, the main thread included, and each of them
// takes the next subproblem from a shared counter. d == 0 is the plain sequential search.
//
// Claims. A dive can meet a leaf above its subproblem root. All the subproblems below that leaf
// share the path down to it, so several workers can meet the same leaf. The first one claims the
// whole range of subproblems and is the only one to report the leaf; the others stay silent or
// skip the range. Hence each solution is reported exactly once, see SharedProgress::claims.
//
// State. SharedProblem is only read once built, SharedProgress is written by every worker, and a
// Worker belongs to a single thread. `claim_lock` and `print_lock` are never held together.
//
// Propagation is change-driven: only the constraints of the variables that changed run again.
//
// What to expect from the output:
// - Satisfaction: num_solutions counts distinct solutions, whatever -p, -sub and -n are.
// - Optimization: num_solutions counts the improving solutions met on the way, so with several
//   workers it varies from run to run, and -n is ignored. With -i, a solution is printed only if
//   it improves on those of every worker. If some variables are unbounded, whether the optimum is
//   proven can vary too.
// - -cutnodes is a budget per worker.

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

namespace cpu {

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

/** The number d of dive levels, for 2^d subproblems: -sub if given, otherwise derived from -p.
 *  With neither, or_nodes is 0 and so is the result, which is the sequential search. */
inline int derive_subproblems_power(int explicit_power, size_t or_nodes, size_t factor) {
  // Small enough for the shifts below and for SharedProgress::pack_claim.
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

/** The number of search threads: or_nodes, where 0 (no -p) means one. */
inline size_t validated_num_workers(size_t or_nodes) {
  // Each worker is a thread with its own copy of the store, so an absurd -p is refused.
  constexpr size_t max_workers = 1024;
  if(or_nodes > max_workers) {
    fprintf(stderr, "%% ERROR: -p %zu exceeds the maximum of %zu search threads.\n",
            or_nodes, max_workers);
    exit(EXIT_FAILURE);
  }
  return battery::max(size_t{1}, or_nodes);
}

/** Which child the path to subproblem k takes at this dive level: 0 is left, 1 is right. */
inline size_t branch_index(size_t k, int remaining_depth) {
  return (k & (size_t{1} << remaining_depth)) >> remaining_depth;
}

/** The end T of the range [L, T) of subproblems that share k's path down to this level. */
inline size_t skip_target(size_t k, int remaining_depth) {
  return ((k >> remaining_depth) + 1) << remaining_depth;
}

/** The start L of that range. */
inline size_t subtree_base(size_t k, int remaining_depth) {
  return (k >> remaining_depth) << remaining_depth;
}

/** What the search threads share and only read. */
template <class Itv>
struct SharedProblem {
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): the constraints depending on each variable.
  battery::vector<int> csr;            // at most 3 * C ints (operand de-duplication below)
  battery::vector<int> csr_offset;     // V + 1 ints; csr_offset[v]..csr_offset[v+1] are v's constraints

  const StrategiesType<Itv>& strategies;
  // The first strategy used by the dive, and by the search below it. -eps_var_order inserts at
  // index 0 a strategy meant for the dive only, so the search has to skip it.
  int   dive_first_strategy;           // always 0: the dive branches on the EPS strategy, if any
  int   solve_first_strategy;          // has_eps_strategy ? 1 : 0
  // The variable to minimize, or -1 for a satisfaction problem.
  int   obj_vid;

  /** `iprop` is only read here: each worker deduces through its own copy, see Worker::iprop. */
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
    // The distinct variables of a constraint x = y op z.
    auto for_each_dep = [&](int c, auto f) {
      auto bc = iprop.load_deduce(c);
      int vx = bc.x, vy = bc.y, vz = bc.z;
      f(vx);
      if(vy != vx) { f(vy); }
      if(vz != vx && vz != vy) { f(vz); }
    };
    // Count, prefix sum, scatter.
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ ++csr_offset[v + 1]; });
    }
    for(int v = 0; v < num_vars; ++v) {
      csr_offset[v + 1] += csr_offset[v];
    }
    csr.resize(csr_offset[num_vars]);
    battery::vector<int> cursor(csr_offset);
    for(int c = 0; c < num_constraints; ++c) {
      for_each_dep(c, [&](int v){ csr[cursor[v]++] = c; });
    }
  }

  // WorklistQueue keeps references into this object, so it can be neither copied nor moved.
  SharedProblem(const SharedProblem&) = delete;
  SharedProblem(SharedProblem&&) = delete;
};

/** What the search threads share and write. The bound only prunes and the counter only hands out
 *  subproblems: the answer comes from the reduction over the workers at the end.
 *
 *  The bound is not a `lala::UB` over `battery::atomic_memory` because its `meet` is not an atomic
 *  read-modify-write: a better bound could be lost when two threads overlap. */
template <class Itv>
struct SharedProgress {
  /** The value of the bound when none has been published. */
  static constexpr value_t<Itv> no_bound = Itv::ub_type::top().load();

  std::atomic<value_t<Itv>> global_best_bound;
  std::atomic<size_t>  next_subproblem;
  std::atomic<bool>    stop;             // the only cooperative termination signal
  std::atomic<size_t>  solutions_found;  // satisfaction problems only: the -n limit is global

  /** Held by any worker that writes to stdout. On a cache line of its own, because the search
   *  polls the atomics above at every node. */
  alignas(64) std::mutex print_lock;

  // ---- Claims --------------------------------------------------------------------------------
  // The dive to subproblem k ends early when it meets a leaf r levels above the subproblem root.
  // The 2^r subproblems [L, L + 2^r) below that leaf share the path down to it, so the dive to any
  // of them meets the same leaf. For example with d = 3, the dives to 010 and 011 both meet a leaf
  // at the end of the path 01 (r = 1), and the range is [2, 4).
  //
  // The claim (L, r) records that this leaf has been met:
  // - the worker that inserts it is the only one to report the leaf;
  // - `next_subproblem` is raised past the range, so that no other worker is sent there;
  // - a worker that was already sent there skips its dive (is_claimed) or, if it is already diving,
  //   fails to claim the leaf and stays silent.

  /** The size of both tables below. One slot per worker is enough, see `claim_overflow`. */
  const size_t num_workers;

  /** In each slot, a claim (L, r) or NO_CLAIM. It is packed into a single word because
   *  `is_claimed` reads it without the lock: mixing the L of one claim with the r of another would
   *  make a worker skip a subproblem that nobody has solved. */
  std::unique_ptr<std::atomic<uint64_t>[]> claims;

  /** The subproblem each worker is on. Not atomic: it is only accessed under `claim_lock`. */
  std::unique_ptr<size_t[]> current_idx;

  /** Makes taking a subproblem and inserting a claim exclude each other, so that `claim_settled`
   *  knows exactly which claims are still in use. */
  std::mutex claim_lock;

  /** Statistics, not read by the search. */
  std::atomic<size_t> claims_lost;      // claim_settled returned false: someone else reports
  std::atomic<size_t> dives_skipped;    // a dive not taken because its index was already claimed
  /** Claims that found no usable slot; the leaf is still reported, possibly twice. Expected to be
   *  0: a claim is in use only while a worker is on its range, the ranges are disjoint, and the
   *  claimer is on the new one, so at most `num_workers - 1` slots are in use. */
  std::atomic<size_t> claim_overflow;

  /** Worker i starts on subproblem i, so the counter starts at `num_workers`. */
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
      current_idx[i] = i;
    }
  }

  /** Tighten the shared bound. \return true if `v` improved it. */
  bool publish_bound(value_t<Itv> v) {
    value_t<Itv> current = global_best_bound.load();
    // A failed compare_exchange_weak reloads `current`, so `v` is compared again.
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

  /** A free slot. No claim packs to 0 because r >= 1. */
  static constexpr uint64_t NO_CLAIM = 0;

  /** r is in the low 8 bits. L takes at most 30 bits, see derive_subproblems_power. */
  static uint64_t pack_claim(size_t L, int r) {
    return (uint64_t(L) << 8) | uint64_t(r);
  }

  /** Decode a claim into its range [L, T). */
  static void unpack_claim(uint64_t word, size_t& L, size_t& T) {
    L = size_t(word >> 8);
    T = L + (size_t{1} << (word & 0xff));
  }

  /** \return the next subproblem, or an index >= num_subproblems if none is left.
   *  The index is recorded under the same lock, otherwise a claim this worker is about to enter
   *  could be considered unused and be replaced. */
  size_t take_next_subproblem(size_t worker_id) {
    std::lock_guard<std::mutex> guard(claim_lock);
    const size_t k = next_subproblem.fetch_add(1);
    current_idx[worker_id] = k;
    return k;
  }

  /** For the tests: put a worker on subproblem `k`. */
  void current_idx_for_test(size_t worker_id, size_t k) {
    std::lock_guard<std::mutex> guard(claim_lock);
    current_idx[worker_id] = k;
  }

  /** Claim the range [L, L + 2^r), with r >= 1.
   *  \return true if the caller has to report the leaf, false if a peer has already claimed it.
   *
   *  If no worker is on the range of a claim, this claim cannot stop anyone any more and its slot
   *  is reused. Without a usable slot, the answer is true: a solution reported twice is better than
   *  a solution lost. */
  bool claim_settled(size_t L, int r) {
    // (0, 0) packs to NO_CLAIM and would match a free slot, which would lose a solution. No caller
    // does that; the early return protects release builds.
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

  /** Is subproblem `k` in a claimed range? Lock-free: missing a claim only costs a useless dive,
   *  and a claim that is found is always real because words are read whole. */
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

  /** Satisfaction only: take one of the `limit` places for a solution (-n, where 0 means no limit).
   *  \return the place, counting from 1, or 0 if none is left and the solution must be discarded.
   *  The worker that gets the place `limit` stops the search.
   *
   *  It returns the place and not a flag because reading the counter again would be a race: peers
   *  may have taken places meanwhile, and a worker would discard a solution it has a place for. */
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

/** The constraints waiting to be propagated: a FIFO queue without duplicates, one per worker. */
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
  /** Enqueue the constraints depending on `vid`. */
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

  /** Call run(c) on each queued constraint until the queue is empty or must_stop() is true.
   *  \return the number of calls. */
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

/** How many levels of the current branch a worker keeps, see save_node. Backtracking mostly goes up
 *  by a few levels, so more of them hardly helps, and each one costs a whole store per worker. */
constexpr int saved_levels = 16;

/** A node to backtrack to: its propagated store and its cursor. Both are needed, because the cursor
 *  of a deeper node would skip variables that are unassigned again, and solutions would be lost. */
template <class Itv>
struct SavedNode {
  typename IStore<Itv>::template snapshot_type<StoreAlloc<Itv>> store;
  int strategy;
  int next_var;
  int depth;    // -1 if nothing was saved here yet

  explicit SavedNode(const StoreAlloc<Itv>& alloc): store(alloc), strategy(0), next_var(0), depth(-1) {}
};

/** The search state of one thread. Its domains are owned by a WorkerSlot. */
template <class Itv>
struct Worker {
  // Domain state
  IStore<Itv>& store;
  // One per worker, because PIR::deduce modifies the store. The bytecodes are shared.
  IProp<Itv>& iprop;
  // The propagated root of the current subproblem, used to backtrack to the nodes that are not in
  // `saved_nodes`. Set by solve_subproblem.
  typename IStore<Itv>::template snapshot_type<StoreAlloc<Itv>> root_snapshot;
  // The cursor at that root, restored together with it.
  int root_strategy;
  int root_next_var;
  // The node at depth d is in saved_nodes[d % saved_levels], see save_node.
  std::vector<SavedNode<Itv>> saved_nodes;

  // Search state
  battery::vector<LightBranch<Itv>> decisions;
  int depth;
  int current_strategy;
  int next_unassigned_var;
  // The index of this worker in SharedProgress::current_idx.
  const size_t id;
  // The subproblem this worker is on.
  size_t subproblem_idx;

  // Propagation state
  WorklistQueue wl;

  // Branch-and-bound state
  bool    has_best;
  value_t<Itv> best_bound;
  LIStore<Itv>& best_store;

  // Merged into `cp.stats` at the end.
  Statistics<BasicAlloc<Itv>> stats;

  Worker(const SharedProblem<Itv>& P, IStore<Itv>& store, IProp<Itv>& iprop, LIStore<Itv>& best_store, size_t id)
   : store(store)
   , iprop(iprop)
   , root_snapshot(store.snapshot(store.get_allocator()))
   , root_strategy(P.solve_first_strategy), root_next_var(0)
   , saved_nodes(saved_levels, SavedNode<Itv>(store.get_allocator()))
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

/** A Worker with the domains and the allocators it uses. The main thread builds all the slots
 *  before starting the search threads.
 *
 *  The allocators must not be shared: battery::statistics_allocator counts its references in a
 *  plain `size_t`, and the workers allocate snapshots during the search, so it would be a data
 *  race. `deps` must not be shared either, or every worker would get the same store. */
template <class Itv>
struct WorkerSlot {
  // The order matters: each member is built from the previous ones.
  BasicAlloc<Itv>  basic_alloc;
  PropAlloc<Itv>   prop_alloc;
  StoreAlloc<Itv>  store_alloc;
  AbstractDeps<BasicAlloc<Itv>, PropAlloc<Itv>, StoreAlloc<Itv>> deps;
  abstract_ptr<IStore<Itv>>  store;
  abstract_ptr<IProp<Itv>>   iprop;
  abstract_ptr<LIStore<Itv>> best_store;
  Worker<Itv> worker;

  /** `idx` is both the index of the worker and its first subproblem. */
  WorkerSlot(const SharedProblem<Itv>& P, const CP<Itv>& cp, size_t idx)
   : basic_alloc(), prop_alloc(), store_alloc()
   , deps(true, basic_alloc, prop_alloc, store_alloc)
   // Both are cloned through the same `deps`, so that `iprop` deduces on this very `store`.
   , store(deps.template clone<IStore<Itv>>(cp.store))
   , iprop(deps.template clone<IProp<Itv>>(cp.iprop))
   , best_store(battery::allocate_shared<LIStore<Itv>, BasicAlloc<Itv>>(basic_alloc, *cp.best, basic_alloc))
   , worker(P, *store, *iprop, *best_store, idx)
  {
    worker.subproblem_idx = idx;
  }

  // `worker` holds references into this object.
  WorkerSlot(const WorkerSlot&) = delete;
  WorkerSlot(WorkerSlot&&) = delete;
};

/** Whether this worker must stop: timeout, signal, or a peer asked for it. Every worker calls it at
 *  every node, since any of them can run out of subproblems before the others.
 *  CP::check_timeout and CP::must_quit are not used because they write to `cp.stats`, which is
 *  shared by the workers. */
template <class Itv>
inline bool worker_must_stop(Worker<Itv>& W, SharedProgress<Itv>& G, const CP<Itv>& cp,
                             const std::chrono::steady_clock::time_point& start) {
  if(G.stop.load(std::memory_order_relaxed)) {
    // Whatever the reason, a part of the tree is left unexplored.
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
  // Only the worker that raises the flag prints the message.
  const bool already_stopped = G.stop.exchange(true);
  if(timed_out && !already_stopped && cp.config.verbose_solving) {
    std::lock_guard<std::mutex> printing(G.print_lock);
    printf("%% CPU: Timeout reached.\n");
  }
  return true;
}

/** Propagate until the queue is empty or the store is bot. \return the number of deductions. */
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

/** The number of variables of strategy `s`. An empty `vars` means all the variables. */
template <class Itv>
inline int strategy_size(const SharedProblem<Itv>& P, int s) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? P.num_vars : static_cast<int>(vars.size());
}

/** The id of the i-th variable of strategy `s`. */
template <class Itv>
inline int var_at(const SharedProblem<Itv>& P, int s, int i) {
  const auto& vars = P.strategies[s].vars;
  return vars.empty() ? i : vars[i].vid();
}

/** The domain of the i-th variable of strategy `s`. */
template <class Itv>
inline const Itv& dom_at(const SharedProblem<Itv>& P, const Worker<Itv>& W, int s, int i) {
  return W.store[var_at(P, s, i)];
}

/** Both bounds have to be finite: splitting [0, +inf) with `indomain_min` would never end. */
template <class Itv>
inline bool is_splittable(const Itv& dom) {
  return dom.lb().load() != dom.ub().load()
      && !dom.lb().is_top() && !dom.ub().is_top();
}

/** Move the cursor to the first variable that is not assigned. It must not go past an unbounded
 *  variable: propagation may still bound it, and its solutions would be lost. */
template <class Itv>
inline void move_cursor_to_next_unassigned(const SharedProblem<Itv>& P, Worker<Itv>& W) {
  while(W.current_strategy < static_cast<int>(P.strategies.size())) {
    int n = strategy_size(P, W.current_strategy);
    while(W.next_unassigned_var < n) {
      const Itv& dom = dom_at(P, W, W.current_strategy, W.next_unassigned_var);
      if(dom.lb().load() != dom.ub().load()) {
        return;
      }
      W.next_unassigned_var++;
    }
    W.current_strategy++;
    W.next_unassigned_var = 0;
  }
}

enum class SelectResult {
  SPLIT,
  ALL_ASSIGNED,
  NO_SPLITTABLE
};

/** The splittable variable with the best key, the first one on a tie. `key` returns a UB to
 *  select the smallest value, and an LB to select the largest. */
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

/** Pick a splittable variable of strategy `s`, from index `from`, following its variable order. */
template <class Itv>
inline bool pick_by_order(const SharedProblem<Itv>& P, const Worker<Itv>& W, int s, int from, int& out) {
  const auto& strat = P.strategies[s];
  switch(strat.var_order) {
    // RANDOM: the variables have been shuffled by the preprocessing.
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

/** Select the next variable to branch on, and its value order. */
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

/** Push the decision to branch on `x`, with the same branches as SplitStrategy::make_branch. */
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
  assert(l != u);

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
      // Not supported on intervals, but reachable with `-eps_value_order median`. abort() and not
      // exit(), which would destroy objects that the other threads are using.
      assert(false);
      {
        std::lock_guard<std::mutex> printing(G.print_lock);
        printf("%% ERROR: push_decision received ValueOrder::MEDIAN, which the interval domain "
               "does not support.\n");
        fflush(stdout);
      }
      abort();
  }

  // ropes[i] is the depth to backtrack to once child i is explored, or -1 if the search is over.
  // The right child inherits it from the parent.
  b.ropes[0] = W.depth + 1;
  b.ropes[1] = W.depth > 0
             ? W.decisions[W.depth - 1].ropes[W.decisions[W.depth - 1].current_idx]
             : -1;                              // the root decision is exhausted -> whole tree done
  ++W.depth;
}

/** Record the solution in the store. \return true if the search must stop because of -n. */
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
    // Published at once, to prune the subtrees of the other workers too.
    improves_on_peers = G.publish_bound(v);
    W.stats.timers.update_timer(Timer::LATEST_BEST_OBJ_FOUND, start);
  }
  // An optimization problem ignores -n, because proving the optimum requires the whole tree.
  else if(cp.config.stop_after_n_solutions != 0) {
    // Take a place before counting or printing the solution: num_solutions, which is summed over
    // the workers, must not exceed the limit.
    const size_t place = G.count_solution(cp.config.stop_after_n_solutions);
    if(place == 0) {
      // No place left: this solution is not part of the answer.
      W.stats.exhaustive = false;
      return true;
    }
    reached_limit = (place == cp.config.stop_after_n_solutions);
  }
  W.store.extract(W.best_store);      // copies the whole data array and marks it non-bot
  ++W.stats.solutions;
  // The objective printed with -i must only improve, because a FlatZinc reader takes the last
  // solution for the optimum. So it has to be better than those of every worker, not only ours.
  if(improves_on_peers && cp.is_printing_intermediate_sol()) {
    // print_solution only writes to stdout, so `print_lock` is enough.
    std::lock_guard<std::mutex> printing(G.print_lock);
    // Checked again under the lock: a peer may have found better while this worker waited.
    if(P.obj_vid < 0 || W.best_bound == G.global_best_bound.load()) {
      cp.print_solution(W.best_store);
    }
  }
  if(reached_limit) {
    W.stats.exhaustive = false;
    G.stop.store(true);
    return true;
  }
  return false;
}

/** Whether all the propagators are entailed. */
template <class Itv>
inline bool all_entailed(const SharedProblem<Itv>& P, const Worker<Itv>& W) {
  for(int i = 0; i < P.num_constraints; ++i) {
    if(!W.iprop.ask(i)) { return false; }
  }
  return true;
}

/** Assign each remaining variable to a value of its domain. Only valid if all_entailed: any value
 *  is then a solution. */
template <class Itv>
inline void materialize_free_vars(const SharedProblem<Itv>& P, Worker<Itv>& W) {
  for(int i = 0; i < P.num_vars; ++i) {
    const Itv& dom = W.store.project(i);
    if(dom.lb().load() == dom.ub().load()) { continue; }
    value_t<Itv> v = !dom.lb().is_top() ? dom.lb().load()
              : !dom.ub().is_top() ? dom.ub().load()
              : value_t<Itv>{0};
    W.store.embed(i, Itv(v));
  }
}

/** Close a leaf that is not a failure: `r` is ALL_ASSIGNED or NO_SPLITTABLE. Also called by the
 *  dive, since a solution can be above a subproblem root.
 *  \return true if the search must stop. */
template <class Itv>
inline bool close_leaf(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                       SelectResult r,
                       const std::chrono::steady_clock::time_point& start) {
  if(r == SelectResult::ALL_ASSIGNED) {
    // The constraints are ternary and at a fixpoint, so they hold once all variables are assigned:
    // no need to check entailment. The last strategy covers every variable (push_default_strategy).
    return record_solution(P, W, G, cp, start);
  }
  // The remaining variables are unbounded, and this node is not explored further. Unless its best
  // solution is known, neither optimality nor unsatisfiability can be claimed.
  if(P.obj_vid >= 0 && W.store.project(P.obj_vid).lb().is_top()) {
    // The objective has no finite best value in this node, so there is no solution to report.
    W.stats.exhaustive = false;
    if(cp.config.verbose_solving >= 1) {
      std::lock_guard<std::mutex> printing(G.print_lock);
      printf("%% WARNING: objective has no finite lower bound, "
             "search is not exhaustive\n");
    }
  }
  else if(all_entailed(P, W)) {
    // Any assignment of the remaining variables is a solution: report one of them. It takes the
    // lower bound of the objective, so it is the best of this node. Without an objective, the
    // other solutions are missing.
    if(P.obj_vid < 0) { W.stats.exhaustive = false; }
    materialize_free_vars(P, W);
    return record_solution(P, W, G, cp, start);
  }
  else {
    W.stats.exhaustive = false;
    if(cp.config.verbose_solving >= 1) {
      std::lock_guard<std::mutex> printing(G.print_lock);
      printf("%% WARNING: infinite element detected during branching, "
             "search is not exhaustive\n");
    }
  }
  return false;
}

/** Dive from the problem root to the root of subproblem `k`: `d` branching decisions given by the
 *  bits of `k`, most significant first. They are applied to the store but not kept on the decision
 *  stack, so that the search can start at depth 0 as if the subproblem were a whole problem.
 *
 *  The dive must be deterministic: every worker has to reach the same node by the same path,
 *  otherwise the subproblems are not a partition of the tree. This is why the objective bound,
 *  which depends on the timing of the workers, is not applied here.
 *
 *  If the dive meets a leaf, only the worker that claims it reports it, see SharedProgress::claims.
 *
 *  \param remaining_depth out: the number of levels that were left when the dive ended.
 *  \param i_claimed out: true if the dive met a leaf and this worker claimed it.
 *  \return true if the root of the subproblem was reached; false on a leaf, or if the search must
 *  stop (SharedProgress::stop tells them apart). */
template <class Itv>
inline bool dive_to_subproblem(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                               size_t k, int d, int& remaining_depth, bool& i_claimed,
                               const std::chrono::steady_clock::time_point& start) {
  remaining_depth = d;
  i_claimed = false;
  // A leaf met here settles the 2^remaining_depth subproblems below it. `remaining_depth` is at
  // least 1 in this loop: after it, the node is the root of subproblem k and concerns no other.
  while(remaining_depth > 0) {
    if(worker_must_stop(W, G, cp, start)) { return false; }

    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += fixpoint_step(W);
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    W.stats.nodes++;
    bool stop_now = (W.stats.nodes >= cp.config.stop_after_n_nodes);
    if(stop_now) {
      W.stats.exhaustive = false;
    }

    // `stop_now` is applied after this analysis, so that a solution at the last node counts.
    if(W.store.is_bot()) {
      // Only the claimer counts the failure: the other workers on this range meet the same one.
      i_claimed = G.claim_settled(subtree_base(k, remaining_depth), remaining_depth);
      if(i_claimed) { W.stats.fails++; }
      else { G.claims_lost.fetch_add(1, std::memory_order_relaxed); }
      if(stop_now) { G.stop.store(true); }
      return false;
    }
    int x = -1;  ValueOrder vo;
    auto r = select_branching_var(P, W, x, vo);
    if(r != SelectResult::SPLIT) {
      // Claim, then report: a worker that loses the claim must not print the solution nor take a
      // -n place. Nothing may come in between, since nobody else will report a claimed leaf.
      i_claimed = G.claim_settled(subtree_base(k, remaining_depth), remaining_depth);
      if(i_claimed) { stop_now |= close_leaf(P, W, G, cp, r, start); }
      else { G.claims_lost.fetch_add(1, std::memory_order_relaxed); }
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
      W.wl.activate(b.var);
    }
    W.stats.stop_timer(Timer::SEARCH, t);
  }
  return true;
}

/** Save the current node before branching on it, unless it is the root, which has its own snapshot.
 *  It takes the place of the node saved `saved_levels` levels above. */
template <class Itv>
inline void save_node(Worker<Itv>& W) {
  if(W.depth == 0) { return; }
  auto& node = W.saved_nodes[W.depth % saved_levels];
  // Copied in place: VStore::snapshot would allocate memory at every node.
  node.store.resize(W.store.vars());
  for(int i = 0; i < W.store.vars(); ++i) {
    node.store[i] = W.store[i];
  }
  node.strategy = W.current_strategy;
  node.next_var = W.next_unassigned_var;
  node.depth = W.depth;
}

/** Go back to the node at `depth` on the current branch. `W.wl` must be empty.
 *
 *  A saved node with the same depth is the right one: the node at `depth` was saved when the search
 *  branched on it, and only deeper nodes were saved since then. This also holds with the nodes left
 *  by the previous subproblem, so they need not be cleared.
 *
 *  VStore::restore only widens the domains, so the current store must be included in the saved one.
 *  It is: domains only shrink below a node, and after a replay from the root, the nodes above the
 *  replayed one are never restored directly, since they were replaced before it. */
template <class Itv>
inline void restore_node(Worker<Itv>& W, int depth) {
  const auto& node = W.saved_nodes[depth % saved_levels];
  if(node.depth == depth) {
    // The saved store is a fixpoint: there is nothing to propagate.
    W.store.restore(node.store);
    W.current_strategy    = node.strategy;
    W.next_unassigned_var = node.next_var;
    return;
  }
  // The root is a fixpoint too, so only the constraints of the replayed decisions have to run.
  W.store.restore(W.root_snapshot);
  W.current_strategy    = W.root_strategy;
  W.next_unassigned_var = W.root_next_var;
  for(int i = 0; i < depth; ++i) {
    if(W.store.embed(W.decisions[i].var, W.decisions[i].current())) {
      W.wl.activate(W.decisions[i].var);
    }
  }
}

/** Search the whole subtree below the current store. */
template <class Itv>
inline void solve_subproblem(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                             const std::chrono::steady_clock::time_point& start) {
  // On a leaf, go back to the closest node with a child left to explore, see restore_node.
  while(true) {
    if(worker_must_stop(W, G, cp, start)) {
      break;
    }

    // -- I. Apply the best bound: the one shared by the workers, then this worker's own --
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
        W.wl.activate(P.obj_vid);
      }
    }

    // -- II. Propagate to a fixpoint --
    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += fixpoint_step(W);
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    // -- III. Branch, or close the leaf --
    W.stats.nodes++;
    // Counted from the subproblem root, so peakDepth does not include the dive.
    W.stats.depth_max = battery::max(W.stats.depth_max, W.depth);
    // The limit is per worker: a global one would need an atomic update at every node.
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
      auto r = cpu::select_branching_var(P, W, x, vo);
      if(r == cpu::SelectResult::SPLIT) {
        cpu::save_node(W);
        cpu::push_decision(W, G, x, vo);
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
        if(W.store.embed(b.var, b.next())) {
          W.wl.activate(b.var);
        }
        is_leaf = false;
      }
      else {
        is_leaf = true;
        stop_now |= cpu::close_leaf(P, W, G, cp, r, start);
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
      cpu::restore_node(W, W.depth - 1);
      // Move on to the other child.
      auto& b = W.decisions[W.depth - 1];
      if(W.store.embed(b.var, b.next())) {
        W.wl.activate(b.var);
      }
    }
    W.stats.stop_timer(Timer::SEARCH, t);
  }
}

/** Add the statistics of a worker to `cp.stats`. The timers are summed over the workers, except
 *  the time of the best solution, for which the earliest is kept. */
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

/** Copy the best solution of all the workers into `cp.best`. On a tie, take the earliest one, so
 *  that it matches the time reported. */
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

/** Set the statistics of the whole run, once the workers are merged. */
template <class Itv>
inline void finalize_stats(CP<Itv>& cp, const std::chrono::steady_clock::time_point& start,
                           size_t num_workers, size_t num_subproblems) {
  cp.stats.timers.update_timer(Timer::OVERALL, start);
  cp.stats.num_blocks = static_cast<int>(num_workers);
  cp.stats.eps_num_subproblems = num_subproblems;
}

/** The loop of a worker: take a subproblem, dive to its root and search it, until none is left.
 *  There are many more subproblems than workers, which balances the load. */
template <class Itv>
inline void eps_driver(const SharedProblem<Itv>& P, Worker<Itv>& W, SharedProgress<Itv>& G, CP<Itv>& cp,
                       size_t num_subproblems, int d,
                       const std::chrono::steady_clock::time_point& start) {
  // A. One pass per subproblem.
  while(W.subproblem_idx < num_subproblems) {
    if(worker_must_stop(W, G, cp, start)) { break; }

    // B. Skip a subproblem claimed by a peer: the dive would only meet the same leaf again, and
    //    the peer has already counted it. A claim is the only valid reason to skip a subproblem,
    //    otherwise its solutions would be lost.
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

    // C. Go back to the problem root. `cp.store` is already propagated (see cpu_solve), and nobody
    //    modifies it during the search, so all the dives start from the same state.
    W.wl.reset();                         // an is_bot early exit can leave stale entries behind
    cp.store->copy_to(W.store);
    W.current_strategy    = P.dive_first_strategy;
    W.next_unassigned_var = 0;
    W.depth               = 0;

    // D. Dive to the root of the subproblem.
    int remaining_depth = d;
    bool i_claimed = false;
    bool reached = dive_to_subproblem(P, W, G, cp, W.subproblem_idx, d, remaining_depth,
                                      i_claimed, start);
    if(G.stop.load(std::memory_order_relaxed)) { break; }

    if(!reached) {
      // E. The dive met a leaf. Its claimer counts the whole range, so that at the end
      //    eps_solved + eps_skipped == num_subproblems, unless the search was interrupted.
      //    `claim_settled` has already raised the counter past the range.
      if(i_claimed) {
        const size_t L = subtree_base(W.subproblem_idx, remaining_depth);
        const size_t T = skip_target(W.subproblem_idx, remaining_depth);
        W.stats.eps_skipped_subproblems += T - L;
      }
    }
    else {
      // F. Search the subproblem. If the dive used an EPS strategy, start from the next strategy,
      //    and reset the cursor since its index refers to another variable there.
      if(P.solve_first_strategy > 0) {
        W.current_strategy    = battery::max(1, W.current_strategy);
        W.next_unassigned_var = 0;
      }
      solve_subproblem(P, W, G, cp, start);
      // An interrupted subproblem is not solved.
      if(W.stats.nodes < cp.config.stop_after_n_nodes
         && !G.stop.load(std::memory_order_relaxed))
      {
        W.stats.eps_solved_subproblems += 1;
      }
    }

    // G. Take the next subproblem.
    W.subproblem_idx = G.take_next_subproblem(W.id);
  }
  if(W.stats.nodes < cp.config.stop_after_n_nodes && !G.stop.load(std::memory_order_relaxed)) {
    W.stats.num_blocks_done = 1;
  }
}

/** Solve the preprocessed problem `cp` over the universe `Itv`. */
template <class Itv>
void solve(CP<Itv>& cp, const std::chrono::steady_clock::time_point& start) {
  cp.stats.print_stat("abstract_domain", name_of_abstract_domain<Itv>());

  // Checked before deriving the subproblems, whose error message would not mention -p.
  const size_t num_workers = validated_num_workers(cp.config.or_nodes);
  // Derived before or_nodes is normalized below: 0 (no -p) has to give a single subproblem.
  const int subproblems_power = derive_subproblems_power(
    cp.config.subproblems_power, cp.config.or_nodes, cp.config.subproblems_factor);
  // The dives read the path from the bits of the index, so it must be exactly 2^subproblems_power.
  const size_t num_subproblems = size_t{1} << subproblems_power;
  // Without -p, the statistics must still report one thread.
  cp.config.or_nodes = battery::max(size_t{1}, cp.config.or_nodes);

  const SharedProblem<Itv> P(
    *cp.iprop,
    cp.store->vars(),
    cp.strategies,
    cp.config.eps_var_order != "default",
    cp.objective.is_satisfaction() ? -1 : cp.minimize_obj_var.vid());
  SharedProgress<Itv> G(num_workers);

  // Built by the main thread before the others start, see WorkerSlot.
  std::vector<std::unique_ptr<WorkerSlot<Itv>>> workers;
  workers.reserve(num_workers);
  for(size_t i = 0; i < num_workers; ++i) {
    workers.push_back(std::make_unique<WorkerSlot<Itv>>(P, cp, i));
  }

  block_signal_ctrlc();                  // once, on the main thread, before the threads exist

  std::vector<std::thread> search_threads;
  search_threads.reserve(num_workers - 1);
  // An exception thrown by a search thread is stored here, and rethrown by the main thread.
  std::vector<std::exception_ptr> worker_errors(num_workers - 1);

  // Starting a thread can fail, e.g. because of a limit on the number of processes. The threads
  // already started must be joined before the exception leaves, or std::terminate is called.
  try {
    for(size_t i = 1; i < num_workers; ++i) {
      Worker<Itv>* W = &workers[i]->worker;
      std::exception_ptr* error = &worker_errors[i - 1];
      search_threads.emplace_back(
        [&P, W, &G, &cp, num_subproblems, subproblems_power, start, error]{
          try {
            eps_driver(P, *W, G, cp, num_subproblems, subproblems_power, start);
          }
          catch(...) {
            *error = std::current_exception();
            G.stop.store(true);
          }
        });
    }
    // The main thread is worker 0.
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
  // If a worker failed, the answer is incomplete: report the failure instead.
  for(std::exception_ptr& error : worker_errors) {
    if(error) { std::rethrow_exception(error); }
  }

  // The search threads are done: reduce their results into `cp`.
  for(const std::unique_ptr<WorkerSlot<Itv>>& slot : workers) {
    merge_worker_stats(cp, slot->worker);
  }
  extract_best_store(P, cp, workers);
  finalize_stats(cp, start, num_workers, num_subproblems);
  cp.print_final_solution();
  // Before print_mzn_statistics, which ends the block of statistics.
  cp.stats.print_stat("cpu_claims_lost", G.claims_lost.load());
  cp.stats.print_stat("cpu_dives_skipped", G.dives_skipped.load());
  cp.stats.print_stat("cpu_claim_overflow", G.claim_overflow.load());
  cp.print_mzn_statistics();
}

} // namespace cpu

void cpu_solve(const Configuration<battery::standard_allocator>& config) {
  std::cout << "% Solver: cpu_solve \n" << std::endl;
  if(config.universe != UniverseKind::AUTO) {
    printf("%% WARNING: -arch cpu ignores -universe (it always uses the lightest sound universe).\n");
  }
  auto start = std::chrono::steady_clock::now();

  CP<Itv64Inf> cp(config);
  cp.preprocess();                     // pointers to cp.store / cp.iprop are only valid after this
  // Propagate the root once for all the workers, and before select_universe, which looks at its
  // bounds. The preprocessing does not guarantee a fixpoint: it propagates the constraints before
  // rewriting them, and only when it simplifies the problem.
  GaussSeidelIteration().fixpoint(cp.iprop->num_deductions(),
    [&](size_t i) { return cp.iprop->deduce(i); },
    [&]() { return cp.iprop->is_bot(); });
  if(cp.config.disable_simplify || cp.config.input_format() == InputFormat::TCN) {
    // Without constraints, this only copies the domains into the constants of the simplifier. They
    // are converted to the selected universe too, and were unbounded until now.
    SimplifierStats unused_stats;
    unused_stats.prepare_next_iteration();
    cp.simplifier->eliminate_useless_variables(
      FormulaArena<battery::standard_allocator>(), {}, unused_stats);
  }
  if(cp.iprop->is_bot()) {
    cp.print_final_solution();
    cp.print_mzn_statistics();
    return;
  }
  // On CPU, 32-bit integers are faster than floats, and they are sound whenever floats are.
  switch(select_universe(*cp.store, *cp.iprop).kind) {
    case UniverseKind::BFLOAT:
    case UniverseKind::B32: { CP<Itv32Bounded> light(cp); cpu::solve(light, start); break; }
    case UniverseKind::INFFLOAT:
    case UniverseKind::INF32: { CP<Itv32Inf> light(cp); cpu::solve(light, start); break; }
    default: cpu::solve(cp, start); break;
  }
}

#endif
